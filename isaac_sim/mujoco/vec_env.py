"""MuJoCo PostFire 환경을 spawn 작업자에 고정 배정해 CPU에서 병렬 실행한다.
PolicyIO와 Rewards가 관측·구동·접촉 이력과 추종 척도를 각 환경에 보관한다.
train.py의 중앙 actor와는 NumPy 배열과 종료한 에피소드의 집계만 주고받는다.
"""

from copy import copy
import math
import multiprocessing as mp
import traceback

import mujoco
import numpy as np

import evaluate as ev
import spawn
from contacts import EPISODE_STEPS, STEP_S
from policy_io import JOINT_NAMES, PolicyIO
from rewards import Rewards, reward_weights, tracking_stds

HORIZON = 24
ISAAC_ENVS = 2048
STAGES = (
    (0, 15., ((-.3, .5), (-.2, .2), (-.5, .5))),
    (300, 18., ((-.5, .8), (-.3, .3), (-.8, .8))),
    (800, 20., ((-.6, .96), (-.36, .36), (-.96, .96))),
)
VELOCITY = (.5, .3, .2, .3, .3, .5)
COMMAND_STEPS = round(10 / STEP_S)


def stage_index(iteration, samples, unit):
    progress = iteration if unit == "iter" else samples // (ISAAC_ENVS * HORIZON)
    return max(i for i, (start, _, _) in enumerate(STAGES) if start <= progress)


def stage_commands(stage, split):
    return STAGES[1 if split and stage == 2 else stage][2]


def environment_config(options):
    c = options.copy()
    c["weights"] = reward_weights(c["reward_profile"], c["reward_weight"])
    c["linear_tracking_std"], c["yaw_tracking_std"] = tracking_stds(
        c["reward_profile"], c.get("linear_tracking_std"), c["yaw_tracking_std"])
    c["stages"] = [
        dict(start_iter=i, start_samples=i * ISAAC_ENVS * HORIZON, max_slope_deg=s,
             command_ranges=stage_commands(k, c["split_curriculum"]))
        for k, (i, s, _) in enumerate(STAGES)
    ]
    c.update(episode_steps=EPISODE_STEPS, step_s=STEP_S, command_steps=COMMAND_STEPS,
             standing_probability=.1, push_interval_s=[10, 15], push_xy=.5,
             root_velocity_abs=VELOCITY, xy_noise_m=.2, footprint_m=.6,
             joint_position_noise=ev.JOINT_POS_RAD, joint_velocity_noise=ev.JOINT_VEL_RAD_S,
             delay_steps=[0, 4], com_range=ev.COM_RANGE_M, map_limit_m=ev.MAP_LIMIT_M,
             min_z_m=ev.MIN_Z_M, observation_noise=False)
    if c["friction_range"] is None:
        c.update(friction_sampling="isaac", friction_range=ev.EFFECTIVE_MU,
                 robot_static_range=ev.ROBOT_STATIC_MU, robot_dynamic_range=ev.ROBOT_DYNAMIC_MU)
    else:
        c["friction_sampling"] = "effective_uniform"
    return c


def startup(c, rng):
    if c["friction_sampling"] == "isaac":
        static = rng.uniform(*c["robot_static_range"])
        dynamic = min(static, rng.uniform(*c["robot_dynamic_range"]))
    else:
        # 후보는 실제 지면 계수를 직접 지정한다. 선택한 모드의 곱셈을 역산한다.
        ground = ev.GROUND_STATIC_MU if c["friction"] == "static" else ev.GROUND_DYNAMIC_MU
        static = dynamic = rng.uniform(*c["friction_range"]) / ground
    p = dict(friction_static=static, friction_dynamic=dynamic, mass_delta_kg=rng.uniform(*c["mass_range"]),
             com=[rng.uniform(*axis) for axis in c["com_range"]])
    ev.set_friction_mode([p], c["friction"])
    return p


def apply_physics(io, params):
    # evaluate._apply의 물성 계산을 새 모델에 딱 한 번 적용한다.
    m = io.model
    body = m.body("body").id
    mass = m.body_mass[body]
    new_mass = mass + params["mass_delta_kg"]
    if new_mass <= 0:
        raise ValueError("몸통 질량이 0 이하입니다.")
    m.body_inertia[body] *= new_mass / mass
    m.body_mass[body] = new_mass
    m.body_ipos[body] += params["com"]
    world = m.body_rootid[m.geom_bodyid] != body
    m.geom_priority[world] = 1
    m.geom_friction[world, 0] *= params["mu_scale"]
    mujoco.mj_setConst(m, io.data)


def termination(decision, grace):
    if not grace:
        return decision.reason
    reason = decision.diagnostic
    if reason in ("window_truncated", "no_contact"):
        return "time_out"
    if reason == "window_complete":
        return "body_contact"
    return reason


class SpotEnv:
    def __init__(self, model, config, index, start):
        self.cfg = config
        physics_seed, episode_seed = np.random.SeedSequence([config["seed"], index]).spawn(2)
        self.params = startup(config, np.random.default_rng(physics_seed))
        self.rng = np.random.default_rng([*episode_seed.generate_state(4), start])
        self.io = PolicyIO(model, None, rng=self.rng)
        apply_physics(self.io, self.params)
        self.rewards = Rewards(self.io, profile=config["reward_profile"], weights=config["weights"],
                               linear_tracking_std=config["linear_tracking_std"], yaw_tracking_std=config["yaw_tracking_std"])
        self.root = int(model.joint("freejoint").dofadr[0])
        limits = model.jnt_range[[model.joint(name).id for name in JOINT_NAMES]]
        self.low = np.maximum(self.io.q0 - config["joint_position_noise"], limits[:, 0])
        self.high = np.minimum(self.io.q0 + config["joint_position_noise"], limits[:, 1])

    def command(self, stage):
        ranges = self.cfg["stages"][stage]["command_ranges"]
        cmd = np.array([self.rng.uniform(*axis) for axis in ranges])
        if self.rng.random() < self.cfg["standing_probability"]:
            cmd.fill(0.)
        return cmd

    def reset(self, stage, initial=False):
        c, rng = self.cfg, self.rng
        points = spawn.spawn_points()
        pool = [p for p in points if p["max_slope_deg"] <= c["stages"][stage]["max_slope_deg"]]
        point = pool[rng.integers(len(pool))]
        x, y = point["x"], point["y"]
        z = spawn.spawn_root_z(x, y, point["z"], radius_m=c["footprint_m"] + c["xy_noise_m"],
                               clearance_m=c["spawn_height"])
        x, y = np.array([x, y]) + rng.uniform(-c["xy_noise_m"], c["xy_noise_m"], 2)
        yaw = rng.uniform(-math.pi, math.pi)
        dq = c["joint_velocity_noise"]
        self.io.reset(root_pose=[x, y, z, math.cos(yaw/2), 0, 0, math.sin(yaw/2)],
                      q=rng.uniform(self.low, self.high), dq=rng.uniform(-dq, dq, 12))
        # Isaac은 CoM 속도(world), MuJoCo는 원점 선속도(world)와 각속도(body)를 쓴다.
        velocity = rng.uniform(-1., 1., 6) * c["root_velocity_abs"]
        body = self.rewards.body
        rot = self.io.data.xmat[body].reshape(3, 3)
        velocity[:3] -= np.cross(velocity[3:], rot @ self.io.model.body_ipos[body])
        velocity[3:] = rot.T @ velocity[3:]
        self.io.data.qvel[self.root:self.root+6] = velocity
        mujoco.mj_forward(self.io.model, self.io.data)
        self.rewards.reset()
        if initial:
            self.rewards.judge.tick = int(rng.integers(EPISODE_STEPS))
        self.steps = 0
        self.push_at = math.ceil(rng.uniform(*c["push_interval_s"]) / STEP_S)
        self.cmd = self.command(stage)
        return self.io.observe(self.cmd)[0]

    def step(self, action, stage):
        self.io.advance(action, on_substep=self.rewards.update)
        obs = self.io.observe(self.cmd)[0]
        result = self.rewards.step(obs)
        self.steps += 1
        xy = math.hypot(obs[0] - self.cmd[0], obs[1] - self.cmd[1])
        yaw = abs(obs[5] - self.cmd[2])
        reason = termination(result.decision, self.cfg["contact_grace"])
        episode = None
        timeout = reason == "time_out" or (reason == "terrain_out_of_bounds" and self.cfg["map_exit"] == "timeout")
        if reason:
            terms = {k: v + self.rewards.grace[k] for k, v in self.rewards.common.items()}
            first_leg = result.decision.first_leg_step
            observed = first_leg is not None and self.rewards.judge.tick > first_leg
            episode = (reason, self.steps, terms, result.decision.recovered if observed else None)
            obs = self.reset(stage)
        else:
            if self.steps % COMMAND_STEPS == 0:
                self.cmd = self.command(stage)
            if self.steps == self.push_at:
                push = self.cfg["push_xy"]
                self.io.data.qvel[self.root:self.root+2] += self.rng.uniform(-push, push, 2)
                mujoco.mj_forward(self.io.model, self.io.data)
            if self.steps == self.push_at or self.steps % COMMAND_STEPS == 0:
                obs = self.io.observe(self.cmd)[0]
        return obs, result.total, reason is not None, timeout, episode, xy, yaw


def worker(pipe, cfg, ids, start, stage):
    try:
        template = mujoco.MjModel.from_xml_path(str(ev.SCENE))
        envs = [SpotEnv(copy(template), cfg, i, start) for i in ids]
        del template
        pipe.send([(env.reset(stage, initial=True), env.params) for env in envs])
        while True:
            message = pipe.recv()
            if message is None:
                break
            actions, stage = message
            pipe.send([env.step(action, stage) for env, action in zip(envs, actions, strict=True)])
    except (EOFError, BrokenPipeError, KeyboardInterrupt):
        pass
    except Exception:
        pipe.send(traceback.format_exc())
    finally:
        pipe.close()


class VectorEnv:
    """환경 순서와 난수열은 작업자 수에 의존하지 않는다."""

    def __init__(self, cfg, count, workers, start, stage):
        ctx = mp.get_context("spawn")
        self.pipes, self.processes = [], []
        self.groups = np.array_split(np.arange(count), workers)
        try:
            for group in self.groups:
                parent, child = ctx.Pipe()
                process = ctx.Process(target=worker, args=(child, cfg, group.tolist(), start, stage), daemon=True)
                process.start()
                child.close()
                self.processes.append(process)
                self.pipes.append(parent)
            obs, self.params = zip(*self.receive())
            self.initial = np.stack(obs)
        except BaseException:
            self.close()
            raise

    def receive(self):
        rows = []
        for pipe in self.pipes:
            data = pipe.recv()
            if isinstance(data, str):
                raise RuntimeError(data)
            rows.extend(data)
        return rows

    def step(self, actions, stage):
        for pipe, group in zip(self.pipes, self.groups):
            pipe.send((actions[group], stage))
        obs, reward, done, timeout, episodes, xy, yaw = zip(*self.receive())
        return (np.stack(obs), np.array(reward, np.float32), np.array(done), np.array(timeout),
                [ep for ep in episodes if ep], np.mean(xy), np.mean(yaw))

    def close(self):
        for pipe in self.pipes:
            try:
                pipe.send(None)
            except (OSError, EOFError):
                pass
            pipe.close()
        for process in self.processes:
            process.join(2)
            if process.is_alive():
                process.terminate()
                process.join()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
