"""학습이 끝난 Spot 정책들을 PostFire 맵의 같은 출발점·속도 명령으로 시험한다.
Isaac Lab Play 태스크에서 자동 리셋 전 상태와 최초 종료 원인을 수집한다.
spot_metrics와 spot_terrain_evaluation의 주행·접촉 지표를 spot_report로 저장한다.
"""
import json
import math
import random
from datetime import datetime
from pathlib import Path

import torch

from spot_metrics import (PUSH_DELTA_MPS, RESPONSE_AT_S, RESPONSE_MODES, response_metrics,
                          tracking_metrics)
from spot_report import save_report
from spot_terrain_evaluation import (ContactDiagnostics, diagnostic_contact, obstacle_metrics, obstacle_scenarios,
                                     turn_metrics, turn_scenarios)

MILESTONES = (500, 1000, 2000, 3000)
BANDS = (15, 20)
# 각각 전진, 후진, 좌우 회전, 대각선 보행. 20초 동안 같은 명령을 유지한다.
COMMANDS = ((0.4, 0., 0.), (-0.3, 0., 0.), (0.35, 0., 0.4), (0.35, 0., -0.4), (0.35, 0.15, 0.))
COMMAND_NAMES = ("forward", "backward", "turn_left", "turn_right", "diagonal")
REASONS = ("time_out", "terrain_out_of_bounds", "body_contact", "fell_through")


def checkpoints(directory):
    """이어 학습한 경우 부모 실행의 재개 시점 이전 모델도 포함한다."""
    selected = {}
    visited = set()
    limit = None
    while directory not in visited:
        visited.add(directory)
        manifest = directory / "training.json"
        meta = json.loads(manifest.read_text()) if manifest.exists() else {}
        files = {int(p.stem[6:]) + 1: p for p in directory.glob("model_*.pt") if p.stem[6:].isdigit()}
        if limit is None:
            if not files:
                raise FileNotFoundError(f"체크포인트 없음: {directory}")
            limit = meta.get("final", max(files))
            if limit not in files:
                raise FileNotFoundError(directory / f"model_{limit - 1}.pt")
            selected[limit] = files[limit]
        for step in MILESTONES:
            if step <= limit and step in files:
                selected.setdefault(step, files[step])
        if not meta.get("resume"):
            break
        parent = Path(meta["resume"])
        limit = min(limit, int(parent.stem[6:]) + 1)
        directory = parent.parent
    return dict(sorted(selected.items()))


def scenarios(points, trials, seed):
    rng = random.Random(seed)
    rows = []
    for band in BANDS:
        pool = [i for i, p in enumerate(points) if band - 1 <= p["max_slope_deg"] <= band]
        if not pool:
            raise ValueError(f"{band - 1}~{band}° 출발 지점 없음")
        for i in range(trials):
            if i % len(pool) == 0:
                rng.shuffle(pool)
            index = pool[i % len(pool)]
            point = points[index]
            vx, vy, wz = COMMANDS[i % len(COMMANDS)]
            # 초기 이동 방향을 맵 중심으로 향하게 하고 회전 원의 중심도 안쪽으로 둔다.
            yaw = math.atan2(-point["y"], -point["x"]) - math.atan2(vy, vx)
            if wz:
                yaw -= math.copysign(math.pi / 2, wz)
            yaw += rng.uniform(-0.25, 0.25)
            rows.append(dict(band=band, trial=i + 1, spawn=index, x=point["x"], y=point["y"],
                             slope=point["max_slope_deg"], yaw=yaw, vx=vx, vy=vy, wz=wz,
                             command=COMMAND_NAMES[i % len(COMMANDS)]))
    return rows


def response_scenarios(cases):
    rows = []
    for case in cases:
        mode = RESPONSE_MODES[(case["trial"] - 1) % len(RESPONSE_MODES)]
        backward = mode == "stop_backward"
        yaw = math.atan2(-case["y"], -case["x"]) + (math.pi if backward else 0)
        vx = COMMANDS[1 if backward else 0][0]
        rows.append(dict(case, command=mode, yaw=yaw, vx=vx, vy=0., wz=0.))
    return rows


def reset_trial(env, env_ids):
    """평가에서만 사용한다. 재시작한 로봇의 데이터는 통계에 추가하지 않는다."""
    robot = env.scene["robot"]
    pose = env.fd_start_pose[env_ids]
    robot.write_root_pose_to_sim(pose, env_ids=env_ids)
    robot.write_root_velocity_to_sim(torch.zeros_like(pose[:, :6]), env_ids=env_ids)


class Measurements:
    def __init__(self, env):
        self.robot = env.scene["robot"]
        self.sensor = env.scene.sensors["contact_forces"]
        self.feet, names = self.robot.find_bodies(".*_foot")
        self.contacts, ordered = self.sensor.find_bodies(names, preserve_order=True)
        if len(names) != 4 or ordered != names:
            raise ValueError(f"발 센서 불일치: {names}, {ordered}")
        self.reason = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.sums = torch.zeros((env.num_envs, 8), device=env.device)
        self.prev = self.robot.data.root_pos_w[:, :2].clone()
        self.start = torch.cat((self.prev, self.robot.data.heading_w[:, None]), dim=1)
        self.samples = torch.empty((env.max_episode_length, env.num_envs, 14), device=env.device)
        self.sample_count = 0

    def measure(self, env):
        # time_out 검사 시점은 물리 스텝 뒤, Isaac Lab의 자동 리셋 전이다.
        data = self.robot.data
        cmd = env.command_manager.get_command("base_velocity")
        velocity = torch.cat((data.root_lin_vel_b[:, :2], data.root_ang_vel_b[:, 2:3]), dim=1)
        xy = torch.linalg.vector_norm(velocity[:, :2] - cmd[:, :2], dim=-1)
        yaw = (velocity[:, 2] - cmd[:, 2]).abs()
        tilt = torch.rad2deg(torch.acos((-data.projected_gravity_b[:, 2]).clamp(-1, 1)))
        pos = data.root_pos_w[:, :2]
        distance = torch.linalg.vector_norm(pos - self.prev, dim=-1)
        self.prev.copy_(pos)
        contact = torch.linalg.vector_norm(self.sensor.data.net_forces_w[:, self.contacts], dim=-1) > 1.0
        speed = torch.linalg.vector_norm(data.body_lin_vel_w[:, self.feet, :2], dim=-1)
        self.samples[self.sample_count].copy_(torch.cat((pos, data.heading_w[:, None], tilt[:, None], cmd,
                                                        velocity, speed.masked_fill(~contact, torch.nan)), dim=1))
        self.sample_count += 1
        values = torch.stack((torch.ones_like(xy), xy, yaw, tilt, distance, (speed * contact).sum(1),
                              contact.sum(1), torch.zeros_like(xy)), dim=1)
        self.sums += torch.where(self.reason[:, None] == 0, values, 0.)

    def finish_step(self, manager, reward):
        active = self.reason == 0
        self.sums[:, 7] += torch.where(active, reward, 0.)
        # 동시 종료 시 추락·충돌이 맵 이탈이나 시간 만료에 우선한다.
        for code, name in enumerate(REASONS, 1):
            self.reason.masked_fill_(active & manager.get_term(name), code)

    def records(self, cases, step, dt, event_step=None):
        if (self.reason == 0).any() or not torch.isfinite(self.sums).all():
            raise RuntimeError("미완료 시험 또는 비정상 측정값이 있어 평가를 중단했습니다.")
        rows, traces = [], {}
        samples = self.samples[:self.sample_count].cpu().numpy()
        starts = self.start.cpu().numpy()
        for index, (case, code, values) in enumerate(zip(cases, self.reason.tolist(), self.sums.tolist())):
            n, xy, yaw, tilt, distance, slip, contacts, reward = values
            reason = REASONS[code - 1]
            row = dict(step=step, **case, reason=reason, seconds=n * dt,
                       distance_m=distance, error_xy=xy / n, error_yaw=yaw / n, tilt_deg=tilt / n,
                       slip_mps=slip / contacts if contacts else None, reward=reward)
            first_episode = samples[:int(n), index]
            if event_step is not None:
                row.update(response_metrics(first_episode, event_step, dt, reason == "time_out", case["command"]))
            elif "obstacle_id" in case:
                row.update(obstacle_metrics(first_episode, case, dt, reason == "time_out"))
            else:
                metrics, trace = tracking_metrics(first_episode, starts[index], dt, case["command"] == "backward")
                row.update(metrics)
                if case["command"] in ("spin_left", "spin_right"):
                    row.update(turn_metrics(first_episode, len(self.samples)))
                if trace is not None:
                    traces[(step, case["band"], case["trial"])] = trace
            rows.append(row)
        return rows, traces


def measured_timeout(env):
    env.fd_measurements.measure(env)
    return env.episode_length_buf >= env.max_episode_length


def prepare_trials(base, cases, world_dir):
    from fire_digger_rl.mdp import _load_spawn_table
    from fire_digger_rl.postfire_env_cfg import BASE_HEIGHT_M, FOOTPRINT_RADIUS_M

    table = _load_spawn_table(world_dir, FOOTPRINT_RADIUS_M, base.device)
    ids = torch.tensor([s["spawn"] for s in cases], device=base.device)
    yaw = torch.tensor([s["yaw"] for s in cases], device=base.device)
    pose = torch.zeros((len(cases), 7), device=base.device)
    pose[:, :2] = table["xy"][ids]
    pose[:, 2] = table["z_top"][ids] + BASE_HEIGHT_M
    pose[:, 3], pose[:, 6] = (yaw / 2).cos(), (yaw / 2).sin()
    base.fd_start_pose = pose
    return torch.tensor([[s["vx"], s["vy"], s["wz"]] for s in cases], device=base.device)


@torch.inference_mode()
def rollout(env, policy, cases, commands, step, seed, app, response=False):
    base = env.unwrapped
    base.reset(seed=seed)
    base.command_manager.get_command("base_velocity").copy_(commands)
    obs = env.get_observations()
    meter = base.fd_measurements = Measurements(base)
    event_step = round(RESPONSE_AT_S / base.step_dt) if response else None
    if response:
        push = torch.tensor([c["command"] == "push" for c in cases], device=base.device)
    for i in range(base.max_episode_length):
        if not app.is_running():
            raise InterruptedError("평가 도중 시뮬레이터가 종료되었습니다.")
        if i == event_step:
            active = meter.reason == 0
            base.command_manager.get_command("base_velocity")[active & ~push] = 0.
            push_ids = (active & push).nonzero().flatten()
            if push_ids.numel():
                data = meter.robot.data
                yaw = data.heading_w[push_ids]
                velocity = data.root_vel_w[push_ids]
                velocity[:, 0] -= PUSH_DELTA_MPS * yaw.sin()
                velocity[:, 1] += PUSH_DELTA_MPS * yaw.cos()
                meter.robot.write_root_velocity_to_sim(velocity, env_ids=push_ids)
            obs = env.get_observations()
        actions = policy(obs)
        obs, reward, _, _ = env.step(actions)
        meter.finish_step(base.termination_manager, reward)
        if i % 50 == 49 and torch.all(meter.reason != 0):
            break
    return meter.records(cases, step, base.step_dt, event_step)


def evaluate(directory, baseline, trials, seed, device, app, rough_diagnostics=False):
    import gymnasium as gym
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_tasks.utils import parse_env_cfg
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
    from rsl_rl.runners import OnPolicyRunner
    from fire_digger_rl import TASK_PLAY
    from fire_digger_rl.postfire_env_cfg import WORLD_DIR

    models = checkpoints(directory)
    points = json.loads((Path(WORLD_DIR) / "spawn_points.json").read_text())["points"]
    cases = scenarios(points, trials, seed)
    responses = response_scenarios(cases)
    cfg = parse_env_cfg(TASK_PLAY, device=device, num_envs=len(cases))
    cfg.seed = seed
    cfg.episode_length_s = 20.0
    cfg.events.reset_base.func = reset_trial
    cfg.events.reset_base.params = {}
    cfg.terminations.time_out.func = measured_timeout
    cfg.commands.base_velocity.resampling_time_range = (25.0, 25.0)
    cfg.commands.base_velocity.rel_standing_envs = 0.0
    cfg.commands.base_velocity.debug_vis = False
    if rough_diagnostics:
        world = json.loads((Path(WORLD_DIR) / "world_gt.json").read_text())
        bounds = cfg.terminations.terrain_out_of_bounds.params
        obstacles = obstacle_scenarios(points, world, len(cases), seed, bounds["half_size_m"] - bounds["buffer_m"])
        turns = turn_scenarios(cases)
        # 공통 시험의 1 N·대상 링크·센서 이력은 진단 롤아웃과 동일하다.
        cfg.terminations.body_contact.func = diagnostic_contact
    agent = load_cfg_from_registry(TASK_PLAY, "rsl_rl_cfg_entry_point")
    raw = gym.make(TASK_PLAY, cfg=cfg)
    try:
        base = raw.unwrapped
        prepare_trials(base, cases, WORLD_DIR)
        env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
        runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device=base.device)
        original = torch.jit.load(str(baseline), map_location=base.device).eval()
        out = directory / "evaluation" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out.mkdir(parents=True)
        print(f"[평가] 정책당 고정 명령 {len(cases)}회 · 정지·외란 {len(responses)}회 → {out}", flush=True)
        records, response_records, traces = [], [], {}
        diagnostics = {}
        if rough_diagnostics:
            diagnostics = {"obstacle_trials": [], "turn_trials": [], "contact_diagnostics": []}
        for step, path in {0: baseline, **models}.items():
            if step == 0:
                def policy(obs):
                    return original(obs["policy"])
            else:
                state = torch.load(path, map_location="cpu", weights_only=True)
                runner.alg.policy.load_state_dict(state["model_state_dict"])
                policy = runner.get_inference_policy(device=base.device)
            commands = prepare_trials(base, cases, WORLD_DIR)
            batch, backward_traces = rollout(env, policy, cases, commands, step, seed, app)
            records.extend(batch)
            traces.update(backward_traces)
            alive = sum(r["reason"] == "time_out" for r in batch)
            print(f"[평가] {path.name} 20초 생존 {alive}/{len(batch)} · 정지·외란 응답 측정", flush=True)
            commands = prepare_trials(base, responses, WORLD_DIR)
            response_batch, _ = rollout(env, policy, responses, commands, step, seed, app, response=True)
            response_records.extend(response_batch)
            if rough_diagnostics:
                print(f"[평가] {path.name} 장애물 횡단 · 제자리 회전 · 접촉 진단", flush=True)
                for name, batch_cases in (("obstacle_trials", obstacles), ("turn_trials", turns)):
                    commands = prepare_trials(base, batch_cases, WORLD_DIR)
                    rows, _ = rollout(env, policy, batch_cases, commands, step, seed, app)
                    diagnostics[name].extend(rows)
                commands = prepare_trials(base, cases, WORLD_DIR)
                contact = base.fd_contact_diagnostics = ContactDiagnostics(base)
                try:
                    rows, _ = rollout(env, policy, cases, commands, step, seed, app)
                    diagnostics["contact_diagnostics"].extend(contact.records(rows, base.step_dt))
                finally:
                    base.fd_contact_diagnostics = None
        save_report(out, directory, records, seed, {0: baseline, **models}, response_records, traces,
                    diagnostics=diagnostics)
        print(f"[평가 완료] {(out / 'report.html').as_uri()}", flush=True)
    finally:
        raw.close()
