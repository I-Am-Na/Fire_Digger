"""Blind Rough 150회 정책에서 시작해 경사·장애물·PostFire 순으로 PPO를 추가 학습한다.
단계별로 새 Isaac Lab 프로세스를 사용하고 50회마다 모델과 옵티마이저를 저장한다.
단계 시작·중간·마지막 모델을 같은 6구간 명령으로 험지와 평지에서 검증한다.
"""
import argparse
import json
from pathlib import Path

from spot_curriculum_maps import INITIAL, NAMES, POSTFIRE, ROBOT, STAGES, generate
from spot_run_status import RunStatus
from train_blind_rough_flat import TASK, flat_config


def store(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    temp.replace(path)


def incoming(root, stage):
    if stage == 1:
        return INITIAL
    previous = root / f"stage_{stage-1}" / "selected.json"
    return Path(json.loads(previous.read_text())["model"])


def candidates(root, stage):
    n = STAGES[stage-1]
    folder = root / f"stage_{stage}"
    return {0: incoming(root, stage), n//2: folder / f"model_{n//2-1}.pt", n: folder / f"model_{n-1}.pt"}


def select(root, stage):
    folder = root / f"stage_{stage}"
    rough, flat = [json.loads((folder / f"{mode}.json").read_text()) for mode in ("rough", "flat")]
    options = candidates(root, stage)
    def error(value):
        return float("inf") if value is None else value

    def rank(n):
        r, f = rough[str(n)], flat[str(n)]
        return r["completed"], f["completed"], -error(r["error_xy_mps"]), -error(r["error_yaw_radps"])
    best = max(options, key=rank)
    result = dict(stage=stage, model=str(options[best]), added_iterations=best,
                  rough=rough[str(best)], flat=flat[str(best)])
    if not options[best].is_file():
        raise FileNotFoundError(options[best])
    store(folder / "selected.json", result)
    print(f"[{stage}단계 선택] 추가 {best}회 · 험지 {rank(best)[0]}/100 · 평지 {rank(best)[1]}/100", flush=True)


def setup(root):
    import numpy as np
    import torch
    from rsl_rl.networks import MLP
    from blind_flat_support import SUPPORT_PARAMS

    state = torch.load(INITIAL, map_location="cpu", weights_only=True)
    assert state["iter"] == 149 and state["optimizer_state_dict"]["state"]
    model = MLP(48, 12, [128]*3, "elu")
    model.load_state_dict({k[6:]: v for k,v in state["model_state_dict"].items() if k.startswith("actor.")})
    assert torch.isfinite(model(torch.zeros(100,48))).all()
    assert ROBOT.is_file() and sum(STAGES) == 3000
    plan = dict(initial=str(INITIAL), robot=str(ROBOT), support=SUPPORT_PARAMS, train_seed=42,
                eval_seed=116, stages=[])
    for stage, (name, count) in enumerate(zip(NAMES, STAGES), 1):
        folder = root / f"stage_{stage}"
        folder.mkdir(exist_ok=True, parents=True)
        world = POSTFIRE if stage == 6 else folder / "world"
        if stage < 6 and not (world / "collision_mesh.usda").exists():
            generate(world, stage)
        files = ["collision_mesh.usd","litter_collision.usd"] if stage == 6 else ["collision_mesh.usda"]
        for file in files:
            if not (world / file).stat().st_size:
                raise ValueError(file)
        h = np.load(world / "terrain_height.npy")
        meta = json.loads((world / "terrain_meta.json").read_text())
        starts = json.loads((world / "spawn_points.json").read_text())["points"]
        assert list(h.shape) == meta["shape"] and np.isfinite(h).all() and starts
        if stage <= 4:
            angles = np.degrees(np.arctan(np.diff(h.astype(float),axis=1)/meta["resolution"]))
            assert angles.min() >= 5*(stage-1)-.001 and angles.max() <= 5*stage+.001
        plan["stages"].append(dict(stage=stage, name=name, iterations=count, world=str(world)))
        print(f"[{stage}] {name} {count}회 · 출발점 {len(starts)}개")
    manifest = root / "plan.json"
    if manifest.exists() and json.loads(manifest.read_text()) != plan:
        raise ValueError("기존 계획과 다른 설정입니다. 새 작업 폴더를 사용하세요.")
    store(manifest, plan)


def configure(args, world):
    from blind_flat_support import SUPPORT_PARAMS, load_support
    from isaaclab.managers import RewardTermCfg
    from blind_postfire_test import configure as terrain_config
    from fire_digger_rl import mdp

    training = args.mode == "train"
    cfg = flat_config(ROBOT, args.device, 64 if training else 100, 42 if training else 116)
    cfg.events.reset_robot_joints.params.update(position_range=(0.,0.), velocity_range=(0.,0.))
    cfg.rewards.load_support = RewardTermCfg(func=load_support, weight=1., params=SUPPORT_PARAMS.copy())
    if args.mode != "flat":
        terrain_config(cfg, world, synthetic=args.stage < 6)
        cfg.events.reset_base.func = mdp.reset_root_from_spawn_points
        cfg.events.reset_base.params = dict(world_dir=str(world), base_height_m=.55,
            xy_noise_m=0., footprint_radius_m=.6, max_slope_deg=90., velocity_range={})
    else:
        cfg.events.reset_base.params = dict(pose_range={}, velocity_range={})
    if not training:
        cfg.commands.base_velocity.resampling_time_range = (30.,30.)
        cfg.commands.base_velocity.rel_standing_envs = 0.
        cfg.observations.policy.enable_corruption = False
    return cfg


def resume_point(root,stage):
    for n in range(STAGES[stage-1], 0, -50):
        candidate = root / f"stage_{stage}" / f"model_{n-1}.pt"
        if candidate.is_file():
            return candidate,n
    return incoming(root,stage),0


def train(raw, args, folder, status):
    import torch
    from isaaclab.utils.io import dump_yaml
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
    from rsl_rl.runners import OnPolicyRunner

    total = STAGES[args.stage-1]
    source, start = resume_point(args.root,args.stage)
    status.begin(folder, iterations=total, start=start, resume=str(source), num_envs=64, seed=42)
    agent = load_cfg_from_registry(TASK, "rsl_rl_cfg_entry_point")
    agent.seed, agent.max_iterations, agent.save_interval = 42, total, 50
    agent.policy.actor_hidden_dims = [128]*3
    agent.policy.critic_hidden_dims = [128]*3
    agent.policy.init_noise_std = .2
    agent.algorithm.learning_rate = 1e-4
    agent.algorithm.schedule = "fixed"
    agent.algorithm.entropy_coef = .001
    dump_yaml(str(folder / "params/agent.yaml"), agent)

    class Runner(OnPolicyRunner):
        def save(self, path, infos=None):
            # 원래 러너의 0, 50, ... 호출은 건너뛰고 49, 99, ...에서 원자적으로 저장한다.
            index = self.current_learning_iteration
            if (index + 1) % 50:
                return
            target = folder / f"model_{index}.pt"
            if target.exists():
                return
            tmp = target.with_suffix(".part")
            super().save(str(tmp), infos)
            tmp.replace(target)
            print(f"[저장] {index+1}/{total} · {target}", flush=True)

        def log(self, *values, **kwargs):
            super().log(*values, **kwargs)
            if (self.current_learning_iteration+1) % 50 == 0:
                self.save(None)

    env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
    runner = Runner(env, agent.to_dict(), log_dir=str(folder), device=env.device)
    runner.load(str(source), map_location=env.device)
    runner.current_learning_iteration = start
    print(f"[시작 모델] {source} · 이번 단계 {start}/{total}", flush=True)
    status.update("training")
    if start < total:
        runner.learn(num_learning_iterations=total-start, init_at_random_ep_len=False)
        runner.writer.close()
    for n,path in candidates(args.root,args.stage).items():
        data = torch.load(path, map_location="cpu", weights_only=True)
        if (n and data["iter"] != n-1) or not all(torch.isfinite(t).all() for t in data["model_state_dict"].values()):
            raise ValueError(path)
    status.update("completed", final=total)
    store(folder / "train.json", dict(iterations=total, source=str(source)))


def evaluate(raw, args, folder, app):
    import torch
    from rsl_rl.networks import MLP
    from compare_blind_rough_flat import COMMANDS
    base = raw.unwrapped
    actor = MLP(48,12,[128]*3,"elu").to(base.device).eval()
    results = {}
    with torch.inference_mode():
        for n,path in candidates(args.root, args.stage).items():
            params = torch.load(path, map_location="cpu", weights_only=True)["model_state_dict"]
            actor.load_state_dict({k[6:]:v for k,v in params.items() if k.startswith("actor.")})
            base.reset(seed=116)
            robot = base.scene["robot"]
            velocity = base.command_manager.get_command("base_velocity")
            active = torch.ones(base.num_envs, dtype=torch.bool, device=base.device)
            errors = torch.zeros(3,device=base.device)
            surviving = {}
            contacts = 0
            for name,vx,vy,w in COMMANDS:
                target = velocity.new_tensor([vx,vy,w])
                velocity[:] = target
                obs = base.observation_manager.compute()
                for _ in range(150):
                    if not app.is_running():
                        raise InterruptedError("평가 중단")
                    action = actor(obs["policy"])
                    if not torch.isfinite(action).all():
                        raise ValueError("정책 출력 오류")
                    obs,_,done,timeout,_ = base.step(action)
                    contacts += int((active & base.termination_manager.get_term("body_contact")).sum())
                    active &= ~(done | timeout)
                    if not active.any():
                        break
                    errors[0] += active.sum()
                    errors[1] += torch.linalg.vector_norm(robot.data.root_lin_vel_b[active,:2]-target[:2],dim=1).sum()
                    errors[2] += (robot.data.root_ang_vel_b[active,2]-w).abs().sum()
                surviving[name] = int(active.sum())
                if not active.any():
                    break
            samples,xy,yaw = errors.tolist()
            results[n] = dict(completed=int(active.sum()), contacts=contacts, segments=surviving,
                              error_xy_mps=xy/samples if samples else None,
                              error_yaw_radps=yaw/samples if samples else None)
            print(f"[{args.mode}] {n}회 {results[n]}", flush=True)
    store(folder / f"{args.mode}.json", results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["check","train","rough","flat","select"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--stage", type=int, choices=range(1,7))
    import sys
    if sys.argv[1:2] == ["check"]:
        setup(parser.parse_args().root)
        return
    if sys.argv[1:2] == ["select"]:
        args = parser.parse_args()
        select(args.root,args.stage)
        return

    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if not args.stage:
        parser.error("--stage 필요")
    folder = args.root / f"stage_{args.stage}"
    world = POSTFIRE if args.stage == 6 else folder / "world"
    status = RunStatus()
    app = AppLauncher(args).app
    try:
        import gymnasium as gym
        from isaaclab.utils.io import dump_yaml
        cfg = configure(args,world)
        cfg.log_dir = str(folder)
        dump_yaml(str(folder / f"params/{args.mode}_env.yaml"),cfg)
        raw = gym.make(TASK,cfg=cfg)
        try:
            base = raw.unwrapped
            if base.observation_manager.group_obs_dim["policy"] != (48,) or abs(base.step_dt-.02)>1e-6:
                raise ValueError("48차원 관측과 50 Hz 제어 설정을 확인하세요.")
            if args.mode == "train":
                train(raw,args,folder,status)
            else:
                evaluate(raw,args,folder,app)
        finally:
            raw.close()
    except BaseException as error:
        status.update("failed", error=str(error))
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
