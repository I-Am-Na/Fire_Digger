"""NVIDIA 험지 기반 장착형 Spot Vision 학습의 한 구간 또는 Smooth 평가를 실행한다.
기본은 공개 Actor, V3는 기존 3,000회 Actor로 시작하고 재개 시 PPO·Adam·환경별 승급 기록을 복원한다.
100회마다 수치와 저장 내용을 확인한 뒤 체크포인트를 원자적으로 게시한다.
"""
import argparse
import hashlib
import json
import math
import os
import traceback
from pathlib import Path

from train_vision_rough import POLICY, ROBOT, ROUGH_MODEL, TASK, initialize_actor, inputs as source_inputs
from vision_floor_plan import FILES, MAPS, SEED, check, floor_batches, save

V3 = os.environ.get("SPOT_POSTFIRE_V3") == "1"
VERSION = "nvidia-traverse-v3" if V3 else "nvidia-rough-10k-1"
LR = 1e-5 if V3 else 2e-5
TARGET = 3000 if V3 else 10000
SMOKE = 40 if V3 else 2
SMOOTH_INTERVAL = 500 if V3 else 1000
LABEL = "V3 NVIDIA 20열 + 평지·돌 8열" if V3 else "NVIDIA ROUGH_TERRAINS_CFG · 10×20"
SMOOTH = MAPS["smooth"]


def inputs():
    return source_inputs(extend=V3)


def transfer_actor(actor):
    """보상과 지형 분포가 달라져 실제 3,000회 저장본의 Actor만 사용한다."""
    import torch

    source_inputs(extend=True)
    raw = torch.load(ROUGH_MODEL, map_location="cpu", weights_only=True)
    state = {k.removeprefix("actor."): v for k,v in raw["model_state_dict"].items() if k.startswith("actor.")}
    check(raw["iter"] == 2999 and state and all(torch.isfinite(v).all() for v in state.values()),
          "기존 3,000회 Actor 확인 필요")
    actor.load_state_dict(state, strict=True)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def smooth_plan(model):
    from compare_blind_rough_flat import COMMANDS
    from smooth_spawn import attach

    paths = [model, ROBOT, ROBOT.parent/"spot.usd", ROBOT.parent/"spot_with_arm.usd",
             *(SMOOTH/name for name in FILES)]
    plan = dict(seed=SEED, model=str(model), world=str(SMOOTH),
                files={str(p): digest(p) for p in paths}, commands=COMMANDS,
                steps_per_command=150, obstacle_steps=600, batches=floor_batches({"smooth": SMOOTH}))
    check(len(plan["batches"]["obstacles"]) == 33, "Smooth 장애물 시험 구성 변경")
    attach(plan, None)
    return plan


def read_checkpoint(path, step, num_envs):
    import torch

    saved = torch.load(path, map_location="cpu", weights_only=True)
    info = saved["infos"]
    check(saved["iter"] == step-1 and info["version"] == VERSION and
          info["num_envs"] == num_envs and info["seed"] == 42, "회차·환경·시드 불일치")
    tensors = list(saved["model_state_dict"].values())
    opt = saved["optimizer_state_dict"]
    check(bool(opt["state"]) and all(g["lr"] == LR for g in opt["param_groups"]), "Adam 또는 학습률 오류")
    tensors.extend(t for v in opt["state"].values() for t in v.values() if torch.is_tensor(t))
    check(all(torch.isfinite(v).all() for v in tensors), "저장본에 비정상 가중치 또는 Adam 상태")
    return saved


def resume(runner, pf, saved):
    import torch

    runner.alg.policy.load_state_dict(saved["model_state_dict"], strict=True)
    runner.alg.optimizer.load_state_dict(saved["optimizer_state_dict"])
    runner.current_learning_iteration = saved["iter"] + 1
    info = saved["infos"]
    pf.restore(info["progress"])
    torch.set_rng_state(info["cpu_rng"])
    if info["gpu_rng"] is not None:
        torch.cuda.set_rng_state(info["gpu_rng"], device=runner.device)


def terrain_report(pf):
    import numpy as np
    if V3:
        from postfire_v3_env import KINDS, NAMES
    else:
        from postfire10k_env import KINDS, NAMES

    kinds = KINDS[pf.columns.cpu().numpy()]
    counts = pf.counts.cpu().numpy()
    result = dict(moves=pf.moves.tolist(), levels=pf.levels.bincount(minlength=10).tolist(),
                episodes={k: dict(zip(("ended", "survived", "passed"),
                                      counts[kinds == i].sum(axis=0).tolist())) for i, k in enumerate(NAMES)})
    if V3:
        levels = pf.levels.cpu().numpy()
        adaptive = pf.adaptive.cpu().numpy()
        stats = pf.stats.cpu().numpy()
        result["explore_max"] = pf.ceiling
        for i, name in enumerate(NAMES):
            group = kinds == i
            row = result["episodes"][name]
            row["adaptive_levels"] = np.bincount(levels[group & adaptive], minlength=10).tolist()
            row.update(zip(("forward_n","forward_ok","reverse_n","reverse_ok","crossed_survived"),
                           stats[group].sum(axis=0).tolist()))
    return result


def train(args):
    import gymnasium as gym
    import torch
    from isaaclab.utils.io import dump_yaml
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
    from rsl_rl.runners import OnPolicyRunner
    if V3:
        from postfire_v3_env import configure
    else:
        from postfire10k_env import configure
    from spot_vision_flat import HIDDEN, check_vision

    root, folder = args.job, args.output
    args.seed, args.robot, args.long_run = 42, ROBOT, True
    args.num_envs = 32 if args.until == SMOKE else 256
    check(0 <= args.start < args.until <= TARGET, "학습 구간 오류")
    cfg = configure(args)
    cfg.log_dir = str(folder)
    agent = load_cfg_from_registry(TASK, "rsl_rl_cfg_entry_point")
    agent.seed = args.seed
    agent.policy.actor_hidden_dims = HIDDEN.copy()
    agent.policy.critic_hidden_dims = HIDDEN.copy()
    agent.policy.init_noise_std = .15 if V3 else .2
    agent.algorithm.learning_rate = LR
    agent.algorithm.schedule = "fixed"
    agent.algorithm.clip_param = .1
    agent.algorithm.entropy_coef = .001
    agent.algorithm.num_mini_batches = 4
    agent.algorithm.num_learning_epochs = 5
    agent.num_steps_per_env = 24
    agent.max_iterations = TARGET
    agent.save_interval = 100
    dump_yaml(str(folder / "params/env.yaml"), cfg)
    dump_yaml(str(folder / "params/agent.yaml"), agent)

    class Runner(OnPolicyRunner):
        def log(self, locs, *values, **kwargs):
            if not all(math.isfinite(v) for v in locs["loss_dict"].values()):
                raise FloatingPointError("PPO 손실 비정상")
            super().log(locs, *values, **kwargs)
            step = self.current_learning_iteration + 1
            if step % 100 == 0 or step == args.until:
                self.publish(root / f"model_{step-1}.pt")
            if step % 10 == 0 or step == args.until:
                save(root/"progress.json", dict(step=step, until=args.until, **terrain_report(base.pf)))

        def save(self, path, infos=None):
            # 기본 러너의 0,100,... 및 맨 끝 중복 요청은 무시한다.
            return

        def publish(self, path):
            step = self.current_learning_iteration + 1
            check(not path.exists(), f"기존 저장점 보호 {path}")
            temp = path.with_suffix(".partial")
            if V3 and args.until == SMOKE:
                check((base.pf.counts[:,0] > 0).all().item(), "점검 중 일부 환경이 리셋되지 않았습니다.")
            state = dict(version=VERSION, seed=args.seed, num_envs=args.num_envs,
                         progress=base.pf.snapshot(), payload=payload, materials=materials,
                         cpu_rng=torch.get_rng_state(), gpu_rng=torch.cuda.get_rng_state(self.device))
            super().save(str(temp), state)
            read_checkpoint(temp, step, args.num_envs)
            save(path.with_suffix(".json"), dict(step=step, sha256=digest(temp), **terrain_report(base.pf)))
            temp.replace(path)
            print(f"[저장 완료] {step}회 {path}", flush=True)

    raw = gym.make(TASK, cfg=cfg)
    try:
        base = raw.unwrapped
        robot = base.scene["robot"]
        names = [f"{leg}_{axis}" for axis in ("hx", "hy", "kn") for leg in ("fl", "fr", "hl", "hr")]
        check(list(robot.joint_names) == names and abs(base.step_dt-.02) < 1e-6
              and base.max_episode_length == 900 and cfg.actions.joint_pos.scale == .2
              and cfg.actions.joint_pos.use_default_offset, "보행 주기·관절·명령 확인 필요")
        check(len(cfg.rewards) == (15 if V3 else 13) and set(base.reward_manager.active_terms) == set(cfg.rewards),
              "보상 구성 변경")
        payload = torch.tensor(base.payload_samples)
        view = robot.root_physx_view
        materials = view.get_material_properties().clone()
        env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
        runner = Runner(env, agent.to_dict(), log_dir=str(folder), device=base.device)
        runner.git_status_repos = []
        if args.start:
            src = root / f"model_{args.start-1}.pt"
            check(digest(src) == json.loads(src.with_suffix(".json").read_text())["sha256"], "재개 해시 오류")
            saved = read_checkpoint(src, args.start, args.num_envs)
            torch.testing.assert_close(payload, saved["infos"]["payload"])
            torch.testing.assert_close(materials, saved["infos"]["materials"])
            resume(runner, base.pf, saved)
            env.reset()
            torch.testing.assert_close(base.scene.terrain.terrain_levels, saved["infos"]["progress"]["levels"].to(base.device))
            torch.testing.assert_close(base.pf.history.cpu(), saved["infos"]["progress"]["history"])
        elif V3:
            transfer_actor(runner.alg.policy.actor)
        else:
            initialize_actor(runner.alg.policy.actor, POLICY)
        check_vision(base)
        save(folder/"payload.json", dict(columns=["base_kg","wrist_kg","dx","dy","dz"], rows=base.payload_samples))
        check(runner.current_learning_iteration == args.start, "시작 회차 오류")
        print(f"[{LABEL} · 학습 구간] {args.start+1}~{args.until}회, {args.num_envs}대", flush=True)
        runner.learn(num_learning_iterations=args.until-args.start, init_at_random_ep_len=False)
        runner.writer.close()
    finally:
        raw.close()


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("train", "smooth"))
    parser.add_argument("job", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("start", type=int)
    parser.add_argument("until", type=int)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.until != SMOKE:
        config = json.loads((args.job/"config.json").read_text())
        check(config["version"] == VERSION and config["target"] == TARGET, "실행 설정과 작업 버전 불일치")
    inputs()
    if args.phase == "smooth":
        os.environ["FIRE_DIGGER_WORLD_DIR"] = str(SMOOTH)
        args.mode, args.walk_v2 = "eval", False
        plan = smooth_plan(args.job / f"model_{args.until-1}.pt")
        save(args.output/"plan.json", plan)
    app = AppLauncher(args).app
    try:
        if args.phase == "train":
            train(args)
        else:
            from vision_smooth import run
            run(args, app, plan, [])
    except BaseException:
        # Kit 종료 시 원래 예외가 사라질 수 있으므로 먼저 실행 로그에 기록한다.
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
