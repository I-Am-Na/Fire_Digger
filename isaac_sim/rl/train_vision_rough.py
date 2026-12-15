"""팔·갈퀴 장착 Spot Vision을 NVIDIA 10×20 지형에서 학습한다.
--extend는 3,000회 모델과 Adam 상태를 이어받아 64대로 4,000회를 추가한다.
--check는 앱 없이 초기 모델과 학습 설정을 확인한다.
"""
import argparse
import hashlib
import io
import json
import math
import os
import sys
from pathlib import Path

import spot_vision_flat as vision
from spot_run_status import RunStatus
from train_blind_rough_flat import TASK, initialize_actor
from vision_rough import configure
from rough_validation import schedule, validate

ROBOT = Path(__file__).resolve().parent / ".assets/spot_stowed_rake_lower.usda"
POLICY = Path.home() / "Documents/Fire_Digger_공유/Spot_Vision_평지/v4.0.0/spot_vision.pt"
ROUGH_RUN = Path.home() / "fire_digger_rl_logs/rsl_rl/spot_vision_rough/20261215_120810_train_Wlp8qwhx"
ROUGH_MODEL = ROUGH_RUN / "model_2999.pt"
ROUGH_DIGEST = "f28d2ba350437bba491ff33b972de54242c75f531c42e447be6b7318370f2a50"
START = 3000
TARGET = 7000


def inputs(extend=False):
    expected = {ROBOT: "74bedb0b3f7211099b3812b904aa659b60a19f7f8286a16580a25c67732bdfca"}
    if extend:
        expected[ROUGH_MODEL] = ROUGH_DIGEST
    else:
        expected[POLICY] = "8cbb14310829d379347ddb0b0299dd36e90289ba0d93db3324d74a80034dfde3"
    for path, digest in expected.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"원본 변경 감지. 모델 및 손목 좌표 재확인 필요 {path}")
    for name in ("spot.usd", "spot_with_arm.usd"):
        if not ROBOT.with_name(name).stat().st_size:
            raise ValueError(name)
    return {str(path): digest for path, digest in expected.items()}


def restore_rough(runner, lr):
    """첫 층의 입력 순서와 Adam 모멘텀을 보존하고 저장된 마지막 회차 다음부터 시작한다."""
    import torch

    raw = ROUGH_MODEL.read_bytes()
    if hashlib.sha256(raw).hexdigest() != ROUGH_DIGEST:
        raise ValueError("3,000회 원본 모델 해시 오류")
    saved = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    states = saved["model_state_dict"]
    if saved["iter"] != START - 1 or not all(torch.isfinite(t).all() for t in states.values()):
        raise ValueError("3,000회 모델의 회차 또는 가중치 오류")
    alg = runner.alg
    policy = alg.policy
    if policy.actor_obs_normalization or policy.critic_obs_normalization or alg.schedule != "fixed":
        raise ValueError("원본의 관측 정규화 또는 고정 학습률 설정 불일치")
    policy.load_state_dict(states, strict=True)
    if policy.std.shape != (12,) or not (policy.std > 0).all():
        raise ValueError("행동 표준편차 오류")
    alg.optimizer.load_state_dict(saved["optimizer_state_dict"])
    for param in policy.parameters():
        state = alg.optimizer.state[param]
        for name in ("exp_avg", "exp_avg_sq"):
            if state[name].shape != param.shape or not torch.isfinite(state[name]).all():
                raise ValueError(f"Adam 상태 오류 {name}")
    old_lr = alg.optimizer.param_groups[0]["lr"]
    alg.learning_rate = lr
    for group in alg.optimizer.param_groups:
        group["lr"] = lr
    runner.current_learning_iteration = saved["iter"] + 1
    print(f"[이어받기] {ROUGH_MODEL} · actor/critic/Adam · std 평균 {policy.std.detach().mean().item():.5f}"
          f" · 기존 lr {old_lr} · 적용 lr {alg.optimizer.param_groups[0]['lr']}", flush=True)


def check_extension(args):
    """실제 학습 폴더의 RSL-RL 구성으로 64대 입력과 이어받기 경계를 검사한다."""
    from types import SimpleNamespace
    import torch
    import yaml
    from rsl_rl.runners import OnPolicyRunner
    from tensordict import TensorDict

    cfg = yaml.safe_load((ROUGH_RUN/"params/agent.yaml").read_text())
    cfg["algorithm"]["learning_rate"] = args.lr
    cfg["obs_groups"] = {"policy": ["policy"], "critic": ["policy"]}
    x = torch.randn(args.num_envs, vision.INPUTS, generator=torch.Generator().manual_seed(args.seed))
    obs = TensorDict({"policy": x}, batch_size=[args.num_envs])
    env = SimpleNamespace(num_envs=args.num_envs, num_actions=12, get_observations=lambda: obs)
    runner = OnPolicyRunner(env, cfg, device="cpu")
    restore_rough(runner, args.lr)
    steps = range(runner.current_learning_iteration + 1, args.target + 1)
    saved = [step for step in steps if schedule(step, args.target, extending=True)[0]]
    if len(steps) != args.iterations or saved != list(range(3100, 7001, 100)):
        raise ValueError("추가 학습 또는 저장 회차 불일치")
    source = torch.load(ROUGH_MODEL, map_location="cpu", weights_only=True)
    torch.testing.assert_close(runner.alg.policy.state_dict(), source["model_state_dict"], rtol=0, atol=0)
    optimizer = runner.alg.optimizer.state_dict()
    torch.testing.assert_close(optimizer["state"], source["optimizer_state_dict"]["state"], rtol=0, atol=0)
    if runner.alg.learning_rate != args.lr or any(g["lr"] != args.lr for g in optimizer["param_groups"]):
        raise ValueError("옵티마이저 복원 후 학습률 불일치")
    with torch.inference_mode():
        actions = runner.alg.policy.act_inference(obs)
        values = runner.alg.policy.evaluate(obs)
        if actions.shape != (64, 12) or not torch.isfinite(actions).all() or not torch.isfinite(values).all():
            raise ValueError("정책 또는 가치망 출력 오류")
    print(f"[CPU 검사 완료] {args.num_envs}대 · {steps.start}~{args.target}회 · 저장 {len(saved)}개 · model_6999.pt")


def train(args, status, launch_env):
    import gymnasium as gym
    import torch
    from isaaclab.utils.io import dump_yaml
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
    from rsl_rl.runners import OnPolicyRunner

    folder = args.folder
    cfg = configure(args)
    cfg.log_dir = str(folder)
    agent = load_cfg_from_registry(TASK, "rsl_rl_cfg_entry_point")
    agent.seed = args.seed
    agent.policy.actor_hidden_dims = vision.HIDDEN.copy()
    agent.policy.init_noise_std = .2
    agent.algorithm.learning_rate = args.lr
    agent.algorithm.schedule = "fixed"
    agent.algorithm.clip_param = .1
    agent.algorithm.entropy_coef = .001
    agent.max_iterations = args.target
    agent.save_interval = 100 if args.long_run else 50
    failed_checks = []
    dump_yaml(str(folder / "params/env.yaml"), cfg)
    dump_yaml(str(folder / "params/agent.yaml"), agent)

    class RoughRunner(OnPolicyRunner):
        def log(self, locs, *values, **kwargs):
            if not all(math.isfinite(v) for v in locs["loss_dict"].values()):
                raise FloatingPointError("PPO 손실 비정상")
            super().log(locs, *values, **kwargs)
            step = self.current_learning_iteration + 1
            save_now, evaluate_now = schedule(step, args.target, extending=args.extend)
            if save_now:
                path = folder / f"model_{step - 1}.pt"
                if path.exists():
                    raise FileExistsError(path)
                self.save(str(path))
            if evaluate_now:
                status.update("evaluating", iteration=step)
                record = validate(folder, step, launch_env)
                if "error" in record:
                    failed_checks.append(step)
                status.update("training", last_validation=record, failed_checks=failed_checks)
            status.update("training", iteration=step)

        def save(self, path, infos=None):
            # 기본 호출은 인덱스 0, 100, ... 에 발생하며 마지막 저장도 한 번 더 요청된다.
            step = self.current_learning_iteration + 1
            if schedule(step, args.target, extending=args.extend)[0] and not Path(path).exists():
                super().save(path, infos)

    raw = gym.make(TASK, cfg=cfg)
    try:
        base = raw.unwrapped
        robot = base.scene["robot"]
        joints = [f"{leg}_{axis}" for axis in ("hx", "hy", "kn") for leg in ("fl", "fr", "hl", "hr")]
        if list(robot.joint_names) != joints or abs(base.step_dt - .02) > 1e-6:
            raise ValueError("다리 관절 순서 또는 50 Hz 제어 주기 오류")
        if len(cfg.rewards) != 13 or set(base.reward_manager.active_terms) != set(cfg.rewards):
            raise ValueError("공개 보상 12개 및 하중 보상 1개 확인 실패")
        with (folder / "payload.json").open("x") as stream:
            json.dump(dict(columns=["base_kg", "wrist_kg", "dx", "dy", "dz"], rows=base.payload_samples), stream)
        env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
        vision.check_vision(base)
        runner = RoughRunner(env, agent.to_dict(), log_dir=str(folder), device=base.device)
        actor = runner.alg.policy.actor
        if args.extend:
            restore_rough(runner, args.lr)
        else:
            initialize_actor(actor, POLICY)
        before = [p.detach().clone() for p in actor.parameters()]
        lr = runner.alg.optimizer.param_groups[0]["lr"]
        if runner.current_learning_iteration + args.iterations != args.target or lr != args.lr:
            raise ValueError("학습 시작 회차 또는 학습률 불일치")
        print(f"[10×20] Vision + 하중 지지 · 학습률 {lr} · 환경 {base.num_envs} · 추가 {args.iterations}회", flush=True)
        status.update("training", actual_lr=lr, iteration=runner.current_learning_iteration)
        runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=False)
        runner.writer.close()
        path = folder / f"model_{args.target - 1}.pt"
        final = torch.load(path, map_location="cpu", weights_only=True)
        if final["iter"] != args.target - 1 or not final["optimizer_state_dict"]["state"]:
            raise ValueError("마지막 저장본의 회차 또는 옵티마이저 오류")
        state = final["model_state_dict"]
        if not all(torch.isfinite(v).all() for v in state.values()):
            raise FloatingPointError("저장 모델 수치 오류")
        if all(torch.equal(p, old) for p, old in zip(actor.parameters(), before)):
            raise ValueError("정책이 갱신되지 않음")
        print(f"[학습 완료] {path}", flush=True)
    finally:
        raw.close()
    status.update("completed", final=args.target, failed_checks=failed_checks)
    if failed_checks:
        print(f"[검증 누락] {failed_checks} · 저장 모델로 validate 가능", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--extend", action="store_true")
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float)
    cpu = "--check" in sys.argv
    launch_env = os.environ.copy()
    if not cpu:
        from isaaclab.app import AppLauncher
        AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.extend:
        if args.num_envs != 64 or args.iterations not in (None, TARGET - START) or args.lr not in (None, 1e-5):
            parser.error("--extend 설정은 64대, 추가 4,000회, 학습률 1e-5입니다.")
        args.iterations, args.lr = TARGET - START, 1e-5
    else:
        args.iterations = 200 if args.iterations is None else args.iterations
        args.lr = 2e-5 if args.lr is None else args.lr
    start = START if args.extend else 0
    args.target = start + args.iterations
    hashes = inputs(args.extend)
    if cpu:
        if args.extend:
            check_extension(args)
            return
        from rsl_rl.networks import MLP
        initialize_actor(MLP(vision.INPUTS, 12, vision.HIDDEN, "elu"), POLICY)
        print("[CPU 검사 완료] 공개 Vision 및 장착 모델")
        return

    if args.iterations < 1 or args.num_envs < 1 or not 0 < args.lr < 1:
        parser.error("학습 횟수, 환경 수, 학습률 확인 필요")
    if not args.folder or not args.folder.is_dir() or any(p.name != "train.log" for p in args.folder.iterdir()):
        parser.error("새 학습 폴더가 필요합니다.")
    args.robot = ROBOT
    args.long_run = args.extend or args.iterations == 3000
    status = RunStatus()
    status.begin(args.folder, iterations=args.iterations, num_envs=args.num_envs, seed=args.seed,
                 match_eval_contacts=args.long_run, save_interval=100 if args.long_run else 50,
                 validation_interval=500 if args.long_run and not args.extend else None, auto_restore=False,
                 start=start, target=args.target, resume=str(ROUGH_MODEL) if args.extend else None,
                 initial_policy=str(ROUGH_MODEL if args.extend else POLICY), robot=str(ROBOT),
                 hashes=hashes, vision=True, load_support=True)
    app = None
    try:
        app = AppLauncher(args).app
        train(args, status, launch_env)
    except BaseException as error:
        status.update("failed", error=str(error))
        raise
    finally:
        if app is not None:
            app.close()


if __name__ == "__main__":
    main()
