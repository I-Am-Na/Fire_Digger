"""PostFire Spot 보행을 Isaac Lab과 RSL-RL PPO로 학습한다.
원본 Actor를 이식하거나 체크포인트에서 재개하며, 맵 이탈 종료 유형과 학습 보상 프로필을 선택한다.
spot_evaluation으로 정책을 비교하고 선택한 중간 모델을 spot_checkpoint_video로 재생한다.
"""

import argparse
from copy import deepcopy
import gc
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp
from time import monotonic

from isaaclab.app import AppLauncher

RL_DIR = Path(__file__).resolve().parent

parser = argparse.ArgumentParser(description="Fire_Digger PostFire Spot 파인튜닝 (rsl_rl PPO)")
parser.add_argument("--num_envs", type=int, default=None, help="환경 수 (기본: env 설정 2048)")
parser.add_argument("--max_iterations", type=int, default=None, help="학습 반복 수 (기본: agent 설정 3000)")
parser.add_argument("--seed", type=int, default=None)
parser.add_argument(
    "--init_jit",
    type=str,
    default=str(RL_DIR / ".assets" / "spot_policy.pt") if (RL_DIR / ".assets" / "spot_policy.pt").is_file() else "nucleus",
    help="actor 초기 가중치 TorchScript 경로. 'nucleus' = Isaac Sim 내장 spot_policy.pt, 'none' = 처음부터 학습",
)
parser.add_argument("--critic_warmup", type=int, default=100, help="actor 를 얼리고 critic 만 학습할 반복 수")
parser.add_argument("--resume", type=str, default=None, help="이어서 학습할 rsl_rl 체크포인트(model_*.pt) 경로")
parser.add_argument(
    "--map_exit", choices=("timeout", "failure"), default="timeout",
    help="학습 중 맵 이탈 종료 유형 (기본: timeout)",
)
parser.add_argument(
    "--reward_profile", choices=("spot", "tracking", "rough"), default="spot",
    help="학습 보상 프로필 (spot: 기존, tracking: 추종 강화, rough: 발 높이·발 디딤·몸통 자세)",
)
parser.add_argument(
    "--yaw_tracking_std", type=float, default=None,
    help="선택한 프로필의 회전속도 추종 오차 척도를 덮어쓸 값 (rad/s)",
)
parser.add_argument("--log_root", type=str, default=str(Path.home() / "fire_digger_rl_logs"), help="로그 폴더 (저장소 밖)")
parser.add_argument("--run_name", type=str, default="")
parser.add_argument("--evaluate", type=Path, help="이미 학습한 실행 폴더만 평가")
parser.add_argument("--eval_trials", type=int, default=100, help="경사 구간별 병렬 시험 수")
parser.add_argument("--eval_seed", type=int, default=116, help="모든 정책에 동일하게 적용할 평가 시드")
parser.add_argument("--eval_rough_diagnostics", action="store_true", help="장애물 횡단·제자리 회전·접촉 회복 평가 추가")
parser.add_argument("--skip_eval", action="store_true", help="학습 후 평가 생략")
parser.add_argument("--video_every", type=int, help="지정한 추가 학습 반복마다 모델을 저장하고 학습 종료 후 MP4 생성")
parser.add_argument("--video_from", type=Path, help="기존 학습 폴더 또는 체크포인트를 MP4로 재생")
parser.add_argument("--contact_trials", nargs="+", help="영상과 첫 접촉을 함께 기록할 고정 명령 시험 (예: 20:42 20:6)")
parser.add_argument("--video_seconds", type=float, default=8.0, help="영상당 최대 시뮬레이션 시간 (기본 8초)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.eval_trials < 1 or (args_cli.evaluate and args_cli.skip_eval):
    parser.error("평가 횟수는 양수여야 하며 --evaluate와 --skip_eval은 함께 쓸 수 없습니다.")
if args_cli.max_iterations is not None and args_cli.max_iterations < 1:
    parser.error("--max_iterations must be positive")
if args_cli.critic_warmup < 0:
    parser.error("--critic_warmup must be nonnegative")
if args_cli.yaw_tracking_std is not None and (
    not math.isfinite(args_cli.yaw_tracking_std) or args_cli.yaw_tracking_std <= 0
):
    parser.error("--yaw_tracking_std must be finite and positive")
if args_cli.video_every is not None and args_cli.video_every < 1:
    parser.error("--video_every는 양수여야 합니다.")
if not 0.1 <= args_cli.video_seconds <= 20.0:
    parser.error("--video_seconds는 0.1~20 범위여야 합니다.")
if sum((bool(args_cli.evaluate), bool(args_cli.video_from), args_cli.video_every is not None)) > 1:
    parser.error("--evaluate, --video_from 및 --video_every 중 하나만 사용할 수 있습니다.")
if args_cli.contact_trials and not (args_cli.video_from and args_cli.video_from.expanduser().is_file()):
    parser.error("--contact_trials는 video 모드에서 단일 체크포인트 파일을 지정해야 합니다.")
if args_cli.video_from or args_cli.video_every is not None:
    args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""AppLauncher 뒤에 import (Isaac Lab 규칙)."""

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, retrieve_file_path  # noqa: E402
from isaaclab.utils.io import dump_yaml  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402

import isaaclab_tasks  # noqa: E402, F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

sys.path.insert(0, str(RL_DIR))
from fire_digger_rl import TASK  # noqa: E402
from spot_evaluation import MILESTONES, evaluate  # noqa: E402
from spot_run_status import RunStatus  # noqa: E402

SPOT_JIT_NUCLEUS = f"{ISAAC_NUCLEUS_DIR}/Samples/Policies/Spot_Policies/spot_policy.pt"  # isaacsim spot.py 와 같은 파일


def _linear_pairs(state_dict: dict) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """state_dict 에서 (weight 2차원, bias) 쌍을 등록 순서대로 꺼낸다 (normalizer 등은 건너뜀)."""
    pairs = []
    for k, w in state_dict.items():
        if k.endswith("weight") and w.dim() == 2:
            b = state_dict.get(k[: -len("weight")] + "bias")
            if b is None:
                raise RuntimeError(f"bias 없음: {k}")
            pairs.append((w, b))
    return pairs


def load_actor_from_jit(runner: OnPolicyRunner, jit_path: str) -> None:
    """TorchScript 정책의 Linear 층을 rsl_rl actor Linear 층에 순서·크기대로 복사한다. 크기가 다르면 멈춘다."""
    jit = torch.jit.load(jit_path, map_location="cpu")
    src = _linear_pairs(jit.state_dict())
    actor = runner.alg.policy.actor
    dst = [m for m in actor.modules() if isinstance(m, torch.nn.Linear)]
    src_shapes = [tuple(w.shape) for w, _ in src]
    dst_shapes = [tuple(m.weight.shape) for m in dst]
    print(f"[init_jit] {jit_path}\n  jit   층: {src_shapes}\n  actor 층: {dst_shapes}")
    if src_shapes != dst_shapes:
        raise RuntimeError("spot_policy.pt 층 크기가 actor 와 다름 → --init_jit none 으로 처음부터 학습하거나 신경망 크기를 맞출 것")
    with torch.no_grad():
        for (w, b), m in zip(src, dst):
            m.weight.copy_(w.to(m.weight.device))
            m.bias.copy_(b.to(m.bias.device))
        probe = torch.linspace(-1, 1, 48 * 8).reshape(8, 48)
        actual = deepcopy(actor).cpu().eval()(probe)
        torch.testing.assert_close(actual, jit.eval()(probe), atol=1e-4, rtol=1e-4)
    print("[init_jit] actor 가중치 이식 완료 (critic·std 는 새로 시작)")


def set_actor_trainable(runner: OnPolicyRunner, trainable: bool) -> None:
    policy = runner.alg.policy
    for p in policy.actor.parameters():
        p.requires_grad_(trainable)
    for name in ("std", "log_std"):
        if hasattr(policy, name):
            getattr(policy, name).requires_grad_(trainable)


class SpotRunner(OnPolicyRunner):
    """RSL-RL은 0부터 세므로 500번째 업데이트 직후의 파일 이름은 model_499.pt이다."""

    last_event_flush = float("-inf")
    video_every = None
    checkpoint_start = 0

    def log(self, locs):
        super().log(locs)
        now = monotonic()
        if now - self.last_event_flush >= 2:
            self.writer.flush()
            self.last_event_flush = now
        it = self.current_learning_iteration
        iteration = it + 1
        video_checkpoint = self.video_every and (iteration - self.checkpoint_start) % self.video_every == 0
        if (iteration in MILESTONES or video_checkpoint) and it % self.save_interval:
            self.save(os.path.join(self.log_dir, f"model_{it}.pt"))


def train(status):
    env_cfg = parse_env_cfg(TASK, device=args_cli.device, num_envs=args_cli.num_envs)
    agent_cfg = load_cfg_from_registry(TASK, "rsl_rl_cfg_entry_point")
    if args_cli.max_iterations is not None:
        agent_cfg.max_iterations = args_cli.max_iterations
    if args_cli.seed is not None:
        agent_cfg.seed = args_cli.seed
    if args_cli.device is not None:
        agent_cfg.device = args_cli.device
    agent_cfg.run_name = args_cli.run_name
    env_cfg.seed = agent_cfg.seed
    env_cfg.curriculum.stage.params["steps_per_iteration"] = agent_cfg.num_steps_per_env
    map_exit = env_cfg.terminations.terrain_out_of_bounds
    map_exit.time_out = args_cli.map_exit == "timeout"
    rewards = env_cfg.rewards
    if args_cli.reward_profile == "tracking":
        rewards.base_linear_velocity.params["std"] = 0.6
        rewards.base_angular_velocity.params["std"] = 1.0
        rewards.gait.weight = 5.0
    elif args_cli.reward_profile == "rough":
        from fire_digger_rl.rough_rewards import configure_rough_rewards

        configure_rough_rewards(rewards)
    if args_cli.yaw_tracking_std is not None:
        rewards.base_angular_velocity.params["std"] = args_cli.yaw_tracking_std

    directory = Path(args_cli.log_root).expanduser().resolve() / "rsl_rl" / agent_cfg.experiment_name
    directory = directory / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if agent_cfg.run_name:
        directory = Path(f"{directory}_{agent_cfg.run_name}")
    try:
        directory.mkdir(parents=True)
    except FileExistsError:
        directory = Path(mkdtemp(prefix=f"{directory.name}_", dir=directory.parent))
    log_dir = str(directory)
    status.begin(directory, iterations=agent_cfg.max_iterations, num_envs=env_cfg.scene.num_envs,
                 seed=agent_cfg.seed, start=None if args_cli.resume else 0, resume=args_cli.resume)
    env_cfg.log_dir = log_dir
    print(f"[INFO] 로그: {log_dir}")
    print(f"[INFO] 학습 맵 이탈: {args_cli.map_exit} (terrain_out_of_bounds.time_out={map_exit.time_out})", flush=True)
    print(
        f"[INFO] 학습 보상 {args_cli.reward_profile}: "
        f"수평 std={rewards.base_linear_velocity.params['std']} m/s, "
        f"회전 std={rewards.base_angular_velocity.params['std']} rad/s, "
        f"gait 가중치={rewards.gait.weight}",
        flush=True,
    )

    env = gym.make(TASK, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = SpotRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)

    warmup = 0
    if args_cli.resume:
        print(f"[INFO] 체크포인트 이어서 학습: {args_cli.resume}")
        runner.load(args_cli.resume)
        runner.current_learning_iteration += 1
        env.unwrapped.common_step_counter = runner.current_learning_iteration * agent_cfg.num_steps_per_env
        env.reset()
        runner.alg.learning_rate = runner.alg.optimizer.param_groups[0]["lr"]
    elif args_cli.init_jit.lower() != "none":
        path = SPOT_JIT_NUCLEUS if args_cli.init_jit.lower() == "nucleus" else args_cli.init_jit
        load_actor_from_jit(runner, retrieve_file_path(path, download_dir=os.path.join(log_dir, "init")))
        # 짧은 점검도 최소 한 번은 actor를 갱신한다.
        warmup = min(args_cli.critic_warmup, agent_cfg.max_iterations - 1)

    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)

    start = runner.current_learning_iteration
    runner.video_every = args_cli.video_every
    runner.checkpoint_start = start
    if warmup > 0:
        status.update("warmup", start=start, warmup=warmup)
        # actor 를 얼리면 KL ≈ 0 → adaptive 학습률이 계속 커지므로 예열 동안은 fixed 로 두고 끝나면 되돌린다
        print(f"[INFO] critic 예열 {warmup} 반복 (actor 고정)")
        set_actor_trainable(runner, False)
        schedule = runner.alg.schedule
        runner.alg.schedule = "fixed"
        runner.learn(num_learning_iterations=warmup, init_at_random_ep_len=True)
        set_actor_trainable(runner, True)
        runner.alg.schedule = schedule
        runner.alg.learning_rate = agent_cfg.algorithm.learning_rate
        for g in runner.alg.optimizer.param_groups:
            g["lr"] = agent_cfg.algorithm.learning_rate
        runner.current_learning_iteration += 1

    remain = agent_cfg.max_iterations - warmup
    if remain > 0:
        status.update("training", start=start, warmup=warmup)
        actor = runner.alg.policy.actor
        before = [p.detach().clone() for p in actor.parameters()]
        runner.learn(num_learning_iterations=remain, init_at_random_ep_len=(warmup == 0))

        with torch.no_grad():
            delta = torch.stack([(p - old).abs().max() for p, old in zip(actor.parameters(), before)]).max()
        if not torch.isfinite(delta) or delta.item() == 0:
            raise RuntimeError("Actor 가중치가 갱신되지 않았거나 유한하지 않습니다.")
        print(f"[검증] Actor 최대 가중치 변화 {delta.item():.6g}")

    runner.writer.close()
    env.close()
    manifest = {
        "start": start,
        "final": runner.current_learning_iteration + 1,
        "resume": str(Path(args_cli.resume).resolve()) if args_cli.resume else None,
        "actor_delta": delta.item(),
    }
    (directory / "training.json").write_text(json.dumps(manifest, indent=2))
    return directory


def main(status):
    if args_cli.video_from or args_cli.video_every is not None:
        from spot_checkpoint_video import record_checkpoints

        if args_cli.video_from:
            record_checkpoints(args_cli.video_from.expanduser().resolve(), args_cli.eval_seed, args_cli.device,
                               args_cli.video_seconds, simulation_app, contact_trials=args_cli.contact_trials,
                               trials=args_cli.eval_trials)
            return
    if args_cli.evaluate:
        directory = args_cli.evaluate.expanduser().resolve()
    else:
        directory = train(status)
        if args_cli.skip_eval and args_cli.video_every is None:
            return
        status.update("evaluating")
        # 학습 씬과 롤아웃 버퍼를 정리한 뒤 독립적인 평가 씬을 생성한다.
        import isaaclab.sim as sim_utils

        gc.collect()
        torch.cuda.empty_cache()
        sim_utils.create_new_stage()
        if args_cli.video_every is not None:
            record_checkpoints(directory, args_cli.eval_seed, args_cli.device, args_cli.video_seconds,
                               simulation_app, every=args_cli.video_every)
            if args_cli.skip_eval:
                return
            gc.collect()
            torch.cuda.empty_cache()
            sim_utils.create_new_stage()
    print(f"[평가] 재실행 명령: {RL_DIR}/run_spot.sh evaluate \"{directory}\" "
          f"--eval_trials {args_cli.eval_trials} --eval_seed {args_cli.eval_seed}"
          f"{' --eval_rough_diagnostics' if args_cli.eval_rough_diagnostics else ''}", flush=True)
    baseline = RL_DIR / ".assets" / "spot_policy.pt"
    if not baseline.is_file():
        baseline = directory / "init" / "spot_policy.pt"
    if not baseline.is_file():
        baseline = Path(retrieve_file_path(SPOT_JIT_NUCLEUS, download_dir=str(directory / "init")))
    evaluate(directory, baseline, args_cli.eval_trials, args_cli.eval_seed, args_cli.device, simulation_app,
             rough_diagnostics=args_cli.eval_rough_diagnostics)


if __name__ == "__main__":
    status = RunStatus()
    try:
        main(status)
        status.update("completed")
    except KeyboardInterrupt:
        status.update("interrupted")
        raise
    except Exception as error:
        status.update("failed", error=f"{type(error).__name__}: {error}"[:500])
        raise
    finally:
        simulation_app.close()
