"""공개 Blind Rough와 Spot Vision을 팔·갈퀴 장착 Spot의 평지 주행에 맞춰 PPO로 학습한다.
Isaac Lab SpotFlat 관측 순서에 맞춰 공개 정책의 첫 층을 재배열하고 출력을 검증한다.
기본 평지 보상에 선택적으로 blind_flat_support의 하중 지지 항목을 더한다.
200회 학습에서는 50회 단위 비교 모델을 저장하고 spot_run_status에 회차를 기록한다.
"""

import argparse
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp
import sys
import traceback

from spot_run_status import RunStatus
import spot_vision_flat as vision


TASK = "Isaac-Velocity-Flat-Spot-v0"


def flat_config(robot_path, device, num_envs, seed, use_vision=False):
    from isaaclab_tasks.utils import parse_env_cfg

    cfg = parse_env_cfg(TASK, device=device, num_envs=num_envs)
    cfg.seed = seed
    cfg.scene.robot.spawn.usd_path = str(robot_path)
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    cfg.scene.terrain.max_init_terrain_level = None
    cfg.scene.terrain.visual_material = None
    cfg.scene.terrain.debug_vis = False
    cfg.curriculum.terrain_levels = None
    cfg.terminations.terrain_out_of_bounds = None
    cfg.events.add_base_mass = None
    cfg.events.push_robot = None
    cfg.events.reset_base.params["velocity_range"] = {}
    command = cfg.commands.base_velocity
    command.debug_vis = False
    command.resampling_time_range = (3.0, 3.0)
    command.rel_standing_envs = 0.2
    command.ranges.lin_vel_x = (-0.3, 0.4)
    command.ranges.lin_vel_y = (0.0, 0.0)
    command.ranges.ang_vel_z = (-0.4, 0.4)
    if use_vision:
        vision.configure_vision(cfg)
    return cfg


def initialize_actor(actor, policy_path):
    import torch

    reference = torch.jit.load(str(policy_path), map_location="cpu").eval()
    weights = {key.removeprefix("actor."): value for key, value in reference.state_dict().items()}
    # 공개 모델은 명령 3개가 맨 앞이고 SpotFlat은 몸통 상태 9개 뒤에 있다.
    first = weights["0.weight"]
    weights["0.weight"] = torch.cat((first[:, 3:12], first[:, :3], first[:, 12:]), dim=1)
    actor.load_state_dict(weights, strict=True)
    probes = torch.randn(200, first.shape[1], generator=torch.Generator().manual_seed(116))
    with torch.no_grad():
        expected = reference(probes)
        actual = actor(probes.to(next(actor.parameters()).device)).cpu()
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
        print(f"[초기 출력 확인] 최대 차이 {(actual - expected).abs().max().item():.3g}", flush=True)


def train(args, status):
    import gymnasium as gym
    import torch
    from isaaclab.utils.io import dump_yaml
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
    from rsl_rl.runners import OnPolicyRunner

    milestones = [50, 100, 150, 200] if args.iterations == 200 else []

    class FlatRunner(OnPolicyRunner):
        def log(self, *values, **kwargs):
            super().log(*values, **kwargs)
            # RSL-RL은 업데이트 후 0부터 번호를 매기며 최종 모델은 learn 종료 시 저장한다.
            index = self.current_learning_iteration
            if index + 1 in milestones[:-1]:
                self.save(str(directory / f"model_{index}.pt"))
                print(f"[비교 모델 저장] {index + 1}회", flush=True)

    cfg = flat_config(args.robot, args.device, args.num_envs, args.seed, args.vision)
    if args.load_support:
        from isaaclab.managers import RewardTermCfg
        from blind_flat_support import SUPPORT_PARAMS, load_support

        cfg.rewards.load_support = RewardTermCfg(func=load_support, weight=1.0, params=SUPPORT_PARAMS.copy())
        print(f"[하중 지지 보상] {SUPPORT_PARAMS}", flush=True)
    agent = load_cfg_from_registry(TASK, "rsl_rl_cfg_entry_point")
    agent.seed = args.seed
    agent.policy.actor_hidden_dims = vision.HIDDEN.copy() if args.vision else [128, 128, 128]
    agent.policy.critic_hidden_dims = [128, 128, 128]
    agent.policy.init_noise_std = 0.2
    agent.algorithm.learning_rate = 1e-4
    agent.algorithm.schedule = "fixed"
    agent.algorithm.entropy_coef = 0.001
    agent.max_iterations = args.iterations
    agent.save_interval = 50 if milestones else min(25, args.iterations)

    root = Path.home() / "fire_digger_rl_logs/rsl_rl/spot_postfire"
    root.mkdir(parents=True, exist_ok=True)
    name = "spot_vision_flat" if args.vision else "blind_rough_flat"
    directory = Path(mkdtemp(prefix=datetime.now().strftime("%Y-%m-%d_%H-%M-%S_") + name + "_", dir=root))
    print(f"[학습 폴더] {directory}", flush=True)
    status.begin(directory, iterations=args.iterations, num_envs=args.num_envs, seed=args.seed,
                 start=0, resume=None, initial_policy=str(args.policy),
                 robot=str(args.robot), vision=args.vision, load_support=args.load_support, comparison_steps=milestones)
    cfg.log_dir = str(directory)
    dump_yaml(str(directory / "params/env.yaml"), cfg)
    dump_yaml(str(directory / "params/agent.yaml"), agent)
    raw = gym.make(TASK, cfg=cfg)
    try:
        base = raw.unwrapped
        robot = base.scene["robot"]
        expected = [f"{leg}_{axis}" for axis in ("hx", "hy", "kn") for leg in ("fl", "fr", "hl", "hr")]
        if list(robot.joint_names) != expected or abs(base.step_dt - 0.02) > 1e-6:
            raise RuntimeError("Spot 관절 순서 또는 50 Hz 제어 주기를 확인하세요.")
        env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
        if args.vision:
            vision.check_vision(base)
        runner = FlatRunner(env, agent.to_dict(), log_dir=str(directory), device=base.device)
        actor = runner.alg.policy.actor
        initialize_actor(actor, args.policy)
        before = [p.detach().clone() for p in actor.parameters()]
        status.update("training")
        runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=False)
        runner.writer.close()
        change = torch.stack([(p.detach() - old).abs().max() for p, old in zip(actor.parameters(), before)]).max()
        if not torch.isfinite(change) or change.item() == 0:
            raise RuntimeError("정책 가중치 갱신 확인 실패")
        checkpoint = directory / f"model_{args.iterations - 1}.pt"
        for step in milestones or [args.iterations]:
            path = directory / f"model_{step - 1}.pt"
            if not path.is_file() or not path.stat().st_size:
                raise FileNotFoundError(path)
        print(f"[학습 완료] {checkpoint}", flush=True)
    finally:
        raw.close()
    status.update("completed", final=args.iterations)
    if args.run_file:
        with args.run_file.open("x", encoding="utf-8") as stream:
            print(directory, file=stream)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vision", action="store_true", help="Spot Vision 235차원 관측과 공개 가중치 사용")
    parser.add_argument("--policy", type=Path, required=True, help="Fire_Digger 관측 순서로 변환한 Spot TorchScript")
    parser.add_argument("--robot", type=Path, required=True, help="팔·갈퀴가 고정된 spot_stowed.usda")
    parser.add_argument("--load-support", action="store_true", help="평지 몸체 처짐과 기울기에 대한 보상 추가")
    parser.add_argument("--run-file", type=Path, help="완료된 학습 폴더 경로를 저장할 새 파일")
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check", action="store_true", help="앱 없이 초기 정책 이식만 검사")
    if "--check" in sys.argv:
        args = parser.parse_args()
        from rsl_rl.networks import MLP

        actor = MLP(vision.INPUTS if args.vision else 48, 12,
                    vision.HIDDEN if args.vision else [128, 128, 128], "elu")
        initialize_actor(actor, args.policy)
        return

    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.iterations < 1 or args.num_envs < 1:
        parser.error("환경 수와 학습 반복 수는 양수여야 합니다.")
    args.policy = args.policy.expanduser().resolve(strict=True)
    args.robot = args.robot.expanduser().resolve(strict=True)
    status = RunStatus()
    app = AppLauncher(args).app
    try:
        train(args, status)
    except BaseException as error:
        status.update("failed", error=str(error))
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
