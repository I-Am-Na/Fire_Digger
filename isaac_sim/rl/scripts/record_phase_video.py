"""Phase 1~4 산지 계층적 RL 체크포인트를 1개 환경에서 재생해 MP4 영상으로 저장한다."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

RL_DIR = Path(__file__).resolve().parents[1]
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))


def build_parser() -> argparse.ArgumentParser:
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description="Fire_Digger Phase 1~4 체크포인트 확인용 MP4 녹화")
    parser.add_argument("--phase", type=int, required=True, choices=[1, 2, 3, 4])
    parser.add_argument("--ckpt", type=str, default=None, help="체크포인트 경로 (미지정 시 phase별 best/last 자동 탐색)")
    parser.add_argument("--low_ckpt", type=str, default=None, help="Phase 4용 동결 하위 정책 체크포인트")
    parser.add_argument("--out", type=str, default=None, help="출력 MP4 경로")
    parser.add_argument("--steps", type=int, default=600, help="녹화할 50 Hz 스텝 수 (기본 600 = 12초)")
    parser.add_argument("--seed", type=int, default=42)
    AppLauncher.add_app_launcher_args(parser)
    return parser


def _default_ckpt(phase: int) -> Path:
    from fire_digger_rl.mountain.ppo_rsl_rl_cfg import PHASE_SPECS

    ckpt_dir = RL_DIR / "checkpoints"
    cand = ckpt_dir / PHASE_SPECS[phase].checkpoint_name
    if cand.is_file():
        return cand
    last = ckpt_dir / f"phase{phase}_last.pt"
    if last.is_file():
        return last
    raise FileNotFoundError(f"Phase {phase} 체크포인트를 찾을 수 없습니다: {cand}")


def main() -> None:
    from isaaclab.app import AppLauncher

    parser = build_parser()
    args = parser.parse_args()
    args.headless = True
    args.enable_cameras = True
    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    try:
        import gymnasium as gym
        import imageio.v2 as imageio
        import torch
        from isaaclab_tasks.utils import parse_env_cfg

        import fire_digger_rl  # noqa: F401
        from fire_digger_rl.mountain.events_dr import ActuatorDelayQueue
        from fire_digger_rl.mountain.high_level_nav_cfg import HierarchicalMountainNavWrapper
        from fire_digger_rl.mountain.ppo_rsl_rl_cfg import PHASE_SPECS
        from models.history_terrain_ppo import HighLevelNavActorCritic
        from scripts.train_phase import load_low_level_policy

        phase_spec = PHASE_SPECS[args.phase]
        ckpt_path = Path(args.ckpt) if args.ckpt else _default_ckpt(args.phase)
        out_path = (
            Path(args.out)
            if args.out
            else RL_DIR / "videos" / f"phase{args.phase}_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)

        env_cfg = parse_env_cfg(phase_spec.task_id, device=args.device, num_envs=1)
        env_cfg.seed = args.seed
        env_cfg.viewer.resolution = (960, 544)
        if hasattr(env_cfg.scene.terrain, "max_init_terrain_level"):
            env_cfg.scene.terrain.max_init_terrain_level = 5 if args.phase == 1 else 7

        env = gym.make(phase_spec.task_id, cfg=env_cfg, render_mode="rgb_array")
        raw_env = env.unwrapped
        device = raw_env.device

        if args.phase in (1, 2, 3):
            policy, _ = load_low_level_policy(
                ckpt_path, device=str(device), mask_terrain_scan=phase_spec.mask_terrain_scan
            )
            policy.eval()
            delay_q = ActuatorDelayQueue(
                num_envs=1,
                action_dim=12,
                max_delay_steps=getattr(env_cfg, "actuator_delay_max_steps", 0),
                device=device,
            )
            obs_dict, _ = env.reset()
            actor_obs = obs_dict["policy"]
        else:
            low_ckpt = args.low_ckpt or str(RL_DIR / "checkpoints" / "phase3_low_level_final.pt")
            low_policy, _ = load_low_level_policy(low_ckpt, device=str(device), mask_terrain_scan=False)
            nav_env = HierarchicalMountainNavWrapper(base_env=raw_env, low_policy=low_policy, use_fsm=False)
            high_policy = HighLevelNavActorCritic().to(device)
            data = torch.load(str(ckpt_path), map_location=device)
            high_policy.load_state_dict(data["model_state_dict"] if "model_state_dict" in data else data)
            high_policy.eval()
            obs = nav_env.reset()

        tmp_path = out_path.with_suffix(".tmp.mp4")
        print(f"[record_phase_video] Phase {args.phase} 녹화 시작: {ckpt_path.name} -> {out_path}", flush=True)
        with imageio.get_writer(
            str(tmp_path), fps=25, codec="libx264", pixelformat="yuv420p", macro_block_size=16
        ) as writer:
            for step in range(args.steps):
                pos = raw_env.scene["robot"].data.root_pos_w[0].detach().cpu().tolist()
                raw_env.sim.set_camera_view(
                    (pos[0] + 2.2, pos[1] - 2.2, pos[2] + 0.9),
                    (pos[0], pos[1], pos[2] - 0.1),
                    raw_env.cfg.viewer.cam_prim_path,
                )

                if args.phase in (1, 2, 3):
                    with torch.no_grad():
                        actions, _ = policy.act_inference(actor_obs)
                    applied = delay_q.push_and_pop(actions)
                    next_obs_dict, _, terminated, truncated, _ = env.step(applied)
                    if (terminated | truncated).any():
                        delay_q.reset(torch.tensor([0], device=device))
                    actor_obs = next_obs_dict["policy"]
                else:
                    with torch.no_grad():
                        cmd = high_policy.act_inference(obs)
                    obs, _, _, _ = nav_env.step(cmd)

                if step % 2 == 0:
                    frame = env.render()
                    if frame is not None:
                        writer.append_data(frame)

        tmp_path.replace(out_path)
        print(f"[record_phase_video] 저장 완료: {out_path}", flush=True)
        env.close()
    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()
