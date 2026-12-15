"""felipemohr/IsaacLab-Quadruped-Tasks `spot_vision` (`model_8k.pt`) 기반 Phase 1~2 추가 학습 스크립트.

- Phase 1 (`FireDigger-SpotVision-Phase1-v0`):
    장애물이 없는 원래 우리 씬(`terrain_only_collision.usd`)에서 `model_8k.pt`를 strict=True로 로드해 바로 추가 학습.
- Phase 2 (`FireDigger-SpotVision-Phase2-v0`):
    돌·통나무·그루터기·낙엽이 포함된 실제 씬(`collision_mesh.usd` + `litter_collision.usd`)에서 Phase 1 체크포인트를 이어받아 학습.
- 실시간 모니터링: `~/fire_digger_rl_logs/rsl_rl/spot_postfire/` (`spot_monitor.py` 자동 연동)
- 자동 영상 저장: 학습 완료 후 `/home/rokey/Fire_Digger/isaac_sim/rl/videos/`에 MP4 저장 (`--no_video`로 비활성화)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

RL_DIR = Path(__file__).resolve().parents[1]
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

OBS_DIM = 235
ACT_DIM = 12
DEFAULT_BASE_CKPT = RL_DIR / ".assets" / "spot_vision" / "model_8k.pt"
PHASE_TASKS = {
    1: "FireDigger-SpotVision-Phase1-v0",
    2: "FireDigger-SpotVision-Phase2-v0",
}


def build_spot_vision_actor_critic(obs_dim: int = OBS_DIM, act_dim: int = ACT_DIM):
    """RSL-RL `spot_vision/model_8k.pt`와 state_dict가 100% 일치하는 ActorCritic (235D -> 12D)."""
    import torch
    import torch.nn as nn
    from torch.distributions import Normal

    class SpotVisionActorCritic(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.actor = nn.Sequential(
                nn.Linear(obs_dim, 512),
                nn.ELU(),
                nn.Linear(512, 256),
                nn.ELU(),
                nn.Linear(256, 128),
                nn.ELU(),
                nn.Linear(128, act_dim),
            )
            self.critic = nn.Sequential(
                nn.Linear(obs_dim, 512),
                nn.ELU(),
                nn.Linear(512, 256),
                nn.ELU(),
                nn.Linear(256, 128),
                nn.ELU(),
                nn.Linear(128, 1),
            )
            self.std = nn.Parameter(torch.ones(act_dim))

        def act_inference(self, obs: torch.Tensor) -> torch.Tensor:
            return self.actor(obs)

        def act(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            mean = self.actor(obs)
            std = self.std.clamp(0.05, 2.0).expand_as(mean)
            dist = Normal(mean, std)
            action = dist.sample()
            log_prob = dist.log_prob(action).sum(dim=-1)
            return action, log_prob, mean

        def evaluate_critic(self, obs: torch.Tensor) -> torch.Tensor:
            return self.critic(obs).squeeze(-1)

        def evaluate_actions(
            self, obs: torch.Tensor, actions: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            mean = self.actor(obs)
            std = self.std.clamp(0.05, 2.0).expand_as(mean)
            dist = Normal(mean, std)
            log_prob = dist.log_prob(actions).sum(dim=-1)
            entropy = dist.entropy().sum(dim=-1)
            values = self.critic(obs).squeeze(-1)
            return values, log_prob, entropy

    return SpotVisionActorCritic()


def load_spot_vision_weights(policy, ckpt_path: Path, device) -> int:
    import torch

    data = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    state = data["model_state_dict"] if isinstance(data, dict) and "model_state_dict" in data else data
    policy.load_state_dict(state, strict=True)
    return int(data.get("iter", data.get("iteration", 0))) if isinstance(data, dict) else 0


def save_spot_vision_ckpt(
    path: Path, policy, optimizer, iteration: int, phase: int, extra: dict | None = None
) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "phase": phase,
            "iter": iteration,
            "model_state_dict": policy.state_dict(),
            "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
            "infos": extra or {},
        },
        str(path),
    )


def build_parser() -> argparse.ArgumentParser:
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description="spot_vision (model_8k.pt) 기반 Phase 1~2 추가 학습")
    parser.add_argument("--phase", type=int, required=True, choices=[1, 2], help="1=장애물 없는 씬, 2=장애물 포함 씬")
    parser.add_argument("--num_envs", type=int, default=1024, help="병렬 환경 수 (기본 1024)")
    parser.add_argument("--max_iterations", type=int, default=1000, help="추가 학습 반복 수 (기본 1000)")
    parser.add_argument("--lr", type=float, default=1.5e-4, help="초기 학습률 (fine-tuning 기본 1.5e-4)")
    parser.add_argument("--critic_warmup", type=int, default=50, help="초반 Actor 동결 Critic 예열 반복 수")
    parser.add_argument("--ent_coef", type=float, default=0.002, help="엔트로피 계수 (사전학습 보존 기본 0.002)")
    parser.add_argument("--init_ckpt", type=str, default=None, help="초기 가중치 경로 (미지정 시 자동 탐색)")
    parser.add_argument("--checkpoint_dir", type=str, default=str(RL_DIR / "checkpoints"))
    parser.add_argument("--log_root", type=str, default=str(Path.home() / "fire_digger_rl_logs"))
    parser.add_argument("--smoke", action="store_true", help="3 iter 스모크 테스트")
    parser.add_argument("--no_video", action="store_true", help="종료 후 자동 영상 녹화 생략")
    parser.add_argument("--record_only", action="store_true", help="학습 없이 체크포인트 영상만 녹화")
    parser.add_argument("--video_steps", type=int, default=600, help="녹화 스텝 수 (50 Hz, 기본 600=12초)")
    parser.add_argument("--seed", type=int, default=42)
    AppLauncher.add_app_launcher_args(parser)
    return parser


def _resolve_init_ckpt(args, ckpt_dir: Path) -> Path:
    if args.init_ckpt:
        return Path(args.init_ckpt)
    if args.phase == 1:
        return DEFAULT_BASE_CKPT
    best = ckpt_dir / "spot_vision_phase1_best.pt"
    if best.is_file():
        return best
    last = ckpt_dir / "spot_vision_phase1_last.pt"
    if last.is_file():
        return last
    return DEFAULT_BASE_CKPT


def _record_video(args, task_id: str, ckpt_path: Path) -> None:
    import gymnasium as gym
    import imageio.v2 as imageio
    import torch
    from isaaclab_tasks.utils import parse_env_cfg
    import fire_digger_rl  # noqa: F401

    env_cfg = parse_env_cfg(task_id, device=args.device, num_envs=1)
    env_cfg.seed = args.seed
    env_cfg.viewer.resolution = (960, 544)
    env = gym.make(task_id, cfg=env_cfg, render_mode="rgb_array")
    raw_env = env.unwrapped
    device = raw_env.device

    policy = build_spot_vision_actor_critic().to(device)
    load_spot_vision_weights(policy, ckpt_path, device)
    policy.eval()

    out_path = RL_DIR / "videos" / f"spot_vision_phase{args.phase}_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.mp4")

    obs_dict, _ = env.reset()
    obs = obs_dict["policy"]
    print(f"[spot_vision video] 녹화 시작: {ckpt_path.name} -> {out_path}", flush=True)
    try:
        with imageio.get_writer(
            str(tmp_path), fps=25, codec="libx264", pixelformat="yuv420p", macro_block_size=16
        ) as writer:
            for step in range(args.video_steps):
                pos = raw_env.scene["robot"].data.root_pos_w[0].detach().cpu().tolist()
                raw_env.sim.set_camera_view(
                    (pos[0] + 2.2, pos[1] - 2.2, pos[2] + 0.9),
                    (pos[0], pos[1], pos[2] - 0.1),
                    raw_env.cfg.viewer.cam_prim_path,
                )
                with torch.no_grad():
                    actions = policy.act_inference(obs)
                next_obs_dict, _, _, _, _ = env.step(actions)
                obs = next_obs_dict["policy"]
                if step % 2 == 0:
                    frame = env.render()
                    if frame is not None:
                        writer.append_data(frame)
        tmp_path.replace(out_path)
        print(f"[spot_vision video] 저장 완료: {out_path}", flush=True)
    finally:
        env.close()


def _train(args, task_id: str, init_ckpt: Path, ckpt_dir: Path) -> Path:
    import gymnasium as gym
    import torch
    import torch.nn as nn
    from isaaclab_tasks.utils import parse_env_cfg
    from torch.utils.tensorboard import SummaryWriter

    import fire_digger_rl  # noqa: F401
    from fire_digger_rl.mountain.terminations import collect_termination_diagnostics
    from spot_run_status import RunStatus

    num_envs = 64 if args.smoke else args.num_envs
    max_iters = 3 if args.smoke else args.max_iterations
    num_steps = 24
    gamma, lam = 0.99, 0.95
    clip_param, ent_coef, val_coef, desired_kl = 0.2, args.ent_coef, 1.0, 0.01
    warmup_iters = 0 if args.smoke else max(0, args.critic_warmup)

    env_cfg = parse_env_cfg(task_id, device=args.device, num_envs=num_envs)
    env_cfg.seed = args.seed
    env = gym.make(task_id, cfg=env_cfg)
    raw_env = env.unwrapped
    device = raw_env.device

    policy = build_spot_vision_actor_critic().to(device)
    base_iter = load_spot_vision_weights(policy, init_ckpt, device)
    print(
        f"[train_spot_vision] Phase {args.phase} ({task_id}) | init={init_ckpt.name} (iter={base_iter}) "
        f"| num_envs={num_envs} | max_iters={max_iters}",
        flush=True,
    )

    lr = args.lr
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)

    run_dir = (
        None
        if args.smoke
        else Path(args.log_root).expanduser()
        / "rsl_rl"
        / "spot_postfire"
        / f"{time.strftime('%Y-%m-%d_%H-%M-%S')}_spot_vision_phase{args.phase}"
    )
    status = writer = None
    if run_dir is not None:
        run_dir.mkdir(parents=True, exist_ok=True)
        status = RunStatus()
        status.begin(run_dir, iterations=max_iters, start=0, warmup=0, num_envs=num_envs, seed=args.seed, task=task_id)
        status.update("training")
        writer = SummaryWriter(log_dir=str(run_dir), flush_secs=5)
        print(f"[train_spot_vision] 모니터 로그: {run_dir}", flush=True)

    obs_buf = torch.zeros((num_steps, num_envs, OBS_DIM), device=device)
    act_buf = torch.zeros((num_steps, num_envs, ACT_DIM), device=device)
    lp_buf = torch.zeros((num_steps, num_envs), device=device)
    rew_buf = torch.zeros((num_steps, num_envs), device=device)
    done_buf = torch.zeros((num_steps, num_envs), device=device)
    val_buf = torch.zeros((num_steps, num_envs), device=device)

    obs_dict, _ = env.reset()
    obs = obs_dict["policy"]
    best_rew = -1e9
    best_path = ckpt_dir / f"spot_vision_phase{args.phase}_best.pt"
    last_path = ckpt_dir / f"spot_vision_phase{args.phase}_last.pt"
    t0 = time.monotonic()
    completed = False

    try:
        for it in range(1, max_iters + 1):
            it_t0 = time.monotonic()
            diag_body = diag_thigh = diag_tilt = done_cnt = surv_cnt = 0
            vel_err_sum = 0.0

            for s in range(num_steps):
                with torch.no_grad():
                    actions, log_probs, _ = policy.act(obs)
                    values = policy.evaluate_critic(obs)
                next_obs_dict, rewards, terminated, truncated, _ = env.step(actions)
                dones = terminated | truncated

                obs_buf[s] = obs
                act_buf[s] = actions
                lp_buf[s] = log_probs
                rew_buf[s] = rewards
                done_buf[s] = dones.float()
                val_buf[s] = values

                cmd = raw_env.command_manager.get_command("base_velocity")[:, :2]
                vel = raw_env.scene["robot"].data.root_lin_vel_b[:, :2]
                vel_err_sum += float(torch.linalg.vector_norm(cmd - vel, dim=-1).mean().item())

                if dones.any():
                    n_done = int(dones.sum().item())
                    done_cnt += n_done
                    surv_cnt += int(truncated[dones].sum().item())
                    diag = collect_termination_diagnostics(raw_env, dones)
                    diag_body += diag["body_hits"]
                    diag_thigh += diag["thigh_hits"]
                    diag_tilt += diag["tilt_hits"]

                obs = next_obs_dict["policy"]

            # GAE 계산
            with torch.no_grad():
                last_val = policy.evaluate_critic(obs)
                adv_buf = torch.zeros_like(rew_buf)
                last_gae = torch.zeros(num_envs, device=device)
                for s in reversed(range(num_steps)):
                    next_non_term = 1.0 - done_buf[s]
                    next_val = last_val if s == num_steps - 1 else val_buf[s + 1]
                    delta = rew_buf[s] + gamma * next_val * next_non_term - val_buf[s]
                    last_gae = delta + gamma * lam * next_non_term * last_gae
                    adv_buf[s] = last_gae
                ret_buf = adv_buf + val_buf

            b_obs = obs_buf.reshape(-1, OBS_DIM)
            b_act = act_buf.reshape(-1, ACT_DIM)
            b_lp = lp_buf.reshape(-1)
            b_ret = ret_buf.reshape(-1)
            b_adv = adv_buf.reshape(-1)
            b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

            total = b_obs.shape[0]
            mb_size = max(1, total // 4)
            surr_sum = val_sum = ent_sum = kl_sum = 0.0
            n_upd = 0
            is_warmup = it <= warmup_iters
            if it == warmup_iters + 1 and warmup_iters > 0:
                best_rew = -1e9
            for _ in range(5):
                perm = torch.randperm(total, device=device)
                for st in range(0, total, mb_size):
                    idx = perm[st : st + mb_size]
                    new_val, new_lp, ent = policy.evaluate_actions(b_obs[idx], b_act[idx])
                    val_loss = (b_ret[idx] - new_val).square().mean()
                    if is_warmup:
                        surr_loss = torch.zeros((), device=device)
                        ent_loss = ent.mean()
                        approx_kl = 0.0
                        loss = val_coef * val_loss
                    else:
                        log_ratio = new_lp - b_lp[idx]
                        ratio = log_ratio.exp()
                        with torch.no_grad():
                            approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                        if approx_kl > desired_kl * 2.0:
                            lr = max(1e-5, lr / 1.5)
                        elif approx_kl < desired_kl / 2.0 and approx_kl > 0.0:
                            lr = min(5e-4, lr * 1.5)
                        for pg in optimizer.param_groups:
                            pg["lr"] = lr

                        surr1 = -b_adv[idx] * ratio
                        surr2 = -b_adv[idx] * ratio.clamp(1.0 - clip_param, 1.0 + clip_param)
                        surr_loss = torch.max(surr1, surr2).mean()
                        ent_loss = ent.mean()
                        loss = surr_loss + val_coef * val_loss - ent_coef * ent_loss

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                    optimizer.step()

                    surr_sum += float(surr_loss.item())
                    val_sum += float(val_loss.item())
                    ent_sum += float(ent_loss.item())
                    kl_sum += float(approx_kl)
                    n_upd += 1

            mean_rew = float(rew_buf.mean().item())
            mean_vel_err = vel_err_sum / num_steps
            it_dt = max(1e-6, time.monotonic() - it_t0)
            fps = (num_steps * num_envs) / it_dt
            step = it - 1

            if writer is not None:
                writer.add_scalar("Train/mean_reward", mean_rew, step)
                writer.add_scalar("Perf/total_fps", fps, step)
                writer.add_scalar("Metrics/base_velocity/error_vel_xy", mean_vel_err, step)
                writer.add_scalar("Loss/surrogate", surr_sum / n_upd, step)
                writer.add_scalar("Loss/value_function", val_sum / n_upd, step)
                writer.add_scalar("Loss/entropy", ent_sum / n_upd, step)
                writer.add_scalar("Loss/approx_kl", kl_sum / n_upd, step)
                writer.add_scalar("Loss/learning_rate", lr, step)
                writer.add_scalar("Policy/mean_noise_std", float(policy.std.clamp(0.05, 2.0).mean().item()), step)
                writer.add_scalar("Episode_Termination/body_hits", float(diag_body), step)
                writer.add_scalar("Episode_Termination/thigh_hits", float(diag_thigh), step)
                writer.add_scalar("Episode_Termination/tilt_hits", float(diag_tilt), step)
                if it == 1 or it % 5 == 0:
                    writer.flush()
                if status is not None and (it == 1 or it % 25 == 0):
                    status.update("training")

            if it == 1 or it % 25 == 0 or it == max_iters:
                surv_str = f"{surv_cnt / done_cnt:.2f}" if done_cnt > 0 else "n/a"
                print(
                    f"[SpotVision P{args.phase} | iter {it:4d}/{max_iters}] "
                    f"rew={mean_rew:+.4f} vel_err={mean_vel_err:.3f} surv={surv_str} "
                    f"term(body={diag_body},thigh={diag_thigh},tilt={diag_tilt}) "
                    f"lr={lr:.2e} ({time.monotonic() - t0:.1f}s)",
                    flush=True,
                )

            if mean_rew > best_rew and not args.smoke:
                best_rew = mean_rew
                save_spot_vision_ckpt(best_path, policy, optimizer, it, args.phase, {"best_rew": best_rew})
            if it % 250 == 0 and not args.smoke:
                save_spot_vision_ckpt(ckpt_dir / f"spot_vision_phase{args.phase}_iter{it}.pt", policy, optimizer, it, args.phase)

        if not args.smoke:
            save_spot_vision_ckpt(last_path, policy, optimizer, max_iters, args.phase, {"best_rew": best_rew})
        else:
            print(f"[SMOKE OK] SpotVision Phase {args.phase}, model_8k.pt 로드 및 {max_iters} iter 통과!", flush=True)
        completed = True
        return best_path if best_path.is_file() else last_path
    finally:
        if writer is not None:
            writer.flush()
            writer.close()
        if status is not None:
            status.update("completed" if completed else "stopped")
        env.close()


def main() -> None:
    from isaaclab.app import AppLauncher

    parser = build_parser()
    args = parser.parse_args()
    if args.record_only:
        args.headless = True
        args.enable_cameras = True
    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    task_id = PHASE_TASKS[args.phase]
    ckpt_dir = Path(args.checkpoint_dir)
    saved_ckpt: Path | None = None
    try:
        if args.record_only:
            ckpt = Path(args.init_ckpt) if args.init_ckpt else (ckpt_dir / f"spot_vision_phase{args.phase}_best.pt")
            _record_video(args, task_id, ckpt)
        else:
            init_ckpt = _resolve_init_ckpt(args, ckpt_dir)
            saved_ckpt = _train(args, task_id, init_ckpt, ckpt_dir)
    except Exception:
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        raise
    finally:
        simulation_app.close()

    if not args.record_only and not args.smoke and not args.no_video and saved_ckpt is not None and saved_ckpt.is_file():
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--phase",
            str(args.phase),
            "--record_only",
            "--init_ckpt",
            str(saved_ckpt),
            "--headless",
        ]
        print(f"[train_spot_vision] Phase {args.phase} 확인용 영상 녹화 실행 중...", flush=True)
        subprocess.run(cmd, check=False)


if __name__ == "__main__":
    main()
