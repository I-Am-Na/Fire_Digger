"""Phase 1~4 단계별 Headless 산지 계층적 RL 학습 스크립트 (Isaac Lab 2.3.2).

특징:
- nvidia-smi / CUDA VRAM 자동 감지로 num_envs 자동 산정 (RTX 5060 8GB -> 1024, Phase 4 -> 512)
- --smoke 옵션(max_iterations=10, --headless)으로 OOM 여부 사전 검증
- Phase 1: z_terrain=0 마스킹으로 고유수용성 추정기(v_hat, z_prop) 먼저 수렴
- Phase 2: phase1_best.pt 로드 -> 로컬 스캔 마스킹 해제 + 10단계 그루터기/바위 커리큘럼
- Phase 3: phase2_best.pt 로드 -> μ=0.25 저마찰 + 스캔 노이즈/결측/지연 + 구동기 지연
- Phase 4: phase3_low_level_final.pt 완전 동결 + SafetyCommandLimiter 연결 -> 10 Hz 상위 정책 학습
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

RL_DIR = Path(__file__).resolve().parents[1]
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))


def detect_gpu_vram_gb() -> tuple[str, float]:
    """nvidia-smi를 통해 GPU 모델명과 총 VRAM(GB)을 감지한다."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        first = out.splitlines()[0].split(",")
        return first[0].strip(), float(first[1].strip()) / 1024.0
    except Exception:
        return "CPU/Unknown", 8.0


def build_parser() -> argparse.ArgumentParser:
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description="Fire_Digger 산지 계층적 RL 단계별 학습 (Phase 1~4)")
    parser.add_argument("--phase", type=int, required=True, choices=[1, 2, 3, 4], help="학습 Phase (1~4)")
    parser.add_argument("--num_envs", type=int, default=None, help="병렬 환경 수 (미지정 시 VRAM 기반 자동 산정)")
    parser.add_argument("--max_iterations", type=int, default=None, help="학습 반복 수")
    parser.add_argument("--smoke", action="store_true", help="OOM 검증용 스모크 테스트 (max_iterations=10)")
    parser.add_argument("--init_ckpt", type=str, default=None, help="이전 Phase 체크포인트 경로")
    parser.add_argument("--low_ckpt", type=str, default=None, help="Phase 4용 동결 하위 정책 체크포인트")
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default=str(RL_DIR / "checkpoints"),
        help="체크포인트 저장 디렉토리",
    )
    parser.add_argument(
        "--log_root",
        type=str,
        default=str(Path.home() / "fire_digger_rl_logs"),
        help="spot_monitor 연동용 TensorBoard/상태 로그 루트 디렉토리",
    )
    parser.add_argument("--bc_iters", type=int, default=0, help="Phase 1용 Spot 교사 정책 BC Warm-start 반복 수")
    parser.add_argument(
        "--bc_teacher",
        type=str,
        default=str(RL_DIR / ".assets" / "spot_policy.pt"),
        help="BC Warm-start용 TorchScript Spot 교사 정책 경로",
    )
    parser.add_argument("--no_video", action="store_true", help="Phase 종료 후 확인용 MP4 자동 녹화 비활성화")
    parser.add_argument("--seed", type=int, default=42)
    AppLauncher.add_app_launcher_args(parser)
    return parser


class _MonitorLogger:
    """spot_monitor.py 연동을 위한 RunStatus + TensorBoard 이벤트 기록기."""

    def __init__(self, run_dir: Path | None) -> None:
        self.run_dir = run_dir
        self._status = None
        self._writer = None

    def start(self, *, iterations: int, num_envs: int, seed: int, task: str) -> None:
        if self.run_dir is None:
            return
        from torch.utils.tensorboard import SummaryWriter
        from spot_run_status import RunStatus

        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._status = RunStatus()
        self._status.begin(
            self.run_dir,
            iterations=iterations,
            start=0,
            warmup=0,
            num_envs=num_envs,
            seed=seed,
            task=task,
        )
        self._status.update("training")
        self._writer = SummaryWriter(log_dir=str(self.run_dir), flush_secs=5)

    def log(
        self,
        it: int,
        *,
        mean_reward: float,
        fps: float,
        stats: dict[str, float],
        policy,
        extra: dict[str, float] | None = None,
    ) -> None:
        if self._writer is None:
            return
        step = it - 1
        self._writer.add_scalar("Train/mean_reward", mean_reward, step)
        self._writer.add_scalar("Perf/total_fps", fps, step)
        self._writer.add_scalar("Loss/surrogate", stats["loss_surrogate"], step)
        self._writer.add_scalar("Loss/value_function", stats["loss_value"], step)
        self._writer.add_scalar("Loss/entropy", stats["entropy"], step)
        self._writer.add_scalar("Loss/approx_kl", stats["approx_kl"], step)
        self._writer.add_scalar("Loss/learning_rate", stats["learning_rate"], step)
        self._writer.add_scalar("Loss/est_vel", stats["loss_est_vel"], step)
        if hasattr(policy, "log_std"):
            self._writer.add_scalar("Policy/mean_noise_std", float(policy.log_std.exp().mean().item()), step)
        if extra:
            for tag, value in extra.items():
                self._writer.add_scalar(tag, value, step)
        if it == 1 or it % 5 == 0:
            self._writer.flush()
        if self._status is not None and (it == 1 or it % 25 == 0):
            self._status.update("training")

    def close(self, completed: bool) -> None:
        if self._writer is not None:
            self._writer.flush()
            self._writer.close()
            self._writer = None
        if self._status is not None:
            self._status.update("completed" if completed else "stopped")
            self._status = None


def _run_bc_warmstart(
    env,
    raw_env,
    policy,
    delay_q,
    teacher_path: str,
    bc_iters: int,
    num_steps_per_env: int,
    gamma: float,
    recon_coef: float,
    ckpt_dir: Path,
    phase: int,
):
    import math
    import torch
    import torch.nn.functional as F
    from fire_digger_rl.mountain.low_level_env_cfg import SPOT_ACTION_SCALE

    teacher_file = Path(teacher_path)
    if not teacher_file.is_file():
        raise FileNotFoundError(f"BC 교사 정책 파일이 없습니다: {teacher_file}")

    device = raw_env.device
    num_envs = raw_env.num_envs
    teacher = torch.jit.load(str(teacher_file), map_location=device)
    teacher.eval()

    scale_t2s = 0.2 / SPOT_ACTION_SCALE  # SpotFlatTerrainPolicy(0.2) -> Mountain(0.25)
    bc_opt = torch.optim.Adam(policy.parameters(), lr=1e-3)

    obs_dict, _ = env.reset()
    actor_obs = obs_dict["policy"]
    priv_obs = obs_dict["critic"]
    teacher_prev_act = torch.zeros((num_envs, 12), device=device)
    t0 = time.monotonic()

    print(f"[BC Warm-start] 교사={teacher_file.name}, {bc_iters} iters 시작 (scale={scale_t2s:.2f})", flush=True)
    for it in range(1, bc_iters + 1):
        obs_list, priv_list, tgt_list, vel_list, next_prop_list, rew_list, done_list = [], [], [], [], [], [], []
        ep_rew_accum = 0.0
        dagger_student_mix = 0.0 if it <= bc_iters // 2 else 0.5

        for _ in range(num_steps_per_env):
            with torch.no_grad():
                policy.update_normalizers(actor_obs, priv_obs)
                true_lin_vel = raw_env.scene["robot"].data.root_lin_vel_b.clone()
                teacher_obs = torch.cat((true_lin_vel, actor_obs[:, :33], teacher_prev_act), dim=-1)
                teacher_act = teacher(teacher_obs)
                target_act = teacher_act * scale_t2s
                if dagger_student_mix > 0.0:
                    student_mean, _ = policy.act_inference(actor_obs)
                    exec_act = (1.0 - dagger_student_mix) * target_act + dagger_student_mix * student_mean
                else:
                    exec_act = target_act

            applied = delay_q.push_and_pop(exec_act)
            next_obs_dict, rewards, terminated, truncated, _ = env.step(applied)
            dones = terminated | truncated
            next_actor_obs = next_obs_dict["policy"]
            next_priv_obs = next_obs_dict["critic"]

            obs_list.append(actor_obs)
            priv_list.append(priv_obs)
            tgt_list.append(target_act)
            vel_list.append(true_lin_vel)
            next_prop_list.append(next_actor_obs[:, :45])
            rew_list.append(rewards)
            done_list.append(dones)
            ep_rew_accum += float(rewards.mean().item())

            teacher_prev_act = teacher_act.clone()
            if dones.any():
                done_ids = torch.nonzero(dones, as_tuple=False).squeeze(-1)
                delay_q.reset(done_ids)
                teacher_prev_act[done_ids] = 0.0

            actor_obs, priv_obs = next_actor_obs, next_priv_obs

        with torch.no_grad():
            ret = policy.evaluate_critic(actor_obs, priv_obs)
            returns = []
            for t in reversed(range(num_steps_per_env)):
                ret = rew_list[t] + gamma * (~done_list[t]).float() * ret
                returns.append(ret)
            returns.reverse()

        b_obs = torch.cat(obs_list, dim=0)
        b_priv = torch.cat(priv_list, dim=0)
        b_tgt = torch.cat(tgt_list, dim=0)
        b_vel = torch.cat(vel_list, dim=0)
        b_next_prop = torch.cat(next_prop_list, dim=0)
        b_ret = torch.cat(returns, dim=0)

        total = b_obs.shape[0]
        mb_size = max(1, total // 4)
        bc_mse_sum = est_mse_sum = 0.0
        updates = 0
        for _ in range(3):
            perm = torch.randperm(total, device=device)
            for s in range(0, total, mb_size):
                idx = perm[s : s + mb_size]
                fused, v_hat, z_prop, _ = policy.encode(b_obs[idx])
                pred_act = policy.actor(fused)
                bc_loss = F.mse_loss(pred_act, b_tgt[idx])
                est_loss, _ = policy.compute_estimator_loss(
                    v_hat, z_prop, b_vel[idx], b_next_prop[idx], recon_coef=recon_coef
                )
                val_pred = policy.critic(
                    torch.cat((fused, policy.priv_norm.normalize(b_priv[idx])), dim=-1)
                ).squeeze(-1)
                val_loss = F.mse_loss(val_pred, b_ret[idx])
                loss = bc_loss + 0.5 * est_loss + 0.25 * val_loss
                bc_opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                bc_opt.step()
                bc_mse_sum += float(bc_loss.item())
                est_mse_sum += float(est_loss.item())
                updates += 1

        if it == 1 or it % 25 == 0 or it == bc_iters:
            print(
                f"[BC Warm-start | iter {it:3d}/{bc_iters}] "
                f"rew={ep_rew_accum / num_steps_per_env:+.4f} "
                f"bc_mse={bc_mse_sum / max(1, updates):.4f} "
                f"est_mse={est_mse_sum / max(1, updates):.4f} ({time.monotonic() - t0:.1f}s)",
                flush=True,
            )

    with torch.no_grad():
        policy.log_std.fill_(math.log(0.4))
    save_checkpoint(ckpt_dir / f"phase{phase}_bc_warmstart.pt", policy, None, 0, phase, extra={"bc_iters": bc_iters})
    return actor_obs, priv_obs


def save_checkpoint(path: Path, policy, optimizer, iteration: int, phase: int, extra: dict | None = None) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "phase": phase,
        "iteration": iteration,
        "model_state_dict": policy.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "mask_terrain_scan": getattr(policy, "mask_terrain_scan", False),
        "extra": extra or {},
    }
    torch.save(payload, str(path))


def load_low_level_policy(ckpt_path: str | Path, device: str, mask_terrain_scan: bool):
    import torch
    from models.history_terrain_ppo import HistoryTerrainActorCritic

    policy = HistoryTerrainActorCritic(mask_terrain_scan=mask_terrain_scan).to(device)
    data = torch.load(str(ckpt_path), map_location=device)
    state = data["model_state_dict"] if "model_state_dict" in data else data
    policy.load_state_dict(state, strict=True)
    policy.set_mask_terrain_scan(mask_terrain_scan)
    return policy, data


def run_low_level_phase(
    args, phase_spec, num_envs: int, max_iters: int, ckpt_dir: Path, monitor: _MonitorLogger
) -> None:
    import gymnasium as gym
    import torch
    from isaaclab_tasks.utils import parse_env_cfg

    import fire_digger_rl  # noqa: F401
    from fire_digger_rl.mountain.events_dr import ActuatorDelayQueue
    from fire_digger_rl.mountain.terminations import collect_termination_diagnostics
    from models.history_terrain_ppo import (
        HistoryTerrainActorCritic,
        LOW_ACTION_DIM,
        LOW_ACTOR_OBS_DIM,
        LOW_PRIV_OBS_DIM,
        MountainPPOUpdater,
        PROP_DIM,
        RolloutBuffer,
    )

    env_cfg = parse_env_cfg(phase_spec.task_id, device=args.device, num_envs=num_envs)
    env_cfg.seed = args.seed
    env = gym.make(phase_spec.task_id, cfg=env_cfg)
    raw_env = env.unwrapped
    device = raw_env.device

    policy = HistoryTerrainActorCritic(mask_terrain_scan=phase_spec.mask_terrain_scan).to(device)

    # 이전 Phase 체크포인트 자동 탐색 또는 명시적 로드
    init_ckpt = args.init_ckpt
    if init_ckpt is None and phase_spec.phase == 2 and (ckpt_dir / "phase1_best.pt").is_file():
        init_ckpt = str(ckpt_dir / "phase1_best.pt")
    elif init_ckpt is None and phase_spec.phase == 3 and (ckpt_dir / "phase2_best.pt").is_file():
        init_ckpt = str(ckpt_dir / "phase2_best.pt")

    if init_ckpt:
        print(f"[train_phase] Phase {phase_spec.phase} 초기 가중치 로드: {init_ckpt}", flush=True)
        policy, _ = load_low_level_policy(init_ckpt, device=str(device), mask_terrain_scan=phase_spec.mask_terrain_scan)

    updater = MountainPPOUpdater(policy, cfg=phase_spec.ppo)
    buf = RolloutBuffer(
        num_steps=phase_spec.num_steps_per_env,
        num_envs=num_envs,
        obs_dim=LOW_ACTOR_OBS_DIM,
        action_dim=LOW_ACTION_DIM,
        priv_dim=LOW_PRIV_OBS_DIM,
        track_estimator=True,
        device=device,
    )
    delay_q = ActuatorDelayQueue(
        num_envs=num_envs,
        action_dim=LOW_ACTION_DIM,
        max_delay_steps=getattr(env_cfg, "actuator_delay_max_steps", 0),
        device=device,
    )

    if args.bc_iters > 0 and phase_spec.phase == 1:
        actor_obs, priv_obs = _run_bc_warmstart(
            env=env,
            raw_env=raw_env,
            policy=policy,
            delay_q=delay_q,
            teacher_path=args.bc_teacher,
            bc_iters=args.bc_iters,
            num_steps_per_env=phase_spec.num_steps_per_env,
            gamma=phase_spec.ppo.gamma,
            recon_coef=phase_spec.ppo.recon_loss_coef,
            ckpt_dir=ckpt_dir,
            phase=phase_spec.phase,
        )
    else:
        obs_dict, _ = env.reset()
        actor_obs = obs_dict["policy"]
        priv_obs = obs_dict["critic"]
    best_reward = -1e9
    t0 = time.monotonic()
    completed = False
    monitor.start(iterations=max_iters, num_envs=num_envs, seed=args.seed, task=phase_spec.task_id)

    try:
        for it in range(1, max_iters + 1):
            # Phase 1 정규화 페널티 램프업(500 iter) 이후부터 best_reward를 공정하게 비교
            if phase_spec.phase == 1 and it == 500:
                best_reward = -1e9
            iter_t0 = time.monotonic()
            ep_rew_accum = 0.0
            diag_body = diag_thigh = diag_tilt = 0
            for _ in range(phase_spec.num_steps_per_env):
                with torch.no_grad():
                    policy.update_normalizers(actor_obs, priv_obs)
                    actions, log_probs, _, _ = policy.act(actor_obs)
                    values = policy.evaluate_critic(actor_obs, priv_obs)
                    true_lin_vel = raw_env.scene["robot"].data.root_lin_vel_b.clone()

                applied_actions = delay_q.push_and_pop(actions)
                next_obs_dict, rewards, terminated, truncated, _ = env.step(applied_actions)
                dones = terminated | truncated
                next_actor_obs = next_obs_dict["policy"]
                next_priv_obs = next_obs_dict["critic"]

                buf.add(
                    obs=actor_obs,
                    actions=actions,
                    log_probs=log_probs,
                    rewards=rewards,
                    dones=dones,
                    values=values,
                    priv_obs=priv_obs,
                    true_lin_vel=true_lin_vel,
                    next_prop=next_actor_obs[:, :PROP_DIM],
                )
                ep_rew_accum += float(rewards.mean().item())

                if dones.any():
                    done_ids = torch.nonzero(dones, as_tuple=False).squeeze(-1)
                    delay_q.reset(done_ids)
                    diag = collect_termination_diagnostics(raw_env, dones)
                    diag_body += diag["body_hits"]
                    diag_thigh += diag["thigh_hits"]
                    diag_tilt += diag["tilt_hits"]

                actor_obs, priv_obs = next_actor_obs, next_priv_obs

            with torch.no_grad():
                last_vals = policy.evaluate_critic(actor_obs, priv_obs)
            buf.compute_returns(last_vals, phase_spec.ppo.gamma, phase_spec.ppo.lam)
            stats = updater.update(buf)

            mean_step_rew = ep_rew_accum / phase_spec.num_steps_per_env
            lvl = (
                float(raw_env.scene.terrain.terrain_levels.float().mean().item())
                if getattr(raw_env.scene.terrain, "terrain_levels", None) is not None
                else 0.0
            )
            iter_dt = max(1e-6, time.monotonic() - iter_t0)
            fps = (phase_spec.num_steps_per_env * num_envs) / iter_dt
            monitor.log(
                it,
                mean_reward=mean_step_rew,
                fps=fps,
                stats=stats,
                policy=policy,
                extra={
                    "Curriculum/stage/stage": lvl,
                    "Episode_Termination/body_hits": float(diag_body),
                    "Episode_Termination/thigh_hits": float(diag_thigh),
                    "Episode_Termination/tilt_hits": float(diag_tilt),
                },
            )
            if it == 1 or it % 25 == 0 or it == max_iters:
                print(
                    f"[Phase {phase_spec.phase} | iter {it:4d}/{max_iters}] "
                    f"rew={mean_step_rew:+.4f} est_mse={stats['loss_est_vel']:.4f} "
                    f"lvl={lvl:.2f} term(body={diag_body},thigh={diag_thigh},tilt={diag_tilt}) "
                    f"lr={stats['learning_rate']:.2e} ({time.monotonic() - t0:.1f}s)",
                    flush=True,
                )

            if mean_step_rew > best_reward and not args.smoke:
                best_reward = mean_step_rew
                save_checkpoint(
                    ckpt_dir / phase_spec.checkpoint_name,
                    policy,
                    updater.optimizer,
                    it,
                    phase_spec.phase,
                    extra={"best_step_reward": best_reward, "num_envs": num_envs},
                )
            if it % 250 == 0 and not args.smoke:
                save_checkpoint(
                    ckpt_dir / f"phase{phase_spec.phase}_iter{it}.pt",
                    policy,
                    updater.optimizer,
                    it,
                    phase_spec.phase,
                )

        if args.smoke:
            print(f"[SMOKE OK] Phase {phase_spec.phase}, num_envs={num_envs}, {max_iters} iters OOM 없음!", flush=True)
        else:
            save_checkpoint(
                ckpt_dir / f"phase{phase_spec.phase}_last.pt",
                policy,
                updater.optimizer,
                max_iters,
                phase_spec.phase,
                extra={"best_step_reward": best_reward, "num_envs": num_envs},
            )
        completed = True
    finally:
        monitor.close(completed=completed)
        env.close()


def run_high_level_phase4(
    args, phase_spec, num_envs: int, max_iters: int, ckpt_dir: Path, monitor: _MonitorLogger
) -> None:
    import gymnasium as gym
    import torch
    from isaaclab_tasks.utils import parse_env_cfg

    import fire_digger_rl  # noqa: F401
    from fire_digger_rl.mountain.high_level_nav_cfg import HierarchicalMountainNavWrapper
    from models.history_terrain_ppo import (
        HIGH_ACTION_DIM,
        HIGH_OBS_DIM,
        HighLevelNavActorCritic,
        MountainPPOUpdater,
        RolloutBuffer,
    )

    low_ckpt = args.low_ckpt or str(ckpt_dir / "phase3_low_level_final.pt")
    if not Path(low_ckpt).is_file():
        raise FileNotFoundError(f"Phase 3 동결 하위 정책 체크포인트 없음: {low_ckpt}")

    env_cfg = parse_env_cfg(phase_spec.task_id, device=args.device, num_envs=num_envs)
    env_cfg.seed = args.seed
    base_env = gym.make(phase_spec.task_id, cfg=env_cfg)
    raw_env = base_env.unwrapped
    device = raw_env.device

    low_policy, _ = load_low_level_policy(low_ckpt, device=str(device), mask_terrain_scan=False)
    nav_env = HierarchicalMountainNavWrapper(base_env=raw_env, low_policy=low_policy, use_fsm=False)

    high_policy = HighLevelNavActorCritic().to(device)
    if args.init_ckpt and Path(args.init_ckpt).is_file():
        data = torch.load(args.init_ckpt, map_location=device)
        high_policy.load_state_dict(data["model_state_dict"] if "model_state_dict" in data else data)

    updater = MountainPPOUpdater(high_policy, cfg=phase_spec.ppo)
    buf = RolloutBuffer(
        num_steps=phase_spec.num_steps_per_env,
        num_envs=num_envs,
        obs_dim=HIGH_OBS_DIM,
        action_dim=HIGH_ACTION_DIM,
        priv_dim=0,
        track_estimator=False,
        device=device,
    )

    obs = nav_env.reset()
    best_reach = -1.0
    t0 = time.monotonic()
    completed = False
    monitor.start(iterations=max_iters, num_envs=num_envs, seed=args.seed, task=phase_spec.task_id)

    try:
        for it in range(1, max_iters + 1):
            iter_t0 = time.monotonic()
            reached_cnt = 0
            fatal_cnt = 0
            done_cnt = 0
            rew_accum = 0.0
            for _ in range(phase_spec.num_steps_per_env):
                with torch.no_grad():
                    high_policy.update_normalizers(obs)
                    raw_act, log_prob, cmd = high_policy.act(obs)
                    val = high_policy.evaluate_critic(obs)

                next_obs, rewards, dones, info = nav_env.step(cmd)
                buf.add(obs=obs, actions=raw_act, log_probs=log_prob, rewards=rewards, dones=dones, values=val)
                rew_accum += float(rewards.mean().item())
                reached_cnt += int(info["reached"].sum().item())
                fatal_cnt += int(info["fatal_hit"].sum().item())
                done_cnt += int(dones.sum().item())
                obs = next_obs

            with torch.no_grad():
                last_val = high_policy.evaluate_critic(obs)
            buf.compute_returns(last_val, phase_spec.ppo.gamma, phase_spec.ppo.lam)
            stats = updater.update(buf)

            reach_rate = reached_cnt / max(1, done_cnt)
            mean_step_rew = rew_accum / phase_spec.num_steps_per_env
            iter_dt = max(1e-6, time.monotonic() - iter_t0)
            fps = (phase_spec.num_steps_per_env * num_envs) / iter_dt
            monitor.log(
                it,
                mean_reward=mean_step_rew,
                fps=fps,
                stats=stats,
                policy=high_policy,
                extra={
                    "Metrics/high_nav/reach_rate": reach_rate,
                    "Episode_Termination/fatal_hits": float(fatal_cnt),
                },
            )
            if it == 1 or it % 25 == 0 or it == max_iters:
                print(
                    f"[Phase 4 HighNav | iter {it:4d}/{max_iters}] "
                    f"rew={mean_step_rew:+.4f} "
                    f"reach={reach_rate:.3f} ({reached_cnt}/{done_cnt}) fatal={fatal_cnt} "
                    f"lr={stats['learning_rate']:.2e} ({time.monotonic() - t0:.1f}s)",
                    flush=True,
                )

            if reach_rate >= best_reach and not args.smoke:
                best_reach = reach_rate
                save_checkpoint(
                    ckpt_dir / phase_spec.checkpoint_name,
                    high_policy,
                    updater.optimizer,
                    it,
                    4,
                    extra={"best_reach_rate": best_reach, "low_ckpt": low_ckpt},
                )

        if args.smoke:
            print(f"[SMOKE OK] Phase 4 HighNav, num_envs={num_envs}, {max_iters} iters OOM 없음!", flush=True)
        completed = True
    finally:
        monitor.close(completed=completed)
        base_env.close()


def main() -> None:
    from isaaclab.app import AppLauncher

    parser = build_parser()
    args = parser.parse_args()
    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    try:
        from fire_digger_rl.mountain.ppo_rsl_rl_cfg import PHASE_SPECS, recommend_num_envs_for_vram_gb

        gpu_name, vram_gb = detect_gpu_vram_gb()
        phase_spec = PHASE_SPECS[args.phase]
        num_envs = args.num_envs or recommend_num_envs_for_vram_gb(vram_gb, is_high_level=(args.phase == 4))
        max_iters = 10 if args.smoke else (args.max_iterations or phase_spec.default_iterations)
        ckpt_dir = Path(args.checkpoint_dir)
        run_dir = (
            None
            if args.smoke
            else Path(args.log_root).expanduser() / "rsl_rl" / "spot_postfire" / f"{time.strftime('%Y-%m-%d_%H-%M-%S')}_phase{args.phase}"
        )
        monitor = _MonitorLogger(run_dir)
        if run_dir is not None:
            print(f"[train_phase] 모니터 로그 경로: {run_dir}", flush=True)

        print(
            f"[train_phase] GPU={gpu_name} ({vram_gb:.1f} GB) | {phase_spec.name} | "
            f"num_envs={num_envs} | max_iters={max_iters}",
            flush=True,
        )

        if args.phase in (1, 2, 3):
            run_low_level_phase(args, phase_spec, num_envs, max_iters, ckpt_dir, monitor)
        else:
            run_high_level_phase4(args, phase_spec, num_envs, max_iters, ckpt_dir, monitor)
        train_ok = True
    except Exception:
        train_ok = False
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        raise
    finally:
        simulation_app.close()

    if train_ok and not args.smoke and not args.no_video:
        ckpt_path = ckpt_dir / phase_spec.checkpoint_name
        if not ckpt_path.is_file():
            ckpt_path = ckpt_dir / f"phase{args.phase}_last.pt"
        if ckpt_path.is_file():
            cmd = [
                sys.executable,
                str(RL_DIR / "scripts" / "record_phase_video.py"),
                "--phase",
                str(args.phase),
                "--ckpt",
                str(ckpt_path),
                "--headless",
            ]
            if args.phase == 4 and args.low_ckpt:
                cmd.extend(["--low_ckpt", args.low_ckpt])
            print(f"[train_phase] Phase {args.phase} 확인용 영상 녹화 실행 중...", flush=True)
            subprocess.run(cmd, check=False)


if __name__ == "__main__":
    main()
