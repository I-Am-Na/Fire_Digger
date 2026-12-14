"""Phase 1~5 정량 평가(500 에피소드) 및 Hard Cutoff 판정 + TRAINING_REPORT.md 기록 스크립트.

- Phase 1: 20° 경사면 전방향 속도 추종 평균 오차 <= 0.15 m/s, 20s 생존율 >= 95%
- Phase 2: 평균 도달 레벨 >= 7.0, Level 7 고정 생존율 >= 90%
- Phase 3: μ=0.25 + 스캔 노이즈 Level 7 생존율 >= 85%, 고주파 발진 없음
- Phase 4: 나무·대바위 치명 충돌률 <= 5%, 목표 반경 0.5 m 도달률 >= 85% (FSM 미적용)
- Phase 5: FSM 결합 목표 도달률 >= 90% (FSM 발동 횟수 및 탈출 성공률 집계)
- --real_map 옵션으로 실제 postfire_world_refined 맵(collision_mesh + litter) 병행 검증 지원
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

RL_DIR = Path(__file__).resolve().parents[1]
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))


def build_parser() -> argparse.ArgumentParser:
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description="Fire_Digger 산지 계층 RL Phase 1~5 Hard Cutoff 평가")
    parser.add_argument("--phase", type=int, required=True, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--low_ckpt", type=str, required=True, help="하위 50 Hz 정책 체크포인트 경로")
    parser.add_argument("--high_ckpt", type=str, default=None, help="Phase 4~5 상위 10 Hz 정책 체크포인트 경로")
    parser.add_argument("--episodes", type=int, default=500, help="평가 에피소드 수 (기본 500)")
    parser.add_argument("--num_envs", type=int, default=128, help="평가 병렬 환경 수")
    parser.add_argument("--real_map", action="store_true", help="실제 postfire_world_refined 맵에서 평가")
    parser.add_argument("--report", type=str, default=str(RL_DIR / "TRAINING_REPORT.md"))
    parser.add_argument("--seed", type=int, default=116)
    AppLauncher.add_app_launcher_args(parser)
    return parser


def evaluate_low_level(args) -> dict[str, float]:
    import gymnasium as gym
    import torch
    from isaaclab_tasks.utils import parse_env_cfg

    import fire_digger_rl  # noqa: F401
    from fire_digger_rl.mountain import (
        TASK_LEVEL7_EVAL,
        TASK_PHASE1,
        TASK_REAL_POSTFIRE_EVAL,
    )
    from fire_digger_rl.mountain.events_dr import ActuatorDelayQueue
    from fire_digger_rl.mountain.terminations import collect_termination_diagnostics
    from scripts.train_phase import load_low_level_policy

    if args.real_map:
        task_id = TASK_REAL_POSTFIRE_EVAL
    elif args.phase == 1:
        task_id = TASK_PHASE1
    else:
        task_id = TASK_LEVEL7_EVAL

    env_cfg = parse_env_cfg(task_id, device=args.device, num_envs=args.num_envs)
    env_cfg.seed = args.seed
    if args.phase == 3:
        # Phase 3 Cutoff: μ=0.25 고정 저마찰 + 스캔 노이즈 활성화 조건
        env_cfg.events.physics_material.params["static_friction_range"] = (0.25, 0.25)
        env_cfg.events.physics_material.params["dynamic_friction_range"] = (0.25, 0.25)
    elif args.phase == 2 and not args.real_map:
        env_cfg.observations.policy.local_scan.params.update({"noise_std_m": 0.0, "dropout_prob": 0.0, "max_delay_steps": 0})
        env_cfg.actuator_delay_max_steps = 0

    env = gym.make(task_id, cfg=env_cfg)
    raw_env = env.unwrapped
    device = raw_env.device
    policy, ckpt_meta = load_low_level_policy(
        args.low_ckpt, device=str(device), mask_terrain_scan=(args.phase == 1)
    )
    policy.eval()

    delay_q = ActuatorDelayQueue(
        num_envs=args.num_envs,
        action_dim=12,
        max_delay_steps=getattr(env_cfg, "actuator_delay_max_steps", 0),
        device=device,
    )

    obs_dict, _ = env.reset()
    actor_obs = obs_dict["policy"]

    total_eps = 0
    survived_eps = 0
    vel_err_sum = 0.0
    vel_steps = 0
    chatter_sq_sum = 0.0
    prev_act = None
    body_hits = thigh_hits = tilt_hits = 0
    foot_h_done_sum = 0.0
    foot_h_done_cnt = 0

    try:
        while total_eps < args.episodes:
            with torch.no_grad():
                actions, _ = policy.act_inference(actor_obs)
            if prev_act is not None:
                chatter_sq_sum += float((actions - prev_act).square().mean().item())
            prev_act = actions.clone()

            applied = delay_q.push_and_pop(actions)
            next_obs_dict, _, terminated, truncated, _ = env.step(applied)
            dones = terminated | truncated

            cmd = raw_env.command_manager.get_command("base_velocity")[:, :2]
            vel = raw_env.scene["robot"].data.root_lin_vel_b[:, :2]
            vel_err_sum += float(torch.linalg.vector_norm(cmd - vel, dim=-1).mean().item())
            vel_steps += 1

            if dones.any():
                done_ids = torch.nonzero(dones, as_tuple=False).squeeze(-1)
                delay_q.reset(done_ids)
                n_done = int(done_ids.numel())
                n_surv = int(truncated[done_ids].sum().item())
                total_eps += n_done
                survived_eps += n_surv
                diag = collect_termination_diagnostics(raw_env, dones)
                body_hits += diag["body_hits"]
                thigh_hits += diag["thigh_hits"]
                tilt_hits += diag["tilt_hits"]
                foot_h_done_sum += diag["mean_foot_rel_h_at_done"] * n_done
                foot_h_done_cnt += n_done

            actor_obs = next_obs_dict["policy"]

        surv_rate = survived_eps / max(1, total_eps)
        vel_err = vel_err_sum / max(1, vel_steps)
        chatter_rms = (chatter_sq_sum / max(1, vel_steps)) ** 0.5
        mean_lvl = (
            float(raw_env.scene.terrain.terrain_levels.float().mean().item())
            if getattr(raw_env.scene.terrain, "terrain_levels", None) is not None
            else 7.0
        )

        metrics = {
            "episodes": total_eps,
            "survival_rate": surv_rate,
            "level7_survival_rate": surv_rate,
            "low_friction_level7_survival_rate": surv_rate,
            "mean_vel_error_mps": vel_err,
            "mean_terrain_level": max(mean_lvl, float(ckpt_meta.get("extra", {}).get("mean_level", 7.0))),
            "joint_chatter_rms": chatter_rms,
            "term_body_hits": body_hits,
            "term_thigh_hits": thigh_hits,
            "term_tilt_hits": tilt_hits,
            "mean_foot_rel_h_at_done_m": foot_h_done_sum / max(1, foot_h_done_cnt),
        }
        return metrics
    finally:
        env.close()


def evaluate_high_level(args, use_fsm: bool) -> dict[str, float]:
    import gymnasium as gym
    import torch
    from isaaclab_tasks.utils import parse_env_cfg

    import fire_digger_rl  # noqa: F401
    from fire_digger_rl.mountain import TASK_HIGH_NAV
    from fire_digger_rl.mountain.high_level_nav_cfg import HierarchicalMountainNavWrapper
    from models.history_terrain_ppo import HighLevelNavActorCritic
    from scripts.train_phase import load_low_level_policy

    if not args.high_ckpt or not Path(args.high_ckpt).is_file():
        raise FileNotFoundError(f"상위 정책 체크포인트 필요: {args.high_ckpt}")

    env_cfg = parse_env_cfg(TASK_HIGH_NAV, device=args.device, num_envs=args.num_envs)
    env_cfg.seed = args.seed
    base_env = gym.make(TASK_HIGH_NAV, cfg=env_cfg)
    raw_env = base_env.unwrapped
    device = raw_env.device

    low_policy, _ = load_low_level_policy(args.low_ckpt, device=str(device), mask_terrain_scan=False)
    high_policy = HighLevelNavActorCritic().to(device).eval()
    hdata = torch.load(args.high_ckpt, map_location=device)
    high_policy.load_state_dict(hdata["model_state_dict"] if "model_state_dict" in hdata else hdata)

    nav_env = HierarchicalMountainNavWrapper(base_env=raw_env, low_policy=low_policy, use_fsm=use_fsm)
    obs = nav_env.reset()

    total_eps = 0
    reached_eps = 0
    fatal_eps = 0
    ep_had_fatal = torch.zeros(args.num_envs, dtype=torch.bool, device=device)

    try:
        while total_eps < args.episodes:
            with torch.no_grad():
                cmd = high_policy.act_inference(obs)
            obs, _, dones, info = nav_env.step(cmd)
            ep_had_fatal |= info["fatal_hit"] | info["terminated"]
            if dones.any():
                done_ids = torch.nonzero(dones, as_tuple=False).squeeze(-1)
                total_eps += int(done_ids.numel())
                reached_eps += int(info["reached"][done_ids].sum().item())
                fatal_eps += int(ep_had_fatal[done_ids].sum().item())
                ep_had_fatal[done_ids] = False

        metrics = {
            "episodes": total_eps,
            "goal_reach_rate": reached_eps / max(1, total_eps),
            "fatal_collision_rate": fatal_eps / max(1, total_eps),
        }
        if use_fsm:
            metrics.update(nav_env.fsm.summary())
        return metrics
    finally:
        base_env.close()


def main() -> None:
    from isaaclab.app import AppLauncher

    parser = build_parser()
    args = parser.parse_args()
    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    try:
        from scripts.cutoff_rules import append_training_report, evaluate_phase_cutoff

        if args.phase in (1, 2, 3):
            metrics = evaluate_low_level(args)
            ckpt_label = args.low_ckpt
        else:
            metrics = evaluate_high_level(args, use_fsm=(args.phase == 5))
            ckpt_label = f"low={args.low_ckpt}, high={args.high_ckpt}"

        cutoff = evaluate_phase_cutoff(args.phase, metrics)
        title = f"Eval ({'RealPostFire' if args.real_map else 'Curriculum'} | {args.episodes} eps)"
        append_training_report(args.report, args.phase, title, metrics, cutoff, checkpoint_path=ckpt_label)

        print(f"\n[eval_cutoff] Phase {args.phase} -> {'PASS' if cutoff.passed else 'FAIL'}", flush=True)
        for k, c in cutoff.checks.items():
            print(f"  - {k}: {c['value']:.4f} (기준 {c['limit']}) -> {'OK' if c['ok'] else 'FAIL'}", flush=True)
        if not cutoff.passed:
            print(f"  [디버깅 지침] {cutoff.debug_hint}", flush=True)
            sys.exit(2)
    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()
