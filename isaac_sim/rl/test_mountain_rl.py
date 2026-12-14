"""Fire_Digger 산지 계층적 강화학습 종합 CPU 단위 테스트 (Isaac Lab 없이 실행 가능)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

RL_DIR = Path(__file__).resolve().parent
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

from fire_digger_rl.mountain.math_core import (  # noqa: E402
    apply_scan_degradation,
    compute_foot_stumble_penalty,
    compute_quantile_base_height_l2,
    compute_slope_aligned_orientation_l2,
    compute_swing_foot_clearance_penalty,
    detrend_height_grid,
    fit_macro_plane_normal,
    make_grid_xy,
)
from fire_digger_rl.mountain.ppo_rsl_rl_cfg import recommend_num_envs_for_vram_gb  # noqa: E402
from models.deploy_controller import MountainDeployController, SPOT_DEFAULT_JOINT_POS  # noqa: E402
from models.history_terrain_ppo import (  # noqa: E402
    HIGH_ACTION_DIM,
    HIGH_OBS_DIM,
    HighLevelNavActorCritic,
    HistoryTerrainActorCritic,
    LOW_ACTION_DIM,
    LOW_ACTOR_OBS_DIM,
    LOW_PRIV_OBS_DIM,
    MountainPPOUpdater,
    PPOHyperParams,
    PROP_DIM,
    RolloutBuffer,
)
from models.safety_limiter import SafetyCommandLimiter, SafetyLimiterConfig  # noqa: E402
from models.stuck_escape_fsm import MODE_ESCAPE_BACK, MODE_ESCAPE_TURN, MODE_NORMAL, StuckEscapeConfig, StuckEscapeFSM  # noqa: E402
from scripts.cutoff_rules import append_training_report, evaluate_phase_cutoff  # noqa: E402
from scripts.export_deploy import export_policies, verify_standalone_inference  # noqa: E402


def test_macro_plane_fitting_and_slope_alignment():
    xy = make_grid_xy(0.6, 0.6, 0.1)
    # 20도 오르막 평면: z = tan(20 deg) * x
    slope_rad = math.radians(20.0)
    z = (math.tan(slope_rad) * xy[:, 0]).unsqueeze(0)
    normal, _ = fit_macro_plane_normal(xy, z, max_slope_deg=25.0)

    expected = torch.tensor([[-math.sin(slope_rad), 0.0, math.cos(slope_rad)]])
    torch.testing.assert_close(normal, expected, atol=1e-4, rtol=1e-4)

    # 몸체가 20도 경사면과 평행하게 피치 회전(y축 기준 -20도)하면 정렬 오차는 0에 가까워야 함
    half = -slope_rad * 0.5
    q_aligned = torch.tensor([[math.cos(half), 0.0, math.sin(half), 0.0]])
    err_aligned = compute_slope_aligned_orientation_l2(q_aligned, normal)
    assert err_aligned.item() < 1e-5

    # 반대로 35도 급경사 입력은 최대 25도로 클리핑되어야 함
    z_steep = (math.tan(math.radians(35.0)) * xy[:, 0]).unsqueeze(0)
    normal_clip, _ = fit_macro_plane_normal(xy, z_steep, max_slope_deg=25.0)
    tilt_deg = math.degrees(math.acos(float(normal_clip[0, 2].clamp(-1.0, 1.0))))
    assert abs(tilt_deg - 25.0) < 0.2


def test_detrend_height_grid_separates_slope_from_obstacles():
    xy = make_grid_xy(4.0, 4.0, 0.2)
    z_slope = math.tan(math.radians(20.0)) * xy[:, 0]
    z = z_slope.clone()
    # 중심 근처 소수 포인트에 0.50 m 그루터기/나무 추가
    stump_mask = (xy[:, 0] > 0.7) & (xy[:, 0] < 1.1) & (xy[:, 1].abs() < 0.25)
    z[stump_mask] += 0.50

    detrended = detrend_height_grid(xy, z.unsqueeze(0))[0]
    assert detrended[stump_mask].mean().item() > 0.42
    assert detrended[~stump_mask].abs().mean().item() < 0.03


def test_quantile_base_height_and_unidirectional_foot_clearance():
    # 배 밑 25개 점 중 6개(24%)에 0.20 m 그루터기 → 80% 분위수는 0.20 m를 포착해야 함
    underbelly = torch.zeros((1, 25))
    underbelly[0, :6] = 0.20
    # 로봇이 0.55 m 그대로 유지하면 (0.55 - (0.20 + 0.55))^2 = 0.04 페널티
    pen_low = compute_quantile_base_height_l2(torch.tensor([0.55]), underbelly, target_height_m=0.55, quantile=0.80)
    # 로봇이 배를 0.75 m로 들어 올리면 페널티 0
    pen_lifted = compute_quantile_base_height_l2(torch.tensor([0.75]), underbelly, target_height_m=0.55, quantile=0.80)
    assert pen_low.item() > 0.03
    assert pen_lifted.item() < 1e-6

    # 단방향 발 높이: 장애물 넘기 위해 0.30 m 높이 들어도 감점 0 (기존 54% 감점 문제 완전 해결)
    foot_z_high = torch.tensor([[0.30, 0.30, 0.0, 0.0]])
    foot_z_low = torch.tensor([[0.05, 0.05, 0.0, 0.0]])
    ground_z = torch.zeros((1, 4))
    speed = torch.tensor([[0.5, 0.5, 0.0, 0.0]])
    in_contact = torch.tensor([[False, False, True, True]])

    pen_high = compute_swing_foot_clearance_penalty(foot_z_high, ground_z, speed, in_contact, target_clearance_m=0.14)
    pen_low_foot = compute_swing_foot_clearance_penalty(foot_z_low, ground_z, speed, in_contact, target_clearance_m=0.14)
    assert pen_high.item() == 0.0
    assert pen_low_foot.item() > 0.0

    # 발 걸림(Stumble): 수평 40 N, 수직 5 N (비율 8 > 3)
    forces = torch.tensor([[[40.0, 0.0, 5.0], [2.0, 0.0, 80.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])
    assert compute_foot_stumble_penalty(forces).item() == 1.0


def test_scan_degradation_noise_and_dropout():
    torch.manual_seed(0)
    clean = torch.zeros((8, 221))
    prev = torch.full((8, 221), 0.5)
    out = apply_scan_degradation(clean, noise_std_m=0.02, dropout_prob=0.1, prev_valid_scan=prev)
    assert (out == 0.5).float().mean().item() > 0.04
    assert torch.isfinite(out).all()


def test_safety_command_limiter_coupling_and_slew():
    cfg = SafetyLimiterConfig(vx_max=0.8, vx_min=-0.5, vy_max=0.3, wz_max=0.8, max_lin_accel=0.4, max_ang_accel=1.0, dt=0.1)
    lim = SafetyCommandLimiter(cfg, num_envs=1)

    # 첫 스텝 급가속 요청: Slew-rate에 의해 dv_xy <= 0.04, dwz <= 0.10
    vx, vy, wz = lim.filter(0.8, 0.0, 0.8)
    assert abs(vx) <= 0.04 + 1e-5
    assert abs(wz) <= 0.10 + 1e-5

    # 여러 스텝 최대 회전(0.8) + 최대 전진(0.8) 인가 시 커플링 상한 <= 0.40 m/s
    for _ in range(30):
        vx, vy, wz = lim.filter(0.8, 0.0, 0.8)
    assert abs(wz - 0.8) < 1e-4
    assert vx <= 0.40 + 1e-4


def test_stuck_escape_fsm_trigger_and_sequence():
    fsm = StuckEscapeFSM(StuckEscapeConfig(dt=0.1, window_sec=3.0, backup_duration_sec=1.5, turn_duration_sec=1.0))

    # 3.0 s (=30 스텝) 동안 전진 명령(0.4 m/s)인데 위치 변화 없음 → ESCAPE_BACK 진입
    for _ in range(30):
        cmd, esc = fsm.step((0.4, 0.0, 0.0), pos_xy=(1.0, 2.0), tilt_deg=10.0, left_front_step_mean=0.1, right_front_step_mean=0.5)
    assert esc is True
    assert int(fsm.mode[0].item()) == MODE_ESCAPE_BACK
    assert abs(cmd[0] - (-0.35)) < 1e-5

    # 1.5 s (=15 스텝) 후진 후 ESCAPE_TURN 전환 (좌측 단차 0.1 < 우측 0.5 → +0.6 rad/s)
    for step_i in range(15):
        cmd, esc = fsm.step(
            (0.4, 0.0, 0.0),
            pos_xy=(1.0 - 0.03 * step_i, 2.0),
            tilt_deg=10.0,
            left_front_step_mean=0.1,
            right_front_step_mean=0.5,
        )
    assert int(fsm.mode[0].item()) == MODE_ESCAPE_TURN
    cmd_turn, esc = fsm.step((0.4, 0.0, 0.0), pos_xy=(0.55, 2.0), tilt_deg=10.0, left_front_step_mean=0.1, right_front_step_mean=0.5)
    assert esc is True
    assert abs(cmd_turn[2] - 0.60) < 1e-5

    # 나머지 0.9 s (9 스텝) 회전 완료 후 NORMAL 복귀 및 탈출 성공 집계
    for _ in range(9):
        _, esc = fsm.step((0.4, 0.0, 0.0), pos_xy=(0.55, 2.0), tilt_deg=10.0, left_front_step_mean=0.1, right_front_step_mean=0.5)
    assert int(fsm.mode[0].item()) == MODE_NORMAL
    summary = fsm.summary()
    assert summary["fsm_triggers"] == 1
    assert summary["fsm_escape_successes"] == 1


def test_history_terrain_ppo_masking_and_update():
    ac = HistoryTerrainActorCritic(mask_terrain_scan=True)
    obs = torch.randn(8, LOW_ACTOR_OBS_DIM)
    priv = torch.randn(8, LOW_PRIV_OBS_DIM)

    # Phase 1 마스킹 시 z_terrain은 정확히 0 텐서
    _, _, _, z_terrain = ac.encode(obs)
    assert torch.all(z_terrain == 0.0)

    # 마스킹 해제 시 z_terrain은 0이 아님
    ac.set_mask_terrain_scan(False)
    _, _, _, z_terrain_unmasked = ac.encode(obs)
    assert z_terrain_unmasked.abs().sum().item() > 0.0

    # PPO + 보조 속도 추정 손실 업데이트 1회 실행
    buf = RolloutBuffer(num_steps=4, num_envs=8, obs_dim=LOW_ACTOR_OBS_DIM, action_dim=LOW_ACTION_DIM, priv_dim=LOW_PRIV_OBS_DIM, track_estimator=True)
    for _ in range(4):
        act, lp, _, _ = ac.act(obs)
        val = ac.evaluate_critic(obs, priv)
        buf.add(
            obs=obs,
            actions=act.detach(),
            log_probs=lp.detach(),
            rewards=torch.ones(8),
            dones=torch.zeros(8),
            values=val.detach(),
            priv_obs=priv,
            true_lin_vel=torch.randn(8, 3),
            next_prop=obs[:, :PROP_DIM],
        )
    buf.compute_returns(torch.zeros(8), gamma=0.99, lam=0.95)
    updater = MountainPPOUpdater(ac, PPOHyperParams(num_learning_epochs=2, num_mini_batches=2))
    stats = updater.update(buf)
    assert stats["loss_est_vel"] >= 0.0
    assert math.isfinite(stats["loss_surrogate"])


def test_high_level_nav_ppo_and_jit_export(tmp_path: Path):
    high = HighLevelNavActorCritic()
    obs = torch.randn(6, HIGH_OBS_DIM)
    raw, lp, cmd = high.act(obs)
    assert raw.shape == (6, HIGH_ACTION_DIM)
    assert (cmd[:, 0] >= -0.50 - 1e-5).all() and (cmd[:, 0] <= 0.80 + 1e-5).all()

    exported = export_policies(None, None, tmp_path / "exported")
    assert Path(exported["policy_low_50hz_jit"]).is_file()
    assert Path(exported["policy_high_10hz_jit"]).is_file()
    assert Path(exported["manifest"]).is_file()

    # Isaac Lab 없는 CPU 단독 추론 검증 (자율 모드 + 외부 /cmd_vel 모드)
    bench = verify_standalone_inference(tmp_path / "exported", steps=20)
    assert bench["hz_capable"] > 50.0

    ctrl = MountainDeployController.from_jit(exported["policy_low_50hz_jit"])
    out = ctrl.step_with_cmd(
        external_cmd=(0.5, 0.0, 0.2),
        ang_vel_b=np.zeros(3, dtype=np.float32),
        projected_gravity_b=np.array([0.0, 0.0, -1.0], dtype=np.float32),
        joint_pos=SPOT_DEFAULT_JOINT_POS.copy(),
        joint_vel=np.zeros(12, dtype=np.float32),
    )
    assert out["target_joint_pos"].shape == (12,)


def test_cutoff_rules_and_vram_recommendation(tmp_path: Path):
    # RTX 5060 8GB -> 하위 1024, 상위 512
    assert recommend_num_envs_for_vram_gb(8.0, is_high_level=False) == 1024
    assert recommend_num_envs_for_vram_gb(8.0, is_high_level=True) == 512
    assert recommend_num_envs_for_vram_gb(24.0, is_high_level=False) == 4096

    res_pass = evaluate_phase_cutoff(1, {"mean_vel_error_mps": 0.12, "survival_rate": 0.97})
    assert res_pass.passed is True

    res_fail = evaluate_phase_cutoff(2, {"mean_terrain_level": 6.2, "level7_survival_rate": 0.85})
    assert res_fail.passed is False
    assert "그루터기" in res_fail.debug_hint

    report = tmp_path / "TRAINING_REPORT.md"
    append_training_report(report, 1, "Phase 1 Test", {"mean_vel_error_mps": 0.12, "survival_rate": 0.97}, res_pass)
    assert "PASS" in report.read_text(encoding="utf-8")
