"""spot_rl_policy.py 순수 함수 단위 테스트 (Isaac Sim 불필요, torch 필요).
검증: 235D 관측 순서·차원, 높이 스캔 격자(isaaclab grid_pattern ordering="xy")·yaw 회전·clip, 체크포인트 로드, 관절 기본 자세 매핑.
실행: cd isaac_sim && python3 -m pytest -q test_spot_rl_policy.py
"""

import math

import numpy as np
import pytest

import spot_rl_policy as rl

torch = pytest.importorskip("torch")

SPOT_DOF_NAMES = [  # Isaac 5.1 spot.usd PhysX 관절 순서
    "fl_hx", "fr_hx", "hl_hx", "hr_hx", "fl_hy", "fr_hy", "hl_hy", "hr_hy", "fl_kn", "fr_kn", "hl_kn", "hr_kn",
]


def test_scan_grid_matches_training_sensor():
    g = rl.SCAN_OFFSETS
    assert g.shape == (187, 2) and rl.SCAN_DIM == 187
    # x(17개, −0.8~0.8) 가 가장 빠르게 변하고 y(11개, −0.5~0.5) 가 느리게 변한다
    np.testing.assert_allclose(g[0], [-0.8, -0.5], atol=1e-9)
    np.testing.assert_allclose(g[1], [-0.7, -0.5], atol=1e-9)
    np.testing.assert_allclose(g[16], [0.8, -0.5], atol=1e-9)
    np.testing.assert_allclose(g[17], [-0.8, -0.4], atol=1e-9)
    np.testing.assert_allclose(g[-1], [0.8, 0.5], atol=1e-9)


def test_scan_world_xy_rotates_by_yaw_only():
    pts = rl.scan_world_xy((2.0, 3.0), math.pi / 2)
    # 몸체 전방 +0.8 m 지점(g[16]: x=0.8, y=-0.5) → yaw 90° 에서 월드 (2+0.5, 3+0.8)
    np.testing.assert_allclose(pts[16], [2.5, 3.8], atol=1e-9)


def test_height_scan_obs_formula_and_clip():
    body_z = 1.0
    ground = np.array([0.5, 0.0, 1.2, -5.0, np.nan])
    np.testing.assert_allclose(rl.height_scan_obs(body_z, ground), [0.0, 0.5, -0.7, 1.0, -1.0], atol=1e-6)


def test_observation_order_and_body_frame():
    yaw = math.pi / 2
    quat = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
    obs = rl.build_observation(
        command=(0.5, 0.0, 0.2),
        lin_vel_w=(0.0, 1.0, 0.0),          # 월드 +y = yaw 90° 몸체 전방
        ang_vel_w=(0.0, 0.0, 0.3),
        quat_wxyz=quat,
        joint_pos_rel=np.arange(12) * 0.01,
        joint_vel=np.arange(12) * 0.1,
        last_action=-np.ones(12),
        scan=np.full(187, 0.25),
    )
    assert obs.shape == (235,) and obs.dtype == np.float32
    np.testing.assert_allclose(obs[0:3], [0.5, 0.0, 0.2], atol=1e-6)        # 명령이 맨 앞
    np.testing.assert_allclose(obs[3:6], [1.0, 0.0, 0.0], atol=1e-6)        # 몸체 선속도
    np.testing.assert_allclose(obs[6:9], [0.0, 0.0, 0.3], atol=1e-6)        # 몸체 각속도
    np.testing.assert_allclose(obs[9:12], [0.0, 0.0, -1.0], atol=1e-6)      # 중력 방향
    np.testing.assert_allclose(obs[12:24], np.arange(12) * 0.01, atol=1e-6)
    np.testing.assert_allclose(obs[24:36], np.arange(12) * 0.1, atol=1e-6)
    np.testing.assert_allclose(obs[36:48], -1.0)
    np.testing.assert_allclose(obs[48:], 0.25)


def test_projected_gravity_on_slope():
    pitch = math.radians(20.0)                                  # 앞으로 숙임(+pitch)
    quat = (math.cos(pitch / 2), 0.0, math.sin(pitch / 2), 0.0)
    obs = rl.build_observation((0, 0, 0), (0, 0, 0), (0, 0, 0), quat, np.zeros(12), np.zeros(12), np.zeros(12),
                               np.zeros(187))
    np.testing.assert_allclose(obs[9:12], [math.sin(pitch), 0.0, -math.cos(pitch)], atol=1e-6)


def test_command_clamped_to_training_range():
    np.testing.assert_allclose(rl.clamp_command((2.0, -1.0, 5.0)), [0.8, -0.3, 0.8])


def test_default_joint_pos_by_name_and_mismatch():
    pos = rl.default_joint_pos(SPOT_DOF_NAMES)
    np.testing.assert_allclose(pos[:4], [0.1, -0.1, 0.1, -0.1])
    np.testing.assert_allclose(pos[4:8], [0.9, 0.9, 1.1, 1.1])
    np.testing.assert_allclose(pos[8:], -1.5)
    with pytest.raises(ValueError):
        rl.default_joint_pos(SPOT_DOF_NAMES[:-1] + ["arm0_sh0"])


def test_load_actor_from_curriculum_checkpoint_format(tmp_path):
    import torch.nn as nn

    class _AC(nn.Module):  # curriculum_train.ActorCritic 과 같은 키 구조
        def __init__(self):
            super().__init__()
            mlp = lambda out: nn.Sequential(  # noqa: E731
                nn.Linear(235, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(),
                nn.Linear(128, out))
            self.actor, self.critic, self.std = mlp(12), mlp(1), nn.Parameter(torch.ones(12))

    ac = _AC()
    ckpt = tmp_path / "curriculum_phase5_best.pt"
    torch.save({"model_state_dict": ac.state_dict(), "iter": 1234, "phase": 5}, str(ckpt))

    actor, meta = rl.load_actor(ckpt)
    assert meta == {"iter": 1234, "phase": 5}
    x = torch.randn(1, 235)
    with torch.no_grad():
        torch.testing.assert_close(actor(x), ac.actor(x))


def test_ground_z_many_falls_back_to_heightmap_then_nan():
    fn = rl.make_ground_z_many(
        raycast_z=lambda x, y: 1.0 if x > 0 else None,
        heightmap_z=lambda x, y: 0.5 if y > 0 else None,
    )
    np.testing.assert_allclose(fn(np.array([[1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]])), [1.0, 0.5, np.nan])
