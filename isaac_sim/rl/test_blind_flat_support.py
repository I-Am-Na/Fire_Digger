"""평지 하중 지지 보상과 종료 시점 집계를 CPU에서 검증한다.
가상 Spot 자세를 사용해 높이·기울기 경계와 감점 하한을 검사한다.
Isaac Sim이나 학습 앱을 실행하지 않는다.
"""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from blind_flat_support import SUPPORT_PARAMS, load_support
from compare_blind_rough_flat import measure


class SupportTest(unittest.TestCase):
    def test_pose(self):
        height = torch.tensor([0.50, 0.42, 0.37, 0.32, 0.50, 0.25])
        tilt = torch.tensor([0., 10., 0., 0., 30., 90.])
        origins = torch.ones(6, 3)
        data = SimpleNamespace(root_link_pos_w=origins.clone(), projected_gravity_b=torch.zeros_like(origins))
        data.root_link_pos_w[:, 2] += height
        data.projected_gravity_b[:, 2] = -torch.cos(torch.deg2rad(tilt))
        class Scene(dict):
            env_origins = origins
        env = SimpleNamespace(scene=Scene(robot=SimpleNamespace(data=data)))
        torch.testing.assert_close(load_support(env, **SUPPORT_PARAMS),
                                   torch.tensor([0.5, 0.5, -0.375, -3., -3., -3.]), atol=1e-5, rtol=0)

    @patch("compare_blind_rough_flat.capture_frame", return_value=torch.ones(1))
    def test_first_step_terminal_pose(self, capture):
        base = Mock(num_envs=2, device="cpu", step_dt=0.02)
        base.scene = {"robot": Mock()}
        base.command_manager.get_command.return_value = torch.zeros(2, 3)
        base.observation_manager.compute.return_value = {"policy": torch.zeros(2, 48)}
        base.fd_posture = torch.tensor([[0.31, 30.], [0.45, 5.]])
        base.termination_manager.active_terms = ["body_contact"]
        base.termination_manager.get_term.return_value = torch.ones(2, dtype=torch.bool)
        base.step.return_value = ({}, None, torch.ones(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool), {})
        rows, failures = measure(base, lambda obs: obs[:, :12], Mock(), Mock(), 116)
        self.assertEqual(rows[0]["completed"], 0)
        self.assertAlmostEqual(rows[0]["mean_height_m"], 0.38)
        self.assertEqual(len(failures), 2)
        self.assertEqual(failures[0]["elapsed_s"], 0.02)
        self.assertEqual(failures[0]["tilt_deg"], 30.)
