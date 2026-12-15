"""Isaac Sim 없이 CPU에서 혼합 지형 평가의 초기화와 통계를 검사한다.
가짜 환경이 접촉과 이탈 직후 로봇을 원위치로 옮겨 최초 실패 보존을 검증한다.
실제 두 검증 맵에 대해서도 각 타일의 출발점과 8방향 배치를 검사한다.
"""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch

import evaluate as ev
from trials import batches, summarize, write


class Scene(dict):
    pass


class FakeEnv:
    device = "cpu"
    num_envs = 4
    active_terms = ["body_contact", "tile_exit", "map_exit"]

    def __init__(self):
        self.scene = Scene(robot=self)
        self.scene.sensors = {"contact_forces": self}
        self.command_manager = self.observation_manager = self.termination_manager = self
        self.data = SimpleNamespace(root_pos_w=torch.zeros(4,3), root_quat_w=torch.zeros(4,4),
                                    root_lin_vel_b=torch.zeros(4,3), root_ang_vel_b=torch.zeros(4,3),
                                    joint_pos=torch.zeros(4,12), joint_vel=torch.zeros(4,12),
                                    default_joint_pos=torch.zeros(4,12), default_joint_vel=torch.zeros(4,12))
        self.cmd = torch.zeros(4,3)
        self.data.net_forces_w = torch.zeros(4,4,3)
        self.data.net_forces_w[1:, :, 2] = 25.
        self.seen = []

    def find_bodies(self, pattern):
        return list(range(4)), ["fl_foot", "fr_foot", "hl_foot", "hr_foot"]

    def write_root_pose_to_sim(self, pose, env_ids):
        self.data.root_pos_w[env_ids] = pose[:, :3]
        self.data.root_quat_w[env_ids] = -pose[:, 3:]

    def write_root_velocity_to_sim(self, velocity, env_ids):
        self.data.root_lin_vel_b[env_ids] = velocity[:, :3]
        self.data.root_ang_vel_b[env_ids] = velocity[:, 3:]

    def reset(self, seed):
        self.n = 0
        ev.reset_mixed(self, torch.arange(4))

    def get_command(self, name):
        return self.cmd

    def get_term(self, name):
        return self.flags[name]

    def compute(self):
        return {"policy": torch.zeros(4,48)}

    def step(self, actions):
        self.n += 1
        if self.n % ev.STEPS == 1:
            self.seen.append(self.cmd[3].tolist())
        self.data.root_lin_vel_b[:, :2] = self.cmd[:, :2]
        self.data.root_ang_vel_b[:, 2] = self.cmd[:, 2]
        if self.n == 1:
            self.data.root_pos_w[0, 2] = .19
        if self.n == 151:
            self.data.root_pos_w[1, 1] = self.mixed_center[1, 1] - 4.
        if self.n == 900:
            self.data.root_pos_w[2, 0] = 50.
        self.flags = dict(body_contact=torch.tensor([True, False, self.n == 900, False]),
                          tile_exit=ev.tile_exit(self), map_exit=ev.map_exit(self))
        stop = self.flags["body_contact"]
        limit = self.flags["tile_exit"] | self.flags["map_exit"]
        ev.reset_mixed(self, (stop | limit).nonzero(as_tuple=True)[0])
        return self.compute(), None, stop, limit, {}


class TestMixed(unittest.TestCase):
    root = Path.home() / "Documents/Fire_Digger_공유/Spot_Mixed_100_v1"

    def test_maps(self):
        for seed in (2116, 2117):
            world = self.root / f"validation_{seed}"
            full = batches(world, "full")
            pilot = batches(world, "pilot")
            self.assertEqual([len(group) for group in full], [100]*8)
            self.assertEqual(pilot, [full[0][:20]])
            self.assertEqual(len({r["case"] for group in full for r in group}), 800)
            for group in full:
                self.assertEqual(len({tuple(r["center"]) for r in group}), 100)
                env = FakeEnv()
                env.num_envs = 100
                ev.install_starts(env, group)
                env.data.root_pos_w = env.mixed_pose[:, :3].clone()
                env.data.root_lin_vel_b = env.data.root_ang_vel_b = torch.zeros(100, 3)
                self.assertFalse(ev.map_exit(env).any() or ev.tile_exit(env).any())

    def test_boundary(self):
        env = FakeEnv()
        cases = batches(self.root / "validation_2116", "full")[0][-4:]
        ev.install_starts(env, cases)
        env.reset(116)
        env.data.root_pos_w[:, 0] = torch.tensor([48.99, 49., 50., -50.])
        self.assertEqual(ev.tile_exit(env).tolist(), [False, True, True, True])
        self.assertEqual(ev.map_exit(env).tolist(), [False, False, True, True])
        ev.reset_mixed(env, torch.tensor([1, 3]))
        self.assertEqual(ev.tile_exit(env).tolist(), [False, False, True, False])
        torch.testing.assert_close(env.data.root_pos_w[[1,3]], env.mixed_pose[[1,3], :3])

    def test_first_failure(self):
        env = FakeEnv()
        cases = batches(self.root / "validation_2116", "pilot")[0][:4]
        rows = ev.measure(env, lambda obs: obs[:, :12], SimpleNamespace(is_running=lambda: True), cases, False)
        torch.testing.assert_close(torch.tensor(env.seen), torch.tensor([cmd[1:] for cmd in ev.COMMANDS]))
        self.assertEqual([r["reason"] for r in rows],
                         ["body_contact", "tile_exit", "body_contact+tile_exit+map_exit", "completed"])
        self.assertEqual([r["step"] for r in rows], [1, 151, 900, 900])
        self.assertEqual([r["first_foot_step"] for r in rows], [None, 1, 1, 1])
        self.assertEqual([r["command"] for r in rows], ["stand", "forward", "stop", "completed"])
        self.assertEqual([r["command_s"] for r in rows], [.02, .02, 3., 3.])
        self.assertAlmostEqual(rows[0]["end_z"], .19)
        self.assertEqual(rows[2]["end_x"], 50.)
        self.assertEqual(rows[3]["error_xy_mps"], 0.)
        self.assertEqual(rows[3]["error_yaw_radps"], 0.)
        with TemporaryDirectory() as folder:
            folder = Path(folder)
            plan = dict(groups=[cases])
            for key in ev.RUNS:
                write(folder / f"{key}.json", rows)
            summarize(folder, plan)
            with (folder / "summary.csv").open(encoding="utf-8-sig") as f:
                s = next(csv.DictReader(f))
            self.assertEqual((s["completed"], s["body_contact"], s["first_step_contact"]), ("1", "2", "1"))
            with (folder / "commands.csv").open(encoding="utf-8-sig") as f:
                counts = list(csv.DictReader(f))
            self.assertEqual([r["completed"] for r in counts[:6]], ["3", "2", "2", "2", "2", "1"])
            write(folder / "vision.json", rows[::-1])
            with self.assertRaises(ValueError):
                summarize(folder, plan)
        with TemporaryDirectory() as folder:
            folder = Path(folder)
            write(folder / "original.json", rows)
            summarize(folder, dict(groups=[cases], original=True))
            with (folder / "summary.csv").open(encoding="utf-8-sig") as stream:
                summary = next(csv.DictReader(stream))
            self.assertEqual((summary["policy"], summary["trials"], summary["completed"]), ("original", "4", "1"))
            self.assertFalse((folder / "paired.csv").exists())


if __name__ == "__main__":
    unittest.main()
