"""앱 실행 없이 10×20 저장본과 Smooth 전용 재생·평가 입력을 검증한다.
기존 150회 시험과의 좌표·명령 일치 및 구간별 도착점 계산을 확인한다.
첫 종료 이후 데이터 제외와 주행·장애물 분리 집계도 검사한다.
"""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from vision_floor_plan import make_plan, read
from vision_smooth import DEMO, WALK, WALK_DEMO, WORLD, motion, prepare, report


class SmoothTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan, cls.demo = prepare(DEMO)

    def test_same_cases(self):
        other = make_plan()
        for key in ("commands", "seed", "steps_per_command", "obstacle_steps"):
            self.assertEqual(other[key], self.plan[key])
        for label, cases in self.plan["batches"].items():
            for a, b in zip(cases, other["batches"][label], strict=True):
                for key in a.keys() - {"refined_deg", "slope"}:
                    self.assertEqual(a[key], b[key])
        self.assertEqual([r.get("obstacle_kind") for r in self.demo], [None, None, "rocks", "logs"])

    def test_tracking(self):
        row = dict(x=0., y=0., yaw=0., completed=True, obstacle_id=None)
        trace = np.zeros((900, 10))
        trace[:, 4:7] = np.repeat([cmd[1:] for cmd in self.plan["commands"]], 150, axis=0)
        target = motion(row, trace, .02)
        np.testing.assert_allclose(target[-1], [1.9310684, 1.11587393, 0.], atol=1e-6)
        trace[:, :2] = target[:, :2]
        motion(row, trace, .02)
        self.assertFalse(row["opposite"])
        self.assertEqual(row["end_error_m"], 0.)
        trace[:, :2] *= -1
        motion(row, trace, .02)
        self.assertTrue(row["opposite"])
        row["completed"] = False
        motion(row, trace[:2], .02)
        self.assertIsNone(row["stop_mps"])
        self.assertIsNone(row["opposite"])

    def test_summary(self):
        rows = []
        for batch in self.plan["batches"].values():
            for c in batch:
                obs = c.get("obstacle_id")
                row = dict(id=c["id"], spawn=c["spawn"], obstacle_id=obs, direction=c.get("direction"), completed=True,
                           reason="completed", failed_command="", error_xy=.1, error_yaw=.1, mean_tilt=6.,
                           tilt_std=1., slip_mps=.03, distance_m=4., end_error_m=.2, mean_path_error_m=.1,
                           stop_mps=.01, opposite=False, crossed=bool(obs))
                if obs:
                    row["crossing_s"] = 4.
                rows.append(row)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaises(ValueError):
                report(folder, rows[:-1])
            report(folder, rows)
            summary = read(folder/"summary.json")
            self.assertEqual((summary["completed"], summary["crossed"]), (624, 33))


@unittest.skipUnless(WALK.is_dir(), "v2 로컬 맵 필요")
class WalkTests(unittest.TestCase):
    def test_v2(self):
        original, _ = prepare(DEMO)
        plan, demo = prepare(WALK_DEMO, walk=True)
        self.assertEqual(plan["excluded"], ["Logs", "Stumps"])
        self.assertEqual(len(plan["poses"]), 647)
        for field in ("commands", "model", "steps_per_command", "seed"):
            self.assertEqual(plan[field], original[field])
        self.assertEqual([c.get("obstacle_id") for c in demo], [None]*3+["Rock_00", "Rock_05"])
        for name, batch in plan["batches"].items():
            if name == "obstacles":
                self.assertEqual(len(batch), 23)
                self.assertTrue(all(c["obstacle_kind"] == "rocks" for c in batch))
            else:
                for a, b in zip(batch, original["batches"][name], strict=True):
                    for key in ("id", "spawn", "x", "y", "yaw"):
                        self.assertEqual(a[key], b[key])
        with self.assertRaises(ValueError):
            prepare(WALK_DEMO, "mesh", walk=True)

    def test_map(self):
        full = read(WALK.parent/"world_gt.json")
        walk = read(WALK/"world_gt.json")
        for group in ("logs", "stumps"):
            self.assertEqual(len(full[group]), 8)
            self.assertFalse(walk[group])
        for group in ("rocks", "litter", "embers"):
            self.assertEqual(full[group], walk[group])
        h = np.load(WALK/"terrain_height.npy")
        np.testing.assert_array_equal(h, np.load(WALK.parent/"terrain_height.npy"))
        self.assertAlmostEqual(float(np.ptp(h)/np.ptp(np.load(WORLD/"terrain_height.npy"))), .75, places=6)
        meta = read(WALK/"terrain_meta.json")
        self.assertEqual(meta["collision_mesh"]["parts"], {"terrain": 1, "rocks": 8})
        self.assertEqual(len(meta["traversability"]["approach"]), 8)
        for key in ("resolution", "ground_friction"):
            self.assertEqual(meta[key], read(WORLD/"terrain_meta.json")[key])


class SpawnTests(unittest.TestCase):
    def test_pose_only(self):
        import torch
        from types import SimpleNamespace
        from smooth_spawn import install
        plan, _ = prepare(DEMO, "mesh")
        visual, _ = prepare(DEMO, "scene")
        self.assertNotIn("scene", plan)
        self.assertEqual(visual["poses"], plan["poses"])
        self.assertEqual(len(plan["poses"]), 657)
        for cases in plan["batches"].values():
            batch = cases + [cases[-1]]*(78-len(cases))
            pose = torch.zeros((78, 7))
            pose[:, :2] = torch.tensor([[r["x"],r["y"]] for r in batch])
            yaw = torch.tensor([r["yaw"] for r in batch])
            pose[:, 3], pose[:, 6] = (yaw/2).cos(), (yaw/2).sin()
            install(SimpleNamespace(fd_start_pose=pose), plan, batch)
            torch.testing.assert_close(pose, torch.tensor([plan["poses"][r["id"]] for r in batch]))

    def test_comparison(self):
        from smooth_spawn import compare
        from vision_smooth import BASELINE
        from vision_floor_plan import save
        plan, _ = prepare(DEMO, "mesh")
        with tempfile.TemporaryDirectory() as tmp:
            after = Path(tmp)
            for name in plan["batches"]:
                (after/f"{name}.json").write_bytes((BASELINE/f"{name}.json").read_bytes())
            result = compare(BASELINE, after, plan)
            self.assertEqual(result["walk"]["after"], 277)
            self.assertEqual(result["walk"]["gained"], [])
            self.assertEqual(result["stand_exit"], [48, 48])
            self.assertEqual(result["obstacles"]["after"], 5)
            rows = read(after/"obstacles.json")
            rows[0]["yaw"] += .1
            save(after/"obstacles.json", rows)
            with self.assertRaises(ValueError):
                compare(BASELINE, after, plan)


if __name__ == "__main__":
    unittest.main()
