"""Isaac Sim 앱 없이 지면 대조 시험의 계획과 첫 종료, 비교 보고서를 확인한다.
실제 체크포인트·맵을 읽고 임시 폴더의 합성 결과로 짝 비교를 검사한다.
중도 실패, 장애물 횡단 분리, 출발 불일치 및 시험 누락을 다룬다.
"""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from vision_floor_plan import make_plan, read, save
from vision_floor_report import report
from vision_floor_worker import summarize


class FloorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = make_plan()

    def test_plan(self):
        cases = self.plan["batches"]
        self.assertEqual(len(cases), 9)
        self.assertEqual(len({(r["spawn"], r["direction"]) for k, group in cases.items()
                              if k != "obstacles" for r in group}), 624)
        self.assertEqual(len({(r["spawn"], r["obstacle_id"]) for r in cases["obstacles"]}), 33)

    def test_first_episode(self):
        meter = SimpleNamespace(sample_count=900, samples=torch.zeros((900, 2, 14)),
                                sums=torch.tensor([[151, 151, 0, 151, 1, 0, 0, 0],
                                                   [900, 9, 9, 9000, 3, 1, 20, 0]]))
        meter.samples[151:, 0, 3] = 80
        rows = summarize(meter, self.plan["batches"]["yaw_000"][:2], ["body_contact", ""],
                         .02, self.plan["commands"], 150)
        self.assertEqual(rows[0]["failed_command"], "forward")
        self.assertEqual(rows[0]["peak_tilt"], 0)
        self.assertIsNone(rows[0]["slip_mps"])
        self.assertAlmostEqual(rows[1]["slip_mps"], .05)
        self.assertTrue(rows[1]["completed"])

    def test_report_and_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save(root/"plan.json", self.plan)
            for key in ("refined", "smooth"):
                folder = root/key
                folder.mkdir()
                (folder/"gpu.csv").write_text("30, 1024\n40, 2048\n")
                for label, trials in self.plan["batches"].items():
                    obstacle = label == "obstacles"
                    rows = []
                    for case in trials:
                        fail = key == "refined" and case["id"] == "yaw_000_000"
                        rows.append(dict(id=case["id"], spawn=case["spawn"], x=case["x"], y=case["y"],
                            yaw=case["yaw"], direction=case.get("direction"), obstacle_id=case.get("obstacle_id"),
                            completed=not fail, failed_command="stand" if fail else "",
                            seconds=1 if fail else (12 if obstacle else 18),
                            reason="body_contact" if fail else "completed", error_xy=.1, error_yaw=.1,
                            tilt_std=1, mean_tilt=5, distance_m=2, slip_mps=.01, crossed=obstacle))
                    (folder/f"{label}.mp4").write_bytes(b"mock")
                    save(folder/f"{label}.json", dict(rows=rows, wall_s=5, steps=600 if obstacle else 900))
            report(root)
            summary = read(root/"summary.json")
            self.assertEqual(summary["smooth_only"], 1)
            self.assertEqual(summary["both"], 623)
            self.assertEqual(summary["smooth"]["completed"], 624)
            self.assertEqual(summary["refined"]["crossed"], 33)
            self.assertEqual(summary["smooth"]["gpu_pct"], 35)
            self.assertIn("623/624", (root/"index.html").read_text())
            batch = folder/"yaw_000.json"
            data = read(batch)
            data["rows"][0]["yaw"] += 1
            save(batch, data)
            with self.assertRaises(ValueError):
                report(root)
            data["rows"].pop()
            save(batch, data)
            with self.assertRaises(ValueError):
                report(root)


if __name__ == "__main__":
    unittest.main()
