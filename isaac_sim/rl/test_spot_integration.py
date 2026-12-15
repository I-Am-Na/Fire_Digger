"""통합 모니터의 학습 로그 생성·실시간 조회와 두 종류의 평가 CSV를 검사한다.
임시 실행 폴더를 만들고 spot_monitor와 training_log만 호출한다.
Isaac Sim, MuJoCo 모델, PyTorch 없이 macOS와 Linux에서 실행한다.
"""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from spot_monitor import Dashboard
from spot_run_status import process_token

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mujoco"))
from training_log import TrainingLog


class IntegrationTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.isaac = self.root / "isaac"
        self.mujoco = self.root / "mujoco"
        self.app = Dashboard(self.isaac, self.mujoco)

    def test_updates_during_training_and_resume(self):
        query = dict(source="auto", view="auto")
        with TrainingLog("재개", root=self.mujoco, iterations=2, num_envs=8,
                         seed=116, start=500, warmup=1, resume="model_499.pt") as log:
            log.write(500, fps=25, reward=10, length=50, stage=1, slope=18,
                      rewards={"gait": 0.8}, terminations={"body_contact": 0.25})
            data = self.app.snapshot(query)
            self.assertEqual((data["source"], data["view"]), ("mujoco", "training"))
            run = data["run"]
            self.assertTrue(run["active"])
            self.assertEqual((run["phase"], run["done"], run["completed"]), ("warmup", 1, 501))
            self.assertEqual(run["series"]["Episode_Termination/body_contact"], [(501, 0.25)])
            self.assertAlmostEqual(run["series"]["Episode_Reward/gait"][0][1], 0.8)
            log.write(501, fps=45, reward=30, length=60, stage=2, slope=20,
                      error_xy=0.2, error_yaw=0.3, extra={"Loss/value_function": 0.05})
            run = self.app.snapshot(query)["run"]
            self.assertEqual((run["phase"], run["done"], run["stage_changes"]), ("training", 2, [502]))
            self.assertEqual(run["metrics"]["reward"], 30)
            log.actor_delta = 0.1
        run = self.app.snapshot(query)["run"]
        self.assertFalse(run["active"])
        self.assertEqual((run["phase"], run["resume"]), ("completed", "model_499.pt"))

    def test_macos_token(self):
        with patch("spot_run_status.sys.platform", "darwin"), patch(
            "spot_run_status.subprocess.check_output", return_value=" Sun Dec 13 12:00:00 2026\n"
        ) as ps:
            self.assertEqual(process_token(22), "darwin:22:Sun Dec 13 12:00:00 2026")
            self.assertIsNone(process_token(-2))
            ps.assert_called_once()
            ps.side_effect = OSError()
            self.assertIsNone(process_token(22))

    def test_early_exit_nonfinite_and_exceptions(self):
        with TrainingLog("stop", root=self.mujoco, iterations=10, num_envs=2, seed=0) as log:
            log.write(0, fps=12, reward=float("nan"))
        snap = self.app.snapshot({"source": "mujoco"})
        self.assertEqual(snap["run"]["phase"], "interrupted")
        self.assertEqual(snap["run"]["health"]["state"], "error")
        json.dumps(snap, allow_nan=False)
        with self.assertRaises(ValueError):
            with TrainingLog("fail", root=self.mujoco, iterations=1, num_envs=1, seed=0) as log:
                log.write(0, fps=10, terminations={"body_contact": 80})
        self.assertEqual(self.app.snapshot(dict(source="mujoco", run="fail"))["run"]["phase"], "failed")

    def test_same_name_different_sources(self):
        for i, root in enumerate([self.isaac, self.mujoco]):
            with TrainingLog("same", root=root, iterations=1, num_envs=1, seed=i) as log:
                log.write(0, fps=1, reward=2*i)
        data = self.app.snapshot(dict(run="same", compare_source="mujoco", compare_run="same"))
        self.assertEqual(data["run"]["metrics"]["reward"], 0)
        self.assertEqual(data["comparison"]["metrics"]["reward"], 2)

    def test_evaluation_policy_selection_and_missing_values(self):
        isaac = self.isaac / "train" / "evaluation" / "day"
        isaac.mkdir(parents=True)
        (isaac / "models.json").write_text('{"seed":116}')
        (isaac / "summary.csv").write_text("step,band,trials,success_pct\n0,all,200,7\n500,all,200,29\n",
                                           encoding="utf-8-sig")
        mj = self.mujoco / "fixed"
        mj.mkdir(parents=True)
        (mj / "meta.json").write_text('{"args":{"policy":"spot_policy.pt","cmd_scale":"1.2"}}')
        (mj / "summary.csv").write_text("band,trials,success_pct,error_xy\nall,200,1.5,NaN\n")
        (mj / "command_summary.csv").write_text("band,command,trials,bias_wz\n15,forward,20,0.1\n")
        query = dict(source="mujoco", view="auto", compare_source="isaac", compare_run="train/evaluation/day")
        data = self.app.snapshot(query)
        self.assertEqual(data["view"], "evaluation")
        self.assertEqual(data["run"]["scale"], 1.2)
        self.assertEqual(data["run"]["steps"]["0"][1]["bias_wz"], 0.1)
        self.assertIsNone(data["run"]["steps"]["0"][0]["error_xy"])
        self.assertEqual(data["comparison"]["steps"]["500"][0]["success_pct"], 29)
        self.assertEqual(data["comparison"]["seed"], 116)
        json.dumps(data, allow_nan=False)
        (self.mujoco / "external").symlink_to(isaac, target_is_directory=True)
        self.assertEqual(len(self.app.snapshot(query)["runs"]), 1)
        query["compare_run"] = "../day"
        self.assertIsNone(self.app.snapshot(query)["comparison"])


if __name__ == "__main__":
    unittest.main()
