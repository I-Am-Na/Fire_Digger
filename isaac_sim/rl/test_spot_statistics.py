"""Spot 모니터의 통계 수치와 비교 가능 조건, PPO 기록 경로를 검증한다.
실제 평가 형식의 임시 CSV와 TrainingLog 이벤트를 생성한다.
Isaac Sim이나 로봇 모델은 사용하지 않는다.
"""

import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

from spot_monitor import Dashboard
from spot_statistics import clustered, distribution, holm, mcnemar, sign_test, signed_rank, wilson
from spot_ppo_metrics import ppo_health

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mujoco"))
from training_log import TrainingLog, batch_metrics


class StatisticsTest(unittest.TestCase):
    def test_hand_calculations(self):
        self.assertAlmostEqual(wilson(3, 200)[0], .5114237793)
        self.assertAlmostEqual(wilson(0, 10)[1], 27.7532799863)
        self.assertEqual(mcnemar(0, 0), 1)
        self.assertEqual(mcnemar(1, 7), 18 / 256)
        self.assertEqual(sign_test(np.array([1., 2., 3.])), .25)
        self.assertEqual(signed_rank(np.array([0., 1., 1., 1., 1.])), .125)
        self.assertEqual(signed_rank(np.array([0., 0.])), 1.)
        rows = [{"p": p} for p in [.04, .01, .03, None]]
        holm(rows, "p")
        self.assertEqual([r.get("p_holm") for r in rows], [.06, .03, .06, None])

    def test_clusters_and_missing_data(self):
        sites = [(15, 1)] * 3 + [(15, 2)] * 2 + [(20, 3), (20, 4)]
        delta = np.array([1., 1., 1., 1., 1., 2., 2.])
        result = clustered(sites, delta)
        self.assertEqual(result["cluster_p"], .125)
        self.assertEqual(result["ci"], [9/7, 9/7])
        self.assertIsNone(clustered(sites[:-1], delta[:-1])["ci"])
        self.assertEqual(result, clustered(sites, delta))
        rows = [{"seconds": x} for x in [1, 2, 3, 4, "nan", "inf", ""]]
        dist = distribution(rows, "seconds")
        self.assertEqual((dist["n"], dist["worst"], dist["iqr"]), (4, 1, 1.5))


class DashboardTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.folder = self.root / "isaac" / "test" / "evaluation" / "day"
        self.folder.mkdir(parents=True)
        self.dashboard = Dashboard(self.root / "isaac", self.root / "mujoco")
        self.query = dict(source="isaac", run="test/evaluation/day", step="3000",
                          compare_source="isaac", compare_run="test/evaluation/day", compare_step="0")
        (self.folder / "models.json").write_text('{"seed":116}')
        (self.folder / "summary.csv").write_text("step,band,trials,success_pct\n0,all,8,0\n3000,all,8,100\n")
        self.rows = [dict(step=step, band=15, trial=i+1, spawn=i//2, command="forward",
                          x=i//2, y=1, yaw=0, slope=14.2, vx=.4, vy=0, wz=0, success=bool(step),
                          reason="time_out" if step else "body_contact", seconds=20 if step else 4,
                          error_xy=.1 if step else .5, error_yaw=.02, slip_mps="nan" if i == 0 else .1)
                     for step in (0, 3000) for i in range(8)]
        self.write_rows()

    def write_rows(self):
        with (self.folder / "trials.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(reversed(self.rows[:8]))
            writer.writerows(self.rows[8:])

    def test_comparison(self):
        result = self.dashboard.statistics(self.query)
        json.dumps(result, allow_nan=False)
        metrics = {r["key"]: r for r in result["paired"]["metrics"]}
        self.assertEqual(len(result["paired"]["changes"]), 8)
        self.assertEqual(metrics["success"]["p"], 2/256)
        self.assertEqual(metrics["success"]["cluster_p"], 2/16)
        self.assertEqual(metrics["success"]["delta"], 100)
        self.assertEqual(metrics["body_contact"]["delta"], -100)
        self.assertEqual(metrics["slip_mps"]["n"], 7)
        self.assertAlmostEqual(metrics["error_xy"]["delta"], -.4)
        self.assertNotIn("error_xy_complete", metrics)
        self.assertEqual(result["current"]["ranking"][0][0], "3000")

    def test_unpaired_and_reload(self):
        self.assertIn("paired", self.dashboard.statistics(self.query))
        self.rows[0]["yaw"] = 1.25
        self.write_rows()
        self.assertNotIn("paired", self.dashboard.statistics(self.query))
        self.rows[0] = self.rows[1]
        self.write_rows()
        self.assertNotIn("paired", self.dashboard.statistics(self.query))
        (self.folder / "trials.csv").unlink()
        result = self.dashboard.statistics(self.query)
        self.assertFalse(result["current"]["complete"])
        self.assertNotIn("paired", result)
        with self.assertRaises(KeyError):
            self.dashboard.statistics(dict(self.query, run="../outside"))
        with self.assertRaises(KeyError):
            self.dashboard.statistics(dict(self.query, step="9999"))

    def test_conditions(self):
        import shutil
        first = self.root / "mujoco" / "first"
        second = self.root / "mujoco" / "second"
        shutil.copytree(self.folder, first)
        config = dict(args=dict(seed=116), scene_meta=dict(timestep=.002))
        (first / "meta.json").write_text(json.dumps(config))
        conditions = [dict(band=15, trial=i+1, q=[.1], dq=[0.]) for i in range(8)]
        (first / "conditions.json").write_text(json.dumps(conditions))
        shutil.copytree(first, second)
        mixed = dict(self.query, source="mujoco", run="first")
        self.assertNotIn("paired", self.dashboard.statistics(mixed))
        query = dict(mixed, compare_source="mujoco", compare_run="second")
        self.assertIn("paired", self.dashboard.statistics(query))
        conditions[0]["q"] = [.25]
        (second / "conditions.json").write_text(json.dumps(conditions))
        self.assertNotIn("paired", self.dashboard.statistics(query))
        (second / "conditions.json").unlink()
        self.assertNotIn("paired", self.dashboard.statistics(query))
        (self.folder / "models.json").unlink()
        self.assertNotIn("paired", self.dashboard.statistics(self.query))

    def test_auxiliary_metrics(self):
        (self.folder / "learning_curve.csv").write_text(
            "training_seed,step,split,success_pct,env_steps\n"
            "1,0,flat,99,0\n1,3000,flat,90,30000\n1,3000,seen,80,30000\n"
            "1,3000,unseen,60,30000\n1,3000,test,81,30000\n2,3000,test,79,30000\n")
        (self.folder / "contact_diagnostics.csv").write_text(
            "step,band,trial,observed_s,recovered\n3000,15,1,1,True\n3000,15,1,1,True\n"
            "3000,15,2,.2,False\n3000,15,3,0,False\n0,15,1,1,True\n")
        (self.folder / "response_trials.csv").write_text(
            "step,command,response_success,response_s\n3000,push,True,0.5\n3000,push,False,2\n")
        current = self.dashboard.statistics(self.query)["current"]
        self.assertEqual(current["diagnostics"][0][1:3], [2, 50])
        self.assertEqual(current["diagnostics"][2][1:3], [1, .5])
        curves = current["learning"]
        self.assertEqual(curves["efficiency"], [("1", 30000)])
        data = {r[1]: r for r in curves["curves"]}
        self.assertEqual((data["flat"][5], data["unseen"][5]), (9, 20))
        self.assertAlmostEqual(data["test"][4], 2**.5)

    def test_training(self):
        stats = batch_metrics([0., 0.], [0., np.log(1.5)], [2, 4], [1, 3], .2)
        self.assertAlmostEqual(stats["approx_kl"], (.5 - np.log(1.5))/2)
        self.assertEqual(stats["clip_fraction"], .5)
        self.assertEqual(stats["explained_variance"], 1)
        self.assertIsNone(batch_metrics([0], [0], [1], [1], .2)["explained_variance"])
        with TrainingLog("test", root=self.root / "mujoco", iterations=21, warmup=1,
                         seed=116, num_envs=4) as log:
            for i in range(21):
                log.write(i, fps=25, reward=20, ppo=dict(stats, target_kl=.01, entropy=2 if i <= 10 else 0,
                          value_loss=2 if i <= 10 else 50, policy_loss=-.1, grad_norm=2., learning_rate=.0003))
        run = self.dashboard.snapshot(dict(source="mujoco"))["run"]
        states = {r["key"]: r["state"] for r in run["ppo"]}
        self.assertEqual([states[k] for k in ("approx_kl", "clip_fraction", "value_loss", "entropy")], ["warn"]*4)
        self.assertEqual(states["noise_std"], "missing")
        self.assertEqual(states["explained_variance"], "ok")
        self.assertIn("Loss/grad_norm", run["series"])
        items = ppo_health({"Loss/approx_kl": {0: .002}, "Loss/grad_norm": {0: None}}, 0, None, 0)
        states = {r["key"]: r["state"] for r in items}
        self.assertEqual((states["approx_kl"], states["grad_norm"]), ("pending", "error"))

    def test_isaac_kl_target_with_yaml_tags(self):
        with TrainingLog("tagged", root=self.root / "isaac", iterations=1, seed=116, num_envs=8) as log:
            params = log.directory / "params"
            params.mkdir()
            (params / "agent.yaml").write_text("test: !!python/tuple [1, 2]\nalgorithm:\n  desired_kl: 0.01\n")
            log.write(0, fps=100, extra={"Loss/approx_kl": .03})
        run = self.dashboard.snapshot(dict(source="isaac", run="tagged"))["run"]
        item = next(r for r in run["ppo"] if r["key"] == "approx_kl")
        self.assertEqual(item["state"], "warn")
