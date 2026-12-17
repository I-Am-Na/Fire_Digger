"""PC A 로컬 Spot 측정의 구간 분리, 명령, 이동량, 안전 중단을 검사한다.
spot_benchmark의 물리 콜백을 모의 로봇으로 21초간 재현한다.
Isaac Sim 앱과 ROS 노드를 띄우지 않고 표준 unittest로 실행한다.
"""
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import AsyncMock, Mock, patch
import asyncio
import csv
import tempfile

import numpy as np

import spot_benchmark as bench


class RobotTrialTests(TestCase):
    def test_scene_guard(self):
        stage = Mock()
        stage.GetRootLayer.return_value.realPath = str(bench.MAP)
        stage.GetRootLayer.return_value.customLayerData = {"fireDiggerVersion": "Optimization_V1"}
        present = {bench.VIEW, "/World/Spot/body/arm0_link_wr1/rake/tooth3"}
        stage.GetPrimAtPath.side_effect = present.__contains__
        stage.Traverse.return_value = []
        bench.validate_scene(stage, True)
        with self.assertRaises(RuntimeError):
            bench.validate_scene(stage, False)
        present.add("/World/ROS_SensorGraph")
        with self.assertRaises(RuntimeError):
            bench.validate_scene(stage, True)
        present.remove("/World/ROS_SensorGraph")
        present.remove(bench.VIEW)
        with self.assertRaises(RuntimeError):
            bench.validate_scene(stage, True)

    def test_original_and_other_versions_are_rejected_before_inspecting_prims(self):
        stage = Mock()
        for name in ("Smooth_Trees.usda", "Optimization_V2.usda"):
            stage.GetRootLayer.return_value.realPath = str(bench.MAP.with_name(name))
            with self.assertRaises(RuntimeError):
                bench.validate_scene(stage, True)
        stage.GetPrimAtPath.assert_not_called()

    def test_nonfinite_and_tip(self):
        for p, q in (([np.nan, 4.5, 1], [1, 0, 0, 0]), ([-8, 4.5, 1], [0, 1, 0, 0]),
                     ([-8, 6, 1], [1, 0, 0, 0])):
            with self.assertRaises(ValueError):
                bench.check_pose(p, q)

    def test_cycle(self):
        d = SimpleNamespace(tick=0, ready=True, cmd=np.zeros(3), target=np.zeros(12),
                            control=lambda joint_positions: joint_positions)
        xyz = np.array([*bench.SPAWN, 1.2])
        robot = SimpleNamespace(get_world_pose=lambda: (xyz, [1, 0, 0, 0]))
        robot.apply_action = lambda _: xyz.__setitem__(0, xyz[0] + d.cmd[0]*bench.DT)
        d.spot = SimpleNamespace(robot=robot)
        d.infer = Mock()
        app = SimpleNamespace(get_update_number=lambda: d.tick//4, next_update_async=AsyncMock())
        trial = bench.Trial(d, app, Mock(), Mock(), lambda: True)
        trial.callback_id = 0
        pending = []
        with tempfile.TemporaryDirectory() as tmp, patch.object(bench, "OUTPUT", Path(tmp)), \
                patch.object(bench.time, "monotonic", side_effect=lambda: d.tick*0.01), \
                patch.object(bench.asyncio, "ensure_future", side_effect=pending.append), \
                patch("builtins.print"):
            for _ in range(4203):
                trial.step(0.005)
            with next(Path(tmp).glob("*complete.csv")).open() as f:
                rows = list(csv.DictReader(f))
        self.assertEqual([r["segment"] for r in rows], ["warmup", "stand", "accelerate", "walk", "settle"])
        self.assertEqual(d.infer.call_count, 1050)
        self.assertAlmostEqual(float(rows[1]["dx_m"]), 0)
        self.assertAlmostEqual(float(rows[3]["dx_m"]), 2)
        self.assertAlmostEqual(float(rows[3]["rtf"]), 0.5)
        self.assertAlmostEqual(float(rows[3]["kit_fps"]), 25.0)
        trial.timeline.pause.assert_not_called()
        self.assertEqual(len(pending), 1)
        asyncio.run(pending.pop())
        app.next_update_async.assert_awaited_once()
        trial.manager.deregister_callback.assert_called_once_with(0)
        trial.timeline.pause.assert_called_once()
        self.assertEqual(d.tick, 4200)
        self.assertFalse(d.cmd.any())

    def test_invalid_interval(self):
        with self.assertRaises(ValueError):
            bench.interval("stand", 0.0, (1, 40, 200, 0, 0), (1, 41, 204, 0, 0))

    def test_manual_pause_keeps_only_finished_segments(self):
        drive = SimpleNamespace(cmd=np.array([.25, 0., 0.]))
        trial = bench.Trial(drive, Mock(), Mock(), Mock(), lambda: True)
        trial.rows.append(bench.interval("stand", 0, (0, 0, 400, 0, 0), (10, 400, 2000, 0, 0)))
        trial.current = "walk"
        with tempfile.TemporaryDirectory() as tmp, patch.object(bench, "OUTPUT", Path(tmp)), \
                patch.object(bench.asyncio, "ensure_future", side_effect=lambda c: c.close()), \
                patch("builtins.print"):
            trial.interrupted(None)
            trial.interrupted(None)
            path, = Path(tmp).glob("*.csv")
            self.assertTrue(path.name.endswith("_partial.csv"))
            with path.open() as f:
                self.assertEqual([r["segment"] for r in csv.DictReader(f)], ["stand"])
        trial.timeline.pause.assert_not_called()
        self.assertFalse(drive.cmd.any())

    def test_warmup_without_view_does_not_touch_robot(self):
        drive = Mock(ready=False, tick=0, cmd=np.zeros(3))
        manager = Mock()
        manager.get_physics_sim_view.side_effect = [None, None, object()]
        trial = bench.Trial(drive, Mock(), Mock(), manager, lambda: True)
        trial.step(bench.DT)
        trial.step(bench.DT)
        drive.initialize.assert_not_called()
        trial.timeline.pause.assert_not_called()
        self.assertEqual(drive.tick, 0)
        with patch.object(trial, "sample", return_value=("warmup", 0.0)):
            trial.step(bench.DT)
        drive.initialize.assert_called_once()
        self.assertEqual(drive.tick, 1)

    def test_initialization_error_is_contained_and_never_pauses_another_stage(self):
        drive = Mock(ready=False, cmd=np.zeros(3))
        drive.initialize.side_effect = RuntimeError("initialization failed")
        trial = bench.Trial(drive, Mock(next_update_async=AsyncMock()), Mock(), Mock(), Mock(return_value=True))
        pending = []
        with patch.object(bench.asyncio, "ensure_future", side_effect=pending.append), patch("builtins.print"):
            trial.step(bench.DT)
            trial.step(bench.DT)
        self.assertTrue(trial.finished)
        self.assertEqual(len(pending), 1)
        drive.initialize.assert_called_once()
        trial.timeline.pause.assert_not_called()
        trial.same_stage.return_value = False
        asyncio.run(pending.pop())
        trial.timeline.pause.assert_not_called()
