"""Spot 재촬영 시험 선택, 충돌면과 센서 시각의 대응을 검사한다.
Isaac Sim 앱 없이 간단한 삼각형 지형과 모의 PhysX 보고를 사용한다.
같은 주행의 최초 접촉과 뒤늦은 몸통 충돌, 자료 누락을 구분한다.
"""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import torch

from spot_contact_replay import CollisionSurface, ContactReplay, ContactTrace, approach_cases, select_cases
from spot_terrain_evaluation import ContactDiagnostics


class TestContactReplay(unittest.TestCase):
    def setUp(self):
        v = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [1., 1., 0.],
                      [.4, .4, .2], [.6, .4, .2], [.5, .7, .2]])
        f = np.array([[0, 1, 2], [4, 5, 6], [2, 1, 3]])
        self.mesh = CollisionSurface(v, f, [dict(id="Log_01", x=.5, y=.5)], True)
        scene = NS(sensors={"contact_forces": NS(cfg=NS(history_length=3))})
        self.base = NS(cfg=NS(decimation=10), _sim_step_counter=100, scene=scene,
                       step_dt=.02, device="cpu", num_envs=1)
        self.case = dict(band=20, trial=42, x=-1.2, y=-6.6, slope=19., command="backward")

    def test_select(self):
        other = dict(self.case, trial=1)
        self.assertEqual(select_cases([other, self.case], ["20:42", "20:1"]), [self.case, other])
        for invalid in (["20:42", "20:42"], ["20:0"], ["14:1"]):
            with self.assertRaises(ValueError):
                select_cases([self.case], invalid)

    def test_target_uses_nearest_spawn_with_correct_heading(self):
        points = [dict(x=1., y=-3., max_slope_deg=12.), dict(x=1., y=0., max_slope_deg=17.)]
        world = dict(rocks=[], logs=[dict(id="Log_07", x=1., y=2.)], stumps=[])
        cases = [self.case, *approach_cases(points, world)]
        target, regular = select_cases(cases, ["target:Log_07", "20:42"])
        self.assertEqual((target["spawn"], target["slope"], target["vx"]), (1, 17., .3))
        self.assertAlmostEqual(target["yaw"], np.pi / 2)
        self.assertEqual(regular, self.case)
        requested = ["target:Log_07_P000"]
        other, = select_cases(approach_cases(points, world, requested), requested)
        self.assertEqual((other["spawn"], other["target_id"]), (0, "Log_07"))
        with self.assertRaises(ValueError):
            select_cases(approach_cases(points, world, ["target:Log_07_P002"]), ["target:Log_07_P002"])

    def test_contact_trace_keeps_link_and_sensor_order(self):
        robot = NS(body_names=["body", "hl_foot"], data=NS(body_link_pose_w=torch.ones(1, 2, 7)))
        sensor = NS(body_names=["hl_foot", "body"], data=NS(net_forces_w_history=torch.zeros(1, 3, 2, 3)))
        class Scene(dict):
            sensors = {"contact_forces": sensor}
        trace = ContactTrace(NS(scene=Scene(robot=robot), step_dt=.02))
        with torch.inference_mode():
            sensor.data.net_forces_w_history[0, 1, 0] = torch.tensor([3., 4., 0.])
            trace.sample()
            robot.data.body_link_pose_w.zero_()
            sensor.data.net_forces_w_history.zero_()
            trace.sample()
        with TemporaryDirectory() as folder:
            path = Path(folder) / "trace.npz"
            trace.save(path)
            with np.load(path) as data:
                np.testing.assert_allclose(data["time_s"], [.02, .04])
                self.assertEqual(data["links"].tolist(), robot.body_names)
                self.assertEqual(data["sensors"].tolist(), sensor.body_names)
                np.testing.assert_allclose(data["peak_force_n"], [[5., 0.], [0., 0.]])
                np.testing.assert_allclose(data["pose_xyz_wxyz"][:, 0, 0], [1., 0.])

    def test_face_requires_valid_index_and_position(self):
        point = [.5, .5, .2]
        self.assertEqual(self.mesh.identify(1, point)[0], "Log_01")
        self.assertEqual(self.mesh.identify(2, [.7, .7, .0])[0], "terrain")
        for index in (-1, 0, 2**32 - 1):
            self.assertEqual(self.mesh.identify(index, point)[0], "unknown")
        self.assertEqual(self.mesh.nearby(point), ["Log_01"])
        self.assertEqual(self.mesh.nearby([.5, .5, 2]), [])

    def test_report_timing_and_body_followup(self):
        replay = ContactReplay(self.base, {"CollisionMesh": self.mesh})
        pxr = NS(PhysicsSchemaTools=NS(intToSdfPath=str))
        other = "/World/ground/terrain/CollisionMesh"
        header = NS(num_contact_data=1, contact_data_offset=0, actor1="/Robot/fr_lleg", actor0="/ground",
                    collider0=other)
        point = NS(position=(.5, .5, .2), face_index0=1)
        with patch.dict(sys.modules, {"pxr": pxr}):
            for tick in (107, 108, 111):
                self.base._sim_step_counter = tick
                replay.on_contact([header], [point])
        meter = ContactDiagnostics(self.base)
        meter.start(torch.zeros(1, 2), 1., ["body", "fr_lleg"], 2)
        meter.forces[:, 0] = torch.tensor([[0., 4.], [2., 0.]])
        meter.tilts[:, 0] = torch.tensor([8., 19.])
        meter.count = 2
        result = replay.report(self.case, {"end": "body_contact"}, meter)
        json.dumps(result, allow_nan=False)
        body, shin = result["links"]
        self.assertTrue(shin["first"])
        self.assertEqual(shin["surfaces"], ["Log_01"])
        self.assertEqual([p["tick"] for p in shin["points"]], [8])
        self.assertFalse(body["first"])
        self.assertEqual(body["surfaces"], ["unknown"])
        self.assertEqual(result["end"], "body_contact")
        self.assertFalse(result["recovered"])

    def test_truncated_video_is_not_failed_recovery(self):
        meter = ContactDiagnostics(self.base)
        meter.start(torch.tensor([[0., 3.]]), 1., ["body", "fr_lleg"], 1)
        meter.forces[0, 0] = torch.tensor([0., 3.])
        meter.tilts.zero_()
        meter.count = 1
        result = ContactReplay(self.base, {}).report(self.case, {"end": "clip_limit"}, meter)
        self.assertEqual(result["end"], "window_truncated")
        self.assertIsNone(result["recovered"])


if __name__ == "__main__":
    unittest.main()
