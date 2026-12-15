"""상공·Spot 전면 3분할 처리의 CPU 회귀시험이다. Isaac Sim이나 ROS 노드를 시작하지 않는다.
일반 Smooth 지형으로 깊이를 근사하고 노출 원판 또는 낙엽 더미를 투영한다.
렌더링과 실제 탐지율 측정을 대신하지 않는다.
"""
from concurrent.futures import Future
import json
import os
import unittest
from pathlib import Path

import cv2
import numpy as np

from spot_smoke import SmokeView
from sky_thermal import APERTURE, FOCAL, FULL, PANEL, SIZE, SkyThermal

SUFFIX = {"v2": "_v2", "v2-low": "_v2_low"}.get(os.getenv("FIRE_DIGGER_SMOOTH_VERSION"), "")


WORLD = Path(__file__).resolve().parents[1] / ("postfire_world_refined_smooth" + SUFFIX)
LABELS = {"0": "BACKGROUND", "1": {"class": "ground"}, "2": "temperature:254 class:exposed_ember"}


def project(x, y, z, pose):
    f = SIZE * FOCAL / APERTURE
    c = (SIZE - 1)/2
    return np.array([c + f*(x-pose[0])/(pose[2]-z), c - f*(y-pose[1])/(pose[2]-z)])


def fixture(pose, litter=False):
    h = np.load(WORLD / "terrain_height.npy")
    if litter:
        piles = json.loads((WORLD / "world_gt.json").read_text())["litter"]
        iy, ix = np.indices(h.shape, np.float32)
        for p in piles:
            r2 = ((ix/40-10-p["x"])**2 + (iy/40-10-p["y"])**2) / p["radius_m"]**2
            h += p["height_m"] * np.maximum(0, 1-r2)
    v, u = np.indices((SIZE, SIZE), np.float32)
    sx = (u - (SIZE-1)/2) * APERTURE / (FOCAL*SIZE)
    sy = ((SIZE-1)/2 - v) * APERTURE / (FOCAL*SIZE)
    depth = np.full(u.shape, pose[2], np.float32)
    for _ in range(15):
        x, y = pose[0] + depth*sx, pose[1] + depth*sy
        depth = pose[2] - cv2.remap(h, (x+10)*40, (y+10)*40, cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REPLICATE)
    valid = (np.abs(x) <= 10) & (np.abs(y) <= 10)
    depth[~valid] = np.inf
    ids = valid.astype(np.uint32)
    targets = []
    if litter:
        for p in piles:
            ids[valid & (np.hypot(x-p["x"], y-p["y"]) < p["radius_m"])] = 3
        labels = {"0": "BACKGROUND", "1": "ground", "3": {"class": "soil_cover"}}
        labels["2"] = LABELS["2"]
    else:
        labels = LABELS
    folder = WORLD / "effects_litter" if litter else WORLD
    for e in json.loads((folder / "embers_gt.json").read_text())["embers"]:
        if e["label"] == "buried_ember_zone":
            continue
        x, y, z = [e[k] for k in "xyz"]
        a, b = project(x, y, z, pose)
        if not (0 <= a < SIZE and 0 <= b < SIZE):
            continue
        targets.append((a, b))
        r = e["radius_m"] * SIZE * FOCAL / (APERTURE*(pose[2]-z))
        mask = (u-a)**2 + (v-b)**2 <= r*r
        depth[mask] = pose[2]-z
        ids[mask] = 2
    return (np.zeros((SIZE,SIZE,3),np.uint8), ids, labels, depth, pose), targets


class SkyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline = SkyThermal(WORLD / "effects_capture")
        cls.args, cls.targets = fixture(FULL)

    def test_framing(self):
        h = np.load(WORLD / "terrain_height.npy")
        v, u = np.indices(h.shape)
        pixels = project(u*.025-10, v*.025-10, h, FULL)
        self.assertGreater(pixels.min(), 0)
        self.assertLess(pixels.max(), SIZE)
        self.assertLess(FULL[2]-h.min(), self.pipeline.cfg["max_depth_m"])
        self.assertEqual(len(self.targets), 8)

    def test_panels(self):
        on, bg, blobs, hot = self.pipeline.frame(*self.args, True, False)
        off, _, direct, _ = self.pipeline.frame(*self.args, False, False)
        print("전체 합성 시험", len(blobs), len(direct), hot, round(bg, 1))
        self.assertEqual(on.shape, (PANEL, 3*PANEL, 4))
        self.assertGreater(hot, 0)
        np.testing.assert_array_equal(on[:, :2*PANEL], off[:, :2*PANEL])
        self.assertTrue(np.any(on[:, 2*PANEL:] != off[:, 2*PANEL:]))
        self.assertGreater(len(blobs), 0)
        for b in blobs:
            error = min(np.hypot(b.peak_u-u, b.peak_v-v) for u,v in self.targets)
            self.assertLess(error, 8)
        self.assertEqual(len(self.pipeline.detect(np.full_like(self.args[3],20.), self.args[3],
                                                   np.isfinite(self.args[3]))[1]),0)

    def test_closeups(self):
        for e in self.pipeline.sources:
            x,y,z = e["position"]
            args, targets = fixture((x,y,z+3.5))
            img, _, blobs, hot = self.pipeline.frame(*args, True, True)
            self.assertTrue(len(targets) and hot > 0)
            self.assertTrue(img[:, :PANEL, :3].any() == bool(blobs))
            self.assertGreaterEqual(len(blobs), 1, e)

    def test_smoke_overlay(self):
        # 연기 추론은 모의 결과로 대체하고 실제 RGB 패널 경계와 이전 상자 미사용을 확인한다.
        smoke = object.__new__(SmokeView)
        smoke.started = True
        smoke.process = object()
        result = Future()
        result.set_result([[100, 100, 400, 300, .91]])
        image = np.zeros((240, 960, 4), np.uint8)
        self.assertEqual(smoke.overlay(image, result), "YOLO 연기 1개 (최고 91.0%)")
        np.testing.assert_array_equal(image[50, 100], [0, 225, 255, 255])
        self.assertFalse(image[:, 320:].any())
        fresh = np.zeros_like(image)
        self.assertEqual(smoke.overlay(fresh, None), "YOLO 대기 중")
        self.assertFalse(fresh.any())

    def test_spot_front(self):
        # Spot 전면 카메라의 평면 깊이를 합성한다. 잔불 라벨을 주지 않고 옆으로 이동한다.
        pipeline = SkyThermal(WORLD / "effects_litter")
        rgb = np.zeros((480, 640, 3), np.uint8)
        ids = np.full((480, 640), 3, np.uint32)
        mapping = {"3": {"class": "soil_cover"}}
        f = 640 * 12. / 20.955
        v, _ = np.indices(ids.shape, dtype=np.float32)
        depth = np.where(v > 240, .6*f/(v-239.5), np.inf)
        depth[depth > 9.] = np.inf
        for source, yaw in zip(pipeline.sources, (-2.35, .91)):
            x, y, z = source["position"]
            c, s = np.cos(yaw), np.sin(yaw)
            for side in (-.35, .35):
                world = np.array([[s, -c, 0, 0], [0, 0, 1, 0], [-c, -s, 0, 0],
                                  [x-2*c+side*s, y-2*s-side*c, z+.63, 1]])
                camera = {"cameraViewTransform": np.linalg.inv(world).ravel(),
                          "cameraFocalLength": 12., "cameraAperture": [20.955, 15.71625]}
                image, _, blobs, hot = pipeline.spot_frame(rgb, ids, mapping, depth, camera, (320, 240))
                self.assertEqual(image.shape, (240, 960, 4))
                self.assertEqual(hot, 0)
                self.assertEqual(len(blobs), 1)
                self.assertLess(abs(blobs[0].peak_u - (319.5-side*f/2)), 12)
                self.assertLess(abs(blobs[0].peak_v - (239.5+.6*f/2)), 12)
                px, py = blobs[0].peak_u // 2, blobs[0].peak_v // 2
                np.testing.assert_array_equal(image[py, px+8, :3], [255, 225, 0])
                np.testing.assert_array_equal(image[py, 640+px+8, :3], [255, 255, 255])
                yy, xx = np.nonzero(image[:, :320, :3].any(axis=2))
                distances = np.hypot(xx-px, yy-py)
                self.assertTrue(np.all((distances > 4) & (distances < 12)))
                np.testing.assert_array_equal(image[120, 480, :3], [167, 105, 49])
                self.assertTrue(image[:, 640:, :3].any())

    def test_leaf_depth_edges(self):
        pipeline = SkyThermal(WORLD / "effects_litter")
        v, u = np.indices((120, 160))
        valid = np.ones(u.shape, bool)
        cover = valid.copy()
        temps = np.where((v-60)**2 + (u-80)**2 < 15**2, 75., 20.).astype(np.float32)
        leaves = (2. + .15 * ((u // 3) % 2)).astype(np.float32)
        self.assertFalse(pipeline.detect(temps, leaves, valid)[1])
        self.assertEqual(len(pipeline.detect(temps, leaves, valid, cover)[1]), 1)
        self.assertFalse(pipeline.detect(temps, leaves, valid, u > 85)[1])
        cliff = np.where(u < 80, 2., 3.).astype(np.float32)
        self.assertFalse(pipeline.detect(temps, cliff, valid, cover)[1])
        self.assertFalse(pipeline.detect(np.roll(temps, -66, axis=1), leaves, valid, cover)[1])

    def test_litter(self):
        pipeline = SkyThermal(WORLD / "effects_litter")
        self.assertEqual(len(pipeline.sources), 8)
        poses = [FULL] + [(x, y, z+3.5) for x, y, z in (g["position"] for g in pipeline.sources)]
        for index, pose in enumerate(poses):
            args, _ = fixture(pose, litter=True)
            on, _, blobs, hot = pipeline.frame(*args, True, True)
            off, _, direct, _ = pipeline.frame(*args, False, True)
            print("낙엽 합성 시험", pose, [round(b.peak_c, 1) for b in blobs], len(direct))
            if pose == FULL:
                self.assertGreater(hot, 0)
                self.assertEqual(len(direct), 6)
                # 8개 위치를 합성해도 전체 맵에서는 근접한 열 봉우리가 합쳐질 수 있다.
                sources = pipeline.sim.heat_sources(None, None, None, pipeline.sources)
                self.assertEqual(len(sources), 8)
                self.assertGreater(len(blobs), len(direct))
            else:
                self.assertTrue(blobs)
            np.testing.assert_array_equal(on[:, :2*PANEL], off[:, :2*PANEL])
            if pose != FULL:
                center = min(blobs, key=lambda b: np.hypot(b.peak_u-SIZE/2, b.peak_v-SIZE/2))
                cls = args[1][center.peak_v, center.peak_u]
                self.assertLess(np.hypot(center.peak_u-SIZE/2, center.peak_v-SIZE/2), 15)
                self.assertEqual(cls, 3 if index <= 2 else 2)
                if index <= 2:
                    self.assertTrue(55 < center.peak_c < 95)


if __name__ == "__main__":
    unittest.main()
