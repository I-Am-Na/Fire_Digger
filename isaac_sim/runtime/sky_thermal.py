"""Smooth 상공 또는 이동 중인 Spot 전면 카메라의 RGB·시맨틱·깊이 한 프레임을 처리한다.
열 분포 합성은 ember_vision의 ThermalSimulator, 탐지는 ThresholdDetector를 쓴다.
전면 낙엽 내부의 깊이 요철은 가림 판정에서만 완화한다.
정답 좌표는 합성에만 사용한다. Spot 전면 화면은 열원 후보의 최고 온도 위치에 작은 원을 표시한다.
"""
import os
from pathlib import Path

import cv2
import numpy as np
import yaml

from ember_vision.detection import ThresholdDetector, depth_edges, is_cut_off
from ember_vision.evaluation import load_gt_file
from ember_vision.geometry import Intrinsics, depth_to_points, optical_to_frame_rotation, robust_depth
from ember_vision.image_utils import colorize_spec_thermal
from ember_vision.thermal_model import HeatSpreadParams, ThermalParams, ThermalSimulator, parse_semantic_labels

SIZE = 640
PANEL = 400
FULL = (0., 0., 12.25)
APERTURE = 24.0
FOCAL = 10.8
PALETTE = {"soil_cover": (167, 105, 49), "buried_ember_zone": (45, 220, 255),
           "ground": (96, 96, 96), "exposed_ember": (45, 220, 255), "tree": (34, 156, 53),
           "log": (132, 85, 61), "stump": (110, 72, 40),
           "rock": (158, 138, 111), "background": (0, 0, 0), "unlabelled": (40, 40, 40)}


def coefficients(items):
    return {key: float(value) for key, value in (item.split(":") for item in items)}


def draw_spot_peak(panels, blob, width, height):
    """원을 표시해도 중앙의 실제 열화상 색은 그대로 보이게 한다."""
    rgb, _, thermal = panels
    ph, pw = thermal.shape[:2]
    x = int((blob.peak_u + .5) * pw / width)
    y = int((blob.peak_v + .5) * ph / height)
    radius = 8
    for img, color in ((rgb, (255, 225, 0)), (thermal, (255, 255, 255))):
        cv2.circle(img, (x, y), radius, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.circle(img, (x, y), radius, color, 2, cv2.LINE_AA)
    text = f"{blob.peak_c:.1f}C"
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, .43, 1)
    tx = max(2, min(x - tw // 2, pw - tw - 2))
    ty = y - radius - baseline - 4
    if ty < th + 2:
        ty = y + radius + th + 4
    for color, stroke in (((0, 0, 0), 3), ((255, 255, 255), 1)):
        cv2.putText(thermal, text, (tx, ty), font, .43, color, stroke, cv2.LINE_AA)


class SkyThermal:
    def __init__(self, folder):
        folder = Path(folder)
        settings = yaml.safe_load((folder / "vision_smooth.yaml").read_text(encoding="utf-8"))
        cfg = settings["thermal_sim_node"]["ros__parameters"]
        spread = cfg["heat_spread"].copy()
        if folder.name == "effects_litter" and "FIRE_DIGGER_TREE_HEAT_LENGTH_M" in os.environ:
            spread["length_m"] = float(os.environ["FIRE_DIGGER_TREE_HEAT_LENGTH_M"])
        spread["absorption"] = coefficients(spread["absorption"])
        params = {k: cfg[k] for k in ("ambient_c", "time_of_day", "default_cover_cm", "exposed_delta_k",
                  "rock_day_delta_k", "rock_night_delta_k", "ground_variation_k", "noise_k", "blur_px_per_cm")}
        self.sim = ThermalSimulator(ThermalParams(**params, fixed_deltas=coefficients(cfg["fixed_deltas"]),
                                                  heat_spread=HeatSpreadParams(**spread)))
        self.litter = folder.name == "effects_litter"
        self.sources = load_gt_file((folder if self.litter else folder.parent) / "embers_gt.json")
        if self.litter and [g["label"] for g in self.sources] != ["buried_ember_zone"] * 2 + ["exposed_ember"] * 6:
            raise ValueError("매립 2개와 노출 6개의 잔불 좌표를 확인하세요.")
        self.cfg = settings["hotspot_detector_node"]["ros__parameters"]
        self.detector = ThresholdDetector(**self.cfg)

    def detect(self, temps, depth, valid, cover=None):
        ambient, delta, blobs = self.detector.detect(temps, valid)
        edges = depth_edges(depth) if self.cfg["reject_cut_off"] and blobs else None
        visible = []
        cover_edges = None
        cut = recovered = 0
        for b in blobs:
            z = robust_depth(depth, b.core_mask, self.cfg["min_depth_m"], self.cfg["max_depth_m"])
            if not np.isfinite(z):
                continue
            if edges is not None and is_cut_off(b, delta, edges):
                cut += 1
                if cover is None or not cover[b.peak_v, b.peak_u]:
                    continue
                if cover_edges is None:
                    # 잎 사이의 거리 변화만 완화한다. 덮개 경계·깊이 결측·큰 단차는 원래 판정을 유지한다.
                    mask = (cover & valid).astype(np.float32)
                    inside = cv2.erode(mask, np.ones((5, 5), np.uint8))
                    d = np.where(valid, depth, 0).astype(np.float32)
                    kernel = np.ones((3, 3), np.uint8)
                    span = cv2.dilate(d, kernel) - cv2.erode(d, kernel)
                    weights = cv2.GaussianBlur(mask, (11, 11), 2.25)
                    smoothed = cv2.GaussianBlur(d * mask, (11, 11), 2.25) / np.maximum(weights, 1e-6)
                    smooth = depth_edges(smoothed)
                    cover_edges = edges & ((inside == 0) | (span > .55) | smooth)
                if is_cut_off(b, delta, cover_edges):
                    continue
                recovered += 1
            visible.append(b)
        self.diagnostic = f"열원 후보 {len(blobs)} · 가림 판정 {cut} · 낙엽 재검출 {recovered}"
        return ambient, visible

    def spot_frame(self, rgb, ids, mapping, depth, camera, panel):
        """같은 렌더 프레임의 USD 뷰 행렬과 광학계로 전면 깊이를 월드 좌표에 투영한다."""
        h, w = depth.shape
        if ids.shape != (h, w) or rgb.shape != (h, w, 3):
            raise ValueError("전면 영상 크기 불일치")
        view = np.asarray(camera["cameraViewTransform"], dtype=float).reshape(4, 4)
        world = np.linalg.inv(view)
        focal = w * float(np.asarray(camera["cameraFocalLength"]).item()) / float(camera["cameraAperture"][0])
        if not np.isfinite(world).all() or not np.isfinite(focal) or focal <= 0:
            raise ValueError("카메라 자세·초점 대기 중")
        # Replicator의 행벡터 변환에서 마지막 행이 위치다. Smooth는 1 단위가 1 m다.
        return self.frame(rgb, ids, mapping, depth, world[3, :3], True, True,
                          rotation=world[:3, :3].T, focal=focal, panel=panel)

    def frame(self, rgb, ids, mapping, depth, position, spread, boxes, *,
              rotation=None, focal=None, panel=(PANEL, PANEL)):
        # 수직 하향 USD 카메라. 영상 중앙이 광축이며 픽셀 좌표는 중심을 사용한다.
        h, w = depth.shape
        pw, ph = panel
        if focal is None:
            focal = w * FOCAL / APERTURE
        optical = optical_to_frame_rotation("usd")
        if rotation is not None:
            optical = rotation @ optical
        intrinsics = Intrinsics(focal, focal, (w-1)/2, (h-1)/2, w, h)
        valid = np.isfinite(depth) & (depth > 0)
        if not valid.any():
            raise ValueError("유효한 깊이 대기 중")
        labels = parse_semantic_labels(mapping)
        points = depth_to_points(depth, intrinsics, optical, position) if spread else None
        self.sim.p.heat_spread.enabled = spread
        temps = self.sim.render(ids, labels, valid, points, self.sources if spread else None)
        cover = None
        if self.litter and rotation is not None:
            cover_ids = [k for k, name in labels.items() if name == "soil_cover"]
            if cover_ids:
                cover = np.isin(ids, cover_ids)
        ambient, blobs = self.detect(temps, depth, valid, cover)

        semantic = np.full((h, w, 3), 40, np.uint8)
        for sid, name in labels.items():
            semantic[ids == sid] = PALETTE.get(name, (40, 40, 40))
        thermal = colorize_spec_thermal(temps)[:, :, ::-1].copy()
        thermal[~valid] = 0
        panels = [cv2.resize(img, panel, interpolation=cv2.INTER_AREA)
                  for img in (rgb, semantic, thermal)]
        if boxes:
            for b in blobs:
                if rotation is not None:
                    draw_spot_peak(panels, b, w, h)
                    continue
                x, y, bw, bh = b.bbox
                lo = (int(x * pw / w), int(y * ph / h))
                hi = (int((x + bw) * pw / w), int((y + bh) * ph / h))
                overlays = [(panels[2], (70, 242, 255))]
                if not self.litter:
                    overlays.append((panels[0], (255, 54, 210)))
                for img, color in overlays:
                    cv2.rectangle(img, lo, hi, color, 1, cv2.LINE_AA)
                    org = (min(lo[0], pw - 48), max(14, lo[1] - 4))
                    for ink, width in (((0, 0, 0), 3), ((255, 255, 255), 1)):
                        cv2.putText(img, f"{b.peak_c:.0f}C", org, cv2.FONT_HERSHEY_SIMPLEX,
                                    .43, ink, width, cv2.LINE_AA)
        image = cv2.cvtColor(np.hstack(panels), cv2.COLOR_RGB2RGBA)
        hot = sum(np.count_nonzero(ids == k) for k, name in labels.items()
                  if name in ("exposed_ember", "buried_ember_zone"))
        return image, ambient, blobs, hot
