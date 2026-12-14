"""Isaac Sim 없이 테스트할 가짜 장면 (평평한 지면 + 원판 물체들).

카메라는 map 의 (0, 0, height) 에서 +x 방향을 보고 pitch 만큼 아래를 본다.
물체는 지면 위 원판으로 두고, 각 원판에 시맨틱 라벨을 붙인다.
"""
import math

import numpy as np

from .geometry import Intrinsics, look_down_camera_rotation

# (라벨, map x, map y, 반지름 m)
DEFAULT_OBJECTS = [
    ('hotspot_3cm', 2.0, 0.3, 0.25),
    ('rock', 2.6, -0.7, 0.20),
    ('hotspot_1cm', 3.5, 0.9, 0.20),
]


def make_intrinsics(width=640, height=480, hfov_deg=70.0):
    fx = width / (2.0 * math.tan(math.radians(hfov_deg) / 2.0))
    return Intrinsics(fx, fx, width / 2.0, height / 2.0, width, height)


def render_scene(K: Intrinsics, cam_height=0.8, pitch_down_deg=35.0, objects=None):
    """returns dict(depth, seg, labels, rgb, R_map_opt, t_map_opt, objects)."""
    objects = DEFAULT_OBJECTS if objects is None else objects
    R = look_down_camera_rotation(math.radians(pitch_down_deg))
    t = np.array([0.0, 0.0, cam_height])

    us, vs = np.meshgrid(np.arange(K.width) + 0.5, np.arange(K.height) + 0.5)
    rays = np.stack([(us - K.cx) / K.fx, (vs - K.cy) / K.fy, np.ones_like(us)], axis=-1)
    rays_map = rays @ R.T                         # optical 광선 -> map
    rz = rays_map[..., 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        s = np.where(rz < -1e-6, -cam_height / rz, np.inf)   # 광축 거리 = depth
    hit = np.isfinite(s)
    sg = np.where(hit, s, 0.0)                # 하늘(inf)은 무늬 계산에서 뺀다
    px = t[0] + sg * rays_map[..., 0]
    py = t[1] + sg * rays_map[..., 1]

    labels = {0: 'BACKGROUND', 1: 'ground'}
    seg = np.where(hit, 1, 0).astype(np.int32)
    for i, (label, ox, oy, r) in enumerate(objects, start=2):
        labels[i] = label
        m = hit & ((px - ox) ** 2 + (py - oy) ** 2 <= r * r)
        seg[m] = i

    depth = s.astype(np.float32)              # 하늘은 inf (Isaac 과 같음)

    palette = {0: (135, 190, 235), 1: (95, 80, 60), 'hotspot': (100, 85, 62),
               'rock': (130, 130, 130)}
    rgb = np.zeros((K.height, K.width, 3), np.uint8)
    for idx, label in labels.items():
        key = idx if idx in (0, 1) else ('hotspot' if label.startswith('hotspot') else label)
        rgb[seg == idx] = palette.get(key, (200, 200, 0))
    # 지면에 약간의 무늬
    noise = (np.sin(px * 7.0) * np.cos(py * 5.0) * 10).astype(np.int16)
    rgb = np.where(hit[..., None], np.clip(rgb.astype(np.int16) + noise[..., None], 0, 255),
                   rgb).astype(np.uint8)
    return {'depth': depth, 'seg': seg, 'labels': labels, 'rgb': rgb,
            'R_map_opt': R, 't_map_opt': t, 'objects': objects}
