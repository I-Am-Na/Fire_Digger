"""PC A 실제 탑뷰 맵 수령 전까지 사용하는 임시 topview_map.png 및 map_meta.json 생성기.

web/backend/static/maps/에 1000x1000 (resolution=0.05, origin=(-25.0, -25.0)) 기준
격자·원점·임시 장애물이 표시된 탑뷰 PNG와 메타 JSON을 자동 준비한다.
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw

from config import DEFAULT_MAP_META, MAP_IMAGE_PATH, MAP_META_PATH, MAPS_DIR


def ensure_placeholder_map(
    image_path: Path = MAP_IMAGE_PATH,
    meta_path: Path = MAP_META_PATH,
) -> None:
    """topview_map.png와 map_meta.json이 없을 때만 임시 개발용 맵 에셋을 생성한다."""
    MAPS_DIR.mkdir(parents=True, exist_ok=True)

    if not meta_path.is_file():
        with meta_path.open("w", encoding="utf-8") as f:
            json.dump(DEFAULT_MAP_META, f, indent=2, ensure_ascii=False)
            f.write("\n")

    if image_path.is_file():
        return

    width = int(DEFAULT_MAP_META["width_px"])
    height = int(DEFAULT_MAP_META["height_px"])
    resolution = float(DEFAULT_MAP_META["resolution"])
    origin_x = float(DEFAULT_MAP_META["origin_x"])
    origin_y = float(DEFAULT_MAP_META["origin_y"])

    def world_to_px(wx: float, wy: float) -> tuple[int, int]:
        px = int(round((wx - origin_x) / resolution))
        py = int(round(height - (wy - origin_y) / resolution))
        return px, py

    # Dark terrain base
    img = Image.new("RGB", (width, height), (28, 36, 30))
    draw = ImageDraw.Draw(img)

    # 5m grid lines
    for wx in range(-25, 26, 5):
        x0, y0 = world_to_px(wx, -25.0)
        x1, y1 = world_to_px(wx, 25.0)
        color = (64, 82, 68) if wx == 0 else (40, 52, 43)
        draw.line([(x0, y0), (x1, y1)], fill=color, width=2 if wx == 0 else 1)

    for wy in range(-25, 26, 5):
        x0, y0 = world_to_px(-25.0, wy)
        x1, y1 = world_to_px(25.0, wy)
        color = (64, 82, 68) if wy == 0 else (40, 52, 43)
        draw.line([(x0, y0), (x1, y1)], fill=color, width=2 if wy == 0 else 1)

    # Placeholder tree obstacles (world coords in meters)
    trees = [
        (-12.0, 10.0, 1.4),
        (-6.5, 4.0, 1.1),
        (5.5, 8.5, 1.5),
        (11.0, -2.5, 1.3),
        (-9.0, -8.0, 1.6),
        (3.0, -11.0, 1.2),
        (15.0, 12.0, 1.5),
        (-16.0, -14.0, 1.4),
    ]
    for tx, ty, radius_m in trees:
        cx, cy = world_to_px(tx, ty)
        r_px = int(round(radius_m / resolution))
        draw.ellipse(
            [(cx - r_px, cy - r_px), (cx + r_px, cy + r_px)],
            fill=(45, 76, 50),
            outline=(78, 122, 84),
            width=2,
        )

    # World origin crosshair (0, 0)
    ox, oy = world_to_px(0.0, 0.0)
    draw.line([(ox - 14, oy), (ox + 14, oy)], fill=(180, 210, 185), width=2)
    draw.line([(ox, oy - 14), (ox, oy + 14)], fill=(180, 210, 185), width=2)
    draw.text((ox + 8, oy - 16), "(0,0)", fill=(195, 225, 200))

    # Axis & metadata legend
    draw.text((16, 16), "Fire_Digger Temp Top-View Map (50m x 50m, 0.05 m/px)", fill=(180, 200, 185))
    draw.text((width - 60, oy + 8), "+X (m)", fill=(180, 210, 185))
    draw.text((ox + 8, 16), "+Y (m)", fill=(180, 210, 185))

    img.save(image_path, format="PNG")
