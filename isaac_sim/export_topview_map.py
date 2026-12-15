"""현재 지도를 위에서 직교 투영으로 찍어 2D 탑뷰 맵(topview_map.png)과 World↔픽셀 메타(map_meta.json)를 만든다. Script Editor 실행 (Play 불필요).
연동: INTERFACE_SPEC 0.3 변환식 · 6장 GET /api/map (origin_x/y = 이미지 좌하단 World 좌표, resolution m/px) → D(web/backend/static/maps/).
  이미지 위쪽 = +Y, 오른쪽 = +X. px = (x - origin_x) / res, py = height_px - (y - origin_y) / res.
Smooth 및 평지의 지형 범위를 자동 감지한다. litter-arm은 Spot 배치 전에 한 번 호출하며 업로드는 선택 사항이다.
"""
import asyncio
import json
import math
import os
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import omni.replicator.core as rep
import omni.usd
from pxr import Gf, Usd, UsdGeom

# ---------------- 설정 ----------------
AUTO_BOUNDS = True                  # True면 지형 프림 Bounding Box로 범위 자동 산출 (실패 시 MAP_MIN_M/MAX_M 폴백)
TERRAIN_PRIM_CANDIDATES = ("/World/PostFireWorld/Terrain", "/World/ForestFloor", "/World/Terrain", "/World/GroundPlane")
MAX_HALF_EXTENT_M = 50.0            # 자동 범위 안전 상한 (SkyDome 등 과대 바운딩 방지)
MAP_MIN_M = (-10.0, -10.0)          # 폴백 맵 좌하단 (x, y) m = origin_x, origin_y
MAP_MAX_M = (10.0, 10.0)            # 폴백 맵 우상단 (x, y) m
RESOLUTION = 0.05                   # m/px (명세 예시값) → 20m / 0.05 = 400 px
CAM_HEIGHT_M = 60.0                 # 직교 카메라 높이 (나무 최고 ≈ 5m 보다 충분히 위)
CAM_PATH = "/World/TopviewMapCam"
HIDE_PATHS = ["/World/Spot", "/World/base_link"]   # 찍는 동안 숨길 로봇 (끝나면 원래대로)
OUT_DIR = Path.home() / "rokey3_ws/Fire_Digger/isaac_sim/maps"
IMAGE_URL = "/static/maps/topview_map.png"         # 명세 GET /api/map image_url
META_NAME = "map_meta.json"                        # web/backend/config.py MAP_META_PATH 와 같은 이름
WARMUP_STEPS = 4                    # 재질·조명 로딩 대기
AUTO_UPLOAD = True                  # True면 캡처 직후 Backend POST /api/map으로 자동 푸시
WEB_API_URL = os.getenv("FIRE_DIGGER_WEB_API_URL", "http://10.10.0.3:8000")


def _set_visibility(stage, paths, visible, saved=None):
    saved = {} if saved is None else saved
    for p in paths:
        prim = stage.GetPrimAtPath(p)
        if not prim.IsValid():
            continue
        img = UsdGeom.Imageable(prim)
        if visible:
            if p in saved:
                img.GetVisibilityAttr().Set(saved[p])
        else:
            saved[p] = img.GetVisibilityAttr().Get()
            img.MakeInvisible()
    return saved


def _make_camera(stage, width_m, height_m, cx_m, cy_m, mpu):
    if stage.GetPrimAtPath(CAM_PATH).IsValid():
        stage.RemovePrim(CAM_PATH)
    cam = UsdGeom.Camera.Define(stage, CAM_PATH)
    cam.CreateProjectionAttr(UsdGeom.Tokens.orthographic)
    # 직교 카메라 aperture 단위 = 장면 단위의 1/10 (Gf.Camera.APERTURE_UNIT)
    cam.CreateHorizontalApertureAttr(width_m / mpu / Gf.Camera.APERTURE_UNIT)
    cam.CreateVerticalApertureAttr(height_m / mpu / Gf.Camera.APERTURE_UNIT)
    cam.CreateClippingRangeAttr(Gf.Vec2f(1.0 / mpu, (CAM_HEIGHT_M + 10.0) / mpu))
    # 회전 없음 = -Z(아래)를 봄, 이미지 위쪽 = +Y, 오른쪽 = +X
    xf = UsdGeom.Xformable(cam.GetPrim())
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(cx_m / mpu, cy_m / mpu, CAM_HEIGHT_M / mpu))


def _save_png(path, arr):
    try:
        from PIL import Image
        Image.fromarray(arr).save(path)
        return True
    except ImportError:
        np.save(str(path) + ".npy", arr)
        return False


def _detect_bounds_m(stage, mpu: float) -> tuple[tuple[float, float], tuple[float, float]]:
    """지형 프림 Bounding Box로 (min_xy, max_xy) [m]를 자동 산출 (실패 시 MAP_MIN_M/MAX_M 폴백)."""
    if not AUTO_BOUNDS:
        return MAP_MIN_M, MAP_MAX_M
    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    for cand in TERRAIN_PRIM_CANDIDATES:
        prim = stage.GetPrimAtPath(cand)
        if not prim.IsValid():
            continue
        rng = bbox_cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if rng.IsEmpty():
            continue
        mn, mx = rng.GetMin(), rng.GetMax()
        min_x = max(-MAX_HALF_EXTENT_M, float(mn[0]) * mpu)
        min_y = max(-MAX_HALF_EXTENT_M, float(mn[1]) * mpu)
        max_x = min(MAX_HALF_EXTENT_M, float(mx[0]) * mpu)
        max_y = min(MAX_HALF_EXTENT_M, float(mx[1]) * mpu)
        if (max_x - min_x) >= 2.0 and (max_y - min_y) >= 2.0:
            print(f"[topview] 자동 지형 범위 감지({cand}): x=[{min_x:.2f}, {max_x:.2f}], y=[{min_y:.2f}, {max_y:.2f}] m")
            return (round(min_x, 3), round(min_y, 3)), (round(max_x, 3), round(max_y, 3))
    return MAP_MIN_M, MAP_MAX_M


def _upload_map_to_backend(png_path: Path, meta: dict) -> None:
    """캡처된 topview_map.png와 메타를 Backend POST /api/map으로 자동 업로드한다."""
    if not AUTO_UPLOAD or not WEB_API_URL:
        return
    boundary = "----FireDiggerMapUploadBoundary"
    parts: list[bytes] = []
    for key in ("width_px", "height_px", "resolution", "origin_x", "origin_y"):
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{key}"\r\n\r\n'
            f"{meta[key]}\r\n".encode("utf-8")
        )
    parts.append(
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image_file"; filename="topview_map.png"\r\n'
        f"Content-Type: image/png\r\n\r\n".encode("utf-8")
        + png_path.read_bytes()
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(parts)

    url = f"{WEB_API_URL.rstrip('/')}/api/map"
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            print(f"[topview] Backend 자동 업로드 성공 ({resp.status}): {url}")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"[topview] Backend 자동 업로드 건너뜀({url}): {exc}")


async def run(*, upload=AUTO_UPLOAD):
    stage = omni.usd.get_context().get_stage()
    mpu = UsdGeom.GetStageMetersPerUnit(stage)
    min_xy, max_xy = _detect_bounds_m(stage, mpu)
    raw_w = max_xy[0] - min_xy[0]
    raw_h = max_xy[1] - min_xy[1]
    # 픽셀 수를 올림으로 정하고, 촬영 폭·높이와 최대 좌표·중심을 (px * RESOLUTION)에 정확히 일치시킴
    w_px = max(1, int(math.ceil(raw_w / RESOLUTION - 1e-9)))
    h_px = max(1, int(math.ceil(raw_h / RESOLUTION - 1e-9)))
    width_m = w_px * RESOLUTION
    height_m = h_px * RESOLUTION
    max_xy = (round(min_xy[0] + width_m, 6), round(min_xy[1] + height_m, 6))
    cx, cy = min_xy[0] + width_m / 2.0, min_xy[1] + height_m / 2.0
    _make_camera(stage, width_m, height_m, cx, cy, mpu)
    saved = _set_visibility(stage, HIDE_PATHS, False)

    rp = annot = None
    try:
        rp = rep.create.render_product(CAM_PATH, (w_px, h_px))
        annot = rep.AnnotatorRegistry.get_annotator("rgb")
        annot.attach(rp)
        for _ in range(WARMUP_STEPS):
            await rep.orchestrator.step_async(rt_subframes=4, delta_time=0.0)
        data = annot.get_data()
        if (not isinstance(data, np.ndarray) or data.ndim != 3 or data.shape[:2] != (h_px, w_px)
                or data.shape[2] < 3 or data.dtype != np.uint8):
            raise RuntimeError("탑뷰 RGB 프레임 크기 또는 형식 오류")
        rgb = data[:, :, :3].copy()
    finally:
        try:
            if annot is not None:
                annot.detach()
        finally:
            try:
                if rp is not None:
                    rp.destroy()
            finally:
                _set_visibility(stage, HIDE_PATHS, True, saved)
                if stage.GetPrimAtPath(CAM_PATH).IsValid():
                    stage.RemovePrim(CAM_PATH)

    if omni.usd.get_context().get_stage() != stage:
        raise RuntimeError("캡처 중 장면이 변경되어 지도 저장을 건너뜁니다.")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png = OUT_DIR / "topview_map.png"
    if not _save_png(png, rgb):
        # PNG 없이 메타만 갱신하면 기존 PNG와 새 메타가 어긋남 → 메타 기록 중단 (.npy 는 진단용으로 남김)
        print(f"[topview] 실패: PIL 없음 → PNG 저장 불가. {png}.npy 만 저장했고 {META_NAME} 는 갱신하지 않음.")
        return
    meta = {"image_url": IMAGE_URL, "width_px": w_px, "height_px": h_px, "resolution": RESOLUTION,
            "origin_x": min_xy[0], "origin_y": min_xy[1]}
    (OUT_DIR / META_NAME).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if upload:
        await asyncio.get_running_loop().run_in_executor(None, _upload_map_to_backend, png, meta)

    print(f"[topview] 저장: {png}, {OUT_DIR / META_NAME}")
    print(f"[topview] {w_px}x{h_px}px, resolution {RESOLUTION} m/px, origin ({min_xy[0]}, {min_xy[1]}), "
          f"범위 x {min_xy[0]}~{max_xy[0]} y {min_xy[1]}~{max_xy[1]} m, 이미지 shape {rgb.shape}")
    print("[topview] 확인: 바닥이 이미지 가장자리에 딱 맞는지, 위쪽 = +Y(Isaac 뷰포트 Top 뷰와 같은 방향)인지")


if not globals().get("TOPVIEW_EMBEDDED", False):
    asyncio.ensure_future(run())
