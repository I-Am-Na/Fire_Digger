"""현재 지도를 위에서 직교 투영으로 찍어 2D 탑뷰 맵(topview_map.png)과 World↔픽셀 메타(map_meta.json)를 만든다. Script Editor 실행 (Play 불필요).
연동: INTERFACE_SPEC 0.3 변환식 · 6장 GET /api/map (origin_x/y = 이미지 좌하단 World 좌표, resolution m/px) → D(web/backend/static/maps/).
  이미지 위쪽 = +Y, 오른쪽 = +X. px = (x - origin_x) / res, py = height_px - (y - origin_y) / res.
범위 기본값은 현재 바닥(BurntForestFloor.usd /World/ForestFloor, x·y −10~10m). 지도 크기가 바뀌면 MAP_MIN_M/MAP_MAX_M 수정.
"""
import asyncio
import json
from pathlib import Path

import numpy as np
import omni.replicator.core as rep
import omni.usd
from pxr import Gf, UsdGeom

# ---------------- 설정 ----------------
MAP_MIN_M = (-10.0, -10.0)          # 맵 좌하단 (x, y) m = origin_x, origin_y
MAP_MAX_M = (10.0, 10.0)            # 맵 우상단 (x, y) m
RESOLUTION = 0.05                   # m/px (명세 예시값) → 20m / 0.05 = 400 px
CAM_HEIGHT_M = 60.0                 # 직교 카메라 높이 (나무 최고 ≈ 5m 보다 충분히 위)
CAM_PATH = "/World/TopviewMapCam"
HIDE_PATHS = ["/World/Spot", "/World/base_link"]   # 찍는 동안 숨길 로봇 (끝나면 원래대로)
OUT_DIR = Path.home() / "rokey3_ws/Fire_Digger/isaac_sim/maps"
IMAGE_URL = "/static/maps/topview_map.png"         # 명세 GET /api/map image_url
META_NAME = "map_meta.json"                        # web/backend/config.py MAP_META_PATH 와 같은 이름
WARMUP_STEPS = 4                    # 재질·조명 로딩 대기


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


async def run():
    stage = omni.usd.get_context().get_stage()
    mpu = UsdGeom.GetStageMetersPerUnit(stage)
    width_m, height_m = MAP_MAX_M[0] - MAP_MIN_M[0], MAP_MAX_M[1] - MAP_MIN_M[1]
    w_px, h_px = int(round(width_m / RESOLUTION)), int(round(height_m / RESOLUTION))
    cx, cy = (MAP_MIN_M[0] + MAP_MAX_M[0]) / 2.0, (MAP_MIN_M[1] + MAP_MAX_M[1]) / 2.0
    _make_camera(stage, width_m, height_m, cx, cy, mpu)
    saved = _set_visibility(stage, HIDE_PATHS, False)

    rp = rep.create.render_product(CAM_PATH, (w_px, h_px))
    annot = rep.AnnotatorRegistry.get_annotator("rgb")
    annot.attach(rp)
    try:
        for _ in range(WARMUP_STEPS):
            await rep.orchestrator.step_async(rt_subframes=4)
        rgb = np.ascontiguousarray(annot.get_data()[:, :, :3])
    finally:
        annot.detach()
        rp.destroy()
        _set_visibility(stage, HIDE_PATHS, True, saved)
        if stage.GetPrimAtPath(CAM_PATH).IsValid():
            stage.RemovePrim(CAM_PATH)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png = OUT_DIR / "topview_map.png"
    if not _save_png(png, rgb):
        # PNG 없이 메타만 갱신하면 기존 PNG와 새 메타가 어긋남 → 메타 기록 중단 (.npy 는 진단용으로 남김)
        print(f"[topview] 실패: PIL 없음 → PNG 저장 불가. {png}.npy 만 저장했고 {META_NAME} 는 갱신하지 않음.")
        return
    meta = {"image_url": IMAGE_URL, "width_px": w_px, "height_px": h_px, "resolution": RESOLUTION,
            "origin_x": MAP_MIN_M[0], "origin_y": MAP_MIN_M[1]}
    (OUT_DIR / META_NAME).write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"[topview] 저장: {png}, {OUT_DIR / META_NAME} → 두 파일을 그대로 web/backend/static/maps/ 에 복사")
    print(f"[topview] {w_px}x{h_px}px, resolution {RESOLUTION} m/px, origin ({MAP_MIN_M[0]}, {MAP_MIN_M[1]}), "
          f"범위 x {MAP_MIN_M[0]}~{MAP_MAX_M[0]} y {MAP_MIN_M[1]}~{MAP_MAX_M[1]} m, 이미지 shape {rgb.shape}")
    print("[topview] 확인: 바닥이 이미지 가장자리에 딱 맞는지, 위쪽 = +Y(Isaac 뷰포트 Top 뷰와 같은 방향)인지")


asyncio.ensure_future(run())
