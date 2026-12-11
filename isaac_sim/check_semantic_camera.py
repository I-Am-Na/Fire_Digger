"""임시 카메라로 잔불 1개를 촬영해 RGB·semantic(640×480) 1프레임을 저장하고 라벨 매핑·픽셀 수를 출력. Script Editor 실행.
연동: create_embers.py 결과(/World/Embers) · Replicator semantic_segmentation (ROS /camera/semantic 과 같은 annotator).
출력: OUT_DIR/{rgb.png, semantic_color.png, semantic_ids.npy} + 콘솔에 idToLabels, 클래스별 픽셀 수.
카메라 내부 파라미터는 명세 미정 → 임시값(FOCAL_MM). 검사 후 카메라 prim은 기본 삭제(KEEP_CAMERA).
"""

import asyncio
from pathlib import Path

import numpy as np
import omni.replicator.core as rep
import omni.usd
from pxr import Gf, UsdGeom

# ───────── 설정 ─────────
TARGET = "/World/Embers/Ember_00"   # 촬영할 잔불
CAM_DIST_M = 3.0                    # 잔불까지 수평 거리
CAM_HEIGHT_M = 0.5                  # 카메라 높이 (4족 로봇 전면 카메라 근사)
RES = (640, 480)                    # INTERFACE_SPEC 1.x
FOCAL_MM = 12.0                     # 임시값 (hFOV 약 82°, 명세 미정)
CAM_PATH = "/World/SemCheckCam"
KEEP_CAMERA = False                 # True면 카메라 prim 남김 (뷰포트에서 보기용, 저장 전 삭제 권장)
OUT_DIR = Path("/tmp/fire_digger_semcheck")


def _place_camera(stage):
    target_prim = stage.GetPrimAtPath(TARGET)
    if not target_prim.IsValid():
        raise RuntimeError(f"{TARGET} 없음 — create_embers.py 먼저 실행")
    mpu = UsdGeom.GetStageMetersPerUnit(stage)
    u = 1.0 / mpu
    t = UsdGeom.XformCache().GetLocalToWorldTransform(target_prim).ExtractTranslation()
    target = Gf.Vec3d(t[0], t[1], 0.05 * u)
    # 원점(로봇 스폰) 쪽에서 잔불을 바라보도록 배치
    d = Gf.Vec3d(-t[0], -t[1], 0.0)
    d = d.GetNormalized() if d.GetLength() > 1e-6 else Gf.Vec3d(-1, 0, 0)
    eye = Gf.Vec3d(t[0], t[1], 0) + d * (CAM_DIST_M * u) + Gf.Vec3d(0, 0, CAM_HEIGHT_M * u)

    if stage.GetPrimAtPath(CAM_PATH).IsValid():
        stage.RemovePrim(CAM_PATH)
    cam = UsdGeom.Camera.Define(stage, CAM_PATH)
    cam.CreateFocalLengthAttr(FOCAL_MM)
    cam.CreateHorizontalApertureAttr(20.955)
    cam.CreateVerticalApertureAttr(20.955 * RES[1] / RES[0])
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.05 * u, 100.0 * u))
    view = Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1))
    cam.AddTransformOp().Set(view.GetInverse())
    return eye, target, mpu


def _colorize(ids, id_to_labels):
    color = np.zeros((*ids.shape, 3), np.uint8)
    for sid, labels in id_to_labels.items():
        cls = str(labels.get("class", "")) if isinstance(labels, dict) else str(labels)
        if "exposed_ember" in cls:
            c = (255, 40, 0)
        elif "tree" in cls:
            c = (0, 200, 0)
        elif "ground" in cls:
            c = (90, 90, 90)
        else:
            c = (0, 0, 0)
        color[ids == int(sid)] = c
    return color


def _save_png(path, arr):
    try:
        from PIL import Image
        Image.fromarray(arr).save(path)
    except ImportError:
        np.save(str(path) + ".npy", arr)


async def run():
    stage = omni.usd.get_context().get_stage()
    eye, target, mpu = _place_camera(stage)

    rp = rep.create.render_product(CAM_PATH, RES)
    rgb_annot = rep.AnnotatorRegistry.get_annotator("rgb")
    sem_annot = rep.AnnotatorRegistry.get_annotator("semantic_segmentation", init_params={"colorize": False})
    rgb_annot.attach(rp)
    sem_annot.attach(rp)
    try:
        for _ in range(3):  # 재질·조명 로딩 대기
            await rep.orchestrator.step_async(rt_subframes=4)
        rgb = rgb_annot.get_data()[:, :, :3]
        sem = sem_annot.get_data()
        ids = sem["data"].astype(np.int32)
        id_to_labels = sem["info"]["idToLabels"]
    finally:
        rgb_annot.detach()
        sem_annot.detach()
        rp.destroy()
        if not KEEP_CAMERA and stage.GetPrimAtPath(CAM_PATH).IsValid():
            stage.RemovePrim(CAM_PATH)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _save_png(OUT_DIR / "rgb.png", rgb)
    _save_png(OUT_DIR / "semantic_color.png", _colorize(ids, id_to_labels))
    np.save(OUT_DIR / "semantic_ids.npy", ids)

    total = ids.size
    print(f"[semcheck] eye(m)={tuple(round(v * mpu, 2) for v in eye)} target={TARGET}")
    print(f"[semcheck] idToLabels = {id_to_labels}")
    ember_px = 0
    for sid in sorted(int(k) for k in id_to_labels):
        n = int((ids == sid).sum())
        labels = id_to_labels.get(str(sid), id_to_labels.get(sid))
        print(f"[semcheck]   id {sid:>3}: {n:>7} px ({100 * n / total:5.2f}%)  {labels}")
        if "exposed_ember" in str(labels):
            ember_px += n
    verdict = "OK" if ember_px > 0 else "FAIL — 잔불 픽셀 없음(라벨/카메라 위치 확인)"
    print(f"[semcheck] exposed_ember 픽셀 {ember_px} → {verdict}")
    print(f"[semcheck] 저장: {OUT_DIR}/rgb.png, semantic_color.png, semantic_ids.npy")


asyncio.ensure_future(run())
