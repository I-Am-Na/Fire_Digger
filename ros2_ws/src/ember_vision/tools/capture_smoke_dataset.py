"""Isaac Sim Omniverse Flow 잔불 연기 자동 촬영 및 프레임 추출 스크립트.
역할: BurntForestFloor.usd를 읽기 전용으로 열어 Flow 연기(fuel=0)와 숲 배경을 메모리상에 구성하고,
      다각도 동영상(.mp4) 촬영 및 일정 간격 640x480 프레임 + 2D 투영 초벌 YOLO 라벨을 저장한다.
연동: /home/rokey/isaacsim/python.sh 로 독립 실행 (기존 venv·USD·ROS 설정 무변경).
출력: /home/rokey/fire_digger_data/smoke_yolo/{01_videos,02_frames_raw,03_dataset/preview_boxes}
"""

import argparse
import glob
import math
import os
import random
from pathlib import Path

import numpy as np


DEFAULT_USD = "/home/rokey/Fire_Digger/isaac_sim/BurntForestFloor.usd"
DEFAULT_OUT_ROOT = "/home/rokey/fire_digger_data/smoke_yolo"
IMG_W, IMG_H = 640, 480
RENDER_W, RENDER_H = 1280, 960  # 고해상도 렌더링 후 640x480 AREA 다운샘플링으로 선명도 확보
PRESET_RADIUS = 10.0  # Flow Fire.usda 프리셋 기본 반지름 (cm)


def parse_args():
    parser = argparse.ArgumentParser(description="Isaac Sim Flow smoke dataset capture")
    parser.add_argument("--mode", choices=["pilot", "full"], default="pilot",
                        help="pilot: 테스트 5장 + 짧은 클립 1개, full: 전체 약 480장")
    parser.add_argument("--usd", default=DEFAULT_USD, help="읽기 전용으로 로드할 USD 씬 경로")
    parser.add_argument("--out-root", default=DEFAULT_OUT_ROOT, help="데이터셋 상위 저장 경로")
    parser.add_argument("--headless", action="store_true", default=True,
                        help="Headless 모드로 실행 (기본 True)")
    parser.add_argument("--gui", action="store_true", default=False,
                        help="GUI 창을 띄워 실행")
    parser.add_argument("--seed", type=int, default=42, help="랜덤 시드")
    return parser.parse_args()


def _find_flow_preset():
    root = os.path.expanduser("~/isaacsim/extscache")
    # Fire.usda를 기반으로 fuel=0 처리하면 연기 물리/렌더 파이프라인이 가장 안정적임
    for pattern in (
        os.path.join(root, "omni.flowusd-*", "data", "presets", "Fire", "Fire.usda"),
        os.path.join(root, "omni.flowusd-*", "data", "presets", "Smoke", "*.usda"),
    ):
        hits = sorted(glob.glob(pattern))
        if hits:
            return hits[-1]
    raise FileNotFoundError(f"omni.flowusd 프리셋을 찾을 수 없습니다: {root}")


def _yup_to_zup(v, Gf):
    return Gf.Vec3f(v[2], v[0], v[1])


def _scale_attr(prim, name, k, Gf):
    if not prim or not prim.IsValid():
        return
    a = prim.GetAttribute(name)
    if a and a.HasAuthoredValue():
        v = a.Get()
        if isinstance(v, Gf.Vec3f):
            a.Set(v * k)
        else:
            a.Set(type(v)(v * k))


def _set_attr_if_exists(prim, name, val):
    if not prim or not prim.IsValid():
        return False
    a = prim.GetAttribute(name)
    if a and a.IsValid():
        a.Set(val)
        return True
    return False


def _enable_flow():
    import carb.settings
    import omni.kit.app

    mgr = omni.kit.app.get_app().get_extension_manager()
    for ext in ("omni.usd.schema.flow", "omni.flowusd"):
        if not mgr.is_extension_enabled(ext):
            mgr.set_extension_enabled_immediate(ext, True)
    s = carb.settings.get_settings()
    for key in (
        "/rtx/flow/enabled",
        "/rtx/flow/rayTracedTranslucencyEnabled",
        "/rtx/flow/rayTracedReflectionsEnabled",
        "/rtx/flow/pathTracingEnabled",
    ):
        s.set(key, True)
    # DLSS 저해상도 업스케일링 비활성화 (네이티브 해상도 선명 렌더링)
    s.set("/rtx/post/aa/op", 3)          # TAA 네이티브
    s.set("/rtx/post/dlss/execMode", 2)  # Quality (AA op=3 시 미사용)


def _setup_lighting_and_forest_props(stage, rng):
    """메모리 상에만 조명, 탄 나무 기둥, 바위·재 더미를 추가해 숲 배경 다양성 확보."""
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade

    if not stage.GetPrimAtPath("/World").IsValid():
        UsdGeom.Xform.Define(stage, "/World")

    # 조명 (기존 조명이 없으면 태양광 + 하늘 DomeLight 추가)
    lights_root = "/World/CaptureLights"
    if not stage.GetPrimAtPath(lights_root).IsValid():
        UsdGeom.Xform.Define(stage, lights_root)
        sun = UsdLux.DistantLight.Define(stage, f"{lights_root}/Sun")
        sun.CreateIntensityAttr(2800.0)
        sun.CreateAngleAttr(1.0)
        sun.CreateColorAttr(Gf.Vec3f(1.0, 0.96, 0.88))
        UsdGeom.XformCommonAPI(sun).SetRotate(
            Gf.Vec3f(-42.0, 25.0, 0.0), UsdGeom.XformCommonAPI.RotationOrderXYZ
        )

        dome = UsdLux.DomeLight.Define(stage, f"{lights_root}/SkyDome")
        dome.CreateIntensityAttr(650.0)
        dome.CreateColorAttr(Gf.Vec3f(0.68, 0.78, 0.90))

    # 재질 헬퍼
    mats_root = "/World/CaptureLooks"
    UsdGeom.Scope.Define(stage, mats_root)

    def make_mat(name, color, roughness=0.9):
        path = f"{mats_root}/{name}"
        mat = UsdShade.Material.Define(stage, path)
        shader = UsdShade.Shader.Define(stage, f"{path}/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return mat

    bark_mat = make_mat("CharredBark", (0.04, 0.035, 0.03), 0.95)
    rock_mat = make_mat("ForestRock", (0.09, 0.085, 0.08), 0.92)
    ash_mat = make_mat("EmberAsh", (0.05, 0.045, 0.042), 0.98)
    floor_mat = make_mat("BurntSoil", (0.035, 0.028, 0.022), 0.97)
    log_mat = make_mat("CharredLog", (0.025, 0.02, 0.018), 0.96)

    # 외부 텍스처 누락으로 바닥이 흰색으로 나오는 것을 방지 (메모리 상에서만 재질 바인딩)
    floor_prim = stage.GetPrimAtPath("/World/ForestFloor")
    if floor_prim and floor_prim.IsValid():
        UsdShade.MaterialBindingAPI.Apply(floor_prim).Bind(
            floor_mat, UsdShade.Tokens.strongerThanDescendants
        )

    # 탄 나무 기둥과 바위 배치 (원점 반경 1.6m 이내는 비워 촬영 방해 방지)
    props_root = "/World/CaptureProps"
    if stage.GetPrimAtPath(props_root).IsValid():
        stage.RemovePrim(props_root)
    UsdGeom.Xform.Define(stage, props_root)

    # 쓰러진 탄 통나무 몇 개 배치 (자연스러운 산불 현장 소품)
    for i in range(8):
        angle = rng.uniform(0, 2.0 * math.pi)
        dist = rng.uniform(1.6, 6.5)
        lx, ly = dist * math.cos(angle), dist * math.sin(angle)
        log = UsdGeom.Cylinder.Define(stage, f"{props_root}/Log_{i:02d}")
        log_r = rng.uniform(0.06, 0.13)
        log.CreateRadiusAttr(log_r)
        log.CreateHeightAttr(rng.uniform(1.0, 2.4))
        log.CreateAxisAttr("X")
        UsdGeom.XformCommonAPI(log).SetTranslate(Gf.Vec3d(lx, ly, log_r * 0.7))
        UsdGeom.XformCommonAPI(log).SetRotate(
            Gf.Vec3f(0.0, 0.0, rng.uniform(0, 180)),
            UsdGeom.XformCommonAPI.RotationOrderXYZ,
        )
        UsdShade.MaterialBindingAPI.Apply(log.GetPrim()).Bind(log_mat)

    for i in range(18):
        angle = (2.0 * math.pi * i / 18.0) + rng.uniform(-0.15, 0.15)
        dist = rng.uniform(2.4, 8.5)
        tx, ty = dist * math.cos(angle), dist * math.sin(angle)
        height = rng.uniform(2.8, 5.5)
        radius = rng.uniform(0.11, 0.24)
        cyl = UsdGeom.Cylinder.Define(stage, f"{props_root}/Tree_{i:02d}")
        cyl.CreateRadiusAttr(radius)
        cyl.CreateHeightAttr(height)
        cyl.CreateAxisAttr("Z")
        UsdGeom.XformCommonAPI(cyl).SetTranslate(Gf.Vec3d(tx, ty, height * 0.5))
        UsdGeom.XformCommonAPI(cyl).SetRotate(
            Gf.Vec3f(rng.uniform(-4, 4), rng.uniform(-4, 4), 0.0),
            UsdGeom.XformCommonAPI.RotationOrderXYZ,
        )
        UsdShade.MaterialBindingAPI.Apply(cyl.GetPrim()).Bind(bark_mat)

    for i in range(14):
        angle = rng.uniform(0, 2.0 * math.pi)
        dist = rng.uniform(1.4, 6.5)
        rx, ry = dist * math.cos(angle), dist * math.sin(angle)
        sph = UsdGeom.Sphere.Define(stage, f"{props_root}/Rock_{i:02d}")
        sph.CreateRadiusAttr(1.0)
        sx, sy, sz = rng.uniform(0.12, 0.35), rng.uniform(0.12, 0.35), rng.uniform(0.06, 0.18)
        UsdGeom.XformCommonAPI(sph).SetTranslate(Gf.Vec3d(rx, ry, sz * 0.4))
        UsdGeom.XformCommonAPI(sph).SetScale(Gf.Vec3f(sx, sy, sz))
        UsdShade.MaterialBindingAPI.Apply(sph.GetPrim()).Bind(rock_mat)

    # 원점 고정 원판(AshPile) 제거: YOLO가 바닥 원판을 연기로 착각하는 현상 방지


def _set_lighting_preset(stage, sun_intensity, sun_rot, dome_intensity, dome_color):
    from pxr import Gf, UsdGeom, UsdLux

    sun_prim = stage.GetPrimAtPath("/World/CaptureLights/Sun")
    if sun_prim.IsValid():
        sun = UsdLux.DistantLight(sun_prim)
        sun.GetIntensityAttr().Set(float(sun_intensity))
        UsdGeom.XformCommonAPI(sun).SetRotate(
            Gf.Vec3f(*sun_rot), UsdGeom.XformCommonAPI.RotationOrderXYZ
        )
    dome_prim = stage.GetPrimAtPath("/World/CaptureLights/SkyDome")
    if dome_prim.IsValid():
        dome = UsdLux.DomeLight(dome_prim)
        dome.GetIntensityAttr().Set(float(dome_intensity))
        dome.GetColorAttr().Set(Gf.Vec3f(*dome_color))


def _create_smoke_emitter(
    stage,
    app,
    prim_path="/World/EmberSmoke",
    xyz=(0.0, 0.0, 0.0),
    radius_m=0.08,
    smoke_amount=1.2,
    temperature=1.8,
    wind_xyz=(0.0, 0.0, 0.0),
    attenuation=0.45,
    layer=1,
    timeline=None,
):
    """Fire.usda 프리셋을 복사한 뒤 fuel=0으로 순수 잔불 연기를 구성."""
    import omni.timeline
    from pxr import Gf, Sdf, Usd, UsdGeom

    if timeline is None:
        timeline = omni.timeline.get_timeline_interface()

    mpu = UsdGeom.GetStageMetersPerUnit(stage)
    zup = UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z

    # Flow 프림 삭제·재생성·수정은 GPU 크래시 방지를 위해 반드시 Stop 상태에서 수행
    was_playing = bool(timeline and timeline.is_playing())
    if was_playing:
        timeline.stop()
        for _ in range(5):
            app.update()

    if stage.GetPrimAtPath(prim_path).IsValid():
        stage.RemovePrim(prim_path)
        for _ in range(5):
            app.update()

    preset_file = _find_flow_preset()
    src = Sdf.Layer.FindOrOpen(preset_file)
    if not src:
        raise RuntimeError(f"Flow 프리셋 열기 실패: {preset_file}")

    # 프리셋 루트 prim 이름 확인 (/Fire 등)
    root_specs = [p.name for p in src.rootPrims]
    src_root = f"/{root_specs[0]}"
    if not Sdf.CopySpec(src, src_root, stage.GetRootLayer(), prim_path):
        raise RuntimeError(f"Flow 프리셋 복사 실패: {src_root} -> {prim_path}")

    k = (radius_m / mpu) / PRESET_RADIUS
    root = stage.GetPrimAtPath(prim_path)
    emitter = stage.GetPrimAtPath(f"{prim_path}/flowEmitterSphere")
    sim = stage.GetPrimAtPath(f"{prim_path}/flowSimulate")
    adv = stage.GetPrimAtPath(f"{prim_path}/flowSimulate/advection")
    adv_smoke = stage.GetPrimAtPath(f"{prim_path}/flowSimulate/advection/smoke")
    vort = stage.GetPrimAtPath(f"{prim_path}/flowSimulate/vorticity")
    summ = stage.GetPrimAtPath(f"{prim_path}/flowSimulate/summaryAllocate")
    colormap = stage.GetPrimAtPath(f"{prim_path}/flowOffscreen/colormap")
    shadow = stage.GetPrimAtPath(f"{prim_path}/flowOffscreen/shadow")
    ray = stage.GetPrimAtPath(f"{prim_path}/flowRender/rayMarch")

    _scale_attr(emitter, "radius", k, Gf)
    # 4096 블록 상한 완전 회피 (넓게 퍼지는 연기 수용)
    _scale_attr(sim, "densityCellSize", k * 1.8, Gf)
    _scale_attr(summ, "speedThreshold", k, Gf)

    if sim and sim.IsValid():
        _set_attr_if_exists(sim, "forceSimulate", True)
        _set_attr_if_exists(sim, "simulateWhenPaused", True)
        _set_attr_if_exists(sim, "timeScale", 2.4)
        _set_attr_if_exists(sim, "maxStepsPerSimulate", 2)

    if vort and vort.IsValid():
        # velocityLinearMask=0 유지 (블록 폭증 방지) + 대각선으로 퍼지는 실타래 와류
        _set_attr_if_exists(vort, "forceScale", 16.0)
        _set_attr_if_exists(vort, "smokeMask", 1.0)
        _set_attr_if_exists(vort, "velocityMask", 0.7)
        _set_attr_if_exists(vort, "velocityLinearMask", 0.0)

    if adv and adv.IsValid():
        g_attr = adv.GetAttribute("gravity")
        if g_attr and g_attr.HasAuthoredValue():
            g = g_attr.Get() * k
            if zup:
                g = _yup_to_zup(g, Gf)
            g_attr.Set(g)
        _set_attr_if_exists(adv, "combustionEnabled", False)
        _set_attr_if_exists(adv, "coolingRate", 0.15)
        _set_attr_if_exists(adv, "buoyancyPerTemp", 20.0)
        _set_attr_if_exists(adv, "buoyancyPerSmoke", 2.4)

    if adv_smoke and adv_smoke.IsValid():
        # fade를 0.10으로 낮춰 레퍼런스처럼 위로 길게 흩어지는 반투명 꼬리 형성
        _set_attr_if_exists(adv_smoke, "fade", 0.10)
        _set_attr_if_exists(adv_smoke, "damping", 0.02)

    if emitter and emitter.IsValid():
        wx, wy, wz = (v / mpu for v in wind_xyz)
        up_vel = (1.10 / mpu)
        vel = Gf.Vec3f(wx, wy, up_vel + wz) if zup else Gf.Vec3f(wx, up_vel + wz, -wy)
        _set_attr_if_exists(emitter, "velocity", vel)
        _set_attr_if_exists(emitter, "velocityIsWorldSpace", True)
        _set_attr_if_exists(emitter, "coupleRateVelocity", 5.0)

        # 불꽃 제거(fuel=0) + 속이 비치는 은은한 잔불 연기
        _set_attr_if_exists(emitter, "fuel", 0.0)
        _set_attr_if_exists(emitter, "coupleRateFuel", 0.0)
        _set_attr_if_exists(emitter, "burn", 0.0)
        _set_attr_if_exists(emitter, "coupleRateBurn", 0.0)
        _set_attr_if_exists(emitter, "smoke", float(smoke_amount) * 1.55)
        _set_attr_if_exists(emitter, "coupleRateSmoke", 11.0)
        _set_attr_if_exists(emitter, "temperature", float(temperature))
        _set_attr_if_exists(emitter, "coupleRateTemperature", 7.0)

    # 광학 밀도 보정: 뭉친 크림 질감 제거, 얇고 투명한 연기 결 강조
    scaled_atten = float(attenuation) / max(k, 1e-4) * 0.23
    if ray and ray.IsValid():
        _set_attr_if_exists(ray, "attenuation", scaled_atten)
        _set_attr_if_exists(ray, "colorScale", 1.55)
    if shadow and shadow.IsValid():
        _set_attr_if_exists(shadow, "enabled", True)
        _set_attr_if_exists(shadow, "attenuation", scaled_atten * 0.18)

    # 컬러맵: 레퍼런스 사진처럼 푸른빛이 도는 반투명 연백색(Blue-White)
    if colormap and colormap.IsValid():
        from pxr import Vt
        _set_attr_if_exists(colormap, "colorScale", 1.35)
        _set_attr_if_exists(
            colormap,
            "xPoints",
            Vt.FloatArray([0.0, 0.08, 0.25, 0.50, 0.78, 1.0]),
        )
        _set_attr_if_exists(
            colormap,
            "rgbaPoints",
            Vt.Vec4fArray([
                Gf.Vec4f(0.70, 0.79, 0.93, 0.00),
                Gf.Vec4f(0.75, 0.84, 0.96, 0.10),
                Gf.Vec4f(0.81, 0.88, 0.97, 0.26),
                Gf.Vec4f(0.87, 0.92, 0.99, 0.44),
                Gf.Vec4f(0.92, 0.95, 0.99, 0.56),
                Gf.Vec4f(0.96, 0.98, 1.00, 0.64),
            ]),
        )

    for prim in Usd.PrimRange(root):
        a = prim.GetAttribute("layer")
        if a and a.IsValid():
            a.Set(int(layer))

    r = radius_m / mpu
    xf = UsdGeom.Xformable(root)
    xf.ClearXformOpOrder()
    x, y, z = (v / mpu for v in xyz)
    xf.AddTranslateOp().Set(Gf.Vec3d(x, y, z + r) if zup else Gf.Vec3d(x, z + r, -y))

    if was_playing:
        timeline.play()
    return root


def _look_at_matrix(eye, target, up=(0.0, 0.0, 1.0)):
    """USD 카메라(+X 우, +Y 상, -Z 전방)용 4x4 World 변환 행렬 계산."""
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)

    fwd = target - eye
    fwd = fwd / (np.linalg.norm(fwd) + 1e-12)
    right = np.cross(fwd, up)
    right = right / (np.linalg.norm(right) + 1e-12)
    cam_up = np.cross(right, fwd)

    # USD 카메라는 -Z가 시선 방향
    rot = np.eye(4, dtype=np.float64)
    rot[0, :3] = right
    rot[1, :3] = cam_up
    rot[2, :3] = -fwd
    # Gf.Matrix4d는 row-vector 규약: row 0=right, row 1=up, row 2=-fwd, row 3=eye
    mat = np.eye(4, dtype=np.float64)
    mat[0, :3] = right
    mat[1, :3] = cam_up
    mat[2, :3] = -fwd
    mat[3, :3] = eye
    return mat, right, cam_up, fwd


def _project_smoke_bbox(eye, right, cam_up, fwd, smoke_xyz, plume_radius, plume_height, hfov_deg):
    """3D 연기 기둥(원기둥 근사)의 8개 모서리를 2D 픽셀 좌표로 투영해 YOLO 정규화 박스 반환."""
    sx, sy, sz = smoke_xyz
    pts = []
    for dz in (0.02, plume_height):
        for dx in (-plume_radius, plume_radius):
            for dy in (-plume_radius, plume_radius):
                pts.append(np.array([sx + dx, sy + dy, sz + dz], dtype=np.float64))

    fx = (IMG_W * 0.5) / math.tan(math.radians(hfov_deg * 0.5))
    fy = fx
    cx, cy = IMG_W * 0.5, IMG_H * 0.5

    us, vs = [], []
    eye_arr = np.asarray(eye, dtype=np.float64)
    for p in pts:
        rel = p - eye_arr
        z_cam = float(np.dot(rel, fwd))
        if z_cam <= 0.15:
            continue
        x_cam = float(np.dot(rel, right))
        y_cam = float(np.dot(rel, cam_up))
        u = cx + (x_cam / z_cam) * fx
        v = cy - (y_cam / z_cam) * fy
        us.append(u)
        vs.append(v)

    if len(us) < 2:
        return None
    x1 = max(0.0, min(float(IMG_W - 1), min(us)))
    x2 = max(0.0, min(float(IMG_W - 1), max(us)))
    y1 = max(0.0, min(float(IMG_H - 1), min(vs)))
    y2 = max(0.0, min(float(IMG_H - 1), max(vs)))
    if (x2 - x1) < 10.0 or (y2 - y1) < 10.0:
        return None

    xc = ((x1 + x2) * 0.5) / IMG_W
    yc = ((y1 + y2) * 0.5) / IMG_H
    bw = (x2 - x1) / IMG_W
    bh = (y2 - y1) / IMG_H
    return (0, xc, yc, bw, bh)


def _bbox_from_smoke_diff(bgr_smoke, bgr_clean, roi_box=None, thresh=8, min_pixels=35):
    """연기 ON/OFF 동일 시점 두 프레임에서 밝아진 픽셀(그림자 제외)만 추출해 타이트 YOLO 박스 계산."""
    import cv2

    # 연기는 어두운 숲 배경보다 밝게 나타나므로 양(+)의 밝기 증가만 취해 바닥 그림자 오염 차단
    pos_diff = np.max(np.clip(bgr_smoke.astype(np.int16) - bgr_clean.astype(np.int16), 0, 255), axis=2).astype(np.uint8)
    mask = (pos_diff >= thresh).astype(np.uint8) * 255

    # 3D 투영 ROI 바깥의 원경 노이즈 제거
    if roi_box is not None:
        _, rxc, ryc, rbw, rbh = roi_box
        rx1 = max(0, int((rxc - rbw * 0.85) * IMG_W))
        rx2 = min(IMG_W, int((rxc + rbw * 0.85) * IMG_W))
        ry1 = max(0, int((ryc - rbh * 0.85) * IMG_H))
        ry2 = min(IMG_H, int((ryc + rbh * 0.85) * IMG_H))
        roi_mask = np.zeros_like(mask)
        roi_mask[ry1:ry2, rx1:rx2] = 255
        mask = cv2.bitwise_and(mask, roi_mask)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    ys, xs = np.where(mask > 0)
    if len(xs) < min_pixels:
        return None
    x1 = max(0, int(np.percentile(xs, 1)) - 4)
    x2 = min(IMG_W - 1, int(np.percentile(xs, 99)) + 4)
    y1 = max(0, int(np.percentile(ys, 1)) - 4)
    y2 = min(IMG_H - 1, int(np.percentile(ys, 99)) + 4)
    if (x2 - x1) < 12 or (y2 - y1) < 12:
        return None

    xc = ((x1 + x2) * 0.5) / IMG_W
    yc = ((y1 + y2) * 0.5) / IMG_H
    bw = (x2 - x1) / IMG_W
    bh = (y2 - y1) / IMG_H
    return (0, xc, yc, bw, bh)


def _draw_yolo_box(bgr_img, box):
    import cv2

    out = bgr_img.copy()
    if box is None:
        return out
    _, xc, yc, bw, bh = box
    x1 = int((xc - bw * 0.5) * IMG_W)
    y1 = int((yc - bh * 0.5) * IMG_H)
    x2 = int((xc + bw * 0.5) * IMG_W)
    y2 = int((yc + bh * 0.5) * IMG_H)
    cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 255), 2)
    cv2.putText(out, "smoke (auto)", (x1, max(16, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    return out


def _build_clip_specs(mode):
    """촬영 클립 목록 구성 (pilot: 1클립 5장, full: 10클립 약 480장)."""
    if mode == "pilot":
        return [
            {
                "name": "pilot_near_orbit",
                "has_smoke": True,
                "smoke_radius": 0.045,
                "smoke_amount": 1.3,
                "temperature": 2.0,
                "wind": (0.60, 0.25, 0.0),
                "attenuation": 0.55,
                "sun": (1200.0, (-42.0, 25.0, 0.0), 260.0, (0.55, 0.65, 0.78)),
                "dist_range": (1.4, 2.2),
                "height_range": (0.45, 0.70),
                "angle_range": (0.0, 2.0 * math.pi),
                "num_frames": 5,
                "steps_between": 8,
                "plume_r": 0.45,
                "plume_h": 1.05,
            }
        ]

    # full 모드: 총 10개 클립, 약 480장 (양성 8클립 400장 + 음성 배경 2클립 80장)
    return [
        # 근거리 다각도 (2클립, 100장)
        {"name": "clip01_near_thin", "has_smoke": True, "smoke_radius": 0.042, "smoke_amount": 1.25,
         "temperature": 1.8, "wind": (0.35, 0.15, 0.0), "attenuation": 0.50,
         "sun": (1200.0, (-42.0, 25.0, 0.0), 260.0, (0.55, 0.65, 0.78)),
         "dist_range": (1.0, 1.7), "height_range": (0.42, 0.65), "angle_range": (0.0, 2.0 * math.pi),
         "num_frames": 50, "steps_between": 5, "plume_r": 0.15, "plume_h": 0.44},
        {"name": "clip02_near_med", "has_smoke": True, "smoke_radius": 0.052, "smoke_amount": 1.50,
         "temperature": 2.1, "wind": (0.20, 0.45, 0.0), "attenuation": 0.58,
         "sun": (1050.0, (-35.0, -30.0, 0.0), 240.0, (0.60, 0.66, 0.74)),
         "dist_range": (1.1, 1.8), "height_range": (0.40, 0.68), "angle_range": (0.3, 2.0 * math.pi + 0.3),
         "num_frames": 50, "steps_between": 5, "plume_r": 0.18, "plume_h": 0.50},
        # 중거리 순찰 시점 (3클립, 150장)
        {"name": "clip03_mid_orbit", "has_smoke": True, "smoke_radius": 0.048, "smoke_amount": 1.40,
         "temperature": 2.0, "wind": (0.45, -0.20, 0.0), "attenuation": 0.55,
         "sun": (1350.0, (-50.0, 15.0, 0.0), 280.0, (0.54, 0.65, 0.80)),
         "dist_range": (1.7, 2.9), "height_range": (0.45, 0.70), "angle_range": (0.0, 2.0 * math.pi),
         "num_frames": 50, "steps_between": 5, "plume_r": 0.16, "plume_h": 0.47},
        {"name": "clip04_mid_wind", "has_smoke": True, "smoke_radius": 0.050, "smoke_amount": 1.45,
         "temperature": 1.9, "wind": (0.65, 0.30, 0.0), "attenuation": 0.56,
         "sun": (1150.0, (-30.0, 60.0, 0.0), 230.0, (0.58, 0.64, 0.72)),
         "dist_range": (1.9, 3.3), "height_range": (0.45, 0.72), "angle_range": (0.5, 2.0 * math.pi + 0.5),
         "num_frames": 50, "steps_between": 5, "plume_r": 0.18, "plume_h": 0.48},
        {"name": "clip05_mid_shade", "has_smoke": True, "smoke_radius": 0.045, "smoke_amount": 1.35,
         "temperature": 1.9, "wind": (-0.40, 0.25, 0.0), "attenuation": 0.54,
         "sun": (750.0, (-22.0, -70.0, 0.0), 200.0, (0.48, 0.56, 0.68)),
         "dist_range": (1.6, 3.0), "height_range": (0.42, 0.62), "angle_range": (0.2, 2.0 * math.pi + 0.2),
         "num_frames": 50, "steps_between": 5, "plume_r": 0.16, "plume_h": 0.45},
        # 원거리 및 역광·검증 전용 (3클립, 150장)
        {"name": "clip06_far_view", "has_smoke": True, "smoke_radius": 0.056, "smoke_amount": 1.60,
         "temperature": 2.2, "wind": (0.35, 0.20, 0.0), "attenuation": 0.62,
         "sun": (1300.0, (-48.0, 35.0, 0.0), 270.0, (0.55, 0.65, 0.78)),
         "dist_range": (3.0, 4.6), "height_range": (0.50, 0.80), "angle_range": (0.0, 2.0 * math.pi),
         "num_frames": 50, "steps_between": 5, "plume_r": 0.19, "plume_h": 0.54},
        {"name": "clip07_backlight", "has_smoke": True, "smoke_radius": 0.048, "smoke_amount": 1.40,
         "temperature": 2.0, "wind": (-0.50, -0.25, 0.0), "attenuation": 0.56,
         "sun": (1500.0, (-18.0, 140.0, 0.0), 300.0, (0.72, 0.68, 0.62)),
         "dist_range": (1.5, 3.3), "height_range": (0.45, 0.65), "angle_range": (0.0, 2.0 * math.pi),
         "num_frames": 50, "steps_between": 5, "plume_r": 0.17, "plume_h": 0.47},
        {"name": "clip08_val_mixed", "has_smoke": True, "smoke_radius": 0.048, "smoke_amount": 1.40,
         "temperature": 2.0, "wind": (0.40, -0.35, 0.0), "attenuation": 0.55,
         "sun": (1100.0, (-38.0, -45.0, 0.0), 250.0, (0.56, 0.64, 0.75)),
         "dist_range": (1.3, 3.6), "height_range": (0.42, 0.75), "angle_range": (0.4, 2.0 * math.pi + 0.4),
         "num_frames": 50, "steps_between": 5, "plume_r": 0.17, "plume_h": 0.47},
        # 배경 전용 Negative (2클립, 80장 — 연기 없음)
        {"name": "clip09_bg_train", "has_smoke": False,
         "sun": (1200.0, (-42.0, 25.0, 0.0), 260.0, (0.55, 0.65, 0.78)),
         "dist_range": (1.5, 4.5), "height_range": (0.45, 0.75), "angle_range": (0.0, 2.0 * math.pi),
         "num_frames": 55, "steps_between": 4},
        {"name": "clip10_bg_val", "has_smoke": False,
         "sun": (900.0, (-25.0, -60.0, 0.0), 220.0, (0.52, 0.60, 0.72)),
         "dist_range": (1.5, 4.5), "height_range": (0.45, 0.75), "angle_range": (0.5, 2.0 * math.pi + 0.5),
         "num_frames": 25, "steps_between": 4},
    ]


def main():
    args = parse_args()
    headless = not args.gui
    rng = random.Random(args.seed)

    out_root = Path(args.out_root)
    vid_dir = out_root / "01_videos"
    frame_dir = out_root / "02_frames_raw"
    preview_dir = out_root / "03_dataset" / "preview_boxes"
    for d in (vid_dir, frame_dir, preview_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Isaac Sim 초기화 (단일 GPU + 1280x960 고해상도 렌더링)
    from isaacsim import SimulationApp
    simulation_app = SimulationApp({
        "headless": headless,
        "width": RENDER_W,
        "height": RENDER_H,
        "renderer": "RayTracedLighting",
        "multi_gpu": False,
    })

    import cv2
    import omni.replicator.core as rep
    import omni.timeline
    import omni.usd
    from pxr import Gf, UsdGeom

    # 원본 USD를 먼저 읽기 전용으로 로드해 Hydra RTX 초기화 완료 (절대 저장하지 않음)
    usd_ctx = omni.usd.get_context()
    if os.path.exists(args.usd):
        print(f"[capture] USD 로드: {args.usd}", flush=True)
        usd_ctx.open_stage(args.usd)
        for _ in range(15):
            simulation_app.update()
    else:
        print(f"[capture] 경고: USD 없음({args.usd}), 빈 스테이지 생성", flush=True)
        usd_ctx.new_stage()
        for _ in range(5):
            simulation_app.update()

    # 스테이지 로드 및 RTX 초기화 이후 Flow 확장 활성화 (create_flow_fire.py와 동일 순서)
    print("[capture] Flow 확장 활성화...", flush=True)
    _enable_flow()
    for _ in range(5):
        simulation_app.update()

    stage = usd_ctx.get_stage()
    print("[capture] 숲 배경·조명 구성...", flush=True)
    _setup_lighting_and_forest_props(stage, rng)

    # 촬영용 카메라 생성 (Spot 전방 카메라와 유사한 640x480, ~65 deg HFOV)
    cam_path = "/World/CaptureCamera"
    cam_prim = UsdGeom.Camera.Define(stage, cam_path)
    cam_prim.CreateFocalLengthAttr(28.0)
    cam_prim.CreateHorizontalApertureAttr(36.0)
    cam_prim.CreateVerticalApertureAttr(27.0)
    cam_prim.CreateClippingRangeAttr(Gf.Vec2f(0.1, 100.0))
    hfov_deg = math.degrees(2.0 * math.atan(36.0 / (2.0 * 28.0)))

    rp = rep.create.render_product(cam_path, (RENDER_W, RENDER_H))
    rgb_annot = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb_annot.attach([rp])

    timeline = omni.timeline.get_timeline_interface()
    timeline.play()

    clips = _build_clip_specs(args.mode)
    total_saved = 0

    for spec in clips:
        name = spec["name"]
        print(f"\n[capture] === 클립 시작: {name} (목표 {spec['num_frames']}장) ===")
        _set_lighting_preset(stage, *spec["sun"])

        smoke_path = "/World/EmberSmoke"
        if spec["has_smoke"]:
            _create_smoke_emitter(
                stage,
                simulation_app,
                prim_path=smoke_path,
                xyz=(0.0, 0.0, 0.0),
                radius_m=spec["smoke_radius"],
                smoke_amount=spec["smoke_amount"],
                temperature=spec["temperature"],
                wind_xyz=spec["wind"],
                attenuation=spec["attenuation"],
                layer=1,
                timeline=timeline,
            )
            # 연기가 충분히 길게 피어오를 때까지 워밍업 스텝 (사인파 미세 바람으로 S자 궤적 유도)
            print("[capture] Flow 연기 워밍업 (110 steps)...", flush=True)
            emitter_prim = stage.GetPrimAtPath(f"{smoke_path}/flowEmitterSphere")
            base_wx, base_wy, base_wz = spec["wind"]
            for w_step in range(110):
                if emitter_prim and emitter_prim.IsValid():
                    sway_x = base_wx + 0.55 * math.sin(w_step * 0.16)
                    sway_y = base_wy + 0.45 * math.cos(w_step * 0.13)
                    _set_attr_if_exists(emitter_prim, "velocity", Gf.Vec3f(sway_x, sway_y, 1.20 + base_wz))
                simulation_app.update()
        else:
            if stage.GetPrimAtPath(smoke_path).IsValid():
                was_playing = timeline.is_playing()
                if was_playing:
                    timeline.stop()
                    for _ in range(5):
                        simulation_app.update()
                stage.RemovePrim(smoke_path)
                for _ in range(5):
                    simulation_app.update()
                if was_playing:
                    timeline.play()
            for _ in range(10):
                simulation_app.update()

        clip_frame_dir = frame_dir / name
        clip_frame_dir.mkdir(parents=True, exist_ok=True)
        # 재촬영 시 이전 실행의 잔여 프레임/라벨이 남지 않도록 해당 클립 파일만 정리
        for old_file in clip_frame_dir.iterdir():
            if old_file.is_file() and old_file.suffix.lower() in (".jpg", ".txt"):
                old_file.unlink()

        video_path = vid_dir / f"{name}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(video_path), fourcc, 10.0, (IMG_W, IMG_H))
        if not writer.isOpened():
            writer.release()
            raise RuntimeError(f"VideoWriter 초기화 실패: {video_path}")

        n_frames = spec["num_frames"]
        d_min, d_max = spec["dist_range"]
        h_min, h_max = spec["height_range"]
        a_start, a_end = spec["angle_range"]

        try:
            for idx in range(n_frames):
                t = idx / max(1, n_frames)
                angle = a_start + (a_end - a_start) * t
                dist = d_min + (d_max - d_min) * (0.5 + 0.5 * math.sin(t * math.pi * 2.0))
                cam_h = h_min + (h_max - h_min) * (0.5 + 0.5 * math.cos(t * math.pi * 2.0))

                # 연기 없는 클립은 숲 외곽 쪽도 다양하게 조망
                if spec["has_smoke"]:
                    target_xyz = (rng.uniform(-0.18, 0.18), rng.uniform(-0.18, 0.18), 0.30)
                else:
                    target_xyz = (rng.uniform(-2.0, 2.0), rng.uniform(-2.0, 2.0), 0.35)

                eye_xyz = (
                    target_xyz[0] + dist * math.cos(angle),
                    target_xyz[1] + dist * math.sin(angle),
                    cam_h,
                )
                mat, right, cam_up, fwd = _look_at_matrix(eye_xyz, target_xyz)
                xf = UsdGeom.Xformable(cam_prim)
                xf.ClearXformOpOrder()
                xf.AddTransformOp().Set(Gf.Matrix4d(mat.tolist()))

                # 카메라 이동 후 Flow 시뮬레이션 + 렌더링 안정화 스텝
                for s_idx in range(spec["steps_between"]):
                    if spec["has_smoke"]:
                        emitter_prim = stage.GetPrimAtPath(f"{smoke_path}/flowEmitterSphere")
                        if emitter_prim and emitter_prim.IsValid():
                            phase = 110 + idx * spec["steps_between"] + s_idx
                            base_wx, base_wy, base_wz = spec["wind"]
                            sway_x = base_wx + 0.55 * math.sin(phase * 0.16)
                            sway_y = base_wy + 0.45 * math.cos(phase * 0.13)
                            _set_attr_if_exists(emitter_prim, "velocity", Gf.Vec3f(sway_x, sway_y, 1.20 + base_wz))
                    simulation_app.update()
                    rgba_step = rgb_annot.get_data()
                    if rgba_step is not None and rgba_step.size > 0:
                        bgr_step = cv2.cvtColor(rgba_step[:, :, :3], cv2.COLOR_RGB2BGR)
                        if bgr_step.shape[1] != IMG_W or bgr_step.shape[0] != IMG_H:
                            bgr_step = cv2.resize(bgr_step, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
                        writer.write(bgr_step)

                rgba = rgb_annot.get_data()
                if rgba is None or rgba.size == 0:
                    print(f"[capture] 경고: 빈 프레임 ({name} #{idx})")
                    continue

                bgr = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR)
                if bgr.shape[1] != IMG_W or bgr.shape[0] != IMG_H:
                    bgr = cv2.resize(bgr, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
                img_name = f"{name}_{idx:04d}.jpg"
                img_path = clip_frame_dir / img_name
                if not cv2.imwrite(str(img_path), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
                    raise RuntimeError(f"이미지 저장 실패: {img_path}")

                # 정밀 보정된 3D->2D 투영 기반 일관된 YOLO 자동 라벨 계산
                box = None
                if spec["has_smoke"]:
                    box = _project_smoke_bbox(
                        eye_xyz, right, cam_up, fwd,
                        (0.0, 0.0, 0.0), spec["plume_r"], spec["plume_h"], hfov_deg
                    )
                lbl_path = clip_frame_dir / f"{name}_{idx:04d}.txt"
                if box is not None:
                    lbl_path.write_text(
                        f"{box[0]} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f} {box[4]:.6f}\n",
                        encoding="utf-8",
                    )
                else:
                    lbl_path.write_text("", encoding="utf-8")

                # 프리뷰 이미지 저장 (pilot은 전체, full은 10장마다 1장)
                if args.mode == "pilot" or idx % 10 == 0:
                    vis = _draw_yolo_box(bgr, box)
                    cv2.imwrite(str(preview_dir / img_name), vis)

                total_saved += 1
        finally:
            writer.release()
        print(f"[capture] 완료: {video_path} ({n_frames}장 추출)")

    timeline.stop()
    simulation_app.close()
    print(f"\n[capture] 전체 완료! 총 {total_saved}장 저장됨 -> {out_root}")


if __name__ == "__main__":
    main()
