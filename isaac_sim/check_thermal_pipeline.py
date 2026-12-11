"""열감지 파이프라인 다각도 검증: 고열 물체마다 여러 각도·거리·높이의 임시 카메라로 찍어 semantic → 가상 열화상 → 고열 영역 탐지 → depth 3D 좌표 → 정답 위치·온도 비교.
연동: Replicator rgb / semantic_segmentation / distance_to_image_plane (ROS /camera/rgb·semantic·depth 와 같은 annotator),
  INTERFACE_SPEC 2.2 온도 매핑(배경 18~28°C→강도 20~50, exposed_ember 220~380°C→220~255), B 파트 thermal_sim·hotspot_detector 로직을 흉내.
  THERMAL_MODE="wide"(테스트 전용): 100~900°C→강도 80~255로 넓혀 물체별 온도 차이가 열화상에 보이게 함. semantic 패널도 온도별 색(파랑=저온→빨강=고온).
대상: TARGET_ROOTS 아래 class=exposed_ember 메시 (create_test_objects.py / create_test_cube.py). Flow 불은 semantic·depth에 안 찍혀 대상 불가 (2026-12-11 확인).
출력: OUT_DIR/<대상>_<뷰>.png, OUT_DIR/ALL_<전체뷰>.png (RGB|semantic|열화상 가로 합침), result.json + 콘솔 표·판정.
전체뷰(OVERVIEWS): 맵 전체를 한 장에 담아 모든 대상을 동시에 탐지·매칭. Script Editor 실행 (Play 불필요).
"""
import asyncio
import builtins
import json
import math
import shutil
from pathlib import Path

import numpy as np
import omni.replicator.core as rep
import omni.usd
from pxr import Gf, Usd, UsdGeom

# ---------------- 설정 ----------------
TARGET_ROOTS = ["/World/TestHotObjects", "/World/TestHotCube"]   # 이 prim 자신 또는 자식 중 exposed_ember 라벨 메시를 검사
# 카메라 뷰: (이름, 방위각°, 수평거리 m, 높이 m). 방위각은 대상 기준 월드 방향 (0°=+X 쪽에서, 90°=+Y 쪽에서 바라봄)
VIEWS = [
    ("front_3m",  180, 3.0, 0.5),    # -X 쪽(로봇 스폰 방향)에서 Spot 카메라 높이
    ("left_3m",    90, 3.0, 0.5),
    ("back_3m",     0, 3.0, 0.5),
    ("right_3m",  270, 3.0, 0.5),
    ("near_1.5m", 180, 1.5, 0.5),
    ("far_6m",    225, 6.0, 0.5),
    ("high_2m",   135, 3.0, 2.0),    # 내려다보기
]
# 전체 보기: (이름, 카메라 위치 xyz m, 바라볼 점 xyz m). 20×20m 맵이 다 들어오게 배치 (FOCAL_MM=12 기준 vFOV 약 66°)
OVERVIEWS = [
    ("overview_top",     (0.0, 0.0, 16.0),    (0.0, 0.0, 0.0)),   # 바로 위에서 내려다보기 (화면 위쪽 = +X)
    ("overview_oblique", (-8.0, -8.0, 6.0),   (0.0, 0.0, 0.0)),   # 맵 모서리 쪽 위에서 비스듬히 (대상들이 모인 중앙부 전체)
]
OVERVIEW_MIN_BLOB_PX = 4            # 전체 보기는 물체가 작게 찍혀서 최소 픽셀 기준을 낮춤
OVERVIEW_DEPTH_RANGE_M = (0.15, 40.0)  # 전체 보기 카메라는 15m보다 멀어서 명세 depth 범위(0.15~15m)를 넓힘
LOOK_HEIGHT_M = 0.15                # 대상 바닥에서 이 높이를 바라봄
RES = (640, 480)                    # INTERFACE_SPEC
FOCAL_MM = 12.0                     # 임시값 (hFOV 약 82°, 명세 미정 — setup_sensor_graph.py와 동일)
H_APERTURE_MM = 20.955
CAM_PATH = "/World/ThermalCheckCam"
OUT_DIR = Path("/tmp/fire_digger_thermal_check")
FLOOR_HALF_M = 10.0                 # 맵 밖 카메라는 건너뜀

EMBER_CLASS = "exposed_ember"
EMBER_DEFAULT_TEMP_C = 300.0        # temperature 라벨이 없을 때
# 열화상 온도→강도 매핑. "spec": INTERFACE_SPEC 2.2 그대로 (B thermal_sim_node와 동일, 220~380°C가 강도 220~255에 몰려 차이가 거의 안 보임)
#                       "wide": 테스트 전용 (100~900°C → 80~255, 온도 차이가 INFERNO 색으로 분명히 보임). 명세 변경 아님.
THERMAL_MODE = "wide"
THERMAL_MAPS = {
    "spec": {"temp_c": (220.0, 380.0), "intensity": (220.0, 255.0), "hot_intensity": 200},
    "wide": {"temp_c": (100.0, 900.0), "intensity": (80.0, 255.0), "hot_intensity": 65},
}
TMAP = THERMAL_MAPS[THERMAL_MODE]
HOT_INTENSITY = TMAP["hot_intensity"]   # 열화상 강도 임계값 (배경 최대 50 < 이 값 < ember 최저 강도)
MIN_BLOB_PX = 20                    # 이보다 작은 고열 영역은 노이즈로 무시
DEPTH_RANGE_M = (0.15, 15.0)        # INTERFACE_SPEC depth 유효 범위
PASS_XY_ERR_M = 0.5                 # 3D 위치 오차 합격 기준 (수평). depth는 앞면까지라 물체 반지름만큼은 정상 오차
PASS_TEMP_ERR_C = 10.0              # 온도 오차 합격 기준 (TMAP 온도 범위로 잘린 정답 기준)


# ---------------- 대상 수집 ----------------
def _labels_on(prim):
    """prim에 붙은 semantic 라벨 {instance_name: [labels]} (신·구 API 모두)."""
    try:  # Isaac Sim 5.x: UsdSemantics.LabelsAPI
        from isaacsim.core.utils.semantics import get_labels
        out = get_labels(prim)
        if out:
            return out
    except ImportError:
        pass
    out = {}
    for a in prim.GetAttributes():
        n = a.GetName()
        if n.startswith("semantics:labels:"):                       # Isaac 5 LabelsAPI
            out[n.split(":")[-1]] = [str(x) for x in (a.Get() or [])]
        elif n.startswith("semantic:") and n.endswith(":params:semanticData"):  # 구 SemanticsAPI
            out.setdefault(n.split(":")[1], []).append(str(a.Get()))
    return out


def _collect_targets(stage, mpu):
    targets = []
    for root in TARGET_ROOTS:
        rp = stage.GetPrimAtPath(root)
        if not rp.IsValid():
            continue
        for prim in Usd.PrimRange(rp):
            labs = _labels_on(prim)
            cls = " ".join(labs.get("class", []))
            if EMBER_CLASS not in cls:
                continue
            t = UsdGeom.XformCache().GetLocalToWorldTransform(prim).ExtractTranslation()
            temp = labs.get("temperature", [str(EMBER_DEFAULT_TEMP_C)])[0]
            targets.append({"path": str(prim.GetPath()), "name": prim.GetName(),
                            "xyz": (t[0] * mpu, t[1] * mpu, t[2] * mpu), "temp_c": float(temp)})
    return targets


# ---------------- 열화상·탐지 ----------------
def _labels_of(info, sid):
    lab = info.get(str(sid), info.get(sid, {}))
    return lab if isinstance(lab, dict) else {"class": str(lab)}


def _temp_of(lab):
    if EMBER_CLASS not in str(lab.get("class", "")):
        return None
    try:
        return float(str(lab.get("temperature", "")).split(",")[0])
    except ValueError:
        return EMBER_DEFAULT_TEMP_C


def _temp_to_intensity(temp_c):
    (t0, t1), (i0, i1) = TMAP["temp_c"], TMAP["intensity"]
    return float(np.clip(i0 + (temp_c - t0) / (t1 - t0) * (i1 - i0), i0, i1))


def _intensity_to_temp(i):
    (t0, t1), (i0, i1) = TMAP["temp_c"], TMAP["intensity"]
    return t0 + (i - i0) / (i1 - i0) * (t1 - t0) if i >= i0 else 18 + (i - 20) / 30 * 10


def _temp_color(temp_c):
    """semantic 패널용 온도별 색: TMAP 온도 범위에서 파랑(저온) → 초록 → 빨강(고온)."""
    t0, t1 = TMAP["temp_c"]
    r = float(np.clip((temp_c - t0) / (t1 - t0), 0.0, 1.0))
    pts = [0.0, 0.33, 0.66, 1.0]
    cols = np.array([[40, 80, 255], [0, 220, 120], [255, 220, 0], [255, 20, 0]], np.float32)
    return tuple(int(np.interp(r, pts, cols[:, c])) for c in range(3))


def _inferno(gray):
    pts = np.array([0, 64, 128, 192, 255], np.float32)
    cols = np.array([[0, 0, 4], [87, 16, 110], [188, 55, 84], [249, 142, 9], [252, 255, 164]], np.float32)
    g = gray.astype(np.float32)
    return np.stack([np.interp(g, pts, cols[:, c]) for c in range(3)], -1).astype(np.uint8)


def _blobs(mask):
    try:
        from scipy import ndimage
        lab, n = ndimage.label(mask)
        return [lab == i for i in range(1, n + 1)]
    except ImportError:
        return [mask] if mask.any() else []


def _save_png(path, arr):
    try:
        from PIL import Image
        Image.fromarray(arr).save(path)
    except ImportError:
        np.save(str(path) + ".npy", arr)


def _analyze(ids, info, depth, cam_to_world, mpu, min_px=MIN_BLOB_PX, depth_range=DEPTH_RANGE_M):
    """semantic → 열화상(gray) → blob 탐지 → 월드 좌표. (gray, sem_color, detections) 반환."""
    rng = np.random.default_rng(0)
    gray = (35 + rng.normal(0, 4, ids.shape)).clip(20, 50)
    sem_color = np.zeros((*ids.shape, 3), np.uint8)
    for sid_key in info:
        sid = int(sid_key)
        lab = _labels_of(info, sid)
        m = ids == sid
        temp = _temp_of(lab)
        if temp is not None:
            gray[m] = _temp_to_intensity(temp)
            sem_color[m] = _temp_color(temp)
        elif "ground" in str(lab.get("class", "")):
            sem_color[m] = (90, 90, 90)
        elif "UNLABELLED" in str(lab.get("class", "")):
            sem_color[m] = (40, 40, 40)
    gray = gray.astype(np.uint8)

    W, H = RES
    fx = fy = FOCAL_MM / H_APERTURE_MM * W
    cx, cy = W / 2.0, H / 2.0
    dets = []
    for blob in _blobs(gray >= HOT_INTENSITY):
        n = int(blob.sum())
        if n < min_px:
            continue
        vs, us = np.nonzero(blob)
        dvals = depth[blob]
        dvals = dvals[np.isfinite(dvals) & (dvals >= depth_range[0]) & (dvals <= depth_range[1])]
        if dvals.size == 0:
            continue
        u, v, d = float(us.mean()), float(vs.mean()), float(np.median(dvals))
        pc = Gf.Vec3d((u - cx) / fx * d / mpu, -(v - cy) / fy * d / mpu, -d / mpu)   # USD 카메라: +X 우, +Y 상, -Z 전방
        pw = cam_to_world.Transform(pc)
        dets.append({"px": n, "uv": [round(u, 1), round(v, 1)], "depth_m": round(d, 3),
                     "xyz": (pw[0] * mpu, pw[1] * mpu, pw[2] * mpu),
                     "max_temp_c": round(_intensity_to_temp(int(gray[blob].max())), 1)})
    return gray, sem_color, dets


# ---------------- 카메라 ----------------
def _cam_pose(tgt, az_deg, dist, height, u):
    tx, ty, _ = tgt["xyz"]
    a = math.radians(az_deg)
    ex, ey = tx + dist * math.cos(a), ty + dist * math.sin(a)
    eye = Gf.Vec3d(ex * u, ey * u, height * u)
    look = Gf.Vec3d(tx * u, ty * u, LOOK_HEIGHT_M * u)
    return (ex, ey), Gf.Matrix4d().SetLookAt(eye, look, Gf.Vec3d(0, 0, 1)).GetInverse()


async def run():
    stage = omni.usd.get_context().get_stage()
    mpu = UsdGeom.GetStageMetersPerUnit(stage)
    u = 1.0 / mpu
    targets = _collect_targets(stage, mpu)
    if not targets:
        print(f"[thermal] 대상 없음: {TARGET_ROOTS} 아래 {EMBER_CLASS} 라벨 메시 없음 → create_test_objects.py 먼저 실행")
        return
    print(f"[thermal] 대상 {len(targets)}개 × 뷰 {len(VIEWS)}개 검사 시작 "
          f"(THERMAL_MODE={THERMAL_MODE}: {TMAP['temp_c'][0]:.0f}~{TMAP['temp_c'][1]:.0f}°C → 강도 "
          f"{TMAP['intensity'][0]:.0f}~{TMAP['intensity'][1]:.0f})")
    for t in targets:
        print(f"[thermal]   {t['name']:<10} {t['temp_c']:.0f}°C  semantic색 RGB{_temp_color(t['temp_c'])}")

    if stage.GetPrimAtPath(CAM_PATH).IsValid():
        stage.RemovePrim(CAM_PATH)
    cam = UsdGeom.Camera.Define(stage, CAM_PATH)
    cam.CreateFocalLengthAttr(FOCAL_MM)
    cam.CreateHorizontalApertureAttr(H_APERTURE_MM)
    cam.CreateVerticalApertureAttr(H_APERTURE_MM * RES[1] / RES[0])
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.05 * u, 100.0 * u))
    xop = cam.AddTransformOp()

    shutil.rmtree(OUT_DIR, ignore_errors=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rp = rep.create.render_product(CAM_PATH, RES)
    annots = {
        "rgb": rep.AnnotatorRegistry.get_annotator("rgb"),
        "sem": rep.AnnotatorRegistry.get_annotator("semantic_segmentation", init_params={"colorize": False}),
        "depth": rep.AnnotatorRegistry.get_annotator("distance_to_image_plane"),
    }
    for a in annots.values():
        a.attach(rp)

    rows, overview_rows = [], []
    try:
        for tgt in targets:
            gt_temp = min(max(tgt["temp_c"], TMAP["temp_c"][0]), TMAP["temp_c"][1])   # 매핑 범위로 잘린 정답
            for vname, az, dist, h in VIEWS:
                (ex, ey), cam_to_world = _cam_pose(tgt, az, dist, h, u)
                row = {"target": tgt["name"], "view": vname, "cam_xy": [round(ex, 2), round(ey, 2)]}
                if max(abs(ex), abs(ey)) > FLOOR_HALF_M:
                    row.update(status="SKIP", reason="카메라가 맵 밖")
                    rows.append(row)
                    continue
                xop.Set(cam_to_world)
                for _ in range(3):                          # 카메라 이동 후 렌더 안정화
                    await rep.orchestrator.step_async(rt_subframes=4)
                rgb = annots["rgb"].get_data()[:, :, :3]
                sem = annots["sem"].get_data()
                depth = np.asarray(annots["depth"].get_data(), np.float32) * mpu
                ids = sem["data"].astype(np.int32)
                gray, sem_color, dets = _analyze(ids, sem["info"]["idToLabels"], depth, cam_to_world, mpu)

                # 이 뷰의 주 대상과 가장 가까운 탐지를 매칭
                tx, ty, _ = tgt["xyz"]
                best = min(dets, key=lambda d: math.hypot(d["xyz"][0] - tx, d["xyz"][1] - ty), default=None)
                if best is None:
                    row.update(status="FAIL", reason="고열 영역 없음", n_det=0)
                else:
                    err = math.hypot(best["xyz"][0] - tx, best["xyz"][1] - ty)
                    terr = abs(best["max_temp_c"] - gt_temp)
                    ok = err < PASS_XY_ERR_M and terr <= PASS_TEMP_ERR_C
                    row.update(status="PASS" if ok else "FAIL", n_det=len(dets), px=best["px"],
                               xy_err_m=round(err, 3), temp_c=best["max_temp_c"], temp_err_c=round(terr, 1),
                               depth_m=best["depth_m"], xyz_m=[round(v, 3) for v in best["xyz"]],
                               reason="" if ok else ("위치 오차" if err >= PASS_XY_ERR_M else "온도 오차"))
                rows.append(row)
                _save_png(OUT_DIR / f"{tgt['name']}_{vname}.png",
                          np.concatenate([rgb, sem_color, _inferno(gray)], axis=1))
        # 전체 보기: 한 장에서 모든 대상을 찾아 각 대상의 가장 가까운 탐지와 매칭
        for vname, eye_m, look_m in OVERVIEWS:
            eye = Gf.Vec3d(*(v * u for v in eye_m))
            look = Gf.Vec3d(*(v * u for v in look_m))
            vertical = abs(eye_m[0] - look_m[0]) < 1e-6 and abs(eye_m[1] - look_m[1]) < 1e-6
            up = Gf.Vec3d(1, 0, 0) if vertical else Gf.Vec3d(0, 0, 1)   # 수직 하향이면 Z-up 사용 불가
            cam_to_world = Gf.Matrix4d().SetLookAt(eye, look, up).GetInverse()
            xop.Set(cam_to_world)
            for _ in range(3):
                await rep.orchestrator.step_async(rt_subframes=4)
            rgb = annots["rgb"].get_data()[:, :, :3]
            sem = annots["sem"].get_data()
            depth = np.asarray(annots["depth"].get_data(), np.float32) * mpu
            gray, sem_color, dets = _analyze(sem["data"].astype(np.int32), sem["info"]["idToLabels"],
                                             depth, cam_to_world, mpu, OVERVIEW_MIN_BLOB_PX, OVERVIEW_DEPTH_RANGE_M)
            found = []
            for tgt in targets:
                tx, ty, _ = tgt["xyz"]
                best = min(dets, key=lambda d: math.hypot(d["xyz"][0] - tx, d["xyz"][1] - ty), default=None)
                err = math.hypot(best["xyz"][0] - tx, best["xyz"][1] - ty) if best else None
                ok = err is not None and err < PASS_XY_ERR_M
                found.append({"target": tgt["name"], "found": ok,
                              "xy_err_m": round(err, 3) if err is not None else None,
                              "temp_c": best["max_temp_c"] if best else None, "px": best["px"] if best else 0})
            n_found = sum(f["found"] for f in found)
            missed = [f["target"] for f in found if not f["found"]]
            overview_rows.append({"target": "ALL", "view": vname, "n_det": len(dets),
                                  "status": "PASS" if n_found == len(targets) else "FAIL",
                                  "found": f"{n_found}/{len(targets)}", "detail": found,
                                  "reason": "" if not missed else f"못 찾음: {', '.join(missed)}"})
            _save_png(OUT_DIR / f"ALL_{vname}.png", np.concatenate([rgb, sem_color, _inferno(gray)], axis=1))
    finally:
        for a in annots.values():
            a.detach()
        rp.destroy()
        if stage.GetPrimAtPath(CAM_PATH).IsValid():
            stage.RemovePrim(CAM_PATH)

    done = [r for r in rows if r["status"] != "SKIP"]
    done += overview_rows
    n_pass = sum(r["status"] == "PASS" for r in done)
    result = {"thermal_mode": THERMAL_MODE, "thermal_map": TMAP,
              "targets": [{k: v for k, v in t.items()} for t in targets],
              "views": VIEWS, "rows": rows, "overviews": overview_rows, "pass": n_pass, "total": len(done),
              "all_pass": n_pass == len(done) and len(done) > 0}
    (OUT_DIR / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))

    print(f"[thermal] {'대상':<10} {'뷰':<10} {'결과':<5} {'위치오차m':>8} {'온도°C':>7} {'거리m':>6} {'px':>6}  비고")
    for r in rows:
        print(f"[thermal] {r['target']:<10} {r['view']:<10} {r['status']:<5} "
              f"{r.get('xy_err_m', '-'):>8} {r.get('temp_c', '-'):>7} {r.get('depth_m', '-'):>6} {r.get('px', '-'):>6}  {r.get('reason', '')}")
    for r in overview_rows:
        print(f"[thermal] 전체보기 {r['view']:<17} {r['status']:<5} 찾음 {r['found']} (탐지 {r['n_det']}개)  {r['reason']}")
        for f in r["detail"]:
            print(f"[thermal]     {f['target']:<10} {'O' if f['found'] else 'X'}  오차 {f['xy_err_m']}m  온도 {f['temp_c']}°C  {f['px']}px")
    print(f"[thermal] 사진 저장 위치: {OUT_DIR}/  (대상별 {len(rows)}장 + 전체보기 {len(overview_rows)}장, result.json)")
    print(f"[thermal] 판정: {n_pass}/{len(done)} PASS ({'전체 통과' if result['all_pass'] else '실패 있음'}) — 저장 {OUT_DIR}/")


async def _run_once():
    # 실행 중에 또 Run 하면 두 작업이 같은 카메라·annotator를 지워 서로 깨짐 → 하나만 허용
    if getattr(builtins, "_fire_digger_thermal_running", False):
        print("[thermal] 이미 검사 중 — 끝날 때(판정 출력)까지 기다린 뒤 다시 실행하세요.")
        return
    builtins._fire_digger_thermal_running = True
    try:
        await run()
    finally:
        builtins._fire_digger_thermal_running = False


asyncio.ensure_future(_run_once())
