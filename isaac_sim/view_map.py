"""
view_map.py — 산비탈 맵을 Isaac Sim에 띄워서 눈으로 확인하기 (시각화 전용)

필요 파일: 같은 폴더에 random_world.py

사용법 1) Isaac Sim GUI의 Script Editor (Window > Script Editor)에 아래 3줄 붙여넣고 Run
    import sys; sys.path.append("/home/<you>/ember_project")      # 두 파일이 있는 폴더
    import importlib, view_map; importlib.reload(view_map)
    view_map.show(seed=0)                                          # 시드만 바꿔서 다시 Run 하면 새 맵

사용법 2) Isaac Sim 없이 USD 파일로 저장 (usd-core 필요: pip install usd-core)
    python3 view_map.py --seed 0 --out map_seed0.usda
    -> Isaac Sim에서 File > Open 으로 열기

- 순수 pxr(USD) API만 사용 → Isaac Sim 버전과 무관하게 동작하도록 작성
- 오브젝트는 단순 도형(원기둥·구·캡슐)으로 표시. 나중에 실제 에셋으로 교체
- 잔불에는 커스텀 속성 thermal:temperature 를 넣어 둠 (시맨틱 라벨은 버전별 API라 여기선 생략)
"""
import sys
import importlib
import numpy as np
from pxr import Usd, UsdGeom, UsdLux, UsdPhysics, Sdf, Gf, Vt

import random_world as rw
importlib.reload(rw)

ROOT = "/World/EmberMap"

COL = {
    "ash": (0.24, 0.22, 0.20), "litter": (0.45, 0.33, 0.20),
    "trunk": (0.18, 0.14, 0.11), "char": (0.06, 0.05, 0.05),
    "rock": (0.50, 0.49, 0.47), "log": (0.12, 0.10, 0.09), "stump": (0.20, 0.15, 0.11),
    "ember": (1.0, 0.45, 0.10), "start": (0.95, 0.72, 0.19),
}


def _color(prim_geom, rgb):
    prim_geom.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*rgb)]))


def _xform(prim, t, rot=(0, 0, 0), scale=(1, 1, 1)):
    xf = UsdGeom.XformCommonAPI(prim)
    xf.SetTranslate(Gf.Vec3d(*map(float, t)))
    xf.SetRotate(Gf.Vec3f(*map(float, rot)))
    xf.SetScale(Gf.Vec3f(*map(float, scale)))


def _terrain(stage, Z):
    n = Z.shape[0]
    xs = np.arange(n) * rw.RES
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1).astype(np.float32)
    idx = np.arange(n * n).reshape(n, n)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    faces = np.stack([a, b, c, a, c, d], 1).reshape(-1)
    mesh = UsdGeom.Mesh.Define(stage, f"{ROOT}/Terrain")
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * (len(faces) // 3)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(faces.tolist()))
    mesh.CreateSubdivisionSchemeAttr("none")
    # 정점 색: 오목한 곳(기준 경사면보다 낮은 곳)은 낙엽색, 나머지는 재색
    rel = Z - np.tan(np.radians(14.4)) * Y
    rel = rel - np.median(rel)
    leaf = np.clip((-rel - 0.05) * 4, 0, 1).ravel()
    ash, lit = np.array(COL["ash"]), np.array(COL["litter"])
    cols = (ash[None] * (1 - leaf[:, None]) + lit[None] * leaf[:, None]).astype(np.float32)
    pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex)
    pv.Set(Vt.Vec3fArray.FromNumpy(cols))
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())                       # 나중에 로봇을 올릴 때 바로 쓰도록
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("none")
    return mesh


def _tree(stage, i, x, y, z):
    base = f"{ROOT}/Trees/tree_{i}"
    UsdGeom.Xform.Define(stage, base)
    t = UsdGeom.Cylinder.Define(stage, f"{base}/trunk"); t.CreateRadiusAttr(0.15); t.CreateHeightAttr(6.0); _color(t, COL["trunk"])
    _xform(t.GetPrim(), (x, y, z + 3.0 - 0.05))
    ch = UsdGeom.Cylinder.Define(stage, f"{base}/char"); ch.CreateRadiusAttr(0.16); ch.CreateHeightAttr(2.0); _color(ch, COL["char"])
    _xform(ch.GetPrim(), (x, y, z + 1.0 - 0.05))
    for k, (h, ang) in enumerate([(4.4, 40), (3.8, -130)]):      # 탄 가지 2개
        br = UsdGeom.Cylinder.Define(stage, f"{base}/branch_{k}"); br.CreateRadiusAttr(0.05); br.CreateHeightAttr(1.4); _color(br, COL["trunk"])
        _xform(br.GetPrim(), (x, y, z + h), rot=(45, 0, ang))


def _rock(stage, i, x, y, z, yaw, tilt):
    s = UsdGeom.Sphere.Define(stage, f"{ROOT}/Rocks/rock_{i}"); s.CreateRadiusAttr(1.0); _color(s, COL["rock"])
    _xform(s.GetPrim(), (x, y, z), rot=(tilt[0], tilt[1], np.degrees(yaw)), scale=(0.6, 0.45, 0.3))


def _log(stage, i, x, y, z, yaw, tilt):
    c = UsdGeom.Capsule.Define(stage, f"{ROOT}/Logs/log_{i}"); c.CreateRadiusAttr(0.15); c.CreateHeightAttr(2.7); c.CreateAxisAttr("X")
    _color(c, COL["log"])
    _xform(c.GetPrim(), (x, y, z + 0.12), rot=(tilt[0], tilt[1], np.degrees(yaw)))


def _stump(stage, i, x, y, z):
    c = UsdGeom.Cylinder.Define(stage, f"{ROOT}/Stumps/stump_{i}"); c.CreateRadiusAttr(0.25); c.CreateHeightAttr(0.5); _color(c, COL["stump"])
    _xform(c.GetPrim(), (x, y, z + 0.2))


def _ember(stage, i, x, y, z, rng):
    s = UsdGeom.Sphere.Define(stage, f"{ROOT}/Embers/ember_{i}"); s.CreateRadiusAttr(0.18); _color(s, COL["ember"])
    _xform(s.GetPrim(), (x, y, z), scale=(1.0, 1.0, 0.4))
    a = s.GetPrim().CreateAttribute("thermal:temperature", Sdf.ValueTypeNames.Float)
    a.Set(float(rng.uniform(450, 700)))          # 훈소 온도 범위 (°C)
    s.GetPrim().CreateAttribute("ember:type", Sdf.ValueTypeNames.String).Set("exposed_ember")


def build(stage, seed=0):
    """stage 위에 seed 맵을 (재)생성. 경사 통계와 배치 결과를 반환"""
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    if not stage.GetPrimAtPath("/World").IsValid():
        UsdGeom.Xform.Define(stage, "/World")
    if stage.GetPrimAtPath(ROOT).IsValid():
        stage.RemovePrim(ROOT)
    UsdGeom.Xform.Define(stage, ROOT)
    for g in ("Trees", "Rocks", "Logs", "Stumps", "Embers"):
        UsdGeom.Xform.Define(stage, f"{ROOT}/{g}")

    Z, X, Y, _ = rw.make_terrain(seed)
    mean, mx = rw.slope_stats(Z)
    _terrain(stage, Z)

    rng = np.random.default_rng(seed + 30_000)
    cnt = {}
    for kind, x, y, r, yaw in rw.place_objects(seed):
        i = cnt.get(kind, 0); cnt[kind] = i + 1
        z = rw.height_at(Z, x, y)
        tilt = rw.surface_tilt_deg(Z, x, y, yaw)
        if kind == "tree":
            _tree(stage, i, x, y, z)
        elif kind == "rock":
            _rock(stage, i, x, y, z, yaw, tilt)
        elif kind == "log":
            _log(stage, i, x, y, z, yaw, tilt)
        elif kind == "stump":
            _stump(stage, i, x, y, z)
        elif kind == "ember":
            _ember(stage, i, x, y, z + 0.02, rng)

    # Spot 시작 위치 표시 (노란 원판)
    st = UsdGeom.Cylinder.Define(stage, f"{ROOT}/SpotStart"); st.CreateRadiusAttr(0.4); st.CreateHeightAttr(0.05); _color(st, COL["start"])
    _xform(st.GetPrim(), (2.0, 2.0, rw.height_at(Z, 2.0, 2.0) + 0.03))

    # 조명 (이미 있으면 덮어씀)
    sun = UsdLux.DistantLight.Define(stage, f"{ROOT}/Sun")
    sun.CreateIntensityAttr(3000.0); sun.CreateAngleAttr(1.0)
    _xform(sun.GetPrim(), (0, 0, 0), rot=(-45, 0, -35))
    dome = UsdLux.DomeLight.Define(stage, f"{ROOT}/Sky"); dome.CreateIntensityAttr(600.0)

    info = {"seed": seed, "slope_mean": round(float(mean), 2), "slope_max": round(float(mx), 2),
            "relief_m": round(float(np.ptp(Z - np.tan(np.radians(14.4)) * Y)), 2), "objects": cnt}
    print(f"[view_map] {info}")
    return info


def show(seed=0):
    """Isaac Sim Script Editor에서 호출: 현재 열린 stage에 맵 생성"""
    import omni.usd
    stage = omni.usd.get_context().get_stage()
    return build(stage, seed)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or f"map_seed{a.seed}.usda"
    stage = Usd.Stage.CreateNew(out)
    build(stage, a.seed)
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    stage.GetRootLayer().Save()
    print(f"saved -> {out}")
