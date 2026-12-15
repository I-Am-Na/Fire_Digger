"""기존 Smooth 맵에서 높이 차를 줄이고 잔불 접근면과 돌 노출 높이를 조절한다.
v2-low는 기존 지형 V2에서 경사와 돌·통나무·낙엽 단차를 추가로 낮추고 그루터기를 유지한다.
전체 USD와 보행 전용 USD를 분리하고 두 장면의 충돌·센서·스폰 데이터를 생성한다.
Isaac 앱 없이 USD 라이브러리로 실행하며 기존 맵과 기존 출력은 덮어쓰지 않는다.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import tempfile

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy import ndimage
from scipy.spatial import ConvexHull

import create_postfire_world as base

LOW = os.environ.get("FIRE_DIGGER_SMOOTH_VERSION") == "v2-low"
SOURCE = Path(__file__).resolve().parent / ("postfire_world_refined_smooth_v2" if LOW else "postfire_world_refined_smooth")
DEST = SOURCE.with_name(SOURCE.name + ("_low" if LOW else "_v2"))
SOURCE_USD = "Spot_STEP2_refined_smooth_v2.usdc" if LOW else "Spot_STEP2_refined_smooth.usdc"
FULL = "Spot_STEP2_refined_smooth_v2_low.usdc" if LOW else "Spot_STEP2_refined_smooth_v2.usdc"
STEP = .025
AXIS = np.linspace(-10., 10., 801)
Y, X = np.ogrid[-10:10:801j, -10:10:801j]
ROCK_TOP = [.065, .060, .095, .080, .090, .145, .135, .125]


if LOW:
    ROCK_TOP = [min(.11, z) for z in ROCK_TOP]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(name):
    return json.loads((SOURCE / name).read_text())


def save(file, data):
    file.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def hashes():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in SOURCE.iterdir() if p.is_file()}


def height(h, x, y):
    u, v = np.clip((np.asarray([x, y], float) + 10) / STEP, 0, 800)
    i, j = np.minimum([u, v], 799).astype(int)
    u, v = u-i, v-j
    return (h[j, i]*(1-np.maximum(u, v)) + h[j+1, i+1]*np.minimum(u, v)
            + h[j, i+1]*np.maximum(0, u-v) + h[j+1, i]*np.maximum(0, v-u))


def terrain(old, embers):
    if LOW:
        # V2가 이미 잔불 주변을 평활화했으므로 전체 기복만 한 번 더 낮춘다.
        return (old * .78).astype(np.float32)
    h = old.astype(float)*.75
    for e in embers:
        x, y = e["x"], e["y"]
        weight = .45*np.exp(-((X-x)**2 + (Y-y)**2)/(2*1.6**2))
        h += (height(h, x, y)-h)*weight
    # 완화 영역 경계에서 새로 생기는 급경사를 국소적으로 부드럽게 잇는다.
    for _ in range(3):
        slope = np.hypot(*np.gradient(h, STEP))
        blend = ndimage.gaussian_filter(np.clip((slope-.265)/.06, 0, 1), 10)
        h += blend*(ndimage.gaussian_filter(h, 21)-h)
    h = (h-h.min())*(.75*np.ptp(old)/np.ptp(h)) + .75*old.min()
    return h.astype(np.float32)


def set_points(prim, v):
    mesh = UsdGeom.Mesh(prim)
    mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(v, np.float32)))
    mesh.GetExtentAttr().Set([Gf.Vec3f(*p.tolist()) for p in (v.min(0), v.max(0))])


def colliders(obj):
    return [p for p in Usd.PrimRange(obj) if p.HasAPI(UsdPhysics.CollisionAPI)]


def exposure(obj, h):
    prim, = colliders(obj)
    v, _ = base._world_collider(prim, UsdGeom.XformCache(), 1.)
    dz = v[:, 2]-height(h, v[:, 0], v[:, 1])
    return float(dz.min()), float(dz.max())


def upper_step(obj, h):
    """삼각형을 수평 지름 2.5 cm 이하로 나눠 내부의 지면 굴곡까지 보수적으로 검사한다."""
    prim, = colliders(obj)
    v, f = base._world_collider(prim, UsdGeom.XformCache(), 1.)
    triangles = v[f].astype(float)
    top = -np.inf
    while len(triangles):
        edges = triangles[:, :, :2] - np.roll(triangles[:, :, :2], 1, axis=1)
        split = np.max(np.sum(edges**2, axis=2), axis=1) > STEP**2
        if (~split).any():
            x, y, z = triangles[~split].reshape(-1, 3).T
            top = max(top, float((z-height(h, x, y)).max()))
        if not split.any():
            break
        a, b, c = triangles[split].transpose(1, 0, 2)
        ab, bc, ca = (a+b)/2, (b+c)/2, (c+a)/2
        triangles = np.concatenate([np.stack(t, axis=1) for t in
                                    ((a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca))])
    # 바닥 삼각형 최대 경사 15도 미만. 가장 높은 꼭짓점에서 지름만큼 더 낮아질 수 있다.
    return top + STEP * math.tan(math.radians(15))


def position(stage, old, h, gt):
    root = stage.GetPrimAtPath(base.ROOT)
    mesh = root.GetChild("Terrain")
    points = np.array(mesh.GetAttribute("points").Get())
    np.testing.assert_array_equal(points[:, 2], old.T.ravel())
    points[:, 2] = h.T.ravel()
    set_points(mesh, points)
    gy, gx = np.gradient(h, STEP)
    normals = np.stack((-gx.T, -gy.T, np.ones_like(h)), axis=-1).reshape(-1, 3)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    mesh.GetAttribute("normals").Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(normals)))
    stage.RemovePrim(base.ROOT+"/Section")
    mats = {k: UsdShade.Material.Get(stage, base.ROOT+"/Looks/"+k) for k in ("topsoil", "soil", "bedrock")}
    base._build_section(stage, random.Random(gt["seed"]), AXIS, h, 1., mats)
    for group in ("Embers", "Rocks", "Logs", "Stumps"):
        for i, rec in enumerate(gt[group.lower()]):
            obj = root.GetChild(group).GetChild(rec["id"])
            attr = obj.GetAttribute("xformOp:translate")
            x, y, z = attr.Get()
            z += height(h, x, y)-height(old, x, y)
            if group in ("Embers", "Rocks"):
                rx = (height(h, x, y+.3)-height(h, x, y-.3))/.6
                ry = (height(h, x-.3, y)-height(h, x+.3, y))/.6
                op = obj.GetAttribute("xformOp:rotateXYZ")
                op.Set(Gf.Vec3f(math.degrees(math.atan(rx)), math.degrees(math.atan(ry)), 0))
            if group == "Embers":
                z = height(h, x, y)
                rec["z"] = round(z+rec["thickness_m"]/2, 6)
            elif group == "Rocks":
                z = attr.Get()[2]+ROCK_TOP[i]-exposure(obj, h)[1]
                rec.update(exposed_m=ROCK_TOP[i], embedded=True)
            elif group == "Logs":
                yaw = math.radians(obj.GetAttribute("xformOp:rotateZ").Get())
                length = rec["length_m"]
                dx, dy = length*.5*math.cos(yaw), length*.5*math.sin(yaw)
                a, b = height(h, x-dx, y-dy), height(h, x+dx, y+dy)
                obj.GetChild("Axis").GetAttribute("xformOp:rotateY").Set(-math.degrees(math.atan2(b-a, length)))
                z = (a+b)/2 + .7*rec["radius_m"]
            attr.Set(Gf.Vec3d(x, y, float(z)))
            if group == "Logs":
                low, high = exposure(obj, h)
                sink = max(0., low + .01, high - .18 if LOW else 0.)
                if sink:
                    attr.Set(Gf.Vec3d(x, y, float(z-sink)))
                if LOW:
                    rec["exposed_m"] = round(high-sink, 6)
    for rec in gt["smoke"]:
        rec["z_base"] = round(height(h, rec["x"], rec["y"]), 6)
    for obj in root.GetChild("Litter").GetChildren():
        pile = next(r for r in gt["litter"] if r["id"] == obj.GetName())
        reduction = max(0., pile["height_m"] - .12) if LOW else 0.
        pile["height_m"] -= reduction
        for p in obj.GetChildren():
            if p.IsA(UsdGeom.Mesh):
                v = np.array(p.GetAttribute("points").Get())
                v[:, 2] += height(h, *v[:, :2].T)-height(old, *v[:, :2].T)
                if reduction:
                    xy = v[:, :2] - [pile["x"], pile["y"]]
                    if p.GetName() == "Leaves":
                        # 잎 하나를 같은 양만큼 이동해 각 잎의 크기와 기울기를 유지한다.
                        xy = np.repeat(xy.reshape(-1, 4, 2).mean(axis=1), 4, axis=0)
                    r2 = np.sum(xy**2, axis=1) / pile["radius_m"]**2
                    v[:, 2] -= reduction * np.maximum(0., 1.-r2)
                set_points(p, v)
    ranges = {o.GetName(): exposure(o, h) for g in ("Rocks", "Logs", "Stumps", "Litter")
              for o in root.GetChild(g).GetChildren()}
    require(all(lo < 0 < hi for lo, hi in ranges.values()), f"장애물 접지 오류 {ranges}")
    np.testing.assert_allclose([ranges[r["id"]][1] for r in gt["rocks"]], ROCK_TOP, atol=1e-5)
    return ranges


def combined(stage, out, desc, groups):
    # 기존 재질과 PhysX 낙엽 접촉 설정은 보존하고 삼각형만 교체한다.
    src = SOURCE / desc["file"]
    dest = out / src.name
    shutil.copyfile(src, dest)
    layer = Usd.Stage.Open(str(dest))
    mesh = UsdGeom.Mesh.Get(layer, desc["prim_path"])
    root = stage.GetPrimAtPath(base.ROOT)
    vertices, triangles, parts = [], [], {}
    n = 0
    cache = UsdGeom.XformCache()
    for group in groups:
        prims = colliders(root.GetChild(group))
        parts[group.lower()] = len(prims)
        for prim in prims:
            if group == "Terrain":
                v = np.asarray(prim.GetAttribute("points").Get())
                f = np.asarray(prim.GetAttribute("faceVertexIndices").Get()).reshape(-1, 3)
            else:
                v, f = base._world_collider(prim, cache, 1.)
            vertices.append(v)
            triangles.append(f+n)
            n += len(v)
    v = np.concatenate(vertices)
    f = np.concatenate(triangles).astype(np.int32)
    set_points(mesh.GetPrim(), v)
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(f.ravel()))
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(f), 3, np.int32)))
    layer.GetRootLayer().Save()
    desc.update(vertices=len(v), triangles=len(f), parts=parts, bounds_m=[v.min(0).tolist(), v.max(0).tolist()])


def access(h, obstacles, gt, spawns):
    # 물체별 실제 충돌체의 수평 볼록 껍질을 사용해 폭 1.5 m 통로를 보수적으로 검사한다.
    blocked = np.zeros_like(h, bool)
    for key, tri in obstacles.items():
        if key.startswith("Litter"):
            continue
        poly = tri.reshape(-1, 2)
        x0, y0 = np.searchsorted(AXIS, poly.min(0))
        x1, y1 = np.searchsorted(AXIS, poly.max(0), side="right")
        box = blocked[y0:y1, x0:x1]
        inside = np.ones_like(box)
        for a, b, c in ConvexHull(poly).equations:
            inside &= a*AXIS[x0:x1]+b*AXIS[y0:y1, None]+c <= 0
        box |= inside
    clear = np.minimum(10-np.maximum(abs(X), abs(Y)), ndimage.distance_transform_edt(~blocked)*STEP-.04)
    grad = np.degrees(np.arctan(np.hypot(*np.gradient(h, STEP))))
    u, v = np.ogrid[-16:17, -16:17]
    local = ndimage.maximum_filter(grad, footprint=u*u+v*v <= 16**2)
    labels, _ = ndimage.label((clear >= .75) & (local <= 15))
    x, y, _ = gt["spawn_xyz"]
    code = labels[round((y+10)/STEP), round((x+10)/STEP)]
    require(code > 0, "출발점 통로 없음")
    approach = {}
    for e in gt["embers"]:
        d = np.hypot(X-e["x"], Y-e["y"])
        ok = (labels == code) & (d >= .70) & (d <= .85)
        require(ok.any(), f"잔불 접근 통로 없음 {e['id']}")
        i, j = np.unravel_index(np.argmin(np.where(ok, local, np.inf)), local.shape)
        approach[e["id"]] = dict(x=AXIS[j], y=AXIS[i], max_slope_deg=float(local[i, j]))
    valid = (clear >= .75) & (np.maximum(abs(X), abs(Y)) <= 9.)
    for pile in gt["litter"]:
        valid &= np.hypot(X-pile["x"], Y-pile["y"]) > pile["radius_m"]+.75
    spawns["candidate_area_frac"] = round(float(valid.mean()), 4)
    return dict(ok=True, method="static_corridor", width_m=1.5, slope_limit_deg=15.,
                slope_radius_m=.4, unreachable_embers=[], approach=approach)


def build(out):
    before = hashes()
    old = np.load(SOURCE/"terrain_height.npy")
    gt, spawns, meta = (read(k+".json") for k in ("world_gt", "spawn_points", "terrain_meta"))
    h = terrain(old, gt["embers"])
    dy, dx = np.diff(h, axis=0), np.diff(h, axis=1)
    slopes = np.degrees(np.arctan(np.stack([np.hypot(dx[:-1], dy[:, 1:]), np.hypot(dx[1:], dy[:, :-1])])/STEP))
    require(np.isfinite(slopes).all() and slopes.max() < (15 if LOW else 19) and np.isclose(np.ptp(h)/np.ptp(old), .78 if LOW else .75),
            f"경사 또는 기복 오류 {slopes.max()}")
    shutil.copyfile(SOURCE/SOURCE_USD, out/FULL)
    stage = Usd.Stage.Open(str(out/FULL))
    for path in ("/World/Check/Wire", "/World/Check/Cameras", "/World/Check/Spawns", "/Render"):
        stage.RemovePrim(path)
    ranges = position(stage, old, h, gt)
    bounds = {}
    if LOW:
        for group, limit in (("Logs", .20), ("Rocks", .13), ("Litter", .15)):
            for obj in stage.GetPrimAtPath(base.ROOT + "/" + group).GetChildren():
                bound = upper_step(obj, h)
                require(bound <= limit, f"{obj.GetName()} 단차 상한 {bound:.3f} m 초과")
                bounds[obj.GetName()] = bound
    stage.GetRootLayer().Save()
    obstacles = base._spawn_obstacles(stage)
    pts = spawns["points"]
    kept, checks = base._filter_spawns(pts, obstacles)
    require(len(kept) == len(pts) == 78, f"스폰 간격 부족 {[r for r in checks if r['margin_m'] <= 0]}")
    gradient = np.degrees(np.arctan(np.hypot(*np.gradient(h, STEP))))
    for p in pts:
        i, j = (round((p[k]+10)/STEP) for k in ("y", "x"))
        p.update(z=round(float(h[i, j]), 6), max_slope_deg=round(float(gradient[i-20:i+21, j-20:j+21].max()), 2))
    first = pts[0]
    gt["spawn_xyz"] = [first[k] for k in ("x", "y", "z")]
    i, j = (round((first[k]+10)/STEP) for k in ("y", "x"))
    meta.update(source=SOURCE.name+"/terrain_height.npy", height_range_m=[float(h.min()), float(h.max())],
                section_base_z=float(h.min())-2.5, slope_mean_deg=float(slopes.mean()), slope_max_deg=float(slopes.max()),
                spawn_xyz=gt["spawn_xyz"], spawn_max_slope_1m_deg=float(gradient[i-40:i+41, j-40:j+41].max()))
    meta["traversability"] = access(h, obstacles, gt, spawns)
    meta["spawn_points"]["candidate_area_frac"] = spawns["candidate_area_frac"]
    combined(stage, out, meta["collision_mesh"], ("Terrain", "Rocks", "Logs", "Stumps"))
    combined(stage, out, meta["litter_collision"], ("Litter",))
    np.save(out/"terrain_height.npy", h)
    save(out/"terrain_meta.json", meta)
    save(out/"spawn_points.json", spawns)
    save(out/"world_gt.json", gt)
    save(out/"embers_gt.json", dict(read("embers_gt.json"), embers=gt["embers"]))
    walk = out/"walk"
    walk.mkdir()
    for file in ("terrain_height.npy", "spawn_points.json", "embers_gt.json", "litter_collision.usd"):
        shutil.copyfile(out/file, walk/file)
    combined(stage, walk, meta["collision_mesh"], ("Terrain", "Rocks"))
    meta["traversability"]["method"] = "conservative_full_map_corridor"
    meta["variant"] = "walk"
    save(walk/"terrain_meta.json", meta)
    save(walk/"world_gt.json", dict(gt, logs=[], stumps=[]))
    require(before == hashes(), "원본 파일 변경 감지")
    save(out/"v2_check.json", dict(source_sha256=before, height_ratio=float(np.ptp(h)/np.ptp(old)),
        exposure_m=ranges, upper_step_m=bounds, min_spawn_margin_m=min(r["margin_m"] for r in checks),
        approach=meta["traversability"]["approach"]))
    print(f"경사 평균 {slopes.mean():.2f}° 최대 {slopes.max():.2f}° · 통로 8곳 · 스폰 78곳")


if __name__ == "__main__":
    if DEST.exists():
        raise SystemExit(f"기존 결과 보호: {DEST}")
    with tempfile.TemporaryDirectory(dir=DEST.parent, prefix=".smooth-v2-") as name:
        folder = Path(name)
        build(folder)
        folder.rename(DEST)
    print(DEST)
