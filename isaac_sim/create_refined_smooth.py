"""정밀 PostFire 지면을 평활화하고 2.5 cm 격자의 별도 Isaac Lab 맵을 만든다.
기존 장애물과 물리 재질을 유지하며 높이맵, 충돌면, 스폰, 잔불을 동기화한다.
Spot_STEP2_refined 검사본이 있으면 해당 장면에 지면 삼각망과 근접 카메라를 추가한다.
Isaac Sim 앱 없이 NumPy, SciPy, OpenUSD로 실행한다.
"""
import argparse
import json
from pathlib import Path
import random
import shutil
import tempfile

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt
from scipy import ndimage
from scipy.interpolate import RectBivariateSpline

import create_postfire_world as world

BASE = Path(__file__).resolve().parent
SOURCE = BASE / "postfire_world_refined"
CHECK = Path.home() / "Documents/Fire_Digger_공유/Spot_STEP2/Spot_STEP2_refined.usdc"
STEP = 0.025
AXIS = np.linspace(-10., 10., 801)
TERRAIN = "/World/PostFireWorld/Terrain"
WIRE = "/World/Check/Wire"
CAMERAS = "/World/Check/Cameras"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(name):
    return json.loads((SOURCE / name).read_text(encoding="utf-8"))


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def smooth(h):
    # 경계에서 경사가 갑자기 0이 되지 않도록 끝점 기준으로 반사 연장한다.
    padded = np.pad(h.astype(float), 10, mode="reflect", reflect_type="odd")
    filtered = ndimage.gaussian_filter(padded, sigma=1.5)[10:-10, 10:-10]
    spline = RectBivariateSpline(AXIS[::4], AXIS[::4], filtered)
    return spline(AXIS, AXIS).astype(np.float32)


def geometry(h):
    n = len(h)
    x, y = np.meshgrid(np.linspace(-10., 10., n), np.linspace(-10., 10., n), indexing="ij")
    points = np.stack((x, y, h.T), axis=-1).reshape(-1, 3).astype(np.float32)
    a = np.arange(n*n, dtype=np.int32).reshape(n, n)[:-1, :-1].ravel()
    faces = np.concatenate((np.stack((a, a+n, a+n+1), 1), np.stack((a, a+n+1, a+1), 1)))
    return points, faces


def height(h, x, y):
    # 두 삼각형이 공유하는 좌하단-우상단 대각선을 기준으로 계산한다.
    x, y = (np.asarray([x, y], dtype=float) + 10.) * ((len(h)-1)/20.)
    i, j = np.clip([x, y], 0, len(h)-2).astype(int)
    u, v = x-i, y-j
    return (h[j, i]*(1-np.maximum(u, v)) + h[j+1, i+1]*np.minimum(u, v)
            + h[j, i+1]*np.maximum(0, u-v) + h[j+1, i]*np.maximum(0, v-u))


def slopes(h):
    dy, dx = np.diff(h, axis=0), np.diff(h, axis=1)
    a = np.hypot(dx[:-1], dy[:, 1:])
    b = np.hypot(dx[1:], dy[:, :-1])
    return np.degrees(np.arctan(np.stack((a, b)) / STEP))


def bounds(points):
    return [Gf.Vec3f(*row.tolist()) for row in (points.min(0), points.max(0))]


def set_mesh(mesh, points, faces, normals=None):
    mesh.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))
    mesh.CreateExtentAttr().Set(bounds(points))
    mesh.CreateFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(faces.ravel()))
    mesh.CreateFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
    mesh.CreateSubdivisionSchemeAttr().Set("none")
    if normals is not None:
        mesh.CreateNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normals))
        mesh.SetNormalsInterpolation("vertex")


def load_mesh(stage, path):
    mesh = UsdGeom.Mesh.Get(stage, path)
    require(mesh and np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3), path)
    return (np.asarray(mesh.GetPointsAttr().Get()),
            np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3))


def check_contacts(points, faces, h, count):
    # 원본 내보내기 순서에서 물체 사이의 정점 인덱스 경계를 찾는다.
    left = np.maximum.accumulate(faces.max(1))[:-1]
    right = np.minimum.accumulate(faces.min(1)[::-1])[::-1][1:]
    groups = np.split(faces, np.flatnonzero(left+1 == right)+1)
    require(len(groups) == count, "장애물 분할 불일치")
    stats = []
    for group in groups:
        p = points[np.unique(group)]
        dz = p[:, 2] - height(h, p[:, 0], p[:, 1])
        require(dz.min() <= 0 < dz.max(), "지면과 분리되거나 매몰된 장애물")
        stats.append([round(float(dz.min()), 5), round(float(dz.max()), 5)])
    return stats


def collision(out, meta, old, new, normals, h):
    v, f = new
    v0, f0 = old
    info = meta["collision_mesh"]
    file = out / info["file"]
    shutil.copyfile(SOURCE / info["file"], file)
    stage = Usd.Stage.Open(str(file))
    path = info["prim_path"]
    p, t = load_mesh(stage, path)
    require(np.array_equal(p[:len(v0)], v0) and np.array_equal(t[:len(f0)], f0), "원본 바닥 불일치")
    objects = p[len(v0):]
    triangles = t[len(f0):] - len(v0)
    require(triangles.min() == 0 and triangles.max() < len(objects), "장애물 인덱스 오류")
    points = np.concatenate((v, objects))
    faces = np.concatenate((f, triangles+len(v)))
    # 지면은 곡면 법선을 사용하고 장애물은 정점별 면적 가중 법선을 사용한다.
    a, b, c = objects[triangles].transpose(1, 0, 2)
    obj_normals = np.zeros_like(objects)
    for indices in triangles.T:
        np.add.at(obj_normals, indices, np.cross(b-a, c-a))
    length = np.linalg.norm(obj_normals, axis=1)
    obj_normals[length == 0] = (0, 0, 1)
    obj_normals /= np.linalg.norm(obj_normals, axis=1, keepdims=True)
    set_mesh(UsdGeom.Mesh.Get(stage, path), points, faces, np.concatenate((normals, obj_normals)))
    stage.GetRootLayer().Save()
    info.update(vertices=len(points), triangles=len(faces), bounds_m=np.round(np.array(bounds(points), float), 5).tolist())
    litter = meta["litter_collision"]
    shutil.copyfile(SOURCE / litter["file"], out / litter["file"])
    ls = Usd.Stage.Open(str(out / litter["file"]))
    lp, lf = load_mesh(ls, litter["prim_path"])
    stats = check_contacts(objects, triangles, h, 24) + check_contacts(lp, lf, h, 2)
    return objects, triangles, stats


def reachable(h, points, faces, gt, spawns, meta, slope):
    # 장애물 삼각형을 새 격자에 수직 투영해 지면 위 15 cm 초과 부분을 막는다.
    surface = h.copy()
    for tri in points[faces].astype(float):
        x0, y0 = np.searchsorted(AXIS, tri[:, :2].min(0))
        x1, y1 = np.searchsorted(AXIS, tri[:, :2].max(0), side="right")
        if x0 == x1 or y0 == y1:
            continue
        origin, a, b = tri[0], tri[1]-tri[0], tri[2]-tri[0]
        det = a[0]*b[1] - a[1]*b[0]
        if abs(det) < 1e-12:
            continue
        x, y = AXIS[x0:x1]-origin[0], AXIS[y0:y1, None]-origin[1]
        u, v = (x*b[1]-y*b[0])/det, (y*a[0]-x*a[1])/det
        target = surface[y0:y1, x0:x1]
        np.maximum(target, origin[2]+u*a[2]+v*b[2], out=target, where=(u >= 0) & (v >= 0) & (u+v <= 1))
    rules = spawns["rules"]
    clear = ndimage.distance_transform_edt(surface-h <= rules["step_ok_m"])*STEP
    labels, _ = ndimage.label(clear > rules["robot_radius_m"])
    ids = [labels[round((p["y"]+10)/STEP), round((p["x"]+10)/STEP)] for p in spawns["points"]]
    require(ids[0] and len(set(ids)) == 1, "연결되지 않은 스폰")
    reach = labels == ids[0]
    distance = ndimage.distance_transform_edt(~reach)*STEP
    missed = [e["id"] for e in gt["embers"] if distance[round((e["y"]+10)/STEP), round((e["x"]+10)/STEP)] > 1.]
    require(not missed, f"접근 불가 잔불 {missed}")
    meta["traversability"] = dict(ok=True, method="projected_hard_colliders", unreachable_embers=missed,
        reachable_free_frac=float(reach.sum()/np.count_nonzero(labels)), blocked_frac=float((labels == 0).mean()),
        step_ok_m=rules["step_ok_m"], robot_radius_m=rules["robot_radius_m"],
        slope_limit_deg=rules["blocked_slope_deg"], terrain_slope_over_limit_frac=0.)
    y, x = np.ogrid[-10:10:801j, -10:10:801j]
    valid = reach & (slope <= rules["max_slope_deg"]) & (np.maximum(abs(x), abs(y)) <= 10-rules["edge_m"])
    for pile in gt["litter"]:
        valid &= np.hypot(x-pile["x"], y-pile["y"]) > pile["radius_m"]+rules["robot_radius_m"]
    spawns["candidate_area_frac"] = meta["spawn_points"]["candidate_area_frac"] = round(float(valid.mean()), 4)


def update_metadata(meta, gt, spawns, h):
    s = slopes(h)
    require(np.isfinite(s).all() and s.max() <= 25, "삼각형 경사 상한 초과")
    gy, gx = np.gradient(h, STEP)
    gradient = np.degrees(np.arctan(np.hypot(gx, gy)))
    local = ndimage.maximum_filter(gradient, size=41)
    for pt in spawns["points"]:
        x, y = pt["x"], pt["y"]
        angle = local[round((y+10)/STEP), round((x+10)/STEP)]
        require(angle <= spawns["rules"]["max_slope_deg"], f"스폰 경사 초과 {pt} {angle}")
        pt.update(z=round(float(height(h, x, y)), 6), max_slope_deg=round(float(angle), 2))
    p = spawns["points"][0]
    ix, iy = (round((p[k]+10)/STEP) for k in ("x", "y"))
    meta.update(source="postfire_world_refined/terrain_height.npy", resolution=STEP, shape=list(h.shape),
                height_range_m=[float(h.min()), float(h.max())], section_base_z=float(h.min())-2.5,
                slope_max_deg=float(s.max()), slope_mean_deg=float(s.mean()),
                spawn_max_slope_1m_deg=float(gradient[iy-40:iy+41, ix-40:ix+41].max()))
    gt["spawn_xyz"] = meta["spawn_xyz"] = [p["x"], p["y"], p["z"]]
    for e in gt["embers"]:
        e["z"] = round(float(height(h, e["x"], e["y"])) + e["thickness_m"]/2, 6)
    for smoke in gt["smoke"]:
        smoke["z_base"] = round(float(height(h, smoke["x"], smoke["y"])), 6)
    normals = np.stack((-gx.T, -gy.T, np.ones_like(h)), axis=2).reshape(-1, 3)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    return local, normals


def camera(stage, name, target, offset):
    cam = UsdGeom.Camera.Define(stage, CAMERAS+"/"+name)
    center = Gf.Vec3d(*map(float, target))
    eye = center + Gf.Vec3d(*offset)
    transform = Gf.Matrix4d().SetLookAt(eye, center, Gf.Vec3d(0, 1, 0)).GetInverse()
    cam.AddTransformOp().Set(transform)
    cam.CreateFocalLengthAttr(22.)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.005, 100.))
    return cam


def wire(stage, path, grid, color, width):
    # x, y, 대각선별로 연속된 변을 한 선으로 묶어 중복 없이 모든 변을 그린다.
    n = len(grid)
    lines = [*grid, *grid.transpose(1, 0, 2)]
    lines.extend(grid.diagonal(k, 0, 1).T for k in range(2-n, n-1))
    points = np.concatenate(lines)
    points[:, 2] += 0.0015  # 겹침 방지용 표시선만 1.5 mm 올린다.
    curves = UsdGeom.BasisCurves.Define(stage, path)
    curves.CreateTypeAttr("linear")
    curves.CreateWrapAttr("nonperiodic")
    curves.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
    curves.CreateCurveVertexCountsAttr(Vt.IntArray.FromNumpy(np.array(list(map(len, lines)), np.int32)))
    curves.CreateWidthsAttr([width])
    curves.SetWidthsInterpolation("constant")
    curves.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    curves.CreateExtentAttr(bounds(points))
    return curves


def inspection(out, check, old, new, normals, h, spawns):
    file = out / "Spot_STEP2_refined_smooth.usdc"
    shutil.copyfile(check, file)
    stage = Usd.Stage.Open(str(file))
    require(all(np.array_equal(a, b) for a, b in zip(old, load_mesh(stage, TERRAIN))), "검사본 지면 불일치")
    mesh = UsdGeom.Mesh.Get(stage, TERRAIN)
    set_mesh(mesh, *new, normals)
    for name, size, array in [("displayColor", 3, Vt.Vec3fArray), ("st", 2, Vt.Vec2fArray)]:
        attr = mesh.GetPrim().GetAttribute("primvars:"+name)
        field = np.asarray(attr.Get()).reshape(201, 201, size)
        dense = ndimage.zoom(field, (801/201, 801/201, 1), order=1)
        attr.Set(array.FromNumpy(dense.reshape(-1, size)))
    mats = {layer: UsdShade.Material.Get(stage, world.ROOT+"/Looks/"+layer)
            for layer in ("topsoil", "soil", "bedrock")}
    stage.RemovePrim(world.ROOT+"/Section")
    world._build_section(stage, random.Random(world.SEED), AXIS, h, 1., mats)
    for prim in stage.GetPrimAtPath(world.ROOT+"/Embers").GetChildren():
        attr = prim.GetAttribute("xformOp:translate")
        x, y, _ = attr.Get()
        attr.Set(Gf.Vec3d(x, y, float(height(h, x, y))))
    for i, pt in enumerate(spawns["points"]):
        prim = stage.GetPrimAtPath(f"/World/Check/Spawns/P_{i:03d}")
        prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(pt["x"], pt["y"], pt["z"]+.04))
    grid = new[0].reshape(801, 801, 3)
    wire(stage, WIRE+"/Floor_All", grid, (.02, .94, 1.), .0009).MakeInvisible()
    wire(stage, WIRE+"/Floor_Spawn", grid[60:141, 540:621], (.02, .94, 1.), .0012)
    center = grid[100, 580]
    camera(stage, "Floor_Top", center, (0., 0., 1.65))
    camera(stage, "Floor_Side", center, (0., -1.4, .72))
    camera(stage, "Floor_Wide", center, (0., -2., 3.6))
    stage.GetRootLayer().Save()


def comparison(file, old, new, center):
    """같은 지점 주위의 1 m 정사각형을 나란히 놓은 비물리 검사 장면."""
    stage = Usd.Stage.CreateNew(str(file))
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    UsdLux.DomeLight.Define(stage, "/World/Light").CreateIntensityAttr(600.)
    for name, (points, faces), n, shift, color in (
            ("Original_10cm", old, 201, -.55, (1., .42, .035)),
            ("Smooth_2p5cm", new, 801, .55, (.01, .94, 1.))):
        k = (n-1)//20
        i, j = (round((x+10)*k) - k//2 for x in center)
        indices = np.arange(n*n).reshape(n, n)[i:i+k+1, j:j+k+1].ravel()
        lookup = np.full(n*n, -1, np.int32)
        lookup[indices] = np.arange(len(indices))
        local = lookup[faces]
        local = local[(local >= 0).all(1)]
        patch = points[indices].copy()
        patch -= points[indices[len(indices)//2]]
        patch[:, 0] += shift
        mesh = UsdGeom.Mesh.Define(stage, "/World/"+name)
        set_mesh(mesh, patch, local)
        mesh.CreateDisplayColorAttr([Gf.Vec3f(.1, .11, .13)])
        wire(stage, WIRE+"/"+name, patch.reshape(k+1, k+1, 3), color, .002)
    camera(stage, "Compare_Top", (0, 0, 0), (0., 0., 2.6))
    camera(stage, "Compare_Side", (0, 0, 0), (0., -2.4, 1.15))
    stage.GetRootLayer().Save()


def verify(out, new, objects, triangles):
    stage = Usd.Stage.Open(str(out / "collision_mesh.usd"))
    mesh = stage.GetPrimAtPath("/World/CollisionMesh")
    require(UsdPhysics.CollisionAPI(mesh).GetCollisionEnabledAttr().Get()
            and UsdPhysics.MeshCollisionAPI(mesh).GetApproximationAttr().Get() == "none", "충돌 설정")
    p, t = load_mesh(stage, mesh.GetPath())
    v, f = new
    require(np.array_equal(p[len(v):], objects) and np.array_equal(t[len(f):]-len(v), triangles), "장애물 변경")
    require(np.array_equal(p[:len(v)], v) and np.array_equal(t[:len(f)], f), "충돌면 불일치")
    require(np.array_equal(np.load(out/"terrain_height.npy"), v[:, 2].reshape(801, 801).T), "높이맵 불일치")
    scene = out / "Spot_STEP2_refined_smooth.usdc"
    if scene.is_file():
        check = Usd.Stage.Open(str(scene))
        require(all(np.array_equal(a, b) for a, b in zip(new, load_mesh(check, TERRAIN))), "검사본 불일치")
        for name, edges in (("Floor_All", 1921600), ("Floor_Spawn", 19360)):
            lines = UsdGeom.BasisCurves.Get(check, WIRE+"/"+name)
            counts = np.asarray(lines.GetCurveVertexCountsAttr().Get())
            require(counts.sum() == len(lines.GetPointsAttr().Get()) and (counts-1).sum() == edges, "와이어 개수")
    for filename in ("Floor_Compare.usdc", "Floor_Ridge.usdc"):
        compare = Usd.Stage.Open(str(out/filename))
        for name, count in (("Original_10cm", 200), ("Smooth_2p5cm", 3200)):
            require(len(load_mesh(compare, "/World/"+name)[1]) == count, "비교본 면 수")


def fold_angles(h):
    """대각선과 가로·세로 내부 변의 양쪽 삼각형 단위 법선 사이 각도."""
    dy, dx = np.diff(h.astype(float), axis=0), np.diff(h.astype(float), axis=1)

    def normal(x, y):
        v = np.stack((-x, -y, np.full_like(x, 20/(len(h)-1))), axis=-1)
        return v / np.linalg.norm(v, axis=2, keepdims=True)

    a, b = normal(dx[:-1], dy[:, 1:]), normal(dx[1:], dy[:, :-1])
    dots = [np.sum(v*w, axis=2).ravel() for v, w in
            ((a, b), (b[:-1], a[1:]), (a[:, :-1], b[:, 1:]))]
    angles = np.degrees(np.arccos(np.clip(np.concatenate(dots), -1, 1)))
    return dict(mean=float(angles.mean()), max=float(angles.max()), p95=float(np.percentile(angles, 95)))


def build(out, check):
    h0 = np.load(SOURCE / "terrain_height.npy")
    h = smooth(h0)
    old, new = geometry(h0), geometry(h)
    meta, gt, spawns = map(read, ("terrain_meta.json", "world_gt.json", "spawn_points.json"))
    local, normals = update_metadata(meta, gt, spawns, h)
    objects, triangles, contacts = collision(out, meta, old, new, normals, h)
    reachable(h, objects, triangles, gt, spawns, meta, local)
    np.save(out / meta["file"], h)
    embers = read("embers_gt.json")
    embers["embers"] = gt["embers"]
    for path, data in (("terrain_meta.json", meta), ("spawn_points.json", spawns),
                       ("world_gt.json", gt), ("embers_gt.json", embers)):
        write(out/path, data)
    if check is not None:
        inspection(out, check, old, new, normals, h, spawns)
    else:
        print("전체 검사 장면 생략 · 학습 맵과 바닥 비교 장면을 생성합니다.")
    comparison(out/"Floor_Compare.usdc", old, new, (-7.5, 4.5))
    comparison(out/"Floor_Ridge.usdc", old, new, (6.4, 1.3))
    verify(out, new, objects, triangles)
    delta = np.abs(h[::4, ::4] - h0)
    report = dict(sigma_m=.15, resolution_m=STEP, ground_faces=len(new[1]),
                  mean_abs_change_m=float(delta.mean()), max_abs_change_m=float(delta.max()),
                  max_slope_deg=meta["slope_max_deg"], spawns=len(spawns["points"]),
                  obstacle_vertex_height_ranges_m=contacts)
    report.update(original_fold_deg=fold_angles(h0), smooth_fold_deg=fold_angles(h))
    require(report["smooth_fold_deg"]["max"] < report["original_fold_deg"]["max"], "평활화 검증 실패")
    write(out/"smooth_check.json", report)
    print(json.dumps({k: v for k, v in report.items() if not isinstance(v, list)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=BASE/"postfire_world_refined_smooth")
    scenes = parser.add_mutually_exclusive_group()
    scenes.add_argument("--check-stage", type=Path, help="전체 검사 장면 원본 USDC")
    scenes.add_argument("--skip-inspection", action="store_true", help="외부 검사 장면 없이 학습 맵 생성")
    args = parser.parse_args()
    if args.check_stage is not None and not args.check_stage.is_file():
        parser.error(f"지정한 검사본이 없습니다: {args.check_stage}")
    if not args.skip_inspection and args.check_stage is None and CHECK.is_file():
        args.check_stage = CHECK
    dest = args.output.resolve()
    if dest.exists():
        parser.error(f"기존 폴더는 보존합니다. --output으로 새 경로 지정: {dest}")
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        work = Path(tmp)/"smooth"
        work.mkdir()
        build(work, args.check_stage)
        work.rename(dest)
    print(dest)
