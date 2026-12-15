"""혼합 훈련장의 물리 충돌을 100개의 독립적인 정적 메시로 분리한다.
기존 전체 메시의 삼각형을 그대로 구역별로 재배치하고 Vision에는 전체 표면을 제공한다.
원본 파일은 보존하고 새 USD를 다시 열어 면, 좌표와 재질을 대조한다.
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, Vt


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def geometry(stage, path, points, faces):
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreateSubdivisionSchemeAttr("none")
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.reshape(-1)))
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype=np.int32)))
    m.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(m.GetPointsAttr().Get()))
    return m


def split(folder):
    source = folder / "collision_mesh.usd"
    target = folder / "tile_colliders.usd"
    tmp = target.with_suffix(".partial.usdc")
    meta = json.loads((folder/"terrain_meta.json").read_text())
    with (folder/"tiles.csv").open(encoding="utf-8-sig") as f:
        tiles = list(csv.DictReader(f))
    old = Usd.Stage.Open(str(source))
    mesh = UsdGeom.Mesh.Get(old, "/World/CollisionMesh")
    points = np.asarray(mesh.GetPointsAttr().Get())
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)
    # 삼각형 중심으로 구역을 찾고 원본의 행·열 순서를 검사한다.
    ids = np.empty(len(faces), dtype=np.int32)
    for i in range(0, len(faces), 100000):
        block = faces[i:i+100000]
        cells = ((points[block,:2].mean(axis=1)+50.)//10).astype(int)
        ids[i:i+len(block)] = 10*cells[:,0] + cells[:,1]
    assert np.all(ids[1:] >= ids[:-1]) and np.array_equal(np.unique(ids), np.arange(100))
    limits = np.searchsorted(ids, np.arange(101))
    stage = Usd.Stage.CreateNew(str(tmp))
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, "Z")
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Ground").GetPrim())
    UsdGeom.Xform.Define(stage, "/Ground/Scan")
    geometry(stage, "/Ground/Scan/Surface", points, faces)
    UsdGeom.Xform.Define(stage, "/Ground/Tiles").MakeInvisible()
    materials = {}
    for name, (static, dynamic) in meta["friction_static_dynamic"].items():
        mat = UsdShade.Material.Define(stage, "/Ground/"+name)
        api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        api.CreateStaticFrictionAttr(static)
        api.CreateDynamicFrictionAttr(dynamic)
        api.CreateRestitutionAttr(0.)
        materials[name] = mat
    paths = []
    for i, tile in enumerate(tiles):
        block = faces[limits[i]:limits[i+1]]
        used, indices = np.unique(block.ravel(), return_inverse=True)
        path = "/Ground/Tiles/"+tile["tile"].replace("-", "_")
        name = "LowGrip" if tile["kind"] == "W" else "Soil"
        paths.append((path, name))
        prim = geometry(stage, path, points[used], indices.astype(np.int32).reshape(-1,3)).GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("none")
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(materials[name], materialPurpose="physics")
    stage.GetRootLayer().Save()
    del stage
    check = Usd.Stage.Open(str(tmp))
    assert len(paths) == 100
    scan = UsdGeom.Mesh.Get(check, "/Ground/Scan/Surface")
    assert not scan.GetPrim().HasAPI(UsdPhysics.CollisionAPI)
    assert np.array_equal(scan.GetPointsAttr().Get(), points)
    assert np.array_equal(scan.GetFaceVertexIndicesAttr().Get(), faces.ravel())
    for i, (path, name) in enumerate(paths):
        m = UsdGeom.Mesh.Get(check, path)
        assert UsdPhysics.CollisionAPI(m).GetCollisionEnabledAttr().Get()
        mat, _ = UsdShade.MaterialBindingAPI(m.GetPrim()).ComputeBoundMaterial("physics")
        assert mat.GetPrim().GetName() == name
        xyz = np.asarray(m.GetPointsAttr().Get())
        ij = np.asarray(m.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)
        assert np.array_equal(xyz[ij], points[faces[limits[i]:limits[i+1]]])
    tmp.replace(target)
    target.with_suffix(".json").write_text(json.dumps(dict(source=digest(source), usd=digest(target),
        tiles=len(paths), triangles=len(faces), max_per_tile=int(np.diff(limits).max())), indent=2))
    print(folder.name, len(paths), len(faces), np.diff(limits).max(), flush=True)


if __name__ == "__main__":
    import sys
    for path in sys.argv[1:]:
        split(Path(path).resolve())
