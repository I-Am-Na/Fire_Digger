"""Spot 공용 훈련장 시드별 지형·충돌 USD·출발 자세·통계 자료를 생성한다.
layout의 100개 타일을 단일 정적 메시로 합쳐 RayCaster와 PhysX가 공유한다.
저장된 USD를 다시 열어 높이, 삼각형 방향, 재질, 구역별 개수를 검사한다.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

from layout import HERE, layout
from spawn import foot_geometry, placements
from surface import N, STEP, make_surface, tile_slice

ROBOT = HERE.parent / ".assets/spot_stowed_rake_lower.usda"
FRICTION = {"Soil": (.8,.7), "LowGrip": (.4,.3)}
PALETTE = {"F":"b6beab","H":"aac480","S":"6ba7a3","M":"639369",
           "R":"c2a887","L":"c7a36a","C":"bc8665","W":"978cb4"}


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def mesh_arrays(cells, h):
    # 높이가 일정한 1m 블록은 테두리 5cm 정점은 유지하고 중앙과 연결한다.
    width = len(h)
    block = 20
    tri = np.array([[0,1,width+1],[0,width+1,width]], dtype=np.int32)
    i,j = np.mgrid[0:block,0:block].astype(np.int32)
    dense = ((i*width+j).reshape(-1,1,1) + tri).reshape(-1,3)
    r = np.arange(block,dtype=np.int32)
    edge = np.r_[r,block+r*width,block*width+block-r,(block-r)*width]
    center = np.full_like(edge,block//2*(1+width))
    fan = np.stack((center,edge,np.roll(edge,-1)),axis=1)
    faces, low = [], []
    cursor = 0
    for c in cells:
        sl = tile_slice(c)
        tile = h[sl]
        starts = ((sl[0].start+i[:10,:10]*block)*width + sl[1].start+j[:10,:10]*block)
        windows = np.lib.stride_tricks.sliding_window_view(tile,(block+1,block+1))[::block,::block]
        flat = np.ptp(windows,axis=(-2,-1)) == 0
        for mask,idx in ((flat,fan),(~flat,dense)):
            part = (starts[mask,None,None]+idx).reshape(-1,3)
            if c["kind"] == "W":
                low.append(np.arange(cursor,cursor+len(part),dtype=np.int32))
            cursor += len(part)
            faces.append(part)
    faces = np.concatenate(faces)
    used = np.zeros(h.size,dtype=bool)
    used[faces] = True
    ids = np.flatnonzero(used)
    remap = used.cumsum(dtype=np.int32)-1
    pts = np.empty((len(ids),3),dtype=np.float32)
    pts[:,0] = ids%width*STEP-50
    pts[:,1] = ids//width*STEP-50
    pts[:,2] = h.ravel()[ids]
    return pts,remap[faces],np.concatenate(low),ids


def colors(cells, bumps):
    rgb = np.empty((*bumps.shape,3), dtype=np.uint8)
    for c in cells:
        area = tile_slice(c)
        rgb[area] = list(bytes.fromhex(PALETTE[c["kind"]]))
        if c["kind"] in ("L","R","C"):
            is_log = c["kind"]=="L" or (c["kind"]=="C" and c["level"]%2==0)
            rgb[area][bumps[area]>0] = [125,74,40] if is_log else [99,94,88]
    return rgb


def save_usd(path, cells, h, bumps):
    pts,faces,low,ids = mesh_arrays(cells,h)
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage,1.)
    UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage,"/World").GetPrim())
    mesh = UsdGeom.Mesh.Define(stage,"/World/CollisionMesh")
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts))
    mesh.CreateExtentAttr([Gf.Vec3f(-50,-50,float(h.min())),Gf.Vec3f(50,50,float(h.max()))])
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces),3,dtype=np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel()))
    color = colors(cells,bumps).reshape(-1,3)[ids].astype(np.float32)/255
    mesh.CreateDisplayColorPrimvar("vertex").Set(Vt.Vec3fArray.FromNumpy(color**2.2))
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("none")
    bind = UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
    subset = bind.CreateMaterialBindSubset("LowGrip",Vt.IntArray.FromNumpy(low))
    for name,(static,dynamic) in FRICTION.items():
        mat = UsdShade.Material.Define(stage,"/World/"+name)
        api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        api.CreateStaticFrictionAttr(static)
        api.CreateDynamicFrictionAttr(dynamic)
        api.CreateRestitutionAttr(0.)
        target = bind if name=="Soil" else UsdShade.MaterialBindingAPI.Apply(subset.GetPrim())
        target.Bind(mat,materialPurpose="physics")
    stage.GetRootLayer().Save()
    return len(pts),len(faces),len(low)


def verify_usd(path,h,counts):
    stage = Usd.Stage.Open(str(path))
    mesh = UsdGeom.Mesh.Get(stage,"/World/CollisionMesh")
    assert len([p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]) == 1
    assert UsdPhysics.CollisionAPI(mesh).GetCollisionEnabledAttr().Get()
    assert UsdPhysics.MeshCollisionAPI(mesh).GetApproximationAttr().Get()=="none"
    p = np.asarray(mesh.GetPointsAttr().Get())
    f = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)
    assert (len(p),len(f)) == tuple(counts[:2]) and f.min()>=0 and f.max()<len(p)
    assert np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get())==3)
    xy = np.rint((p[:,:2]+50)/STEP).astype(np.int32)
    assert np.array_equal(p[:,2],h[xy[:,1],xy[:,0]])
    low = UsdGeom.Subset.Get(stage,"/World/CollisionMesh/LowGrip")
    low_ids = np.asarray(low.GetIndicesAttr().Get())
    assert len(low_ids)==counts[2] and low_ids.max()<len(f)
    for name,prim in (("Soil",mesh.GetPrim()),("LowGrip",low.GetPrim())):
        mat,_ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
        api = UsdPhysics.MaterialAPI(mat)
        assert np.allclose([api.GetStaticFrictionAttr().Get(),api.GetDynamicFrictionAttr().Get()],FRICTION[name])
    area = 0
    for i in range(0,len(f),100000):
        part = xy[f[i:i+100000]]
        a = part[:,1]-part[:,0]
        b = part[:,2]-part[:,0]
        det = a[:,0]*b[:,1]-a[:,1]*b[:,0]
        assert np.all(det>0)
        area += int(det.sum())
    assert area==2*(len(h)-1)**2


def build(out, plan, seed, split):
    cells = layout(plan)
    folder = out / f"{split}_{seed}"
    if folder.exists():
        raise FileExistsError(f"기존 폴더 보존: {folder}")
    temp = out / f".{split}_{seed}.partial"
    temp.mkdir(parents=True)
    ground, bumps, stats, obstacles = make_surface(cells,seed)
    h = ground + bumps
    feet = foot_geometry(ROBOT)
    points, poses = placements(cells,h,feet,plan["heading_relative_to_uphill_deg"])
    np.save(temp/"terrain_height.npy",h)
    np.save(temp/"ground_height.npy",ground)
    write(temp/"spawn_points.json",dict(frame="map", unit="m", count=len(points),points=points))
    write(temp/"spawn_poses.json",dict(order=["fl","fr","hl","hr"],feet_body_m=feet.tolist(), poses=poses))
    write(temp/"obstacles.json",obstacles)
    with (temp/"tiles.csv").open("w",newline="",encoding="utf-8-sig") as s:
        w = csv.DictWriter(s,fieldnames=list(stats[0]))
        w.writeheader()
        w.writerows(stats)
    path = temp/"collision_mesh.usd"
    counts = save_usd(path,cells,h,bumps)
    verify_usd(path,h,counts)
    gaps = np.array([p["foot_vertical_gap_m"] for p in poses])
    assert len(poses)==800 and np.all(gaps>.007) and np.all(gaps<.065)
    write(temp/"terrain_meta.json",dict(frame="map",unit="m",seed=seed,split=split,origin_x=-50.,origin_y=-50.,
          resolution=STEP,file="terrain_height.npy",shape=h.shape,height_range_m=[float(h.min()),float(h.max())],
          index="H[iy, ix]",tile_size_m=N*STEP,limit_from_center_m=4.,
          ground_file="ground_height.npy",friction_static_dynamic=FRICTION,vertices=counts[0],triangles=counts[1],
          low_grip_triangles=counts[2],poses=len(poses),max_foot_vertical_gap_m=float(gaps.max()),
          max_ground_slope_deg=max(c["ground_max_deg"] for c in stats),objects=len(obstacles)))
    temp.rename(folder)
    print(f"{folder.name} · USD 대조 완료 · 삼각형 {counts[1]:,}개 · 발 간격 최대 {1000*gaps.max():.1f}mm",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--seed",type=int)
    args = parser.parse_args()
    settings = json.loads((HERE/"plan.json").read_text(encoding="utf-8"))
    jobs = [(s,k) for k in ("train","validation") for s in settings["seeds"][k]
            if args.seed is None or s==args.seed]
    if not jobs:
        parser.error("plan.json에 등록된 시드만 선택하세요.")
    for seed,split in jobs:
        build(args.out.resolve(),settings,seed,split)
