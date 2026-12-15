"""저장된 Spot 혼합 지형과 자세를 앱 없이 다시 검증한다.
시드 간 차이와 지면 연속성, 저마찰 대조군, 발 구 이격 및 장애물 높이를 확인한다.
각 맵의 검사 내역과 재현용 파일 해시를 기록한다.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from build import verify_usd, write
from layout import HERE, layout
from spawn import sample
from surface import STEP, EDGE, X, Y, slopes, tile_slice


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(folder, cells):
    meta = load(folder/"terrain_meta.json")
    h = np.load(folder/meta["file"])
    g = np.load(folder/meta["ground_file"])
    assert np.isfinite(h).all() and np.all(h >= g)
    assert h.shape == (2001,2001)
    assert not np.any(h[::200,:]) and not np.any(h[:,::200])
    verify_usd(folder/"collision_mesh.usd",h,
               [meta[k] for k in ("vertices","triangles","low_grip_triangles")])
    high = []
    for cell in cells:
        sl = tile_slice(cell)
        assert slopes(g[sl]).max() <= cell["slope_cap_deg"]+.001
        assert np.array_equal(g[sl][np.hypot(X,Y)<=1.33],h[sl][np.hypot(X,Y)<=1.33])
        if cell["kind"] == "W":
            assert any(np.array_equal(h[tile_slice(other)],h[sl])
                       for other in cells if other["kind"]==cell["base"])
        if cell["kind"]=="M" and cell["level"]==10:
            dy,dx=np.gradient(g[sl][::2,::2],.1)
            high.extend(np.degrees(np.arctan(np.hypot(dx,dy)))[EDGE[::2,::2]>=1])
    objs=load(folder/"obstacles.json")
    assert len(objs)==meta["objects"]
    for obj in objs:
        x,y = np.rint((np.array([obj["x"],obj["y"]])+50)/STEP).astype(int)
        assert abs(h[y,x]-g[y,x]-obj["exposed_m"])<1e-6
    pts = load(folder/"spawn_points.json")["points"]
    records = load(folder/"spawn_poses.json")
    poses = records["poses"]
    assert len(pts)==500 and len({(p["tile"],p["relative_yaw_deg"]) for p in poses})==800
    for p in poses:
        pt = pts[p["point_id"]]
        assert p["tile"]==pt["tile"] and p["xyz_m"][:2]==[pt["x"],pt["y"]]
    q = np.array([p["quat_wxyz"] for p in poses])
    np.testing.assert_allclose(np.linalg.norm(q,axis=1),1)
    xyz = np.array([p["xyz_m"] for p in poses])
    feet = np.array(records["feet_body_m"]) @ Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix().transpose(0,2,1)
    feet += xyz[:,None,:]
    gaps=feet[:,:,2]-sample(h,feet[:,:,:2])-.035
    np.testing.assert_allclose(gaps,[p["foot_vertical_gap_m"] for p in poses],atol=1e-6)
    # 바닥 기울기 상한으로 구 반경 내 가장 높은 사면 접점까지 보수적으로 검사한다.
    assert np.all(gaps-.035*(1/np.cos(np.radians(25))-1) > .0039)
    return dict(world=folder.name,poses=len(poses),triangles=meta["triangles"],
                max_foot_vertical_gap_mm=round(float(gaps.max())*1000,2),
                level10_mountain_mean_deg=round(float(np.mean(high)),2),
                sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in sorted(folder.iterdir()) if p.is_file()})


if __name__ == "__main__":
    import sys
    out=Path(sys.argv[1])
    plan=load(HERE/"plan.json")
    rows=[]
    for group in ("train","validation"):
        for seed in plan["seeds"][group]:
            result=verify(out/f"{group}_{seed}",layout(plan))
            rows.append(result)
            print(result["world"],result["max_foot_vertical_gap_mm"],result["level10_mountain_mean_deg"],flush=True)
    assert len({r["sha256"]["terrain_height.npy"] for r in rows})==len(rows)
    write(out/"verification.json",rows)
