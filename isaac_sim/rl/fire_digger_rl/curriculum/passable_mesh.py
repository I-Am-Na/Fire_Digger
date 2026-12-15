"""Phase 5 학습용 '넘을 수 있는 장애물만' 충돌 메시 생성기 (원본 collision_mesh.usd 는 수정하지 않음).
collision_mesh.usd = [지면 격자] + [장애물들] 구조에서 장애물을 연결 성분(삼각형 인덱스 경계)으로 나누고,
각 장애물 꼭짓점의 '바로 아래 지면 대비 최대 높이'가 Spot 최대 단차(기본 0.30 m)를 넘으면 제외한다.
넘을 수 없는 그루터기·높은 통나무 회피는 Nav2 costmap 담당. 연동: env_cfg.SpotCurriculumSmoothObstacleEnvCfg
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SPOT_MAX_STEP_M = 0.30


def _ground_height(h: np.ndarray, meta: dict, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """create_refined_smooth.height() 와 같은 삼각형 보간 (H[iy, ix])."""
    res, ox, oy = float(meta["resolution"]), float(meta["origin_x"]), float(meta["origin_y"])
    n = h.shape[0]
    gx, gy = (x - ox) / res, (y - oy) / res
    i, j = np.clip(gx, 0, n - 2).astype(int), np.clip(gy, 0, n - 2).astype(int)
    u, v = gx - i, gy - j
    return (h[j, i] * (1 - np.maximum(u, v)) + h[j + 1, i + 1] * np.minimum(u, v)
            + h[j, i + 1] * np.maximum(0, u - v) + h[j + 1, i] * np.maximum(0, v - u))


def ensure_passable_usd(world_dir: str | Path, max_step_m: float = SPOT_MAX_STEP_M) -> Path:
    wdir = Path(world_dir)
    src = wdir / "collision_mesh.usd"
    out = wdir / f"collision_mesh_passable_{int(round(max_step_m * 100))}cm.usd"
    report = out.with_suffix(".json")
    if out.is_file() and report.is_file() and out.stat().st_mtime >= src.stat().st_mtime:
        return out

    from pxr import Usd, UsdGeom, Vt

    meta = json.loads((wdir / "terrain_meta.json").read_text(encoding="utf-8"))
    h = np.load(str(wdir / meta["file"])).astype(np.float64)
    ny, nx = h.shape
    n_ground_v = nx * ny
    n_ground_f = 2 * (nx - 1) * (ny - 1)

    stage = Usd.Stage.Open(str(src))
    path = meta["collision_mesh"]["prim_path"]
    mesh = UsdGeom.Mesh.Get(stage, path)
    pts = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
    tri = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64).reshape(-1, 3)
    obj_f = tri[n_ground_f:] - n_ground_v
    if obj_f.min() < 0:
        raise RuntimeError("지면/장애물 인덱스 구조가 예상과 다름")
    # 연결 성분 분할 (create_refined_smooth.check_contacts 와 동일 규칙)
    left = np.maximum.accumulate(obj_f.max(1))[:-1]
    right = np.minimum.accumulate(obj_f.min(1)[::-1])[::-1][1:]
    groups = np.split(np.arange(len(obj_f)), np.flatnonzero(left + 1 == right) + 1)

    gt = json.loads((wdir / "world_gt.json").read_text(encoding="utf-8"))
    names = [o["id"] for k in ("rocks", "logs", "stumps") for o in gt.get(k, [])]
    if len(names) != len(groups):
        names = [f"obstacle_{i:02d}" for i in range(len(groups))]

    obj_pts = pts[n_ground_v:]
    keep_f, info = [], []
    for name, g in zip(names, groups):
        vid = np.unique(obj_f[g])
        p = obj_pts[vid]
        dz = float((p[:, 2] - _ground_height(h, meta, p[:, 0], p[:, 1])).max())
        ok = dz <= max_step_m
        info.append({"id": name, "max_height_m": round(dz, 3), "kept": bool(ok)})
        if ok:
            keep_f.append(obj_f[g])
    kept = np.concatenate(keep_f) if keep_f else np.zeros((0, 3), dtype=np.int64)
    used = np.unique(kept)
    remap = np.full(len(obj_pts), -1, dtype=np.int64)
    remap[used] = np.arange(len(used)) + n_ground_v
    new_pts = np.concatenate((pts[:n_ground_v], obj_pts[used])).astype(np.float32)
    new_tri = np.concatenate((tri[:n_ground_f], remap[kept])).astype(np.int32)

    tmp = out.with_suffix(".tmp.usd")
    stage.GetRootLayer().Export(str(tmp))
    st2 = Usd.Stage.Open(str(tmp))
    m2 = UsdGeom.Mesh.Get(st2, path)
    m2.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(new_pts))
    m2.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(new_tri.reshape(-1)))
    m2.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(new_tri), 3, dtype=np.int32)))
    for attr in (m2.GetNormalsAttr(), m2.GetExtentAttr()):
        if attr and attr.HasAuthoredValue():
            attr.Clear()
    m2.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.stack((new_pts.min(0), new_pts.max(0)))))
    st2.GetRootLayer().Save()
    del st2
    tmp.replace(out)
    report.write_text(json.dumps({"max_step_m": max_step_m, "obstacles": info}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[passable_mesh] {sum(i['kept'] for i in info)}/{len(info)} 장애물 유지 → {out}", flush=True)
    return out
