"""Smooth 맵에서 기존 시작점과 방향을 유지한 채 네 발이 지면에 가깝도록 초기 자세를 맞춘다.
10×10의 네 발 최소제곱 방식을 2.5cm 격자에 적용하며 출발점 재선정은 하지 않는다.
동일한 명령과 지형을 쓴 기존 시험과 새 시험을 ID별로 비교한다.
"""
import json
import math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

from vision_floor_plan import check, read, save


def surface(h, xy):
    """Smooth 충돌 메시의 남서-북동 대각선에 맞춰 삼각형 높이를 보간한다."""
    p = (xy + 10.) / .025
    check(np.isfinite(p).all() and p.min() >= 0 and p.max() < 800, "발 위치가 맵을 벗어났습니다.")
    x, y = np.moveaxis(np.floor(p).astype(int), -1, 0)
    u, v = np.moveaxis(p - np.floor(p), -1, 0)
    return ((1-np.maximum(u, v))*h[y, x] + np.minimum(u, v)*h[y+1, x+1]
            + np.maximum(u-v, 0)*h[y, x+1] + np.maximum(v-u, 0)*h[y+1, x])


def fit(h, cases):
    from vision150_terrain import FEET
    feet = np.array(FEET)
    xy = np.array([[r["x"], r["y"]] for r in cases])
    angles = np.zeros((len(cases), 3))
    angles[:, 2] = [r["yaw"] for r in cases]
    jac = np.column_stack((feet[:, 1], -feet[:, 0], np.ones(4)))
    pinv = np.linalg.pinv(jac).T
    for step in range(5):
        rot = Rotation.from_euler("xyz", angles)
        local = feet @ rot.as_matrix().transpose(0, 2, 1)
        at = xy[:, None, :] + local[:, :, :2]
        diff = surface(h, at) - local[:, :, 2]
        if step < 4:
            angles[:, :2] += .8 * (diff @ pinv)[:, :2]
            np.clip(angles[:, :2], -.48, .48, out=angles[:, :2])
    z = diff.max(axis=1) + .035/math.cos(math.radians(25)) + .004
    gap = z[:, None] - diff - .035
    pose = np.column_stack((xy, z, rot.as_quat()[:, [3, 0, 1, 2]]))
    check(np.isfinite(pose).all() and gap.min() >= .004, "스폰 자세 또는 발 간격 오류")
    return pose, gap


def attach(plan, baseline):
    if baseline:
        previous = read(baseline/"plan.json")
        check("scene" not in previous, "이전 합본 메시 시험 필요")
        current = json.loads(json.dumps(plan))
        for key, value in previous.items():
            check(current[key] == value, f"기준 시험 불일치 {key}")
        plan["baseline"] = str(baseline)
    world = Path(plan["world"])
    h = np.load(world/"terrain_height.npy")
    check(h.shape == (801, 801) and read(world/"terrain_meta.json")["resolution"] == .025,
          "Smooth 격자 설정 불일치")
    cases = [r for group in plan["batches"].values() for r in group]
    pose, gap = fit(h, cases)
    plan["spawn"] = "four_feet_fixed_xy_yaw"
    plan["poses"] = {r["id"]: p.tolist() for r, p in zip(cases, pose, strict=True)}
    print(f"[스폰] {len(cases)}건 · 네 발 수직 여유 {gap.min()*1000:.1f}~{gap.max()*1000:.1f} mm")


def install(base, plan, batch):
    """기존 스폰 테이블의 XY를 그대로 두고 Z·자세만 바꾼다."""
    import torch
    old = base.fd_start_pose
    new = old.new_tensor([plan["poses"][r["id"]] for r in batch])
    torch.testing.assert_close(new[:, :2], old[:, :2], atol=1e-6, rtol=0)
    w, x, y, z = new[:, 3:].unbind(dim=1)
    heading = torch.atan2(2*(w*z + x*y), 1-2*(y*y + z*z))
    prior = 2*torch.atan2(old[:, 6], old[:, 3])
    check(((heading - prior).sin().abs() < 1e-5).all().item() and
          ((heading - prior).cos() > 0).all().item(), "스폰 방향 변경 감지")
    old[:, 2:].copy_(new[:, 2:])


def check_geometry(world, robot, plan):
    """실제 USD의 발 위치·지면 높이·장애물 삼각형과 네 발 사이의 간격을 검사한다."""
    from pxr import Usd, UsdGeom
    from scipy.spatial import cKDTree
    from spawn import foot_geometry
    from vision150_terrain import FEET
    feet = foot_geometry(robot)
    np.testing.assert_allclose(feet, FEET, atol=1e-7, rtol=0)
    pose = np.array(list(plan["poses"].values()))
    rot = Rotation.from_quat(pose[:, [4, 5, 6, 3]])
    pos = feet @ rot.as_matrix().transpose(0, 2, 1) + pose[:, None, :3]
    h = np.load(world/"terrain_height.npy")
    check((pos[:, :, 2] - surface(h, pos[:, :, :2])).min() > .039, "발 지면 관통 위험")
    for file in ("collision_mesh.usd", "litter_collision.usd"):
        stage = Usd.Stage.Open(str(world/file))
        mesh = next(UsdGeom.Mesh(p) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh))
        v = np.asarray(mesh.GetPointsAttr().Get())
        faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        if file == "collision_mesh.usd":
            np.testing.assert_array_equal(v[:h.size, 2].reshape(h.shape).T, h)
            faces = faces[2*800*800:]
        triangles = v[faces, :2]
        centers = triangles.mean(axis=1)
        radius = np.linalg.norm(triangles-centers[:, None], axis=2).max()
        nearest = cKDTree(centers).query(pos[:, :, :2])[0].min()
        check(nearest > radius+.035, f"{file} 장애물과 발 겹침 확인 필요")
    print(f"[발 검사] {len(pose)*4}개 위치 · 지면, 장애물, 낙엽 검사 통과")


def compare(before, after, plan):
    """일반 주행과 장애물 횡단을 분리하고 같은 ID의 성공·실패 전환을 기록한다."""
    groups = {"walk": [], "obstacles": []}
    for label, cases in plan["batches"].items():
        old, new = (read(folder/f"{label}.json") for folder in (before, after))
        obstacle = label == "obstacles"
        field = "crossed" if obstacle else "completed"
        for case, a, b in zip(cases, old, new, strict=True):
            check(all(a[k] == b[k] == case[k] for k in ("id", "spawn", "x", "y", "yaw")),
                  "시험 쌍 불일치")
            groups["obstacles" if obstacle else "walk"].append((a, b, field))
    result = {"baseline": str(before)}
    for group, pairs in groups.items():
        result[group] = dict(total=len(pairs),
                             before=sum(a[k] for a, b, k in pairs),
                             after=sum(b[k] for a, b, k in pairs),
                             gained=[a["id"] for a, b, k in pairs if not a[k] and b[k]],
                             lost=[a["id"] for a, b, k in pairs if a[k] and not b[k]])
    for name, fn in {
        "stand_fail": lambda r: r["failed_command"] == "stand",
        "stand_exit": lambda r: r["failed_command"] == "stand" and "terrain_out_of_bounds" in r["reason"],
        "contact": lambda r: "body_contact" in r["reason"],
        "exit": lambda r: "terrain_out_of_bounds" in r["reason"],
        "opposite": lambda r: bool(r["opposite"]),
    }.items():
        result[name] = [sum(fn(p[i]) for p in groups["walk"]) for i in (0, 1)]
    both = [(a, b) for a, b, k in groups["walk"] if a[k] and b[k]]
    result["both_completed"] = len(both)
    for key in ("error_xy", "error_yaw", "end_error_m", "stop_mps"):
        result[key] = [float(np.mean([p[i][key] for p in both])) for i in (0, 1)] if both else None
    save(after/"spawn_comparison.json", result)
    for key, label in (("walk", "완주"), ("obstacles", "장애물 횡단")):
        d = result[key]
        print(f"[{label}] 기존 {d['before']}/{d['total']} · 변경 {d['after']}/{d['total']}"
              f" · 개선 {len(d['gained'])}건 · 악화 {len(d['lost'])}건")
    print(f"[초기 정지 실패] 기존 {result['stand_fail'][0]}건 · 변경 {result['stand_fail'][1]}건")
    return result
