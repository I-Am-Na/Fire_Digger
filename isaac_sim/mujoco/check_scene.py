"""장면·출발점 검증 (SPEC.md 7절 1단계 Claude 담당 두 줄)을 실행하고 실패하면 종료 코드 1을 낸다.
지형 레이캐스트 vs spawn.terrain_z, 장애물 위치·접지, 출발점 151개, 두 장면 로드를 검사한다.
로봇 XML을 주지 않으면 상자 하나짜리 임시 로봇으로 장면만 시험한다. 사용: python check_scene.py [robot_xml]
"""

import json
import math
import random
import sys
import tempfile
from pathlib import Path

import mujoco
import numpy as np

import scene
import spawn

STUB_ROBOT = """<mujoco model="stub_robot">
  <worldbody>
    <body name="body" pos="0 0 0.6"><freejoint name="freejoint"/><geom type="box" size="0.4 0.15 0.1" mass="30"/></body>
  </worldbody>
</mujoco>
"""
TOL_TERRAIN_M = 0.01


def result(name, ok, detail):
    print(f"[{'통과' if ok else '실패'}] {name}: {detail}")
    return ok


def check_terrain(model, data, n=1000, seed=0):
    """지형 geom만 대상으로 위에서 아래로 쏜 레이 높이와 terrain_z의 최대 차이."""
    terrain_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "terrain")
    rng = random.Random(seed)
    geomid = np.zeros(1, dtype=np.int32)
    worst, at = 0.0, None
    for _ in range(n):
        x, y = rng.uniform(-9.95, 9.95), rng.uniform(-9.95, 9.95)
        # 지형 geom 하나만 맞히도록 geomgroup 대신 bodyexclude=-1, 결과 geom을 확인한다.
        dist = mujoco.mj_ray(model, data, np.array([x, y, 10.0]), np.array([0.0, 0.0, -1.0]),
                             None, 1, -1, geomid)
        if geomid[0] != terrain_id:
            # 장애물에 먼저 맞으면 장애물 위에서 다시 쏜다.
            z0 = 10.0 - dist - 1e-4
            while geomid[0] not in (terrain_id, -1):
                dist = mujoco.mj_ray(model, data, np.array([x, y, z0]), np.array([0.0, 0.0, -1.0]),
                                     None, 1, -1, geomid)
                hit = z0 - dist
                z0 = hit - 1e-4
            z = hit
        else:
            z = 10.0 - dist
        err = abs(z - spawn.terrain_z(x, y))
        if err > worst:
            worst, at = err, (round(x, 3), round(y, 3))
    return result("지형 높이", worst <= TOL_TERRAIN_M, f"무작위 {n}점 최대 차이 {worst * 100:.3f} cm (위치 {at})")


def check_obstacles(model):
    gt = json.loads((spawn.WORLD_DIR / "world_gt.json").read_text())
    ok, notes = True, []
    for key in ("rocks", "logs", "stumps", "litter"):
        for item in gt[key]:
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, item["id"])
            if gid < 0:
                if key == "litter":
                    continue
                ok = False
                notes.append(f"{item['id']} 없음")
                continue
            pos = model.geom_pos[gid]
            if math.hypot(pos[0] - item["x"], pos[1] - item["y"]) > 1e-4:
                ok = False
                notes.append(f"{item['id']} xy 불일치")
            # 접지: geom 최저점(AABB 근사가 아니라 방향 벡터로 계산)이 그 아래 지면보다 높지 않아야 한다.
            R = model.geom_quat[gid]
            mat = np.zeros(9)
            mujoco.mju_quat2Mat(mat, R)
            mat = mat.reshape(3, 3)
            size = model.geom_size[gid]
            gtype = model.geom_type[gid]
            if gtype == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
                bottom = pos[2] - math.sqrt(sum((mat[2, i] * size[i]) ** 2 for i in range(3)))
            elif gtype == mujoco.mjtGeom.mjGEOM_CAPSULE:
                bottom = pos[2] - abs(mat[2, 2]) * size[1] - size[0]
            else:  # cylinder
                bottom = pos[2] - size[1] * abs(mat[2, 2]) - size[0] * math.sqrt(max(0.0, 1 - mat[2, 2] ** 2))
            ground = spawn.terrain_z(pos[0], pos[1])
            if bottom > ground + 1e-3:
                ok = False
                notes.append(f"{item['id']} 뜸 {bottom - ground:.3f} m")
    count = sum(1 for key in ("rocks", "logs", "stumps") for _ in gt[key])
    return result("장애물 위치·접지", ok, f"돌·통나무·그루터기 {count}개" + (f", 문제: {'; '.join(notes)}" if notes else ""))


def check_spawns():
    pts = spawn.spawn_points()
    dz = max(abs(spawn.terrain_z(p["x"], p["y"]) - p["z"]) for p in pts)
    ds = max(abs(spawn.slope_deg(p["x"], p["y"]) - p["max_slope_deg"]) for p in pts)
    worst = max(p["max_slope_deg"] for p in pts)
    bands = (sum(14 <= p["max_slope_deg"] <= 15 for p in pts), sum(19 <= p["max_slope_deg"] <= 20 for p in pts))
    ok = len(pts) == 151 and dz <= 5e-4 + 1e-9 and ds <= 0.05 + 1e-6 and worst <= 20.0 and bands == (22, 30)
    return result("출발점", ok, f"{len(pts)}개, z 최대 차이 {dz * 1000:.2f} mm, 경사 최대 차이 {ds:.3f}°, "
                               f"최대 경사 {worst}°, 14~15° {bands[0]}개 · 19~20° {bands[1]}개")


def main():
    robot = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        if robot is None:
            robot = out / "stub_robot.xml"
            robot.write_text(STUB_ROBOT)
            print("로봇 XML 없음 → 임시 상자 로봇으로 장면만 검사")
        checks = []
        path = scene.build_scene(robot, out, litter=True)
        models = {}
        for name in ("postfire_scene.xml", "flat_scene.xml"):
            try:
                models[name] = mujoco.MjModel.from_xml_path(str(out / name))
                checks.append(result(f"{name} 로드", True, f"geom {models[name].ngeom}개, "
                                                         f"body '{models[name].body(1).name}'"))
            except Exception as error:  # noqa: BLE001 — 로드 실패 메시지를 그대로 보여 준다
                checks.append(result(f"{name} 로드", False, str(error)))
        model = models.get("postfire_scene.xml")
        if model is not None:
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            checks.append(check_terrain(model, data))
            checks.append(check_obstacles(model))
        checks.append(check_spawns())
    print("전체 통과" if all(checks) else "실패 항목 있음")
    return 0 if all(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
