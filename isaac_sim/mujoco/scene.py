"""PostFire 지형·장애물 장면(postfire_scene.xml)과 평지 장면(flat_scene.xml)을 MJCF로 만든다 (SPEC.md 1·6절).
지형은 terrain_height.npy hfield, 통나무·그루터기는 create_postfire_world.py의 배치식을 그대로 재계산하고,
돌·낙엽 더미는 world_gt.json 치수로 근사한다. robot.py가 만든 로봇 XML을 include하며 장면이 물리 주기·중력·지면을 소유한다.
"""

import argparse
import json
import math
import os
from pathlib import Path
from xml.sax.saxutils import quoteattr

import numpy as np

import spawn

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / ".assets" / "generated"
TIMESTEP = 0.002                      # SPEC 4절
GROUND_FRICTION = (0.8, 0.7)          # terrain_meta ground_friction (정지, 운동)
HFIELD_BASE_M = 1.0                   # hfield 바닥 두께 (최저점 아래)
# MuJoCo 마찰은 계수 하나다. PhysX 운동 마찰을 미끄러지는 동안의 값으로 쓴다.
MJ_FRICTION = lambda pair: f"{pair[1]:g} 0.005 0.0001"
# 근사 상수 (결과 meta에 남긴다)
ROCK_XY_SCALE = 0.95                  # 원본 rx∈r·[0.9,1.1], ry∈r·[0.75,1.0] 의 평균, radius_m = max(rx, ry)
ROCK_Z_RATIO = {True: 0.55, False: 0.70}   # embedded: rz = r·[0.45,0.65], surface: r·[0.6,0.8]
# 단단한 지면·장애물 접촉 시간상수 (s, 감쇠비). MuJoCo 권장 최소 2×timestep. 기본 0.02는 발이 4 cm 넘게 박혀
# 정강이가 지면에 닿는다 (2026-12-13 진단). PhysX 강체 접촉의 작은 침투에 맞춘다. 낙엽은 자체 solref를 쓴다.
RIGID_SOLREF = (2 * TIMESTEP, 1.0)
LITTER_EFFECTIVE_MASS_KG = 10.0       # 강성 N/m → MuJoCo 가속도 단위 근사: 다리 하나가 받는 질량 (≈ 40 kg / 4)


def rot_matrix_xyz_z(rx, ry, yaw):
    """USD xformOp 순서 rotateXYZ(rx, ry, 0) → rotateZ(yaw)의 회전 (점에는 yaw, X, Y 순으로 적용, 라디안)."""
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(yaw), math.sin(yaw)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Ry @ Rx @ Rz


def quat(R):
    """회전 행렬 → MuJoCo 쿼터니언 (w, x, y, z)."""
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return np.array([w, x, y, z]) / math.sqrt(w * w + x * x + y * y + z * z)


def tilt(x, y, e=0.3):
    """create_postfire_world._tilt_deg: 지면 법선에 Z축을 맞추는 (rx, ry) 라디안."""
    gx = (spawn.terrain_z(x + e, y) - spawn.terrain_z(x - e, y)) / (2 * e)
    gy = (spawn.terrain_z(x, y + e) - spawn.terrain_z(x, y - e)) / (2 * e)
    return math.atan(gy), -math.atan(gx)


def ring_min(x, y, r):
    return min(spawn.terrain_z(x + r * math.cos(a), y + r * math.sin(a))
               for a in np.linspace(0, 2 * math.pi, 8, endpoint=False))


def f(values):
    return " ".join(f"{v:.6g}" for v in values)


def rock_geom(rock):
    """근사: 지면 법선으로 기운 타원체. 윗면이 중심 지면 위 exposed_m 이 되게 묻는다 (yaw 정보 없음 → 0)."""
    x, y, R = rock["x"], rock["y"], rock["radius_m"]
    rz = ROCK_Z_RATIO[bool(rock["embedded"])] * R
    zc = spawn.terrain_z(x, y) + rock["exposed_m"] - rz
    q = quat(rot_matrix_xyz_z(*tilt(x, y), 0.0))
    size = (ROCK_XY_SCALE * R, ROCK_XY_SCALE * R, rz)
    return (f'<geom name={quoteattr(rock["id"])} class="rock" type="ellipsoid" size="{f(size)}" '
            f'pos="{f((x, y, zc))}" quat="{f(q)}"/>')


def log_geom(log):
    """create_postfire_world._build_log 재계산: 양 끝 지면에 맞춘 pitch, 중심 z = 양 끝 평균 + 0.7·반지름."""
    x, y, L, r = log["x"], log["y"], log["length_m"], log["radius_m"]
    a = math.radians(log["yaw_deg"])
    h1 = spawn.terrain_z(x - L / 2 * math.cos(a), y - L / 2 * math.sin(a))
    h2 = spawn.terrain_z(x + L / 2 * math.cos(a), y + L / 2 * math.sin(a))
    pitch = -math.atan2(h2 - h1, L)
    axis = np.array([math.cos(pitch) * math.cos(a), math.cos(pitch) * math.sin(a), -math.sin(pitch)])
    center = np.array([x, y, (h1 + h2) / 2 + 0.7 * r])
    half = max(L - 2 * r, 0.05) / 2
    return (f'<geom name={quoteattr(log["id"])} class="log" type="capsule" size="{r:.6g}" '
            f'fromto="{f(center - half * axis)} {f(center + half * axis)}"/>')


def stump_geom(stump):
    """create_postfire_world._build_stump 재계산: 바닥 = 둘레 8점 최저 지면 − 0.05, 중심 지면 위 높이 = height_m."""
    x, y, r, h = stump["x"], stump["y"], stump["radius_m"], stump["height_m"]
    base = ring_min(x, y, r) - 0.05
    hh = h + (spawn.terrain_z(x, y) - base)
    return (f'<geom name={quoteattr(stump["id"])} class="stump" type="cylinder" size="{r:.6g} {hh / 2:.6g}" '
            f'pos="{f((x, y, base + hh / 2))}"/>')


def litter_geom(pile):
    """근사: 지면 법선으로 기운 납작한 타원체 (반지름 radius_m, 지면 위 높이 height_m). 무른 접촉은 solref 직접형."""
    x, y, R, h = pile["x"], pile["y"], pile["radius_m"], pile["height_m"]
    q = quat(rot_matrix_xyz_z(*tilt(x, y, e=R / 2), 0.0))
    k = pile["compliant"]["stiffness"] / LITTER_EFFECTIVE_MASS_KG
    b = pile["compliant"]["damping"] / LITTER_EFFECTIVE_MASS_KG
    return (f'<geom name={quoteattr(pile["id"])} class="litter" type="ellipsoid" size="{f((R, R, h))}" '
            f'pos="{f((x, y, spawn.terrain_z(x, y)))}" quat="{f(q)}" friction="{MJ_FRICTION(pile["friction"])}" '
            f'solref="{-k:.6g} {-b:.6g}"/>')


def write_hfield(path):
    """MuJoCo 이진 hfield: int32 nrow, int32 ncol, float32[nrow·ncol] (0~1 정규화), 행 = y 오름차순."""
    H, _ = spawn.terrain()
    lo, hi = float(H.min()), float(H.max())
    data = ((H - lo) / (hi - lo)).astype(np.float32)
    with path.open("wb") as out:
        np.array(H.shape, dtype=np.int32).tofile(out)
        data.tofile(out)
    return lo, hi


def header(name, robot_xml, out_dir):
    rel = os.path.relpath(robot_xml, out_dir)
    # 로봇 include 뒤에 option을 둬서 장면의 물리 주기·중력이 우선한다 (SPEC 1절: 장면이 소유).
    return [f'<mujoco model="{name}">',
            f'  <include file={quoteattr(rel)}/>',
            f'  <option timestep="{TIMESTEP}" gravity="0 0 -9.81"/>',
            '  <visual><headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3"/><global offwidth="1280" offheight="720"/></visual>']


def build_scene(robot_xml: Path, out_dir: Path = OUT_DIR, litter: bool = True) -> Path:
    """out_dir/postfire_scene.xml 을 반환하고 out_dir/flat_scene.xml 도 쓴다. 두 장면은 같은 로봇 XML을 한 번씩 include."""
    robot_xml, out_dir = Path(robot_xml).resolve(), Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    gt = json.loads((spawn.WORLD_DIR / "world_gt.json").read_text())
    _, meta = spawn.terrain()
    half_x = (meta["shape"][1] - 1) * meta["resolution"] / 2
    half_y = (meta["shape"][0] - 1) * meta["resolution"] / 2
    cx, cy = meta["origin_x"] + half_x, meta["origin_y"] + half_y
    lo, hi = write_hfield(out_dir / "terrain.bin")
    ground = MJ_FRICTION(GROUND_FRICTION)
    rigid = f(RIGID_SOLREF)

    lines = header("postfire_scene", robot_xml, out_dir) + [
        '  <asset>',
        f'    <hfield name="terrain" file="terrain.bin" size="{half_x:g} {half_y:g} {hi - lo:.6g} {HFIELD_BASE_M:g}"/>',
        '  </asset>',
        '  <default>',
        f'    <default class="obstacle"><geom contype="1" conaffinity="1" condim="3" friction="{ground}" solref="{rigid}"/>',
        '      <default class="rock"><geom rgba="0.35 0.33 0.31 1"/></default>',
        '      <default class="log"><geom rgba="0.20 0.14 0.10 1"/></default>',
        '      <default class="stump"><geom rgba="0.28 0.20 0.13 1"/></default>',
        '      <default class="litter"><geom rgba="0.45 0.35 0.20 0.9"/></default>',
        '    </default>',
        '  </default>',
        '  <worldbody>',
        '    <light pos="0 0 15" dir="0 0 -1" directional="true"/>',
        f'    <geom name="terrain" type="hfield" hfield="terrain" pos="{cx:g} {cy:g} {lo:.6g}" '
        f'friction="{ground}" solref="{rigid}" condim="3" rgba="0.30 0.26 0.22 1"/>',
    ]
    lines += [f"    {rock_geom(item)}" for item in gt["rocks"]]
    lines += [f"    {log_geom(item)}" for item in gt["logs"]]
    lines += [f"    {stump_geom(item)}" for item in gt["stumps"]]
    if litter:
        lines += [f"    {litter_geom(item)}" for item in gt["litter"]]
    lines += ['  </worldbody>', '</mujoco>', '']
    scene = out_dir / "postfire_scene.xml"
    scene.write_text("\n".join(lines))

    flat = header("flat_scene", robot_xml, out_dir) + [
        '  <worldbody>',
        '    <light pos="0 0 15" dir="0 0 -1" directional="true"/>',
        f'    <geom name="floor" type="plane" size="0 0 0.05" friction="{ground}" solref="{rigid}" condim="3" rgba="0.5 0.5 0.5 1"/>',
        '  </worldbody>', '</mujoco>', '']
    (out_dir / "flat_scene.xml").write_text("\n".join(flat))

    (out_dir / "scene_meta.json").write_text(json.dumps({
        "timestep": TIMESTEP, "hfield": {"min_z": lo, "max_z": hi, "base_m": HFIELD_BASE_M, "center": [cx, cy],
                                         "half": [half_x, half_y]},
        "friction_ground_mujoco": GROUND_FRICTION[1], "friction_ground_physx": GROUND_FRICTION,
        "litter": litter,
        "exact": ["terrain (npy 격자 = 원본 지형 정점)", "logs (위치·yaw·pitch·높이 재계산)", "stumps (바닥·높이 재계산)"],
        "approx": {
            "rocks": f"타원체, xy 반경 {ROCK_XY_SCALE}·radius_m, z 반경 {ROCK_Z_RATIO} ·radius_m, yaw 0, 지면 법선 기울기",
            "litter": f"기운 타원체, solref 직접형 = 강성·감쇠 / {LITTER_EFFECTIVE_MASS_KG} kg",
            "friction": "MuJoCo 단일 마찰계수 = PhysX 운동 마찰",
            "rigid_contact": f"지면·장애물 solref {RIGID_SOLREF} (발 침투 ≤ 약 8 mm, 기본 0.02에서는 평지에서도 약 4.5 cm)",
        },
    }, ensure_ascii=False, indent=2))
    return scene


def main():
    parser = argparse.ArgumentParser(description="PostFire MuJoCo 장면 생성")
    parser.add_argument("robot_xml", type=Path, help="robot.py가 만든 로봇 XML (예: .assets/generated/spot_stowed.xml)")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--no-litter", action="store_true")
    args = parser.parse_args()
    print(build_scene(args.robot_xml, args.out_dir, litter=not args.no_litter))


if __name__ == "__main__":
    main()
