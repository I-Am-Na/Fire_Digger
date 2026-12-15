"""Menagerie Spot Arm을 고정 팔·갈퀴와 다리 토크 모터 12개를 갖는 MJCF로 변환한다.
prepare_spot.py의 Isaac 5.1 질량 특성과 SPEC.md의 접촉 geom 이름을 사용한다.
scene.py가 생성된 spot_stowed.xml을 평지와 PostFire 장면에 공통으로 포함한다.
"""

import argparse
import math
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco

ASSET_DIR = Path(__file__).resolve().parent / ".assets"
LEGS = ("fl", "fr", "hl", "hr")
STOW_DEG = {"sh0": 0, "sh1": -160, "el0": 167, "el1": 0, "wr0": -7, "wr1": 0, "f1x": 0}


def set_inertia(body, mass, com, diagonal, axes):
    """USD MassAPI의 링크 기준 CoM, 주관성, 주축 회전(wxyz)을 옮긴다."""
    inertia = body.find("inertial")
    inertia.set("mass", str(mass))
    inertia.set("pos", " ".join(map(str, com)))
    inertia.set("diaginertia", " ".join(map(str, diagonal)))
    inertia.set("quat", " ".join(map(str, axes)))


def stow_arm(body):
    # ../rl/prepare_spot.py:58-103으로 5.1 원본에서 계산한 몸통 + STOW 팔 + 갈퀴 0.6 kg.
    set_inertia(body, 24.77506065, (0.09363215, -0.001131561, 0.08412543),
                (0.35683945, 1.4645237, 1.6941903),
                (0.6986566, -0.6809378, -0.15592404, -0.15456477))
    torso = body.find("geom[@class='collision']")
    del torso.attrib["mesh"]
    torso.attrib.update(name="body_0", type="box", size="0.425 0.1 0.07")
    arm = body.find("body[@name='arm_link_sh0']")
    for link in arm.iter("body"):
        # 합산한 관성을 다시 더하지 않도록 고정 링크의 자동 질량 추정도 끈다.
        link.remove(link.find("inertial"))
        for geom in link.findall("geom"):
            if geom.get("class") == "collision":
                link.remove(geom)
            else:
                geom.set("mass", "0")
        joint = link.find("joint")
        if joint is not None:
            angle = STOW_DEG[joint.get("name").removeprefix("arm_")]
            link.set("axisangle", f"{joint.get('axis')} {math.radians(angle)}")
            link.remove(joint)

    wrist = arm.find(".//body[@name='arm_link_wr1']")
    ET.SubElement(wrist, "geom", {"class": "collision"}, name="rake_0", type="box",
                  pos="0.18 0 0.0175", size="0.14 0.12 0.0525", mass="0")

    # prepare_spot.py:81-87의 시각 형상과 단일 충돌 상자. MJCF size는 반크기다.
    def visual_box(position, size):
        ET.SubElement(wrist, "geom", {"class": "visual", "type": "box", "pos": position,
                                      "size": size, "mass": "0", "rgba": "0.4 0.4 0.4 1"})

    visual_box("0.17 0 0.055", "0.13 0.02 0.015")
    visual_box("0.30 0 0.055", "0.0125 0.12 0.015")
    for y in (-0.105, -0.035, 0.035, 0.105):
        visual_box(f"0.30 {y} 0.01", "0.01 0.0075 0.045")


def configure_leg(body, leg):
    """Isaac 5.1 spot.usd의 hip, uleg, lleg 관성과 관절 피벗을 좌우·앞뒤 대칭으로 적용한다."""
    front = 1 if leg[0] == "f" else -1
    left = 1 if leg[1] == "l" else -1
    hip = body.find(f"body[@name='{leg}_hip']")
    upper = hip.find(f"body[@name='{leg}_uleg']")
    lower = upper.find(f"body[@name='{leg}_lleg']")
    upper.set("pos", f"0 {left * 0.110945} 0")
    lower.set("pos", "0.025 0 -0.3205")
    set_inertia(hip, 1.13688338, (-front * 0.01586739, left * 0.00855842, 0.00000903),
                (0.001149959, 0.0016612653, 0.0017290359),
                (0.9816311, left * 0.0044215247, front * 0.00104843, front * left * 0.19073467))
    set_inertia(upper, 2.25620365, (0.00214442, -left * 0.01110184, -0.07881204),
                (0.026939424, 0.026025372, 0.0029866563),
                (0.99868387, left * 0.045455117, -0.010625258, -left * 0.02124732))
    # 발은 정강이의 geom이므로 고정 발 링크 질량 1 mg도 정강이에 포함한다.
    set_inertia(lower, 0.330001, (0.0059736, 0, -0.17466427),
                (0.0070141945, 0.00709946, 0.00014465585), (0.99998844, 0, -0.004804094, 0))
    upper.find("joint").set("range", "-0.898845 2.295108")
    lower.find("joint").set("range", "-2.7929 -0.2471")
    # spot.usd의 /spot/*/collisions. 정강이 메시의 볼록 껍질이 착지 때 발과 함께
    # 바닥에 닿으면 1 N 접촉 종료가 잘못 발생하므로 Isaac의 캡슐과 구를 사용한다.
    thigh = upper.find("geom[@class='collision']")
    shin = lower.find("geom[@class='collision']")
    del thigh.attrib["mesh"], shin.attrib["mesh"]
    thigh.attrib.update(name=f"{leg}_uleg_0", type="capsule", size="0.035 0.15", pos="0 0 -0.115")
    shin.attrib.update(name=f"{leg}_lleg_0", type="capsule", size="0.015 0.175",
                       pos="0.0105 0 -0.15", quat="0.999746859 0 -0.022498103 0")
    lower.find("geom[@class='foot']").set("name", f"{leg}_foot_0")


def build_robot(asset_dir: Path = ASSET_DIR, out_dir: Path | None = None) -> Path:
    """두 장면에서 참조할 MJCF를 컴파일해 확인한 뒤 원자적으로 교체한다."""
    asset_dir = Path(asset_dir).resolve()
    source = asset_dir / "boston_dynamics_spot"
    output = Path(out_dir).resolve() if out_dir is not None else asset_dir / "generated"
    tree = ET.parse(source / "spot_arm.xml")
    root = tree.getroot()
    # 전역 meshdir는 scene.py의 hfield 파일 terrain.bin에도 적용된다.
    mesh_dir = source / root.find("compiler").attrib.pop("meshdir")
    body = root.find("worldbody/body[@name='body']")
    body.set("pos", "0 0 0.55")
    stow_arm(body)
    for leg in LEGS:
        configure_leg(body, leg)

    # 위치 서보의 gain, bias, ctrlrange를 상속하지 않는 단위 기어비 모터.
    defaults = root.find("default/default[@class='spot']")
    defaults.remove(defaults.find("position"))
    defaults.remove(defaults.find("default[@class='arm']"))
    collision = defaults.find("default[@class='collision']")
    collision.find("geom").attrib.update(friction="0.7 0.005 0.0001", rgba="0 0 0 0")
    foot = collision.find("default[@class='foot']/geom")
    foot.clear()
    # 발의 비틀림·구름 마찰은 Menagerie 값을 쓰고 접선 마찰은 장면의 지면에 맞춘다.
    foot.attrib.update(type="sphere", size="0.035", pos="0 0 -0.3365",
                       condim="6", friction="0.7 0.02 0.01")

    assets = root.find("asset")
    used_meshes = {geom.get("mesh") for geom in body.iter("geom")}
    for mesh in assets.findall("mesh"):
        path = mesh_dir / mesh.get("file")
        if mesh.get("name", path.stem) in used_meshes:
            mesh.set("file", str(path))
        else:
            assets.remove(mesh)

    actuators = root.find("actuator")
    actuators.clear()
    for joint in body.iter("joint"):
        name = joint.get("name")
        ET.SubElement(actuators, "motor", name=name, joint=name, gear="1")

    # home의 qpos는 Menagerie의 다리별 순서이며 정책 출력은 별도로 이름 매핑한다.
    home = root.find("keyframe/key[@name='home']")
    home.set("qpos", "0 0 0.55 1 0 0 0  0.1 0.9 -1.5  -0.1 0.9 -1.5  0.1 1.1 -1.5  -0.1 1.1 -1.5")
    del home.attrib["ctrl"]
    ET.indent(tree)
    output.mkdir(parents=True, exist_ok=True)
    target = output / "spot_stowed.xml"
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        candidate = Path(tmp) / target.name
        tree.write(candidate, encoding="utf-8")
        model = mujoco.MjModel.from_xml_path(str(candidate))
        if (model.nq, model.nv, model.nu) != (19, 18, 12):
            raise ValueError("Spot 자유 관절 및 다리 12축 구성 불일치")
        candidate.replace(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PostFire 고정 팔 Spot MJCF 생성")
    parser.add_argument("--asset-dir", type=Path, default=ASSET_DIR)
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    print(build_robot(args.asset_dir, args.out_dir))
