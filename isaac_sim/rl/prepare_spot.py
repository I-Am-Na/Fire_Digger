"""Isaac Sim 5.1 Spot 보행 모델에 접힌 팔과 갈퀴를 고정한 학습용 USD를 만든다.
spot_with_arm.usd의 링크별 관성·형상을 spot.usd 몸통에 합쳐 다리 12축을 유지한다.
갈퀴는 손목 아래 마운트(spot_arm_excavate_bridge.RAKE_PARTS와 같은 값)이며 지지대·가로대·이빨 4개의 외형을 그대로 충돌체로 사용한다.
Isaac Sim Python과 pxr만 사용하며 앱이나 학습을 시작하지 않는다.
"""
import argparse
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

ASSETS = Path(__file__).resolve().parent / ".assets"
MODEL = ASSETS / "spot_stowed.usda"
# 주행용 접힘 자세(도)와 갈퀴 설계 가정. 실측 후 교체한다.
STOW = dict(sh0=0, sh1=-160, el0=167, el1=0, wr0=-7, wr1=0, f1x=0)
RAKE_KG = 0.6


def mass_part(prim, rot, pos):
    mass = UsdPhysics.MassAPI(prim)
    center = pos + rot @ np.array(mass.GetCenterOfMassAttr().Get())
    axes = rot @ np.array(Gf.Matrix3d(Gf.Quatd(mass.GetPrincipalAxesAttr().Get()))).T
    return mass.GetMassAttr().Get(), center, axes @ np.diag(mass.GetDiagonalInertiaAttr().Get()) @ axes.T


def rake_box(stage, path, center, size):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1)
    cube.AddTranslateOp().Set(Gf.Vec3d(*center))
    cube.AddScaleOp().Set(Gf.Vec3f(*size))
    cube.CreateDisplayColorAttr([(0.24, 0.26, 0.28)])
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())


def add_rake(stage, rake):
    UsdGeom.Xform.Define(stage, rake)
    rake_box(stage, rake + "/mount", (0.17, 0, -0.055), (0.26, 0.04, 0.03))
    rake_box(stage, rake + "/bar", (0.30, 0, -0.055), (0.025, 0.24, 0.03))
    for i in range(4):
        rake_box(stage, rake + f"/tooth{i}", (0.30, (i - 1.5) * 0.07, -0.10), (0.02, 0.015, 0.09))


def build(model=MODEL):
    # 다른 PC에서 처음 실행할 때도 5.1의 동일한 모델을 로컬에 준비한다.
    base_url = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/Robots/BostonDynamics/spot"
    (ASSETS / "configuration").mkdir(parents=True, exist_ok=True)
    for name in ("spot", "spot_with_arm"):
        for relative in (f"{name}.usd", f"configuration/{name}_robot_schema.usd"):
            target = ASSETS / relative
            if not target.is_file():
                temp = target.with_suffix(".part")
                urlretrieve(f"{base_url}/{relative}", temp)
                temp.replace(target)

    arm = Usd.Stage.Open(str(ASSETS / "spot_with_arm.usd"))
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = stage.OverridePrim("/spot")
    root.GetReferences().AddReference(str(ASSETS / "spot.usd"), "/spot")
    stage.SetDefaultPrim(root)
    body = stage.GetPrimAtPath("/spot/body")
    rot, pos = np.eye(3), np.zeros(3)
    parts = [mass_part(body, rot, pos)]
    parent = "/spot/base"
    for name, angle in STOW.items():
        joint = UsdPhysics.RevoluteJoint.Get(arm, parent + "/arm0_" + name)
        if not joint.GetLowerLimitAttr().Get() <= angle <= joint.GetUpperLimitAttr().Get():
            raise ValueError(name)
        # 5.1 원본은 모든 관절의 양쪽 로컬 회전이 단위 회전이고 자식 원점이 피벗이다.
        if any(a.Get() != Gf.Quatf(1) for a in (joint.GetLocalRot0Attr(), joint.GetLocalRot1Attr())) or joint.GetLocalPos1Attr().Get() != Gf.Vec3f(0):
            raise ValueError(f"지원하지 않는 피벗: {name}")
        pos = pos + rot @ np.array(joint.GetLocalPos0Attr().Get())
        axis = Gf.Vec3d.Axis("XYZ".index(joint.GetAxisAttr().Get()))
        rot = rot @ np.array(Gf.Matrix3d(Gf.Rotation(axis, angle))).T
        parent = str(joint.GetBody1Rel().GetTargets()[0])
        link = arm.GetPrimAtPath(parent)
        parts.append(mass_part(link, rot, pos))
        path = "/spot/body/" + link.GetName()
        frame = UsdGeom.Xform.Define(stage, path)
        frame.AddTransformOp().Set(Gf.Matrix4d(Gf.Matrix3d(rot.T.tolist()), Gf.Vec3d(*pos)))
        stage.OverridePrim(path + "/visuals").GetReferences().AddReference(
            str(ASSETS / "spot_with_arm.usd"), parent + "/visuals")
        if name == "wr1":
            add_rake(stage, path + "/rake")
            # 관성 계산은 기존 단일 박스 치수를 쓰고, 질량 중심은 손목 아래로 옮긴 갈퀴 위치(z −0.0925)를 따른다.
            size = np.array([0.28, 0.24, 0.105])
            offset = np.array([0.18, 0, -0.0925])
            inertia = np.diag(size @ size - size**2) * RAKE_KG / 12
            parts.append((RAKE_KG, pos + rot @ offset, rot @ inertia @ rot.T))

    total = sum(m for m, _, _ in parts)
    com = sum(m * c for m, c, _ in parts) / total
    tensor = np.zeros((3, 3))
    for m, c, inertia in parts:
        d = c - com
        tensor += inertia + m * ((d @ d) * np.eye(3) - np.outer(d, d))
    diag, axes = np.linalg.eigh(tensor)
    axes[:, 2] *= np.sign(np.linalg.det(axes))
    mass = UsdPhysics.MassAPI(body)
    mass.GetMassAttr().Set(total)
    mass.GetCenterOfMassAttr().Set(Gf.Vec3f(*com))
    mass.GetDiagonalInertiaAttr().Set(Gf.Vec3f(*diag))
    mass.GetPrincipalAxesAttr().Set(Gf.Quatf(Gf.Matrix3d(axes.T.tolist()).ExtractRotation().GetQuat()))
    if len([p for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)]) != 12:
        raise RuntimeError("Spot 보행 관절 수 불일치")
    # 배포본의 로컬 USD 참조를 재생성 후에도 유지한다.
    layer = Sdf.Layer.CreateAnonymous()
    layer.TransferContent(stage.GetRootLayer())
    for name in ("spot.usd", "spot_with_arm.usd"):
        layer.UpdateCompositionAssetDependency(str(ASSETS / name), "./" + name)
    if not layer.Export(str(model)):
        raise RuntimeError(f"USD 저장 실패: {model}")
    print(f"Spot 몸통 합산 {total:.3f} kg, CoM {com} m → {model}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--blind-flat", action="store_true", help="독립 평지 학습용 모델을 별도 저장")
    build(ASSETS / "spot_stowed_rake_lower.usda" if parser.parse_args().blind_flat else MODEL)
