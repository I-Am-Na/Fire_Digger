"""PC A 단독 보행 시험용 Optimization_V1 장면과 모델·정책 사본을 생성한다.
OpenUSD로 복제한 지형의 참조만 상대 경로로 바꾸고 Spot과 관찰 카메라를 배치한다.
기존 버전은 덮어쓰지 않는다. Isaac Sim 앱과 ROS 노드는 실행하지 않는다.
"""
from hashlib import sha256
from pathlib import Path
import os
import shutil
from tempfile import TemporaryDirectory

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdUtils

SOURCE = Path(__file__).resolve().parents[1]
TARGET = Path.home() / "Documents/Fire_Digger_공유/성능분석/Spot/Optimization_V1"
TERRAIN = "postfire_world_refined_smooth_v2_low"
ROBOT = "rl/.assets/spot_stowed_rake_lower.usda"
ROOT = "Optimization_V1.usda"
VIEW = "/World/SpotView"


def copy_inputs(dest):
    for folder in (TERRAIN, "assets", "rl/.assets"):
        shutil.copytree(SOURCE / folder, dest / folder)
    for name in ("spot_rl_policy.py", "runtime/spot_phase5_drive.py", "optimization/spot_benchmark.py",
                 "rl/checkpoints/curriculum_phase5_best.pt"):
        (dest / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SOURCE / name, dest / name)

    terrain = dest / TERRAIN / "Spot_STEP2_refined_smooth_v2_low.usdc"
    layer = Sdf.Layer.FindOrOpen(str(terrain))

    def localize(path):
        if not Path(path).is_absolute():
            return path
        local = dest / Path(path).relative_to(SOURCE)
        if not local.is_file():
            raise FileNotFoundError(local)
        return os.path.relpath(local, terrain.parent)

    UsdUtils.ModifyAssetPaths(layer, localize)
    layer.Save()


def make_scene(dest):
    stage = Usd.Stage.CreateNew(str(dest / ROOT))
    layer = stage.GetRootLayer()
    layer.subLayerPaths = [f"./{TERRAIN}/effects_litter/Smooth_Trees.usda"]
    layer.customLayerData = {"fireDiggerVersion": "Optimization_V1", "cameraSettings": {"boundCamera": VIEW}}
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    stage.SetTimeCodesPerSecond(60.)
    stage.SetStartTimeCode(0.)
    stage.SetEndTimeCode(3600.)
    spot = stage.DefinePrim("/World/Spot", "Xform")
    spot.GetReferences().AddReference("./" + ROBOT)
    spot.GetAttribute("xformOp:translate").Set(Gf.Vec3d(-8., 4.5, 1.22))
    mass = UsdPhysics.MassAPI(stage.GetPrimAtPath("/World/Spot/body")).GetMassAttr()
    mass.Set(mass.Get() + 3.)
    camera = UsdGeom.Camera.Define(stage, VIEW)
    camera.GetFocalLengthAttr().Set(19.)
    camera.GetHorizontalApertureAttr().Set(24.)
    camera.GetVerticalApertureAttr().Set(13.5)
    camera.GetClippingRangeAttr().Set(Gf.Vec2f(0.05, 500.))
    eye, center = Gf.Vec3d(-5.7, .65, 3.05), Gf.Vec3d(-6.9, 4.5, 1.15)
    camera.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye, center, Gf.Vec3d(0, 0, 1)).GetInverse())
    layer.Save()


def verify(dest):
    layers, assets, missing = UsdUtils.ComputeAllDependencies(str(dest / ROOT))
    if missing:
        raise ValueError(f"미해결 참조 {missing}")
    paths = [Path(layer.realPath) for layer in layers] + [Path(p) for p in assets]
    mdl = Path.home() / "isaacsim/kit/mdl/core"
    for path in paths:
        path = path.resolve(strict=True)
        if not path.is_relative_to(dest) and not (path.suffix == ".mdl" and path.is_relative_to(mdl)):
            raise ValueError(f"외부 참조 {path}")
    stage = Usd.Stage.Open(str(dest / ROOT))
    for path in (VIEW, "/World/Spot/body/arm0_link_wr1/rake/tooth3", "/World/PostFireWorld/Trees/Tree_07"):
        if not stage.GetPrimAtPath(path):
            raise ValueError(f"구성 누락 {path}")
    if sum(p.IsA(UsdPhysics.RevoluteJoint) for p in stage.Traverse()) != 12:
        raise ValueError("보행 관절 수 불일치")
    print(f"USD 레이어 {len(layers)}개, 기타 참조 {len(assets)}개, 미해결 0개")


def build():
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    if TARGET.exists():
        raise FileExistsError(f"기존 V1 보존 · {TARGET}")
    with TemporaryDirectory(dir=TARGET.parent) as tmp:
        dest = Path(tmp).resolve() / TARGET.name
        copy_inputs(dest)
        make_scene(dest)
        verify(dest)
        files = sorted(p for p in dest.rglob("*") if p.is_file())
        with (dest / "SHA256SUMS").open("x", encoding="utf-8") as f:
            for path in files:
                f.write(f"{sha256(path.read_bytes()).hexdigest()}  {path.relative_to(dest)}\n")
        dest.rename(TARGET)
    print(TARGET / ROOT)


if __name__ == "__main__":
    build()
