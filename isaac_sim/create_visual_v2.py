"""기존 Smooth 지형에 낙엽 시각 효과를 얹은 별도 USD 레이어를 만든다.
기존 effects_litter를 참조하고 조명·표면색·잎 수만 저장한다.
원본과 같은 충돌체 및 물리 재질을 사용하는지 앱 없이 검사한다.
"""
import argparse
from pathlib import Path
import tempfile

from pxr import Sdf, Usd, UsdGeom, UsdPhysics

from runtime.litter_lighting import darken_background
from runtime.litter_rake import ROOT, thin_leaves

HERE = Path(__file__).resolve().parent
BASE = HERE / "postfire_world_refined_smooth/effects_litter/Smooth_Embers.usda"
OUT = HERE / "postfire_world_visual_v2/Smooth_Visual_V2.usdc"


def check(scene, source):
    def physics(stage):
        # 속성의 최상위 원본 레이어까지 비교한다. 대형 메시 배열 복사는 필요 없다.
        result = {}
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.CollisionAPI) or prim.HasAPI(UsdPhysics.MaterialAPI):
                result[str(prim.GetPath())] = {
                    str(prop.GetName()): [(spec.layer.identifier, spec.path) for spec in prop.GetPropertyStack()]
                    for prop in prim.GetProperties() if prop.GetName() != "primvars:displayColor"
                }
        return result

    if physics(scene) != physics(source):
        raise ValueError("물리 재질 또는 충돌 속성이 원본과 다릅니다.")
    if sum(p.HasAPI(UsdPhysics.CollisionAPI) for p in scene.Traverse()) != 27:
        raise ValueError("충돌체 개수 확인 필요")
    if sum(p.GetTypeName() == "FlowEmitterSphere" for p in scene.Traverse()) != 8:
        raise ValueError("연기 방출구 개수 확인 필요")
    for i in range(2):
        leaves = UsdGeom.Mesh.Get(scene, f"{ROOT}/Litter/Litter_{i:02d}/Leaves")
        if len(leaves.GetFaceVertexCountsAttr().Get()) != 500:
            raise ValueError("낙엽 수 확인 필요")
    print("시각 V2 · 원본 충돌체 27개 및 물리 재질 일치 · 연기 8개 · 낙엽 500장씩")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    source = Usd.Stage.Open(str(BASE))
    if args.check or OUT.exists():
        check(Usd.Stage.Open(str(OUT)), source)
        return
    stage = Usd.Stage.Open(source.GetRootLayer(), Sdf.Layer.CreateAnonymous())
    darken_background(stage)
    thin_leaves(stage)
    OUT.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        path = Path(tmp) / OUT.name
        layer = Sdf.Layer.CreateNew(str(path))
        layer.TransferContent(stage.GetSessionLayer())
        layer.subLayerPaths = ["../" + BASE.relative_to(HERE).as_posix()]
        layer.defaultPrim = "World"
        scene = Usd.Stage.Open(layer)
        UsdGeom.SetStageMetersPerUnit(scene, 1.)
        UsdGeom.SetStageUpAxis(scene, UsdGeom.Tokens.z)
        scene.SetTimeCodesPerSecond(60)
        scene.SetEndTimeCode(3600)
        layer.Save()
        check(scene, source)
        path.rename(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
