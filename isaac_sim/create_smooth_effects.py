"""Smooth 원본 또는 지형 V2 장면에 Git 촬영 코드의 pilot Flow 연기와 잔불 라벨을 추가한다.
ember_vision의 열 확산 모델로 별도 열화상 지도를 생성하며 RGB 재질은 유지한다.
원본 USD·정답·충돌은 보존한다. Isaac Sim 앱 없이 smooth_effects.sh에서 실행한다.
"""
import argparse
import json
import os
import runpy
import tempfile
from pathlib import Path

import cv2
import numpy as np
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdSemantics

from ember_vision.evaluation import load_gt_file
from ember_vision.image_utils import colorize_spec_thermal, draw_color_bar, SPEC_TICKS
from ember_vision.thermal_model import HeatSpreadParams, ThermalParams, ThermalSimulator

HERE = Path(__file__).resolve().parent
SUFFIX = {"v2": "_v2", "v2-low": "_v2_low"}.get(os.environ.get("FIRE_DIGGER_SMOOTH_VERSION"), "")
WORLD = HERE / f"postfire_world_refined_smooth{SUFFIX}"
SOURCE = WORLD / f"Spot_STEP2_refined_smooth{SUFFIX}.usdc"
VISION = HERE.parent / "ros2_ws/src/ember_vision/config/vision.yaml"
OUT = WORLD / "effects_capture"
CAPTURE = VISION.parents[1] / "tools/capture_smoke_dataset.py"
SMOKE = "/World/PostFireSmoke"
RGB = "Smooth_Embers.usda"
ROOT = "/World/PostFireWorld"
capture = runpy.run_path(str(CAPTURE))
pilot = capture["_build_clip_specs"]("pilot")[0]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def overlay(path, base):
    stage = Usd.Stage.CreateNew(str(path))
    layer = stage.GetRootLayer()
    layer.subLayerPaths = [base]
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetTimeCodesPerSecond(60)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(3600)
    return stage


def capture_smoke(stage, path, center):
    # 새 USD에 기록하므로 타임라인 정지·앱 갱신은 필요 없다.
    return capture["_create_smoke_emitter"](
        stage, None, prim_path=path, xyz=center, radius_m=pilot["smoke_radius"],
        smoke_amount=pilot["smoke_amount"], temperature=pilot["temperature"],
        wind_xyz=pilot["wind"], attenuation=pilot["attenuation"], layer=1, timeline=False)


def add_effects(folder, embers):
    stage = overlay(folder / RGB, "../" + SOURCE.name)
    require(not stage.GetPrimAtPath("/World/Embers"), "잔불 중복")
    UsdGeom.Xform.Define(stage, SMOKE)
    for e in embers:
        prim = stage.GetPrimAtPath(e["prim_path"])
        require(prim and prim.GetChild("Disc") and e["label"] == "exposed_ember", e["id"])
        center = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0).ExtractTranslation()
        np.testing.assert_allclose(center, [e["x"], e["y"], e["z"] - e["thickness_m"]/2], atol=0.001)
        for key, value in (("class", e["label"]), ("temperature", str(e["temp_c"]))):
            UsdSemantics.LabelsAPI.Apply(prim, key).CreateLabelsAttr([value])
        path = SMOKE + "/" + e["id"]
        root = capture_smoke(stage, path, center)
        if e is not embers[0]:
            # 모든 방출구가 촬영 코드와 같은 layer 1을 사용하므로 시뮬레이터와 렌더러는 한 벌만 둔다.
            for child in root.GetChildren():
                if child.GetTypeName() != "FlowEmitterSphere":
                    stage.RemovePrim(child.GetPath())
        # 맵 안쪽에서 잔불과 연기 기둥을 함께 바라본다.
        eye = center + Gf.Vec3d(-1.6 if center[0] > 0 else 1.6, -1.5 if center[1] > 0 else 1.5, 1.15)
        target = center + Gf.Vec3d(0, 0, 0.55)
        cam = UsdGeom.Camera.Define(stage, "/World/Check/Cameras/" + e["id"])
        cam.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1)).GetInverse())
        cam.CreateFocalLengthAttr(16.0)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 100))
    wire = stage.GetPrimAtPath("/World/Check/Wire")
    if wire:  # 지형 V2에는 검사선이 없다.
        wire.SetActive(False)
    camera = {"boundCamera": "/World/Check/Cameras/Ember_01"}
    render = Sdf.Layer.FindOrOpen(capture["_find_flow_preset"]()).customLayerData["renderSettings"]
    stage.GetRootLayer().customLayerData = {"cameraSettings": camera, "renderSettings": render}
    stage.GetRootLayer().Save()


def thermal_profile():
    config = yaml.safe_load(VISION.read_text(encoding="utf-8"))
    params = config["thermal_sim_node"]["ros__parameters"]
    params["heat_spread"]["enabled"] = True
    # PC A의 센서 그래프가 직접 발행하는 월드 원점 프레임.
    params["target_frame"] = "odom"
    return config


def heat_field(stage):
    params = thermal_profile()["thermal_sim_node"]["ros__parameters"]
    spread = params["heat_spread"]
    sim = ThermalSimulator(ThermalParams(
        ambient_c=params["ambient_c"], noise_k=0., ground_variation_k=0.,
        heat_spread=HeatSpreadParams(enabled=True, length_m=spread["length_m"],
                                     max_radius_m=spread["max_radius_m"])))
    ground = UsdGeom.Mesh(stage.GetPrimAtPath(ROOT + "/Terrain"))
    height = np.load(WORLD / "terrain_height.npy")
    # USD 정점 순서는 X 우선이고 높이 배열은 [Y, X]다.
    points = np.asarray(ground.GetPointsAttr().Get()).reshape(*height.T.shape, 3)
    np.testing.assert_allclose(points[..., 2], height.T, atol=1e-5)
    gt = load_gt_file(WORLD / "embers_gt.json")
    return sim.render(np.zeros(points.shape[:2], np.int32), {0: "ground"}, points=points, ground_truth=gt)


def heat_preview(stage):
    bgr = colorize_spec_thermal(heat_field(stage))
    top = np.ascontiguousarray(bgr.transpose(1, 0, 2)[::-1])
    draw_color_bar(top, SPEC_TICKS)
    return top


def validate(folder, embers):
    source = Usd.Stage.Open(str(SOURCE))
    stage = Usd.Stage.Open(str(folder / RGB))

    def collisions(scene):
        return {str(p.GetPath()) for p in scene.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)}

    original = collisions(source)
    require(len(original) == 27 and collisions(stage) == original, "원본 충돌체 변경")
    for path in (ROOT + "/Terrain", ROOT + "/Looks"):
        require(not stage.GetRootLayer().GetPrimAtPath(path), "RGB 지형 또는 재질 변경")
    types = [p.GetTypeName() for p in stage.Traverse()]
    require(types.count("FlowEmitterSphere") == len(embers) == 8, "잔불과 방출구 개수 불일치")
    for kind in ("FlowSimulate", "FlowRender", "FlowOffscreen"):
        require(types.count(kind) == 1, kind + " 중복 또는 누락")
    # 촬영 함수로 만든 단일 원본과 저장 후 다시 연 각 속성을 대조한다.
    ref = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(ref, 1.0)
    UsdGeom.SetStageUpAxis(ref, UsdGeom.Tokens.z)
    reference = capture_smoke(ref, "/Reference", (0, 0, 0))
    for i, e in enumerate(embers):
        prim = stage.GetPrimAtPath(e["prim_path"])
        for key, label in (("class", e["label"]), ("temperature", str(e["temp_c"]))):
            require(list(prim.GetAttribute("semantics:labels:" + key).Get()) == [label], e["id"])
        root = stage.GetPrimAtPath(SMOKE + "/" + e["id"])
        position = UsdGeom.Xformable(root).ComputeLocalToWorldTransform(0).ExtractTranslation()
        np.testing.assert_allclose(position, [e["x"], e["y"],
                                   e["z"] - e["thickness_m"]/2 + pilot["smoke_radius"]], atol=0.001)
        for item in Usd.PrimRange(reference):
            if item == reference or (i and item.GetTypeName() != "FlowEmitterSphere"):
                continue
            dest = stage.GetPrimAtPath(item.GetPath().ReplacePrefix(reference.GetPath(), root.GetPath()))
            require(dest and dest.GetTypeName() == item.GetTypeName(), str(item.GetPath()))
            for attr in item.GetAuthoredAttributes():
                require(dest.GetAttribute(attr.GetName()).Get() == attr.Get(), str(dest.GetPath()) + str(attr.GetName()))
    field = heat_field(stage)
    np.testing.assert_array_equal(cv2.imread(str(folder / "Smooth_Heat.png")), heat_preview(stage))
    require(np.isfinite(field).all(), "열 분포 오류")
    for e in embers:
        x, y = np.rint((np.array([e["x"], e["y"]]) + 10) * 40).astype(int)
        # 경계와 겹치지 않게 맵 안쪽으로 0.5 m 떨어진 표본도 확인한다.
        nearby = field[x + (20 if x < 400 else -20), y]
        require(field[x, y] > 220 and 20 < nearby < field[x, y], e["id"] + " 열 확산 오류")
    # 다른 브랜치에서 별도 ROS 노드를 추가해도 이 뷰어가 읽는 두 노드의 설정은 전부 대조한다.
    saved = yaml.safe_load((folder / "vision_smooth.yaml").read_text())
    expected = thermal_profile()
    for node in ("thermal_sim_node", "hotspot_detector_node"):
        require(saved.get(node) == expected[node], f"{node} 설정 변경")
    print(f"일반 Smooth · {pilot['name']} · 잔불 8 · 연기 8 · 충돌체 {len(original)} · 지면 {field.min():.1f}~{field.max():.1f}°C")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    embers = json.loads((WORLD / "embers_gt.json").read_text())["embers"]
    if args.check:
        validate(OUT, embers)
        return
    require(not OUT.exists(), f"기존 결과 보호. 검사하려면 check 사용: {OUT}")
    with tempfile.TemporaryDirectory(dir=WORLD) as temp:
        folder = Path(temp)
        add_effects(folder, embers)
        top = heat_preview(Usd.Stage.Open(str(folder / RGB)))
        require(cv2.imwrite(str(folder / "Smooth_Heat.png"), top), "열 분포 저장 실패")
        (folder / "vision_smooth.yaml").write_text(
            "# 일반 Smooth 열원 번짐 설정. ember_vision의 vision.yaml에서 생성.\n"
            "# 열 확산을 켜고 PC A의 odom 원점을 사용한다.\n"
            "# 잔불 좌표는 smooth_effects.sh에서 별도로 전달한다.\n"
            + yaml.safe_dump(thermal_profile(), allow_unicode=True, sort_keys=False), encoding="utf-8")
        validate(folder, embers)
        folder.rename(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
