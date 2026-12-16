"""V2-low 낙엽 장면의 그루터기 8개를 같은 위치의 탄 나무로 교체한다.
기존 Smooth_Embers.usda 위에 별도 레이어를 얹어 원본 지형·잔불·연기를 보존한다.
직접 열기용 조명 레이어가 있는 지도는 나무를 재생성할 때 지형 색상도 다시 계산한다.
사방 Depth용 나무 메시, tree 라벨과 Spot 보행용 줄기 충돌체를 앱 없이 검사한다.
"""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import yaml
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdSemantics, UsdShade

HERE = Path(__file__).resolve().parent
WORLD = HERE / "postfire_world_refined_smooth_v2_low"
FOLDER = WORLD / "effects_litter"
BASE = FOLDER / "Smooth_Embers.usda"
SCENE = FOLDER / "Smooth_Trees.usda"
ASSET = HERE / "assets/dead_tree/dead_tree.usd"
ROOT = "/World/PostFireWorld"
TREES = ROOT + "/Trees"
STUMPS = ROOT + "/Stumps"
# 가장자리 나무의 넓은 가지는 맵 경계를 따라 돌린다. 원본 높이는 5 m다.
POSES = [(95, .98), (12, .94), (113, 1.06), (66, 1.0),
         (92, .91), (335, 1.09), (5, .96), (89, 1.02)]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text())


def ground(h, meta, xy):
    # V2-low 지형과 같은 대각선으로 나눈 두 삼각형 위의 높이.
    uv = (xy - [meta["origin_x"], meta["origin_y"]]) / meta["resolution"]
    i, j = np.minimum(np.floor(uv).astype(int), np.array(h.shape[::-1]) - 2).T
    u, v = uv.T - [i, j]
    return (h[j, i] * (1 - np.maximum(u, v)) + h[j+1, i+1] * np.minimum(u, v)
            + h[j, i+1] * np.maximum(0, u-v) + h[j+1, i] * np.maximum(0, v-u))


def stumps(stage):
    return [stage.GetPrimAtPath(f"{STUMPS}/Stump_{i:02d}") for i in range(len(POSES))]


def plant(stage, old, index, terrain, meta, temp):
    x, y, _ = old.GetAttribute("xformOp:translate").Get()
    yaw, scale = POSES[index]
    z = float(ground(terrain, meta, np.array([[x, y]]))[0])
    material = old.GetChild("Collider").GetRelationship("material:binding:physics").GetTargets()
    old.SetActive(False)
    path = f"{TREES}/Tree_{index:02d}"
    tree = UsdGeom.Xform.Define(stage, path)
    tree.AddTranslateOp().Set(Gf.Vec3d(x, y, z))
    tree.AddRotateZOp().Set(yaw)
    for key, value in (("class", "tree"), ("temperature", temp)):
        UsdSemantics.LabelsAPI.Apply(tree.GetPrim(), key).CreateLabelsAttr([value])

    # 에셋 루트의 변환 순서를 건드리지 않고 Y-up 모델을 세운다.
    visual = UsdGeom.Xform.Define(stage, path + "/Visual")
    visual.AddTranslateOp().Set(Gf.Vec3d(0., 0., -.16))
    visual.AddRotateXOp().Set(90.)
    visual.AddScaleOp().Set(Gf.Vec3f(scale))
    model = stage.OverridePrim(path + "/Visual/Model")
    require(model.GetReferences().AddReference("../../assets/dead_tree/dead_tree.usd"), "나무 참조 실패")
    shader = stage.GetPrimAtPath(path + "/Visual/Model/Looks/material0/material0")
    shader.GetAttribute("inputs:base_color_factor").Set(Gf.Vec3f(.19, .15, .12))

    # Phase 5의 위쪽 출발 수직 광선이 가지를 지면으로 읽지 않도록 줄기에만 충돌을 둔다.
    body = UsdGeom.Cylinder.Define(stage, path + "/Collider")
    body.CreateAxisAttr("Z")
    body.CreateRadiusAttr(.22 * scale)
    body.CreateHeightAttr(1.8)
    body.AddTranslateOp().Set(Gf.Vec3d(0, 0, .7))
    body.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    p = body.GetPrim()
    UsdPhysics.CollisionAPI.Apply(p).CreateCollisionEnabledAttr(True)
    UsdShade.MaterialBindingAPI.Apply(p).Bind(
        UsdShade.Material.Get(stage, material[0]), materialPurpose="physics")


def check(path):
    # 실제 실행기처럼 /World 참조를 걸어 합성된 라벨과 충돌체를 확인한다.
    scene = Usd.Stage.CreateInMemory()
    require(scene.OverridePrim("/World").GetReferences().AddReference(str(path), "/World"), "장면 참조 실패")
    source = Usd.Stage.Open(str(BASE))
    require(not scene.GetPrimAtPath(STUMPS).GetChildren(), "기존 그루터기가 남아 있음")
    trees = scene.GetPrimAtPath(TREES).GetChildren()
    require(len(trees) == 8, "나무 수 불일치")
    terrain, meta = np.load(WORLD / "terrain_height.npy"), load(WORLD / "terrain_meta.json")
    rows = []
    for tree, old in zip(trees, stumps(source)):
        pos = np.array(tree.GetAttribute("xformOp:translate").Get())
        np.testing.assert_allclose(pos[:2], old.GetAttribute("xformOp:translate").Get()[:2], atol=1e-6)
        np.testing.assert_allclose(pos[2], ground(terrain, meta, pos[None, :2])[0], atol=1e-5)
        require(list(tree.GetAttribute("semantics:labels:class").Get()) == ["tree"], "tree 라벨 누락")
        require(tree.GetAttribute("semantics:labels:temperature").Get(), "기준 온도 누락")
        body = tree.GetChild("Collider")
        require(body.HasAPI(UsdPhysics.CollisionAPI) and body.GetAttribute("physics:collisionEnabled").Get(),
                "줄기 충돌 누락")
        require(body.GetRelationship("material:binding:physics").GetTargets() ==
                old.GetChild("Collider").GetRelationship("material:binding:physics").GetTargets(), "마찰 재질 변경")
        mesh, = [p for p in Usd.PrimRange(tree) if p.IsA(UsdGeom.Mesh)]
        xf = np.array(UsdGeom.Xformable(mesh).ComputeLocalToWorldTransform(0))
        points = np.asarray(mesh.GetAttribute("points").Get()) @ xf[:3, :3] + xf[3, :3]
        require(np.max(np.abs(points[:, :2])) <= 10., f"{tree.GetName()} 가지 맵 이탈")
        roots = points[points[:, 2] < points[:, 2].min() + .001]
        require(np.all(roots[:, 2] <= ground(terrain, meta, roots[:, :2])), "나무 밑동이 지면에서 뜸")
        height = float(points[:, 2].max() - pos[2])
        require(4.3 < height < 5.4, "나무 높이 또는 방향 확인 필요")
        rows.append(dict(id=tree.GetName(), x=pos[0], y=pos[1], z=pos[2], height_m=round(height, 3),
                         radius_m=body.GetAttribute("radius").Get(),
                         yaw_deg=tree.GetAttribute("xformOp:rotateZ").Get()))

    def collisions(stage):
        return {str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)}

    before, after = collisions(source), collisions(scene)
    require(before - after == {f"{p.GetPath()}/Collider" for p in stumps(source)}, "원본 충돌 변경")
    require(after - before == {f"{p.GetPath()}/Collider" for p in trees}, "추가 충돌 확인 필요")
    require(sum(p.GetTypeName() == "FlowEmitterSphere" for p in scene.Traverse()) == 8, "연기 수 불일치")
    embers = load(FOLDER / "embers_gt.json")["embers"]
    require(len(embers) == 8, "잔불 수 불일치")
    for ember in embers:
        label = scene.GetPrimAtPath(ember["prim_path"]).GetAttribute("semantics:labels:class").Get()
        require(ember["label"] in label, "잔불 라벨 변경")
    for name, targets in (("스폰", load(WORLD / "spawn_points.json")["points"]), ("잔불", embers)):
        gap = min(np.hypot(t["x"] - p["x"], t["y"] - p["y"]) - t["radius_m"]
                  for t in rows for p in targets)
        require(gap > .75, f"{name} 위치와 줄기 간섭")
        print(f"{name} {len(targets)}개 · 줄기 표면까지 최소 {gap:.2f} m")
    print(f"탄 나무 {len(rows)}그루 · 기존 그루터기 0개 · 충돌체 {len(after)}개 · 잔불·연기 각 8개")
    return dict(frame="map", unit="m", label="tree", trees=rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for file in (ASSET, BASE):
        require(file.is_file(), f"필수 파일 누락: {file}")
    gt = FOLDER / "trees_gt.json"
    if args.check:
        require(check(SCENE) == load(gt), "나무 좌표 파일 불일치")
        return
    cfg = yaml.safe_load((FOLDER / "vision_smooth.yaml").read_text())["thermal_sim_node"]["ros__parameters"]
    delta = dict(item.split(":") for item in cfg["fixed_deltas"])
    temp = f"{float(cfg['ambient_c']) + float(delta.get('tree', 0)):g}"
    with tempfile.NamedTemporaryFile(dir=FOLDER, suffix=".usda") as tmp:
        stage = Usd.Stage.CreateNew(tmp.name)
        stage.GetRootLayer().subLayerPaths = ["./" + BASE.name]
        source = Usd.Stage.Open(str(BASE))
        stage.SetTimeCodesPerSecond(source.GetTimeCodesPerSecond())
        stage.SetStartTimeCode(source.GetStartTimeCode())
        stage.SetEndTimeCode(source.GetEndTimeCode())
        stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
        UsdGeom.SetStageMetersPerUnit(stage, 1.)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.Xform.Define(stage, TREES)
        terrain, meta = np.load(WORLD / "terrain_height.npy"), load(WORLD / "terrain_meta.json")
        for i, old in enumerate(stumps(stage)):
            plant(stage, old, i, terrain, meta, temp)
        stage.GetRootLayer().Save()
        del stage
        data = check(Path(tmp.name))
        if (FOLDER / "Smooth_Lighting.usdc").is_file():
            from runtime.litter_lighting import save_tree_lighting
            save_tree_lighting(tmp.name)
        SCENE.write_bytes(Path(tmp.name).read_bytes())
        gt.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    print(SCENE)


if __name__ == "__main__":
    main()
