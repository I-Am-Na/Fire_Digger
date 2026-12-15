"""일반 Smooth 촬영 장면 위에 낙엽 더미별 매립 잔불을 배치하는 시험 레이어를 만든다.
2개는 더미에 묻고 6개는 원위치에 노출한다. 잔불·Flow 방출구·확인 카메라 8세트를 유지한다.
지면·낙엽·돌·통나무·그루터기의 클래스와 기준 온도를 별도 USD 라벨로 저장한다.
상공 열화상용 정답 좌표를 분리하며 원본 지형, 충돌체, 촬영 설정은 보존한다.
"""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdSemantics

from runtime.litter_rake import label_temperatures
import create_smooth_effects as base
from create_smooth_effects import ROOT, SMOKE, WORLD, RGB, require

OUT = WORLD / "effects_litter"
CAMERAS = "/World/Check/Cameras"
EMBERS = ROOT + "/Embers"
LABEL = "buried_ember_zone"


def obstacle_labels(stage, *, write=False):
    for group, label in (("Rocks", "rock"), ("Logs", "log"), ("Stumps", "stump")):
        objects = stage.GetPrimAtPath(f"{ROOT}/{group}").GetChildren()
        require(len(objects) == 8, f"{group} 객체 수 확인")
        for prim in objects:
            attr = prim.GetAttribute("semantics:labels:class")
            if write and not (attr and attr.HasAuthoredValue()):
                UsdSemantics.LabelsAPI.Apply(prim, "class").CreateLabelsAttr([label])
            require(list(prim.GetAttribute("semantics:labels:class").Get() or []) == [label],
                    f"{prim.GetPath()} 클래스 {label} 확인")


def surface(stage, pile):
    mesh = UsdGeom.Mesh.Get(stage, ROOT + "/Litter/" + pile["id"] + "/Base")
    transform = mesh.ComputeLocalToWorldTransform(0)
    vertices = np.array([transform.Transform(Gf.Vec3d(v)) for v in mesh.GetPointsAttr().Get()])
    center = vertices[0]
    np.testing.assert_allclose(center[:2], [pile["x"], pile["y"]], atol=.001)
    # 중심과 맞닿은 삼각형의 바깥쪽 꼭짓점으로 국소 경사를 구한다.
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    ring = np.unique(faces[(faces == 0).any(axis=1)])
    offsets = vertices[ring[ring != 0]] - center
    slope = np.linalg.lstsq(offsets[:, :2], offsets[:, 2], rcond=None)[0]
    normal = Gf.Vec3d(-slope[0], -slope[1], 1.).GetNormalized()
    return Gf.Vec3d(*center), normal, offsets


def build(folder, piles):
    stage = base.overlay(folder / RGB, "../effects_capture/" + RGB)
    obstacle_labels(stage, write=True)
    originals = json.loads((WORLD / "embers_gt.json").read_text())["embers"]
    cover = base.thermal_profile()["thermal_sim_node"]["ros__parameters"]["default_cover_cm"]
    entries = []
    for i, e in enumerate(originals):
        ember = stage.GetPrimAtPath(e["prim_path"])
        smoke = stage.GetPrimAtPath(SMOKE + "/" + e["id"])
        camera = stage.GetPrimAtPath(CAMERAS + "/" + e["id"])
        if i >= len(piles):
            entries.append(e)
            continue
        pile = piles[i]
        top, normal, _ = surface(stage, pile)
        center = top - Gf.Vec3d(0, 0, cover / 100.)
        pose = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), normal))
        UsdGeom.Xformable(ember).MakeMatrixXform().Set(pose.SetTranslateOnly(center))
        ember.GetChild("Disc").GetAttribute("xformOp:translate").Set(Gf.Vec3d(0))
        ember.GetAttribute("semantics:labels:class").Set([LABEL])
        litter = stage.GetPrimAtPath(ROOT + "/Litter/" + pile["id"])
        UsdSemantics.LabelsAPI.Apply(litter, "class").CreateLabelsAttr(["soil_cover"])
        smoke_pos = top + Gf.Vec3d(0, 0, pile["fluff_m"] + base.pilot["smoke_radius"])
        smoke.GetAttribute("xformOp:translate").Set(smoke_pos)
        eye = top + Gf.Vec3d(-1.6 if top[0] > 0 else 1.6, -1.5 if top[1] > 0 else 1.5, 1.15)
        look = Gf.Matrix4d().SetLookAt(eye, top + Gf.Vec3d(0, 0, .4), Gf.Vec3d(0, 0, 1))
        camera.GetAttribute("xformOp:transform").Set(look.GetInverse())
        entries.append(dict(id=e["id"], prim_path=e["prim_path"], pile=pile["id"], label=LABEL,
                            x=center[0], y=center[1], z=center[2], cover_cm=cover))
    label_temperatures(stage, base.OUT, persist=True)
    stage.GetRootLayer().Save()
    (folder / "embers_gt.json").write_text(json.dumps({"embers": entries}, indent=2) + "\n")
    shutil.copyfile(base.OUT / "vision_smooth.yaml", folder / "vision_smooth.yaml")


def check(folder, piles):
    # 실제 뷰어와 똑같이 /World만 참조한다.
    stage = Usd.Stage.CreateInMemory()
    stage.OverridePrim("/World").GetReferences().AddReference(str(folder / RGB), "/World")
    obstacle_labels(stage)
    entries = json.loads((folder / "embers_gt.json").read_text())["embers"]
    originals = json.loads((WORLD / "embers_gt.json").read_text())["embers"]
    require(len(piles) == 2 and len(entries) == len(originals) == 8, "매립 2개와 노출 6개 확인")
    require(entries[2:] == originals[2:], "노출 잔불의 좌표와 라벨 확인")
    for e in entries:
        name = e["id"]
        require(stage.GetPrimAtPath(f"{CAMERAS}/{name}").IsActive(), name + " 카메라")
        smoke = stage.GetPrimAtPath(f"{SMOKE}/{name}")
        require(sum(p.GetTypeName() == "FlowEmitterSphere" for p in Usd.PrimRange(smoke)) == 1,
                name + " 방출구")
        if e["label"] == "exposed_ember":
            prim = stage.GetPrimAtPath(e["prim_path"])
            require(list(prim.GetAttribute("semantics:labels:class").Get()) == [e["label"]], name)
            np.testing.assert_allclose(smoke.GetAttribute("xformOp:translate").Get(),
                                       [e["x"], e["y"], e["z"] - e["thickness_m"]/2
                                        + base.pilot["smoke_radius"]], atol=.001)
    for root in (EMBERS, SMOKE):
        require({p.GetName() for p in stage.GetPrimAtPath(root).GetChildren()} ==
                {e["id"] for e in entries}, root)
    types = [p.GetTypeName() for p in stage.Traverse()]
    for name in ("FlowEmitterSphere", "FlowSimulate", "FlowRender", "FlowOffscreen"):
        require(types.count(name) == (len(entries) if name == "FlowEmitterSphere" else 1), name)
    source = Usd.Stage.Open(str(base.OUT / RGB))
    def collisions(scene):
        return {p.GetPath() for p in scene.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)}
    require(collisions(stage) == collisions(source), "충돌체 변경")
    require((folder / "vision_smooth.yaml").read_bytes() == (base.OUT / "vision_smooth.yaml").read_bytes(),
            "열화상 설정 불일치")
    for e, pile in zip(entries, piles):
        top, normal, ring = surface(stage, pile)
        ember = stage.GetPrimAtPath(e["prim_path"])
        require(e["pile"] == pile["id"] and e["label"] == LABEL and
                list(ember.GetAttribute("semantics:labels:class").Get()) == [LABEL], e["id"])
        disc = UsdGeom.Capsule(ember.GetChild("Disc"))
        world = disc.ComputeLocalToWorldTransform(0)
        center = world.ExtractTranslation()
        np.testing.assert_allclose(center, [e[k] for k in "xyz"], atol=1e-6)
        np.testing.assert_allclose(top - center, [0, 0, e["cover_cm"]/100], atol=1e-6)
        # 원판 전체가 첫 삼각형 고리 안에 있고 최상단이 가장 낮은 접평면보다 아래인지 확인한다.
        radius = disc.GetRadiusAttr().Get()
        height = disc.GetHeightAttr().Get()/2 + radius
        axis = world.TransformDir(Gf.Vec3d(0, 0, 1))
        np.testing.assert_allclose(axis.GetNormalized(), normal, atol=1e-6)
        edges = (ring + np.roll(ring, 1, axis=0)) / 2
        require(np.linalg.norm(edges[:, :2], axis=1).min() > radius + height*axis.GetLength(), "원판 범위")
        gap = Gf.Dot(top-center, normal) + min(0., (ring @ np.array(normal)).min()) - height*axis.GetLength()
        require(gap > 0, "잔불이 낙엽 표면에 노출됨")
        smoke = stage.GetPrimAtPath(SMOKE + "/" + e["id"])
        np.testing.assert_allclose(smoke.GetAttribute("xformOp:translate").Get(),
                                   top + Gf.Vec3d(0, 0, pile["fluff_m"] + base.pilot["smoke_radius"]))
        print(f"{pile['id']} · {e['id']} · 중심 깊이 {e['cover_cm']} cm · 표면 여유 ≥ {gap*1000:.1f} mm")
    print(f"잔불 8 (매립 2 · 노출 6) · 연기 8 · 충돌체 {len(collisions(stage))} · {OUT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    piles = json.loads((WORLD / "world_gt.json").read_text())["litter"]
    require((base.OUT / RGB).is_file(), "먼저 smooth_effects.sh build 실행")
    if args.check:
        check(OUT, piles)
    else:
        require(not OUT.exists(), "기존 결과 보호. litter-check 사용")
        with tempfile.TemporaryDirectory(dir=WORLD) as tmp:
            folder = Path(tmp)
            build(folder, piles)
            check(folder, piles)
            folder.rename(OUT)
