"""Isaac Sim 앱 없이 Smooth 기본 맵과 탄 나무 맵의 더미별 낙엽 수와 반응을 검사한다.
공중 이동과 정지, 실제 지면을 따른 갈퀴 이동을 비교한다.
카메라에 보이는 잔불의 클래스·온도와 원본 레이어 및 보행용 충돌 메시 보존을 확인한다.
Stop을 반복해도 잎과 둔덕, 매립 라벨이 복원되고 같은 궤적으로 재굴착되는지 검사한다.
"""
import json
import os
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

from litter_rake import LitterRake, ROOT, label_temperatures, thin_leaves


SUFFIX = {"v2": "_v2", "v2-low": "_v2_low"}.get(os.getenv("FIRE_DIGGER_SMOOTH_VERSION"), "")


def test_litter(reduced=True, *, trees=False):
    suffix = "_v2_low" if trees else SUFFIX
    world = Path(__file__).resolve().parents[1] / ("postfire_world_refined_smooth" + suffix)
    folder = world / "effects_litter"
    heights = np.load(world / "terrain_height.npy")
    meta = json.loads((world / "terrain_meta.json").read_text())

    def ground(x, y):
        return heights[round((y-meta["origin_y"])/meta["resolution"]),
                       round((x-meta["origin_x"])/meta["resolution"])]

    stage = Usd.Stage.CreateInMemory()
    scene = "Smooth_Trees.usda" if trees else "Smooth_Embers.usda"
    stage.OverridePrim("/World").GetReferences().AddReference(str(folder / scene), "/World")
    original = stage.GetRootLayer().ExportToString()
    if reduced:
        thin_leaves(stage)
    label_temperatures(stage, folder)
    root = stage.GetPrimAtPath(ROOT)
    for group in ("Rocks", "Logs", "Stumps", "Litter"):
        for prim in root.GetChild(group).GetChildren():
            assert list(prim.GetAttribute("semantics:labels:temperature").Get()) == ["21" if group == "Rocks" else "20"]
    rake = LitterRake(stage, folder, ground)
    assert len(rake.piles) == 2

    def visible_ember(pile):
        visible = [p for p in (pile.ember, pile.exposed_prim)
                   if UsdGeom.Imageable(p.GetChild("Disc")).ComputeVisibility() != UsdGeom.Tokens.invisible]
        assert len(visible) == 1
        return visible[0]

    for pile in rake.piles:
        assert visible_ember(pile) == pile.ember
        assert list(pile.ember.GetAttribute("semantics:labels:class").Get()) == ["buried_ember_zone"]
        assert list(pile.exposed_prim.GetAttribute("semantics:labels:class").Get()) == ["exposed_ember"]
        original_disc = pile.ember.GetChild("Disc")
        exposed_disc = pile.exposed_prim.GetChild("Disc")
        assert (UsdGeom.Xformable(original_disc).ComputeLocalToWorldTransform(0)
                == UsdGeom.Xformable(exposed_disc).ComputeLocalToWorldTransform(0))
        assert (original_disc.GetRelationship("material:binding").GetTargets()
                == exposed_disc.GetRelationship("material:binding").GetTargets())
        assert (pile.ember.GetAttribute("semantics:labels:temperature").Get()
                == pile.exposed_prim.GetAttribute("semantics:labels:temperature").Get())
        if reduced:
            count = 250 if trees else 500
            assert pile.quads.shape == (count, 4, 3)
            assert len(pile.leaves.GetFaceVertexCountsAttr().Get()) == count
            assert len(pile.leaves.GetPrim().GetAttribute("primvars:st").Get()) == 4 * count
            np.testing.assert_array_equal(pile.leaves.GetFaceVertexIndicesAttr().Get(), np.arange(4 * count))
        old = pile.quads.copy()
        other = next(p for p in rake.piles if p is not pile)
        untouched = other.quads.copy()
        base = pile.skin.GetPrim().GetParent().GetChild("Base")
        assert base.HasAPI(UsdPhysics.CollisionAPI) and not pile.skin.GetPrim().HasAPI(UsdPhysics.CollisionAPI)

        # 탄 나무 맵에서는 buried·buried2 출발 방향으로 접근한 뒤 50 cm 후진하는 궤적을 쓴다.
        axis = np.array([1., 0.])
        stroke = np.linspace(.35, -.35, 36)
        if trees:
            spawn = {"Ember_00": (-.0719, -4.9341), "Ember_01": (-2.1616, 7.3795)}
            delta = pile.center - spawn[pile.ember.GetName()]
            axis = delta / np.linalg.norm(delta)
            stroke = np.linspace(.12, -.38, 51)
        lateral = np.array([-.105, -.035, .035, .105])[:, None] * [-axis[1], axis[0]]

        def drag(offset):
            rake.reset_path()
            for dx in stroke:
                xy = pile.center + dx * axis + lateral
                tips = np.column_stack((xy, pile.mound(xy) + offset))
                rake.update(tips)
                rake.update(tips)

        def covers_center(quads):
            v = quads[:, :, :2] - pile.center
            w = np.roll(v, 1, axis=1)
            cross = v[:, :, 0] * w[:, :, 1] - v[:, :, 1] * w[:, :, 0]
            return ((cross >= 0).all(axis=1) | (cross <= 0).all(axis=1)).any()

        if trees and reduced:
            assert covers_center(old)
        drag(.3)
        assert visible_ember(pile) == pile.ember
        np.testing.assert_array_equal(old, pile.quads)
        assert not pile.depth.any()
        drag(-.02)
        moved = (pile.quads[:, 0, :2] - old[:, 0, :2]) @ axis
        assert moved.min() < -.1 and moved.max() == 0
        assert pile.exposed and list(pile.ember.GetAttribute("semantics:labels:class").Get()) == ["exposed_ember"]
        assert visible_ember(pile) == pile.exposed_prim
        assert list(visible_ember(pile).GetAttribute("semantics:labels:class").Get()) == ["exposed_ember"]
        if reduced:
            # 큰 잎의 모서리가 쓸기 후 잔불 중심을 덮지 않는지 위에서 투영해 검사한다.
            assert not covers_center(pile.quads)
        np.testing.assert_array_equal(other.quads, untouched)
        np.testing.assert_array_equal(pile.vertices, np.array(base.GetAttribute("points").Get()))
        print(pile.ember.GetName(), "moved", np.count_nonzero(moved))
        swept = pile.quads.copy()
        rake.reset()
        rake.reset()
        assert rake.previous is None
        assert not pile.depth.any() and not pile.exposed
        assert visible_ember(pile) == pile.ember
        assert list(pile.ember.GetAttribute("semantics:labels:class").Get()) == ["buried_ember_zone"]
        np.testing.assert_array_equal(pile.quads, old)
        np.testing.assert_array_equal(pile.leaves.GetPointsAttr().Get(), old.reshape(-1, 3))
        np.testing.assert_array_equal(pile.skin.GetPointsAttr().Get(), pile.vertices)
        drag(-.02)
        assert pile.exposed and visible_ember(pile) == pile.exposed_prim
        np.testing.assert_array_equal(pile.quads, swept)
        rake.reset()
    assert original == stage.GetRootLayer().ExportToString()


if __name__ == "__main__":
    test_litter(False)
    test_litter(True)
    if SUFFIX == "_v2_low":
        test_litter(trees=True)

