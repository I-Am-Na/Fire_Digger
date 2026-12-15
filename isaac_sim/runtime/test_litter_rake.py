"""Isaac Sim 앱 없이 Smooth USD 낙엽 두 더미의 반응을 검사한다.
공중 이동과 정지, 실제 지면을 따른 갈퀴 이동을 비교한다.
클래스·온도, 원본 레이어와 보행용 충돌 메시 보존을 확인한다.
"""
import json
import os
from pathlib import Path

import numpy as np
from pxr import Usd, UsdPhysics

from litter_rake import LitterRake, ROOT, label_temperatures, thin_leaves


SUFFIX = {"v2": "_v2", "v2-low": "_v2_low"}.get(os.getenv("FIRE_DIGGER_SMOOTH_VERSION"), "")


def test_litter(reduced=True):
    world = Path(__file__).resolve().parents[1] / ("postfire_world_refined_smooth" + SUFFIX)
    folder = world / "effects_litter"
    heights = np.load(world / "terrain_height.npy")
    meta = json.loads((world / "terrain_meta.json").read_text())

    def ground(x, y):
        return heights[round((y-meta["origin_y"])/meta["resolution"]),
                       round((x-meta["origin_x"])/meta["resolution"])]

    stage = Usd.Stage.CreateInMemory()
    stage.OverridePrim("/World").GetReferences().AddReference(str(folder / "Smooth_Embers.usda"), "/World")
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
    for pile in rake.piles:
        if reduced:
            assert pile.quads.shape == (500, 4, 3)
            assert len(pile.leaves.GetFaceVertexCountsAttr().Get()) == 500
            assert len(pile.leaves.GetPrim().GetAttribute("primvars:st").Get()) == 2000
            np.testing.assert_array_equal(pile.leaves.GetFaceVertexIndicesAttr().Get(), np.arange(2000))
        old = pile.quads.copy()
        other = next(p for p in rake.piles if p is not pile)
        untouched = other.quads.copy()
        base = pile.skin.GetPrim().GetParent().GetChild("Base")
        assert base.HasAPI(UsdPhysics.CollisionAPI) and not pile.skin.GetPrim().HasAPI(UsdPhysics.CollisionAPI)

        def drag(offset):
            rake.reset_path()
            for dx in np.linspace(.35, -.35, 36):
                xy = pile.center + np.array([(dx, y) for y in (-.105, -.035, .035, .105)])
                tips = np.column_stack((xy, pile.mound(xy) + offset))
                rake.update(tips)
                rake.update(tips)

        drag(.3)
        np.testing.assert_array_equal(old, pile.quads)
        assert not pile.depth.any()
        drag(-.02)
        moved = pile.quads[:, 0, 0] - old[:, 0, 0]
        assert moved.min() < -.1 and moved.max() == 0
        assert pile.exposed and list(pile.ember.GetAttribute("semantics:labels:class").Get()) == ["exposed_ember"]
        if reduced:
            # 큰 잎의 모서리가 쓸기 후 잔불 중심을 덮지 않는지 위에서 투영해 검사한다.
            v = pile.quads[:, :, :2] - pile.center
            w = np.roll(v, 1, axis=1)
            cross = v[:, :, 0] * w[:, :, 1] - v[:, :, 1] * w[:, :, 0]
            assert not ((cross >= 0).all(axis=1) | (cross <= 0).all(axis=1)).any()
        np.testing.assert_array_equal(other.quads, untouched)
        np.testing.assert_array_equal(pile.vertices, np.array(base.GetAttribute("points").Get()))
        print(pile.ember.GetName(), "moved", np.count_nonzero(moved))
    assert original == stage.GetRootLayer().ExportToString()


if __name__ == "__main__":
    test_litter(False)
    test_litter(True)

