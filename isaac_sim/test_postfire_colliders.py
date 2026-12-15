"""PostFire 장애물 충돌체와 RL 내보내기를 Isaac Sim 앱 없이 검사한다.
OpenUSD 메모리 스테이지와 임시 파일만 사용한다.
스폰의 무작위 이동 한계와 장애물 간격을 검사하고 잔해 에셋이 있으면 실제 생성 함수도 대조한다.
"""

from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

import create_postfire_world as world


def world_points(prim):
    points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
    transform = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
    return np.array([transform.Transform(tuple(map(float, xyz))) for xyz in points])


class SpawnClearance(unittest.TestCase):
    def test_projected_triangle_distance(self):
        xy = np.zeros(2)
        for vertices, expected in (
            ([[-3, -2], [3, -2], [0, 3]], 0.),       # 사각형 전체가 삼각형 안
            ([[-2, 0], [2, 0], [-2, 0]], 0.),        # 수직 면의 투영이 사각형을 가로지름
            ([[1, -2], [1, 2], [1, 2]], .8),         # 긴 변 한가운데가 최근접
            ([[.5, .6], [.6, .6], [.5, .7]], .5),    # 변동 범위 모서리와 꼭짓점
            ([[0, .4], [0, .4], [0, .4]], .2),       # 점으로 투영되는 경우
        ):
            tri = np.array([vertices], dtype=float)
            for face in (tri, tri[:, ::-1]):
                self.assertAlmostEqual(world._spawn_distance(xy, face, .2), expected)

    def test_noise_boundary_default_and_original_order(self):
        obstacles = {"Log_00": np.array([[[0., -3.], [0., 3.], [0., 0.]]])}
        points = [dict(x=x, y=0.) for x in (2., .90, .95, -.96)]
        kept, checks = world._filter_spawns(points, obstacles)
        self.assertEqual(kept, [points[0], points[3]])
        self.assertEqual([row["new_index"] for row in checks], [0, None, None, 1])
        self.assertAlmostEqual(checks[1]["margin_m"], -.05)
        with self.assertRaises(ValueError):
            world._filter_spawns(points[1:], obstacles)

    def test_transformed_litter_excludes_spawn_but_terrain_does_not(self):
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(stage, .01)
        for group in ("Rocks", "Logs", "Stumps", "Litter"):
            UsdGeom.Xform.Define(stage, f"{world.ROOT}/{group}")
        path = world.ROOT + "/Litter/Litter_00"
        world._xform(stage, path, 100., (3., -1., .1))
        for name in (path + "/Mound", world.ROOT + "/Terrain"):
            cyl = UsdGeom.Cylinder.Define(stage, name)
            cyl.CreateRadiusAttr(30.)
            world._collider(cyl.GetPrim())
        obs = world._spawn_obstacles(stage)
        self.assertEqual(list(obs), ["Litter_00"])
        pts = [dict(x=0., y=0.), dict(x=3., y=-1.)]
        self.assertEqual(world._filter_spawns(pts, obs)[0], pts[:1])


class PostFireColliders(unittest.TestCase):
    def setUp(self):
        self.stage = Usd.Stage.CreateInMemory()
        self.phys = world._physics_mat(self.stage, "/World/Physics", .7, .5)
        self.path = world.ROOT + "/Stumps/Stump_00"

    def test_open_bottom_and_invalid_side(self):
        v = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [.3, .3, 1.]])
        f = np.array([[0, 1, 3], [1, 2, 3], [2, 0, 3]])
        points, faces = world._close_asset_base(v, f, self.path)
        np.testing.assert_array_equal(faces[:3], f)
        a, b, c = points[faces[3:]].transpose(1, 0, 2)
        self.assertTrue((np.cross(b - a, c - a)[:, 2] < 0).all())
        with self.assertRaises(ValueError):
            world._close_asset_base(v, f[:-1], self.path)

    def test_no_asset_preserves_original_shape(self):
        proxy = UsdGeom.Cylinder.Define(self.stage, self.path + "/Body").GetPrim()
        world._collider(proxy)
        with patch.dict(world._ASSET_FILES, {}, clear=True):
            self.assertIsNone(world._asset_visual(self.stage, self.path + "/Visual", "stump",
                                                  1., (1., 1., 1.), proxy, self.phys))
        self.assertTrue(proxy.HasAPI(UsdPhysics.CollisionAPI))
        empty = UsdGeom.Xform.Define(self.stage, self.path + "/Visual")
        with self.assertRaises(ValueError):
            world._replace_asset_collider(empty.GetPrim(), proxy, self.phys)
        self.assertTrue(proxy.HasAPI(UsdPhysics.CollisionAPI))

    def test_asset_builders_and_export(self):
        assets = Path(__file__).resolve().parent / "assets/debris"
        files = {k: [str(assets / n) for n in names] for k, names in world.VISUAL_ASSETS.items()}
        if not all(Path(f).is_file() for names in files.values() for f in names):
            self.skipTest("정규화 잔해 에셋 4종 필요")
        stage = self.stage
        UsdGeom.SetStageMetersPerUnit(stage, .01)
        mat = UsdShade.Material.Define(stage, "/World/Display")
        mats = {k: mat for k in world.COLORS}
        mats["rock"] = [mat] * 3
        rng = random.Random(17)
        height = np.indices((201, 201))[0] * .015
        expected = []
        with patch.dict(world._ASSET_FILES, files):
            for i, kind in enumerate(("rock_surface", "log_broken", "stump_low", "stump_tall")):
                group = kind.split("_")[0]
                path = f"{world.ROOT}/{group.title()}s/{group.title()}_{i:02d}"
                q = dict(kind=kind, x=float(i), y=-2., yaw=35., **world._sample_dims(rng, kind))
                build = getattr(world, "_build_" + group)
                obj, _ = build(stage, path, rng, q, height, 100., mats, self.phys)
                prims = list(Usd.PrimRange(obj.GetPrim()))
                source, = [p for p in prims if p.IsA(UsdGeom.Mesh) and "/Visual/" in str(p.GetPath())]
                collider, = [p for p in prims if p.HasAPI(UsdPhysics.CollisionAPI)]
                self.assertEqual(collider.GetName(), "Collider")
                self.assertEqual(UsdPhysics.MeshCollisionAPI(collider).GetApproximationAttr().Get(), "none")
                self.assertEqual(UsdGeom.Imageable(collider).ComputeVisibility(), "invisible")
                bound, _ = UsdShade.MaterialBindingAPI(collider).ComputeBoundMaterial("physics")
                self.assertEqual(bound.GetPath(), self.phys.GetPath())
                points = world_points(source) * .01
                faces = world._gprim_tris(source)[1]
                v, f = world._gprim_tris(collider)
                np.testing.assert_allclose(world_points(collider)[:len(points)] * .01, points, atol=1e-6, rtol=0)
                np.testing.assert_array_equal(f[:len(faces)], faces)
                edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
                self.assertEqual(set(map(tuple, edges)), set(map(tuple, edges[:, ::-1])))
                expected.append((points, faces, len(v), len(f)))

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "collision_mesh.usd"
            info = world._export_collision_mesh(stage, None, out, .01)
            self.assertEqual(info["parts"], {"rocks": 1, "logs": 1, "stumps": 2})
            exported = Usd.Stage.Open(str(out))
            vertices, triangles = world._gprim_tris(exported.GetPrimAtPath(info["prim_path"]))
            start = offset = 0
            for points, faces, nv, nf in expected:
                actual = vertices[triangles[start:start + len(faces)]]
                np.testing.assert_allclose(actual, points[faces], atol=1e-6, rtol=0)
                start += nf
                offset += nv
            self.assertEqual((offset, start), (len(vertices), len(triangles)))


if __name__ == "__main__":
    unittest.main()
