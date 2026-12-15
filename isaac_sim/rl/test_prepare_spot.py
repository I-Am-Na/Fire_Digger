"""Spot 갈퀴의 외형과 충돌 범위를 앱 없이 검사한다.
prepare_spot.add_rake로 메모리에 갈퀴만 만들고 USD 속성을 읽는다.
부품 6개의 충돌 활성화와 이빨 사이 빈 공간을 검증한다.
"""
import unittest

try:
    from pxr import Usd, UsdGeom, UsdPhysics
except ModuleNotFoundError as exc:
    if exc.name != "pxr":
        raise
    Usd = None


@unittest.skipIf(Usd is None, "USD Python 모듈 필요")
class RakeTest(unittest.TestCase):
    def setUp(self):
        from prepare_spot import add_rake

        self.stage = Usd.Stage.CreateInMemory()
        add_rake(self.stage, "/rake")
        self.parts = self.stage.GetPrimAtPath("/rake").GetChildren()

    def test_six_visible_colliders(self):
        self.assertEqual({p.GetName() for p in self.parts},
                         {"mount", "bar", "tooth0", "tooth1", "tooth2", "tooth3"})
        for part in self.parts:
            self.assertTrue(part.IsA(UsdGeom.Cube))
            self.assertTrue(part.HasAPI(UsdPhysics.CollisionAPI))
            self.assertTrue(UsdPhysics.CollisionAPI(part).GetCollisionEnabledAttr().Get())
            self.assertEqual(UsdGeom.Imageable(part).ComputePurpose(), UsdGeom.Tokens.default_)
            self.assertFalse(part.HasAPI(UsdPhysics.RigidBodyAPI))

    def test_tooth_gaps(self):
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        bounds = [cache.ComputeWorldBound(p).ComputeAlignedRange() for p in self.parts]
        for y in (-0.105, -0.035, 0.035, 0.105):
            self.assertTrue(any(b.Contains((0.30, y, -0.10)) for b in bounds))
        for y in (-0.07, 0.0, 0.07):
            self.assertFalse(any(b.Contains((0.30, y, -0.10)) for b in bounds))


if __name__ == "__main__":
    unittest.main()
