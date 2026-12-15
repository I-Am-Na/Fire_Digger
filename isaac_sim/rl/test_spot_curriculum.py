"""6단계 학습의 지형 경사·회차와 후보 선택·재개 동작을 앱 없이 확인한다.
임시 폴더에 모의 평가 자료만 생성하며 실제 학습 파일은 변경하지 않는다.
spot_curriculum과 spot_curriculum_maps의 CPU 기능만 호출한다.
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from spot_curriculum import candidates, incoming, select, store, resume_point
from spot_curriculum_maps import STAGES, terrain


class CurriculumTest(unittest.TestCase):
    def test_maps(self):
        self.assertEqual(sum(STAGES),3000)
        for stage in range(1,6):
            x,y,z,step,points = terrain(stage)
            self.assertEqual(z.shape, x.shape)
            self.assertTrue(np.isfinite(z).all())
            self.assertTrue(all(abs(p["x"]) <= 6 and abs(p["y"]) <= 6 for p in points))
            if stage < 5:
                angle = np.rad2deg(np.arctan(np.diff(z,axis=1)/step))
                self.assertAlmostEqual(angle.min(),5*(stage-1))
                self.assertAlmostEqual(angle.max(),5*stage)
            else:
                self.assertGreater(z.max(),0.1)

    def test_continue_and_select(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "stage_1"
            folder.mkdir()
            opts = candidates(root,1)
            self.assertEqual(list(opts),[0,150,300])
            self.assertEqual(resume_point(root,1),(opts[0],0))
            opts[150].touch()
            (folder / "model_199.part").touch()
            self.assertEqual(resume_point(root,1),(opts[150],150))
            opts[300].touch()
            for mode,scores in (("rough",[62,85,85]),("flat",[100,98,92])):
                store(folder / f"{mode}.json", {n: dict(completed=s,error_xy_mps=.2,error_yaw_radps=.1)
                                                   for n,s in zip(opts,scores)})
            select(root,1)
            self.assertEqual(incoming(root,2),opts[150])
