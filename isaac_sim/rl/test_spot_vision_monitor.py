"""Vision 모니터의 실험 발견, 진행률 및 평가 구분을 검증한다.
임시 폴더에 night.py 형식의 로그를 만들고 갱신 전후를 비교한다.
Isaac Sim과 GPU 없이 spot_vision_monitor만 실행한다.
"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from spot_vision_monitor import snapshot


class VisionTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_evaluations(self):
        for i, trials in [(1, 800), (2, 100), (3, 800), (10, 800)]:
            folder = self.root / f"Spot_Vision_Night_v{i}"
            folder.mkdir()
            result = dict(selected=dict(trials=trials, passed=72))
            if i > 1:
                result.update(holdout=i >= 3, holdout_map="validation_2117" if i == 3 else "other")
            (folder / "final.json").write_text(json.dumps(result))
        runs = snapshot(self.root)["runs"]
        self.assertEqual([r["name"] for r in runs], ["v1", "v2", "v3", "v10"])
        self.assertEqual([bool(r["holdout"]) for r in runs], [True, False, True, False])

    def test_live(self):
        self.assertEqual(snapshot(self.root)["runs"], [])
        folder = self.root / "Spot_Vision_Night_v3"
        (folder / "round_0100").mkdir(parents=True)
        (folder / "history.csv").write_text(
            "\ufeffn,trials,passed,flat,contact,exit,xy,yaw,rollback\n"
            "0,100,72,15,25,3,0.175,0.09973,False\n100,100,")
        path = folder / "round_0100/progress.json"
        for n in [5, 10]:
            path.write_text(json.dumps(dict(n=n, reward=n / 2)))
            run = snapshot(self.root)["runs"][0]
            self.assertEqual(run["done"], n)
            self.assertEqual(run["reward"], [(n, n / 2)])
            self.assertEqual(len(run["rows"]), 1)
            self.assertIsNone(run["holdout"])
