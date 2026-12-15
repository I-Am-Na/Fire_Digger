"""시뮬레이터 없이 공개 Vision 보상 설정과 하중 물리 계산을 검사한다.
공개 환경 YAML에서 보상 함수명과 가중치를 읽어 대조한다.
하중 물리 계산과 장기 학습의 저장·검증 일정을 CPU에서 확인한다.
"""
from types import SimpleNamespace as NS
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch
import json

from rough_validation import schedule, validate, WORLD

import torch
import yaml

from train_vision_rough import POLICY
from vision_rough import WRIST, combine_payload, joint_powers_l1, load_support, rewards


class RoughTests(unittest.TestCase):
    def test_long_schedule(self):
        saved = [i for i in range(1, 3001) if schedule(i, 3000)[0]]
        checks = [i for i in range(1, 3001) if schedule(i, 3000)[1]]
        self.assertEqual(saved, list(range(100, 3001, 100)))
        self.assertEqual(checks, list(range(500, 3001, 500)))
        self.assertTrue(set(checks).issubset(saved))

    def test_short_schedule(self):
        self.assertEqual([i for i in range(1, 201) if schedule(i, 200)[0]], [50, 100, 150, 200])
        self.assertEqual(schedule(2, 2), (True, False))
        self.assertEqual(schedule(200, 200), (True, False))

    def test_validation_error(self):
        with TemporaryDirectory() as tmp, patch("rough_validation.subprocess.run") as run, redirect_stdout(StringIO()):
            run.side_effect = OSError("test")
            folder = Path(tmp)
            record = validate(folder, 500, {})
            cmd = run.call_args.args[0]
            self.assertIn(str(folder / "model_499.pt"), cmd)
            self.assertIn(str(WORLD), cmd)
            self.assertEqual(WORLD.name, "validation_2116")
            self.assertEqual(record["error"], "test")
            self.assertEqual(json.loads((folder / "validation_2116.jsonl").read_text()), record)

    def test_public_terms(self):
        public = yaml.load(POLICY.with_name("public_env.yaml").read_text(), Loader=yaml.BaseLoader)["rewards"]
        funcs = {entry["func"].split(":")[-1] for entry in public.values()}
        terms = rewards(NS(**{key: key for key in funcs}), NS, lambda name, **kw: NS(name=name, **kw))
        self.assertEqual(len(terms), 13)
        self.assertEqual(set(terms), set(public) | {"load_support"})
        for name, source in public.items():
            term = terms[name]
            self.assertEqual(term.weight, float(source["weight"]))
            self.assertEqual(getattr(term.func, "__name__", term.func), source["func"].split(":")[-1])
            for param, raw in source["params"].items():
                actual = term.params[param]
                if isinstance(raw, dict):
                    self.assertEqual(raw["name"], actual.name)
                    for key in ("joint_names", "body_names"):
                        if raw[key] != "null":
                            self.assertIn(raw[key], [getattr(actual, key), [getattr(actual, key)]])
                else:
                    self.assertEqual(str(actual), raw)

    def test_height(self):
        hits = torch.zeros(5, 187, 3)
        hits[1, :, 2] = torch.linspace(-.4, .4, 17).repeat(11) + 4.
        hits[1, 93, 2] += .2
        hits[4, :, 2] = float("inf")
        pos = torch.zeros(5, 3)
        pos[:, 2] = torch.tensor([.43, 4.49, .37, .30, .50])
        scene = {"robot": NS(data=NS(root_link_pos_w=pos)), "height_scanner": NS(data=NS(ray_hits_w=hits))}
        torch.testing.assert_close(load_support(NS(scene=scene), .42, .1), torch.tensor([.5, .5, -.375, -3., -3.]))

    def test_tip(self):
        mass = torch.tensor([20., 20.])
        tip = torch.tensor([0., .2])
        offset = torch.tensor([[0., 0., 0.], [-.1, 0., 0.]])
        inertia = torch.eye(3).repeat(2, 1, 1)
        m, c, i = combine_payload(mass, torch.zeros(2, 3), inertia, torch.tensor([0., 3.]), offset, tip, WRIST)
        torch.testing.assert_close(m, torch.tensor([20., 23.2]))
        torch.testing.assert_close(c[0], torch.zeros(3))
        torch.testing.assert_close(c[1], (23 * offset[1] + .2 * torch.tensor(WRIST)) / 23.2)
        torch.testing.assert_close(i[0], inertia[0].flatten())
        self.assertTrue((torch.linalg.eigvalsh(i[1].reshape(3, 3)) >= 1.14999).all())

    def test_power(self):
        data = NS(applied_torque=torch.tensor([[2., -3.]]), joint_vel=torch.tensor([[3., 2.]]))
        self.assertEqual(joint_powers_l1(NS(scene={"robot": NS(data=data)})).item(), 12.)


if __name__ == "__main__":
    unittest.main()
