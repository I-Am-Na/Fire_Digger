"""MuJoCo PPO의 커리큘럼 경계, 접촉 유예, 물성과 C1·C2 보상 옵션을 검증한다.
기존 장면 외에 Isaac Sim과 GPU는 필요하지 않다.
실제 PPO를 한 번씩 수행해 저장된 설정과 TorchScript 출력도 확인한다.
"""

from contextlib import redirect_stderr
from io import StringIO
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import mujoco
import numpy as np
import yaml

from contacts import ContactJudge, EPISODE_STEPS
from evaluate import SCENE
from rewards import Rewards, tracking_stds
from train import configure, parse
from vec_env import HORIZON, ISAAC_ENVS, SpotEnv, stage_index, startup, termination


class ConfigTests(unittest.TestCase):
    def config(self, *options):
        return configure(parse(list(options)), {})[1]

    def test_tracking_defaults_and_resume(self):
        for profile, expected in (("rough", 1.), ("spot", 1.), ("tracking", .6)):
            args = ["--reward_profile", profile]
            self.assertEqual(self.config(*args)["linear_tracking_std"], expected)
            cfg = self.config(*args, "--linear_tracking_std", ".7", "--yaw_tracking_std", "1.5")
            self.assertEqual((cfg["linear_tracking_std"], cfg["yaw_tracking_std"]), (.7, 1.5))
            self.assertEqual(tracking_stds(profile)[0], expected)
        saved = {"options": {"reward_profile": "rough", "linear_tracking_std": .6}}
        self.assertEqual(configure(parse([]), saved)[1]["linear_tracking_std"], .6)
        self.assertEqual(configure(parse(["--linear_tracking_std", ".8"]), saved)[1]["linear_tracking_std"], .8)
        for invalid in ("0", "-1", "nan", "inf"):
            with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                parse(["--linear_tracking_std", invalid])
            with self.assertRaises(ValueError):
                Rewards(None, profile="rough", linear_tracking_std=float(invalid))

    def test_rough_candidates(self):
        def sample(*flags):
            cfg = self.config("--reward_profile", "rough", "--seed", "116", *flags)
            env = SpotEnv(mujoco.MjModel.from_xml_path(str(SCENE)), cfg, 0, 0)
            env.reset(0)
            env.io.advance(np.zeros(12), on_substep=env.rewards.update)
            # 회전 명령 0.5 rad/s이면 rough의 gait_scale이 하한 0.35에 고정된다.
            obs = env.io.observe([.4, 0., .5])[0]
            result = env.rewards.step(obs)
            return result, obs.astype(float)

        base, obs = sample()
        c1, _ = sample("--linear_tracking_std", ".6")
        c2, _ = sample("--reward_weight", "gait=5")
        error = math.hypot(*(obs[9:11] - obs[:2]))
        self.assertAlmostEqual(base.raw["base_linear_velocity"], math.exp(-error))
        self.assertAlmostEqual(c1.raw["base_linear_velocity"], math.exp(-error / .6))
        # 첫 0.02초에는 네 발 모두 공중에 있어 역상 네 쌍의 오차가 8 × 0.02²이다.
        gait = .35 * math.exp(-8 * .02**2 / .1)
        self.assertAlmostEqual(base.weighted["gait"], 10 * gait)
        self.assertAlmostEqual(c2.weighted["gait"], 5 * gait)
        self.assertEqual(base.raw, c2.raw)
        for candidate, key in ((c1, "base_linear_velocity"), (c2, "gait")):
            changed = {k for k, v in base.contribution.items() if candidate.contribution[k] != v}
            self.assertEqual(changed, {key})

    def test_schedule(self):
        for i, expected in ((0, 0), (299, 0), (300, 1), (799, 1), (800, 2)):
            self.assertEqual(stage_index(i, 0, "iter"), expected)
            self.assertEqual(stage_index(0, i * ISAAC_ENVS * HORIZON, "samples"), expected)
        split = self.config("--split_curriculum")["stages"]
        self.assertEqual(split[2]["command_ranges"], split[1]["command_ranges"])
        self.assertEqual(split[2]["max_slope_deg"], 20)
        self.assertEqual(self.config()["stages"][2]["command_ranges"][0], (-.6, .96))

    def test_friction(self):
        self.assertEqual(self.config()["friction"], "static")
        old = {"options": {"friction": "dynamic"}}
        self.assertEqual(configure(parse([]), old)[1]["friction"], "dynamic")
        self.assertEqual(configure(parse(["--friction", "static"]), old)[1]["friction"], "static")
        self.assertEqual(configure(parse([]), {"options": {}})[1]["friction"], "static")
        for mode, factor in (("dynamic", .7), ("static", .8)):
            cfg = self.config("--friction", mode)
            params = startup(cfg, np.random.default_rng(42))
            self.assertAlmostEqual(params["mu_ground"], params["friction_" + mode] * factor)
            self.assertLessEqual(params["friction_dynamic"], params["friction_static"])
            fixed = self.config("--friction", mode, "--friction_range", ".7", ".7")
            self.assertAlmostEqual(startup(fixed, np.random.default_rng(42))["mu_ground"], .7)

    def test_grace(self):
        peak = np.zeros(13)
        peak[2] = 2.
        judge = ContactJudge()
        d = judge.step(peak, (0, 0, .5), 5)
        self.assertEqual(termination(d, False), "body_contact")
        self.assertIsNone(termination(d, True))
        for _ in range(49):
            d = judge.step(peak * 0, (0, 0, .5), 5)
            self.assertIsNone(termination(d, True))
        d = judge.step(peak * 0, (0, 0, .5), 5)
        self.assertTrue(d.recovered)
        self.assertEqual(termination(d, True), "body_contact")
        judge.reset()
        judge.tick = EPISODE_STEPS - 1
        self.assertEqual(termination(judge.step(peak, (0, 0, .5), 5), True), "time_out")
        for xyz, expected in [((0, 0, -4), "fell_through"), ((10, 0, .3), "terrain_out_of_bounds"),
                              ((0, 0, .5), "body_contact")]:
            judge.reset()
            hit = peak.copy()
            if expected != "terrain_out_of_bounds":
                hit[0] = 2
            self.assertEqual(termination(judge.step(hit, xyz, 5), True), expected)
        # 몸통 접촉과 이탈이 동시에 발생하면 SPEC 6절에 따라 접촉이 우선이다.
        judge.reset()
        self.assertEqual(termination(judge.step(hit, (10, 0, .5), 5), True), "body_contact")

    def test_reset_and_map(self):
        for mode in ("timeout", "failure"):
            model = mujoco.MjModel.from_xml_path(str(SCENE))
            env = SpotEnv(model, self.config("--map_exit", mode, "--spawn_height", ".5"), 0, 0)
            first = env.reset(0)
            self.assertEqual(first.shape, (48,))
            np.testing.assert_array_equal(first[36:], 0.)
            env.io.data.qpos[:3] = [9.8, 0, 3.]
            obs, _, done, timeout, episode, *_ = env.step(np.ones(12), 0)
            self.assertTrue(done)
            self.assertEqual(episode[0], "terrain_out_of_bounds")
            self.assertEqual(timeout, mode == "timeout")
            np.testing.assert_array_equal(obs[36:], 0.)

    def test_overrides_and_export(self):
        from train_ppo import train
        import torch
        with TemporaryDirectory() as directory:
            for name, options in [
                ("linear", ["--linear_tracking_std", ".6"]),
                ("weights", ["--reward_weight", "gait=3", "--reward_weight", "foot_slip=-1.25"]),
                ("friction", ["--friction_range", ".7", ".7"]),
                ("mass", ["--mass_range", "-1.5", "-1.5"]),
            ]:
                args = parse(["--max_iterations", "1", "--num_envs", "2", "--workers", "1",
                              "--run_name", name, "--log_root", directory, "--reward_profile", "rough", *options])
                train(args, configure)
                out = Path(directory) / name
                cfg = yaml.safe_load((out / "params/env.yaml").read_text())
                self.assertEqual(cfg["friction"], "static")
                for item in cfg["startup"]:
                    self.assertAlmostEqual(item["mu_ground"], item["friction_static"] * .8)
                self.assertEqual(cfg["linear_tracking_std"], .6 if name == "linear" else 1.)
                self.assertEqual(cfg["yaw_tracking_std"], 2.)
                self.assertEqual(cfg["weights"]["gait"], 3 if name == "weights" else 10)
                self.assertEqual(cfg["weights"]["foot_slip"], -1.25 if name == "weights" else -.5)
                if name == "friction":
                    self.assertEqual(cfg["friction_range"], [.7, .7])
                    for item in cfg["startup"]:
                        self.assertAlmostEqual(item["mu_ground"], .7)
                if name == "mass":
                    self.assertEqual(cfg["mass_range"], [-1.5, -1.5])
                    for item in cfg["startup"]:
                        self.assertEqual(item["mass_delta_kg"], -1.5)
                actor = torch.jit.load(str(out / "policy.pt")).eval()
                self.assertEqual(actor(torch.zeros(1, 48)).shape, (1, 12))
                self.assertEqual(actor(torch.zeros(200, 48)).shape, (200, 12))


if __name__ == "__main__":
    unittest.main()
