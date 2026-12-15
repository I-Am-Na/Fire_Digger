"""GUI와 시뮬레이터를 띄우지 않고 150회 이식 및 험지 계산을 검사한다.
설치된 RSL-RL, 실제 체크포인트와 합성 관측으로 동결·모방·재개를 확인한다.
경사 지면, 스폰, 커리큘럼, 명령 분포, 검증 후보 기준을 별도로 검사한다.
"""
from contextlib import redirect_stdout
import importlib.util
import io
import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch
from tensordict import TensorDict
from rsl_rl.modules import ActorCritic

from train_vision150 import needs_check
from train_vision_rough import inputs
import vision150_policy as policy
import vision150_terrain as terrain


class TerrainTests(unittest.TestCase):
    def test_commands(self):
        torch.manual_seed(116)
        first = torch.arange(40000) < 20000
        x, y, w = terrain.sample_commands(first).T
        self.assertTrue((y == 0.).all() and (x.abs() <= .401).all() and (w.abs() <= .401).all())
        self.assertTrue((x >= -.301).all())
        self.assertAlmostEqual((x[first] == 0.).float().mean().item(), .5, delta=.02)
        self.assertAlmostEqual((x[~first] == 0.).float().mean().item(), .2, delta=.02)
        for mask in (w > 0, w < 0):
            self.assertAlmostEqual(mask[~first].float().mean().item(), .15, delta=.02)

    def test_slope(self):
        for degree in (-25, 0, 25):
            z = 2.0 + torch.tensor(terrain.PROBES)[:, 0] * math.tan(math.radians(degree))
            ground, n = terrain.plane(z[None])
            self.assertAlmostEqual(ground.item(), 2.)
            self.assertAlmostEqual(terrain.relative_tilt(n, n).item(), 0., places=5)
            self.assertGreater(terrain.relative_tilt(torch.tensor([[0., 1., 0.]]), n).item(), 1.)

    def test_translation(self):
        data = NS(root_link_pos_w=torch.tensor([[0., 0., .50], [0., 0., 1.50]]),
                  body_link_pos_w=torch.zeros(2, 4, 3), body_link_lin_vel_w=torch.ones(2, 4, 3))
        data.body_link_pos_w[:, :, 2] = torch.tensor([[.10], [1.10]])
        env = NS(scene={"robot": NS(data=data)}, v150_probes=torch.tensor(terrain.PROBES),
                 common_step_counter=1, v150_feet=list(range(4)))
        with patch.object(terrain, "ground", return_value=torch.arange(2.).view(2, 1).expand(-1, 9)) as query:
            torch.testing.assert_close(terrain.clearance(env), torch.ones(2))
            torch.testing.assert_close(terrain.support(env), torch.full((2,), .5))
            query.assert_called_once()

    def test_selected_joints(self):
        data = NS(joint_acc=torch.tensor([[3., 4., 100.]]), joint_vel=torch.tensor([[3., 4., 10.]]))
        env = NS(scene={"robot": NS(data=data)})
        for metric in (terrain.acceleration, terrain.joint_speed):
            self.assertEqual(metric(env, NS(name="robot", joint_ids=[0, 1])).item(), 5.)

    def test_forward_and_back(self):
        cmd = torch.tensor([[.3, 0., 0.], [-.3, 0., 0.], [0., 0., 0.]])
        data = NS(root_lin_vel_b=cmd.clone(), root_ang_vel_b=torch.zeros_like(cmd))
        env = NS(command_manager=NS(get_command=lambda _: cmd), scene={"robot": NS(data=data)},
                 step_dt=.02, v150_totals=torch.zeros(3, 5))
        torch.testing.assert_close(terrain.velocity_reward(env), torch.ones(3))
        torch.testing.assert_close(env.v150_totals[:, 2], torch.tensor([.006, .006, 0.]))
        data.root_lin_vel_b *= -1.
        terrain.velocity_reward(env)
        torch.testing.assert_close(env.v150_totals[:, 2], torch.zeros(3))

    def test_level(self):
        totals = torch.tensor([[18., 3., 2.9, 1., 1.], [18., 3., 0., 2., 0.],
                               [18., 0., 0., 0., 0.], [18., 3., 2.9, 1., 1.]])
        changes = terrain.level_change(totals, torch.tensor([False]*3 + [True]), torch.ones(4).bool())
        self.assertEqual(changes.tolist(), [1, -1, 0, -1])

    def test_layout_and_spawn(self):
        lab = Path(os.environ.get("ISAACLAB_PATH", Path.home() / "IsaacLab"))
        spec = importlib.util.spec_from_file_location("lab_math_cpu", lab/"source/isaaclab/isaaclab/utils/math.py")
        math_utils = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(math_utils)
        n = 256
        tiles = NS(terrain_types=torch.zeros(n).long(), terrain_levels=torch.zeros(n).long(),
                   terrain_origins=torch.zeros(10, 20, 3), env_origins=torch.zeros(n, 3))
        output = {}
        robot = NS(find_bodies=lambda _: (list(range(4)), list("abcd")),
                   write_root_pose_to_sim=lambda pos, env_ids: output.update(pose=pos),
                   write_root_velocity_to_sim=lambda vel, env_ids: output.update(vel=vel))

        class Scene(dict):
            terrain = tiles
            env_origins = tiles.env_origins

        env = NS(scene=Scene(robot=robot), num_envs=n, device="cpu",
                 termination_manager=NS(terminated=torch.zeros(n).bool(), get_term=lambda _: torch.zeros(n).bool()))
        ids = torch.arange(n)
        terrain.curriculum(env, ids)
        self.assertEqual(tiles.terrain_types[64:].unique().numel(), 20)
        self.assertTrue((tiles.env_origins[:64, 0].abs() == 50).all())
        self.assertEqual(tiles.env_origins[:64].unique(dim=0).size(0), 64)
        env.v150_totals[:] = torch.tensor([18., 3., 2.9, 1., 1.])
        env.termination_manager.get_term = lambda name: torch.full((n,), name == "time_out")
        terrain.curriculum(env, ids[::2])
        self.assertEqual(tiles.terrain_levels.sum().item(), 96)
        stats = terrain.terrain_stats(env)
        self.assertEqual(sum(s["episodes"] for s in stats.values()), 128)
        self.assertEqual(stats["flat"]["survived"], 32)
        self.assertAlmostEqual(stats["flat"]["ratio"], 2.9/3, places=5)
        self.assertEqual(stats["hf_pyramid_slope"]["survived"], 9)
        self.assertEqual(terrain.terrain_stats(env)["flat"]["episodes"], 0)
        env.termination_manager.get_term = lambda name: torch.full((n,), name in ("time_out", "body_contact"))
        env.termination_manager.terminated[65] = True
        terrain.curriculum(env, ids[65:66])
        stairs = terrain.terrain_stats(env)["pyramid_stairs"]
        self.assertEqual((stairs["episodes"], stairs["survived"], stairs["contact"]), (1, 0, 1))
        with patch.dict("sys.modules", {"isaaclab.utils.math": math_utils}), patch.object(
                terrain, "ground", side_effect=lambda _, xy: .35 * xy[..., 0]):
            terrain.spawn(env, ids)
        pose = output["pose"]
        feet = math_utils.quat_apply(pose[:, None, 3:].expand(n, 4, 4), env.v150_rest.expand(n, 4, 3))
        feet += pose[:, None, :3]
        gaps = feet[..., 2] - .35 * feet[..., 0] - .035
        self.assertTrue((gaps > 0).all() and (gaps < .025).all())
        self.assertEqual(output["vel"].abs().sum().item(), 0.)


class TransferTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        x = torch.randn(2, 4, 235) * .1
        obs = TensorDict({"policy": x[0]}, batch_size=[4])
        with redirect_stdout(io.StringIO()):
            net = ActorCritic(obs, {"policy": ["policy"], "critic": ["policy"]}, 12,
                              actor_hidden_dims=policy.ACTOR, critic_hidden_dims=policy.CRITIC)
        self.data = policy.read_source()
        self.alg = NS(policy=net, storage=NS(observations={"policy": x}))
        self.tr = policy.Transfer(self.alg, self.data, 1, 1)
        self.alg.storage.mu = net.actor(x).detach()
        self.alg.storage.sigma = net.std.detach().clone().expand(2, 4, 12)
        self.x = x

    def test_source(self):
        inputs()
        self.assertTrue(self.tr.frozen)
        self.assertTrue(all(p.requires_grad for p in self.alg.policy.critic.parameters()))
        self.assertEqual(self.tr.opt.param_groups[0]["lr"], 2e-5)
        self.assertFalse(self.tr.opt.state)
        self.assertEqual(self.data["optimizer_state_dict"]["param_groups"][0]["lr"], 1e-4)
        for key, v in self.alg.policy.state_dict().items():
            torch.testing.assert_close(v, self.data["model_state_dict"][key], atol=0, rtol=0)
        self.assertAlmostEqual(self.tr.finish(1)["kl"], 0., places=5)
        self.assertFalse(self.tr.frozen)

    def test_hooks_and_resume(self):
        # 합성 텐서에만 미분을 적용해 옵티마이저 훅과 체크포인트 호환성을 확인한다.
        self.tr.finish(1)
        actor = self.alg.policy.actor
        with torch.no_grad():
            list(actor.parameters())[-1].add_(.1)
            self.alg.policy.std.mul_(1.5)
        before = actor(self.x).detach()
        self.tr.opt.step()
        self.assertFalse(torch.equal(actor(self.x), before))
        self.assertTrue((self.alg.policy.std <= self.tr.std * 1.1).all())
        self.assertGreater(self.tr.finish(2)["kl"], .008)
        self.assertLess(self.alg.learning_rate, policy.ACTOR_LR)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"test.pt"
            torch.save(dict(iter=1, model_state_dict=self.alg.policy.state_dict(),
                            optimizer_state_dict=self.tr.opt.state_dict(),
                            infos=dict(version=policy.VERSION, warmup=1)), path)
            tr = policy.Transfer(self.alg, self.data, 1, 1, path)
            self.assertEqual(tr.start, 2)
            self.assertFalse(tr.frozen)
            self.assertEqual(tr.opt.param_groups[0]["lr"], self.tr.opt.param_groups[0]["lr"])

    def test_ppo_buffers(self):
        # 실제 시뮬레이터 없이 4×2 합성 입력만으로 RSL-RL의 버퍼 수명과 훅 호출을 확인한다.
        from rsl_rl.algorithms import PPO

        obs = TensorDict({"policy": self.x[0]}, batch_size=[4])
        alg = PPO(self.alg.policy, num_learning_epochs=2, num_mini_batches=2, schedule="fixed", clip_param=.1)
        alg.init_storage("rl", 4, 2, obs, [12])
        transfer = policy.Transfer(alg, self.data, 1, 1)
        for step in (1, 2):
            with torch.inference_mode():
                for x in self.x:
                    obs["policy"] = x
                    alg.act(obs)
                    alg.process_env_step(obs, torch.zeros(4), torch.zeros(4, dtype=torch.long), {})
                alg.compute_returns(obs)
            losses = alg.update()
            self.assertTrue(all(math.isfinite(v) for v in losses.values()))
            record = transfer.finish(step)
            self.assertEqual(record["critic_only"], step == 1)
            if step == 1:
                self.assertAlmostEqual(record["kl"], 0., places=5)
            else:
                self.assertGreater(record["flat_action_rmse"], 0.)

    def test_candidate_and_schedule(self):
        baseline = dict(passed=72, flat=15, xy=.175, yaw=.10)
        self.assertTrue(policy.candidate(dict(baseline, passed=75), baseline))
        for row in (dict(baseline, passed=74), dict(baseline, passed=90, flat=14),
                    dict(baseline, passed=90, xy=.3), {"error": "invalid"}):
            self.assertFalse(policy.candidate(row, baseline))
        self.assertEqual([n for n in range(1, 3001) if needs_check(n, 3000)],
                         [100, 300, 500, 1000, 1500, 2000, 2500, 3000])
        self.assertFalse(needs_check(2, 2))


if __name__ == "__main__":
    unittest.main()
