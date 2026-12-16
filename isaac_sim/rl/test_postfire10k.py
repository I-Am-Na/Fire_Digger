"""시뮬레이터 없이 야간 학습의 지형·승급·저장점과 평가 집계를 검사한다.
기존 3,000회 모델과 Smooth·2116 기록을 읽고 새 실행 순서는 임시 폴더에서 모의 시험한다.
Isaac Sim 앱, 학습, 재생, 예약 명령은 호출하지 않는다.
"""
import ast
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml

import postfire10k as job
import postfire10k_env as terrain
import postfire10k_worker as worker
from postfire10k_report import fixed_climb, score, rank
from train_vision_rough import ROUGH_RUN, ROUGH_MODEL, inputs
from vision_floor_plan import read, save

REFERENCE = ROUGH_RUN.parent/"20261215_141222_smooth3000_spawn_1qMZquLy"


class NightTests(unittest.TestCase):
    def test_terrain(self):
        # 기존 실험과 현재 설치본을 모두 확인한다. Isaac Lab 앱은 가져오지 않는다.
        raw = yaml.load((ROUGH_RUN/"params/env.yaml").read_text(), Loader=yaml.BaseLoader)
        gen = raw["scene"]["terrain"]["terrain_generator"]
        ref = SimpleNamespace(num_rows=int(gen["num_rows"]), num_cols=int(gen["num_cols"]),
                              size=tuple(map(float, gen["size"])), curriculum=gen["curriculum"] == "true",
                              sub_terrains={k: SimpleNamespace(proportion=float(v["proportion"]))
                                            for k,v in gen["sub_terrains"].items()})
        terrain.verify_generator(ref)
        ref.sub_terrains["boxes"].proportion = .15
        with self.assertRaises(ValueError):
            terrain.verify_generator(ref)
        src = job.LAB/"source/isaaclab/isaaclab/terrains/config/rough.py"
        cfg = next(x.value for x in ast.parse(src.read_text()).body
                   if isinstance(x, ast.Assign) and x.targets[0].id == "ROUGH_TERRAINS_CFG")
        args = {k.arg:k.value for k in cfg.keywords}
        types = args["sub_terrains"]
        self.assertEqual(tuple(map(ast.literal_eval, types.keys)), terrain.NAMES)
        weights = tuple(next(ast.literal_eval(k.value) for k in t.keywords if k.arg == "proportion")
                        for t in types.values)
        self.assertEqual(weights, terrain.PROPORTIONS)
        for n, counts in ((32, [7,6,7,6,3,3]), (256, [52,51,51,51,26,25])):
            cols, field = terrain.layout(n)
            torch.testing.assert_close(cols, torch.div(torch.arange(n), n/20, rounding_mode="floor").long())
            kinds = terrain.KINDS[cols.numpy()]
            self.assertEqual(np.bincount(kinds).tolist(), counts)
            self.assertEqual(field.sum().item(), n//4)
            self.assertEqual(len(np.unique(kinds[field.numpy()])), 6)

    def test_configure_rewards(self):
        import sys
        import vision_rough
        ns = SimpleNamespace
        mdp = ns(UniformVelocityCommand=object)
        envs = ns(mdp=mdp)
        modules = {"isaaclab": ns(envs=envs), "isaaclab.envs": envs, "isaaclab.envs.mdp": mdp}
        gen = ns(num_rows=10, num_cols=20, size=(8.,8.), curriculum=True,
                 sub_terrains={k:ns(proportion=v) for k,v in zip(terrain.NAMES,terrain.PROPORTIONS)})
        reward_terms = vision_rough.rewards(ns(**{k:object() for k in (
            "track_lin_vel_xy_exp", "track_ang_vel_z_exp", "feet_air_time", "joint_deviation_l1",
            "undesired_contacts", "feet_slide", "lin_vel_z_l2", "ang_vel_xy_l2", "action_rate_l2",
            "joint_acc_l2", "flat_orientation_l2")}), ns, lambda *a, **kw: ns(**kw))
        cfg = ns(scene=ns(terrain=ns(terrain_generator=gen)), curriculum=ns(terrain_levels=ns()),
                 events=ns(reset_base=ns(), reset_robot_joints=ns(params={})),
                 commands=ns(base_velocity=ns(ranges=ns())), terminations=ns(terrain_out_of_bounds=ns()),
                 rewards=reward_terms)
        with patch.dict(sys.modules, modules), patch.object(vision_rough, "configure", return_value=cfg):
            result = terrain.configure(ns())
        self.assertEqual(len(result.rewards), 13)
        self.assertIs(result.rewards["rew_lin_vel_xy"].func, terrain.record_tracking)

    def test_slope_routes(self):
        # 이상적인 추종에서 회전 방향·사선·출발 위치 오차를 포함해 8 m 타일 이내인지 확인한다.
        columns, sector, diagonal, choice, sign = torch.cartesian_prod(
            torch.tensor([0,16,18]), torch.arange(8), torch.arange(3), torch.arange(5),
            torch.tensor([-1,1])).T
        draw = torch.stack(((sector+.5)/8, (diagonal+.5)/3, (choice+.5)/5))
        offset, heading, routes = terrain.start_pose(columns, draw)
        slope = columns >= 16
        torch.testing.assert_close(offset.norm(dim=1), 2.35*slope.float())
        forward = torch.stack((heading.cos(), heading.sin()), dim=1)
        self.assertTrue(((offset*forward).sum(1)[slope] < -1.6).all())
        self.assertFalse((routes[slope] == 3).any())
        plan = terrain.commands(routes, sign.float()).repeat_interleave(150, dim=1)
        vx, vy, wz = plan.unbind(2)
        yaw = heading[:,None] + .02*(wz.cumsum(1) - .5*wz)
        vel = torch.stack((vx*yaw.cos()-vy*yaw.sin(), vx*yaw.sin()+vy*yaw.cos()), dim=2)
        xy = offset[:,None,:] + .02*vel.cumsum(1)
        self.assertLess(xy.abs().max().item()+.06, 4.)

    def test_tracking(self):
        p = terrain.Progress(32, "cpu")
        choices = torch.arange(32) % 5
        plan = terrain.commands(choices, torch.ones(32))
        c = torch.zeros(32,3)
        data = SimpleNamespace(root_lin_vel_b=c, root_ang_vel_b=c)
        env = SimpleNamespace(pf=p, step_dt=.02, scene={"robot": SimpleNamespace(data=data)},
                              command_manager=SimpleNamespace(get_command=lambda name: c))
        for i in range(900):
            c.copy_(plan[:,i//150,:])
            reward = terrain.record_tracking(env, .5, "base_velocity")
            self.assertTrue((reward == 1).all())
        good = torch.zeros(32, dtype=torch.bool)
        self.assertTrue((terrain.verdict(p.total, good, p.levels) == 1).all())
        p.total[:,2] *= -1
        self.assertTrue((terrain.verdict(p.total, good, p.levels) == -1).all())

    def test_promotion(self):
        p = terrain.Progress(256, "cpu")
        ids = torch.arange(256)
        use = ~p.field
        p.levels[use] = 3
        failure = torch.zeros_like(ids, dtype=torch.bool)
        for i in range(10):
            p.frames.fill_(900)
            p.total[:] = torch.tensor([18,2,2,1,1,0,0,0,0.])
            p.end(ids, failure if i < 5 else ~failure, ~failure)
            self.assertTrue((p.levels[use] == (4 if 4 <= i < 9 else 3)).all())
            self.assertTrue(((p.levels >= 0) & (p.levels <= 9)).all())
        self.assertEqual(p.moves.tolist(), [192,192])
        q = terrain.Progress(256,"cpu")
        q.restore(p.snapshot())
        q.end(ids, ~failure, failure)
        torch.testing.assert_close(q.snapshot(), p.snapshot())

    def test_models(self):
        from rsl_rl.networks import MLP
        from rsl_rl.runners import OnPolicyRunner
        from tensordict import TensorDict
        from spot_vision_flat import HIDDEN

        inputs(True)
        worker.initialize_actor(MLP(235,12,HIDDEN,"elu"), worker.POLICY)
        cfg = yaml.safe_load((ROUGH_RUN/"params/agent.yaml").read_text())
        cfg["obs_groups"] = {"policy":["policy"], "critic":["policy"]}
        obs = TensorDict({"policy":torch.zeros(256,235)}, batch_size=[256])
        runner = OnPolicyRunner(SimpleNamespace(num_envs=256, num_actions=12,
                                                get_observations=lambda:obs), cfg, device="cpu")
        pf = terrain.Progress(256,"cpu")
        raw = torch.load(ROUGH_MODEL, map_location="cpu", weights_only=True)
        raw["infos"] = dict(version=worker.VERSION, seed=42, num_envs=256, progress=pf.snapshot(),
                            cpu_rng=torch.get_rng_state(), gpu_rng=None)
        with TemporaryDirectory() as folder:
            f = Path(folder)/"model_2999.pt"
            torch.save(raw, f)
            saved = worker.read_checkpoint(f, 3000, 256)
            worker.resume(runner, pf, saved)
            self.assertEqual(runner.current_learning_iteration, 3000)
            torch.testing.assert_close(runner.alg.policy.state_dict(), saved["model_state_dict"])
            torch.testing.assert_close(runner.alg.optimizer.state_dict()["state"], saved["optimizer_state_dict"]["state"])
            self.assertEqual(tuple(runner.alg.policy.act_inference(obs).shape), (256,12))
            with self.assertRaises(ValueError):
                worker.read_checkpoint(f, 3001, 256)

    def test_reset_and_origins(self):
        n = 256
        ids = torch.arange(n)
        t = SimpleNamespace(terrain_types=terrain.layout(n)[0], terrain_levels=ids % 2,
                            terrain_origins=torch.randn(10,20,3), env_origins=torch.zeros(n,3))
        failed = torch.zeros(n, dtype=torch.bool)
        done = SimpleNamespace(terminated=failed, get_term=lambda key: ~failed if key=="time_out" else failed)
        env = SimpleNamespace(scene=SimpleNamespace(terrain=t), device="cpu", num_envs=n, termination_manager=done)
        terrain.curriculum(env, ids)
        env.pf.frames.fill_(900)
        env.pf.total[:] = torch.tensor([18,3,3,1,1,0,0,0,0.])
        terrain.curriculum(env, ids[::2])
        state = env.pf.snapshot()
        env.pf.restore(state)
        terrain.curriculum(env, ids)
        torch.testing.assert_close(state, env.pf.snapshot())
        torch.testing.assert_close(t.env_origins, t.terrain_origins[state["levels"],state["columns"]])

    def test_recover_failed_training(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            starts = []
            def stub(jobdir, kind, start, end, fd):
                starts.append(start)
                for step in range(start+100, end+1, 100):
                    f = root/f"model_{step-1}.pt"
                    f.write_text(str(step))
                    save(f.with_suffix(".json"), dict(step=step,sha256=worker.digest(f)))
                    if step == 200:
                        raise RuntimeError("simulated crash")
            with patch.object(job,"event"), patch.object(job,"invoke",side_effect=stub), patch.object(job.time,"sleep"):
                job.train_block(root,500,-1)
            self.assertEqual(starts,[0,200])
            self.assertEqual(job.latest(root),500)

    def test_maps_and_results(self):
        import trials
        from smooth_spawn import check_geometry

        trials.check(trials.fingerprint(job.WORLD, "full", True))
        ref = read(REFERENCE/"plan.json")
        plan = worker.smooth_plan(ROUGH_MODEL)
        check_geometry(worker.SMOOTH, worker.ROBOT, plan)
        self.assertEqual(plan["files"], ref["files"])
        self.assertEqual(plan["batches"], ref["batches"])
        self.assertEqual(plan["poses"], ref["poses"])
        base = score(REFERENCE)
        self.assertEqual([base[k] for k in ("walk","opened","strict","stopped","hill_n","hill_ok","rock")],
                         [285,180,21,171,33,0,4])
        self.assertEqual(base["climb"], 0)
        mixed = job.summarize(read(ROUGH_RUN/"validation_2116_3000/validate.json"))
        self.assertEqual((mixed["passed"],mixed["flat"]),(96,15))
        meta = job.manifest()
        self.assertEqual(meta["target"], 10000)
        self.assertEqual(meta["terrain"], "ROUGH_TERRAINS_CFG")
        self.assertEqual(meta["version"], "nvidia-rough-10k-1")
        self.assertEqual(job.JOB.name, "nvidia_10000_v2")

    def test_fixed_climb(self):
        height = np.broadcast_to(np.arange(801)*.025*.25, (801,801))
        trace = np.zeros((301,3))
        case = dict(x=0., y=0., yaw=0.)
        trace[299,0] = .90
        self.assertTrue(fixed_climb(height, case, trace))
        self.assertIsNone(fixed_climb(height, dict(case, yaw=np.pi), trace))
        self.assertFalse(fixed_climb(height, case, trace[:300]))
        trace[149,0] = -.25
        self.assertFalse(fixed_climb(height, case, trace))
        trace[149,0] = 0.
        trace[299,0] = .80
        self.assertFalse(fixed_climb(height, case, trace))

    def test_resume_and_schedule(self):
        t = datetime(2026,12,15,20,tzinfo=job.KST)
        self.assertEqual(job.evening(t).hour,22)
        self.assertEqual(job.evening(t.replace(hour=23)).hour,23)
        with TemporaryDirectory() as d:
            root = Path(d)
            for step in (100,200):
                f = root/f"model_{step-1}.pt"
                f.write_bytes(b"test")
                save(f.with_suffix(".json"),dict(step=step,sha256=worker.digest(f)))
            f.write_bytes(b"damaged")
            with patch.object(job, "event"):
                self.assertEqual(job.latest(root),100)
            self.assertTrue(next(root.glob("damaged_*/model_199.pt")).exists())
            with patch.object(job,"invoke",side_effect=RuntimeError("simulated")), patch.object(job,"event"):
                self.assertFalse(job.validate(root,"mixed",100,-1))
            with patch.object(job,"invoke",return_value=ROUGH_RUN/"validation_2116_3000"):
                self.assertTrue(job.validate(root,"mixed",100,-1))

    def test_full_plan(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            calls = []
            def fake(jobdir, kind, start, end, fd):
                calls.append((kind,start,end))
                if kind == "train":
                    for step in range(start+100,end+1,100):
                        path = jobdir/f"model_{step-1}.pt"
                        path.write_text(str(step))
                        save(path.with_suffix(".json"),dict(step=step,sha256=worker.digest(path)))
                if kind == "mixed":
                    return ROUGH_RUN/"validation_2116_3000"
                if kind == "smooth":
                    model, sha = job.checkpoint(jobdir,end)
                    save(jobdir/"plan.json",dict(files={str(model):sha}))
                return jobdir
            smooth = dict(walk=285, opened=180, stopped=171, strict=25, opposite=40,
                          rock=5, contact=81, climb=1, hill_ok=0, hill_n=33)
            with patch.object(job, "invoke", side_effect=fake), patch.object(job, "monitor"), \
                    patch.object(job, "score", return_value=smooth), patch.object(job, "event"):
                job.run(root,-1)
                self.assertEqual(len(list(root.glob("model_*.pt"))),100)
                self.assertEqual(len(calls),50)
                self.assertEqual(sum(k=="mixed" for k,*_ in calls),20)
                self.assertEqual(sum(k=="smooth" for k,*_ in calls),10)
                self.assertEqual((root/"best.pt").read_text(),"1000")
                self.assertTrue(read(root/"best.json")["eligible"])
                lines = (root/"결과.md").read_text().splitlines()
                self.assertEqual({s.count("|") for s in lines if s.startswith("|")}, {15})
                best = read(root/"best.json")
                self.assertGreater(rank(best), rank(dict(best, climb=0, strict=50)))
                self.assertGreater(rank(best), rank(dict(best, rock=4, strict=50)))
                self.assertGreater(rank(read(root/"best.json")),rank(dict(read(root/"best.json"), flat=10)))
                job.run(root,-1)
                self.assertEqual(len(calls),50)


if __name__ == "__main__":
    unittest.main(verbosity=2)
