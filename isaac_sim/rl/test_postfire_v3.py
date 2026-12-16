"""Spot Vision V3의 지형·명령·전후진·통과 보상과 승급을 CPU에서 확인한다.
로컬 Actor와 과거 Smooth 궤적을 대조하고 실행 일정과 복구는 임시 폴더에서 모의 시험한다.
run_postfire10k.sh v3 check에서 호출하며 Isaac Sim과 학습 앱은 실행하지 않는다.
"""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import torch

import postfire10k as job
import postfire10k_env as base
import postfire10k_report as report
import postfire10k_worker as worker
import postfire_v3_env as v3
from test_postfire10k import REFERENCE
from train_vision_rough import ROUGH_MODEL, ROUGH_RUN
from vision_floor_plan import read, save


class TraverseTests(unittest.TestCase):
    def test_config(self):
        fake = NS
        mdp = NS(UniformVelocityCommand=object)
        managers = NS(RewardTermCfg=fake)
        envs = NS(mdp=mdp)
        sub = NS(SubTerrainBaseCfg=fake)
        terrains = NS(sub_terrain_cfg=sub)
        modules = {"isaaclab": NS(managers=managers,envs=envs,terrains=terrains),
                   "isaaclab.managers": managers, "isaaclab.envs": envs, "isaaclab.envs.mdp": mdp,
                   "isaaclab.terrains": terrains, "isaaclab.terrains.sub_terrain_cfg": sub}
        gen = NS(num_rows=10, num_cols=20, size=(8.,8.), curriculum=True, difficulty_range=(0.,1.),
                 sub_terrains={k:NS(proportion=v) for k,v in zip(base.NAMES,base.PROPORTIONS)})
        cfg = NS(scene=NS(terrain=NS(terrain_generator=gen)), curriculum=NS(terrain_levels=NS()),
                 events=NS(reset_base=NS(), reset_robot_joints=NS(params={})),
                 commands=NS(base_velocity=NS(ranges=NS())), terminations=NS(terrain_out_of_bounds=NS()),
                 observations=NS(policy=NS(height_map=NS(noise=NS()))),
                 rewards={"rew_lin_vel_xy":NS(params={}),"pen_flat_orientation":NS()})
        with patch.dict(sys.modules, modules), patch("vision_rough.configure", return_value=cfg):
            out = v3.configure(NS(start=500))
        self.assertEqual(gen.num_cols, 28)
        self.assertEqual(tuple(gen.sub_terrains), v3.NAMES)
        self.assertEqual(out.curriculum.terrain_levels.params["start"], 500)
        self.assertIs(out.rewards["rew_crossing"].func, v3.rock_reward)
        self.assertEqual(out.rewards["rew_lin_vel_xy"].params["std"], .30)
        self.assertIs(out.rewards["pen_flat_orientation"].func, v3.orientation)
        self.assertEqual(out.observations.policy.height_map.noise.std, .025)
        for n, counts in [(32,[5,5,4,5,2,2,3,3,3]), (256,[37,37,36,37,18,18,19,27,27])]:
            p = v3.Progress(n, "cpu")
            self.assertEqual(np.bincount(v3.KINDS[p.columns.numpy()]).tolist(), counts)

    def test_mesh(self):
        cfg = NS(size=(8.,8.))
        for level in range(10):
            for fn in (v3.flat_tile, v3.training_tile, v3.inclined_tile):
                meshes, pos = fn((level+.5)/10, cfg)
                m = meshes[0]
                self.assertTrue((m.face_normals[:,2] > 0.).all())
                self.assertAlmostEqual(m.area_faces.dot(m.face_normals[:,2]), 64.)
                self.assertTrue(np.isfinite(m.vertices).all())
                x,y,z = m.vertices.T
                self.assertTrue((z[(x==0)|(x==8)|(y==0)|(y==8)] == 0).all())
                if fn == v3.flat_tile:
                    self.assertTrue((z==0.).all())
                    continue
                self.assertAlmostEqual(pos[2], .03+level*.01)
                self.assertAlmostEqual(z[(x==4)&(y==4)].item(), pos[2])
                grade = .04+.02*level if fn == v3.inclined_tile else 0.
                local = (abs(x-4)<=2.5)&(abs(y-4)<=2.5)
                rock = np.hypot(x-4,y-4) >= v3.RADII[level]
                np.testing.assert_allclose(z[rock&local], grade*(x[rock&local]-4), atol=1.e-8)

    def test_reference_paths(self):
        # 6개 타일 유형, 8개 방향, 3개 거리/사선, 8개 경로 추첨, 좌우 반전.
        cols, facing, dist, idx, sign = torch.cartesian_prod(torch.tensor([0,16,18,20,22,25]),
             torch.arange(8), torch.tensor([0,500,999]), torch.arange(8), torch.tensor([-1,1])).T
        draw = torch.stack(((facing+.5)/8,dist/1000,(idx+.5)/8))
        xy, yaw, route = v3.start_pose(cols, draw)
        plan = base.commands(route, sign.float(), v3.ROUTES)
        self.assertEqual(set(route.tolist()), set(range(len(v3.ROUTES))))
        for k in range(6):
            vx,vy,w = plan[:,k].unbind(1)
            theta = yaw[:,None] + .02*w[:,None]*(torch.arange(150)+.5)
            v = torch.stack((vx[:,None]*theta.cos()-vy[:,None]*theta.sin(),
                             vx[:,None]*theta.sin()+vy[:,None]*theta.cos()),dim=2)
            path = xy[:,None,:] + .02*v.cumsum(1)
            self.assertLess(path.abs().max().item()+.06,4.)
            xy = path[:,-1]
            yaw = yaw + 3*w
            if k == 2:
                self.assertTrue((plan[cols>=22,1:3,0] == .4).all())
        self.assertTrue((plan[cols>=22,:4,0].sum(1) >= 1.19).all())

    def test_ideal_episode(self):
        ids = torch.arange(256)
        p = v3.Progress(256, "cpu")
        p.levels[:] = ids % 10
        draws = torch.rand((4,256), generator=torch.Generator().manual_seed(42))
        xy, yaw = p.plan(ids, draws)
        xy += .06
        p.position.copy_(xy)
        cmd = torch.zeros(256,3)
        data = NS(root_lin_vel_b=cmd, root_ang_vel_b=cmd, root_pos_w=xy, heading_w=yaw)
        fail = torch.zeros(256,dtype=torch.bool)
        scene = type("Scene", (dict,), {"env_origins":torch.zeros(256,3)})(robot=NS(data=data))
        env = NS(scene=scene, pf=p, step_dt=.02, command_manager=NS(get_command=lambda name:cmd),
                 termination_manager=NS(terminated=fail))
        bonus = torch.zeros(256)
        for tick in range(900):
            cmd.copy_(p.routes[:,tick//150])
            vx,vy,w = cmd.unbind(1)
            mid = yaw+.01*w
            xy[:,0] += .02*(vx*mid.cos()-vy*mid.sin())
            xy[:,1] += .02*(vx*mid.sin()+vy*mid.cos())
            yaw += .02*w
            base.record_tracking(env, .3, "base_velocity")
            v3.direction_reward(env)
            bonus += .02*v3.rock_reward(env)
        torch.testing.assert_close(bonus, p.rock.float())
        self.assertTrue((p.frames == 900).all())
        p.end(ids,fail,~fail)
        self.assertTrue((p.counts[:,2] == 1).all())

    def test_crossing(self):
        p = v3.Progress(256,"cpu")
        p.axis[:,0] = 1.
        ids = torch.where(p.rock)[0][:5]
        p.rock[:] = False
        p.rock[ids] = True
        xy = torch.zeros(256,2)
        on = torch.ones(256,dtype=torch.bool)
        xy[ids[1],1] = .45
        xy[ids[2],0] = -1.
        self.assertFalse(v3.crossing(p,xy,on,~on).any())
        xy[:,0] = 1.2
        failed = ~on
        failed[ids[3]] = True
        on[ids[4]] = False
        self.assertEqual(torch.where(v3.crossing(p,xy,on,failed))[0].tolist(),[ids[0].item()])
        self.assertFalse(v3.crossing(p,xy,on,failed).any())

    def test_direction_and_tilt(self):
        p = v3.Progress(32,"cpu")
        p.axis[:,0] = 1.
        cmd = torch.zeros(32,3)
        cmd[:4,0] = torch.tensor([.4,-.3,-.3,.4])
        cmd[p.rock,0] = .4
        vel = cmd[:,:2].clone()
        vel[2:4] *= -1
        p.heading[:,0] = 1.
        vel[p.rock] = 0.
        yaw = torch.full((32,),np.pi/2)
        reward = v3.advance(p,cmd,vel*.02,yaw,.02)
        torch.testing.assert_close(reward[:4],torch.tensor([1.,1.,-1.,-1.]))
        self.assertTrue((reward[4:]==0).all())
        self.assertAlmostEqual(p.motion[1,3].item(),.006)
        self.assertAlmostEqual(p.motion[2,3].item(),-.006)
        # 몸체가 회전해 옆으로 움직여도 후진 거리는 그대로다.
        pos = p.position.clone()
        pos[1,1] -= .006
        reward = v3.advance(p,cmd,pos,yaw,.02)
        self.assertEqual(reward[1],0.)
        self.assertAlmostEqual(p.motion[1,3].item(),.006)
        up = torch.tensor([[.3,0.,.953939]]*3)
        normal = up.clone()
        normal[1,0] *= -1
        cost = v3.slope_penalty(up,normal,torch.tensor([True,True,False]))
        self.assertLess(cost[0],cost[1])
        self.assertAlmostEqual(cost[2].item(),.09)

    def test_separate_verdict(self):
        total = torch.tensor([[18.,3.,3.,0.,0.,0.,0.,0.,0.]]*5)
        motion = torch.tensor([[2.,2.,1.,1.],[2.,2.,1.,0.],[2.,.2,1.,1.],
                               [2.,2.,1.,1.],[2.,2.,1.,1.]])
        mask = torch.tensor([False]*5)
        rock = torch.tensor([False]*3+[True,True])
        outcome = v3.verdict(total,motion,mask,mask.long(),rock,torch.tensor([False]*4+[True]))
        self.assertEqual(outcome.tolist(), [1,-1,-1,-1,1])

    def test_curriculum_resume(self):
        ids = torch.arange(256)
        fail = torch.zeros(256,dtype=torch.bool)
        term = NS(terminated=fail,get_term=lambda key: ~fail if key=="time_out" else fail)
        t = NS(terrain_origins=torch.randn(10,28,3), terrain_types=v3.layout(256)[0],
               env_origins=torch.zeros(256,3), terrain_levels=torch.zeros_like(ids))
        env = NS(num_envs=256,device="cpu",scene=NS(terrain=t),termination_manager=term,common_step_counter=0)
        v3.curriculum(env,ids,0)
        p=env.pf
        for k in range(6):
            p.plan(ids,torch.rand(4,256))
            p.frames.fill_(900)
            p.total[:,:3] = torch.tensor([18.,3.,3.])
            p.motion[:] = torch.tensor([2.,2.,1.,1.])
            p.crossed[:] = True
            fail.fill_(k in (1,3,4))
            v3.curriculum(env,ids,0)
            self.assertTrue((p.levels[p.adaptive] == int(2<=k<5)).all())
            self.assertTrue((p.levels[p.flat] == 0).all())
            self.assertTrue((p.levels[p.field] <= 3).all())
        self.assertEqual(p.moves.tolist(),[177,177])
        state = p.snapshot()
        env.pf = v3.Progress(256,"cpu")
        env.pf.restore(state)
        v3.curriculum(env,ids,1500)
        torch.testing.assert_close(env.pf.snapshot(),state)
        torch.testing.assert_close(t.env_origins,t.terrain_origins[p.levels,p.columns])
        self.assertEqual(env.pf.ceiling,9)
        if worker.V3:
            data = worker.terrain_report(env.pf)
            self.assertEqual(data["episodes"]["rock"]["crossed_survived"], 27*3)


@unittest.skipUnless(worker.V3, "run_postfire10k.sh v3 check 전용")
class RunnerTests(unittest.TestCase):
    def test_actor(self):
        from rsl_rl.networks import MLP
        from spot_vision_flat import HIDDEN
        from night import network

        actor = MLP(235,12,HIDDEN,"elu")
        worker.transfer_actor(actor)
        x = torch.randn(128,235)
        torch.testing.assert_close(actor(x), network(ROUGH_MODEL,"cpu")(x))
        meta = job.manifest()
        self.assertIn(str(ROUGH_MODEL), meta["hashes"])
        self.assertEqual((meta["target"],meta["lr"],worker.SMOKE),(3000,1.e-5,40))
        self.assertEqual(job.JOB.name,"nvidia_traverse_v3")
        self.assertEqual(job.EVAL_EVERY,{"mixed":500,"smooth":500})

    def test_checkpoint(self):
        # 과거 모델과 Adam 텐서는 CPU 모의 저장본에만 사용한다.
        p = v3.Progress(256, "cpu")
        p.stats[90,2] = 7
        p.history[43,1] = 1
        raw = torch.load(ROUGH_MODEL, map_location="cpu", weights_only=True)
        raw["infos"] = dict(version=worker.VERSION, seed=42, num_envs=256, progress=p.snapshot(),
                            cpu_rng=torch.get_rng_state(), gpu_rng=None)
        with TemporaryDirectory() as folder:
            path = Path(folder)/"model_2999.pt"
            torch.save(raw, path)
            with self.assertRaises(ValueError):
                worker.read_checkpoint(path, 3000, 256)
            for group in raw["optimizer_state_dict"]["param_groups"]:
                group["lr"] = worker.LR
            torch.save(raw, path)
            stored = worker.read_checkpoint(path, 3000, 256)
            restored = v3.Progress(256, "cpu")
            restored.restore(stored["infos"]["progress"])
            torch.testing.assert_close(restored.snapshot(), p.snapshot())
            raw["infos"]["version"] = "nvidia-rough-10k-1"
            torch.save(raw, path)
            with self.assertRaises(ValueError):
                worker.read_checkpoint(path, 3000, 256)

    def test_reference_and_rank(self):
        old = report.score(REFERENCE)
        self.assertEqual((old["reverse"],old["reverse_fail"],old["rock_3s_m"]), (145,30,1.232))
        best = dict(report.MINIMUM,step=500)
        for name in report.MINIMUM:
            bad = dict(best)
            bad[name] -= 1
            self.assertGreater(report.rank(best), report.rank(bad))
        self.assertFalse(report.reverse_ok(np.zeros((750,7))))

    def test_trial(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            calls = []
            def mock(folder,kind,start,end,fd):
                calls.append((kind,start,end))
                if kind == "train":
                    for step in range(start+100,end+1,100):
                        f = folder/f"model_{step-1}.pt"
                        f.write_text(str(step))
                        save(f.with_suffix(".json"),dict(step=step,sha256=worker.digest(f)))
                if kind == "mixed":
                    return ROUGH_RUN/"validation_2116_3000"
                if kind == "smooth":
                    model,sha=job.checkpoint(folder,end)
                    save(root/"plan.json",dict(files={str(model):sha}))
                return folder
            candidate = dict(report.score(REFERENCE), strict=33, rock=6, climb=3)
            with patch.object(job,"invoke",side_effect=mock),patch.object(job,"monitor"), \
                    patch.object(job,"event"),patch.object(job,"score",return_value=candidate):
                job.run(root,-1)
                self.assertEqual(len(calls),18)
                self.assertEqual((root/"best.pt").read_text(),"500")
                self.assertTrue(read(root/"best.json")["eligible"])
                self.assertEqual(len(list(root.glob("model_*.pt"))),30)
                text=(root/"결과.md").read_text()
                self.assertIn("Smooth 6/6", text)
                self.assertEqual({s.count("|") for s in text.splitlines() if s.startswith("|")},{18})
                job.run(root,-1)
                self.assertEqual(len(calls),18)


if __name__ == "__main__":
    unittest.main(verbosity=2)
