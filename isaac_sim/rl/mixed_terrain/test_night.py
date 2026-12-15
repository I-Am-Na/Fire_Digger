"""야간 실행기의 30개 구간과 재개·후보 선택을 앱 없이 시험한다.
훈련 대신 모의 평가값을 임시 폴더에 기록한다.
초기 자세 분배 검사는 PC A의 실제 맵으로 수행한다.
v2의 이탈·관절 감점과 최고 후보 보존, 복구 시점도 검증한다.
"""
import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import night
import night_worker


class Tests(unittest.TestCase):
    def test_start(self):
        stage, level, world = night.schedule(100)
        groups = night.pools(world, level, stage)
        env = SimpleNamespace(num_envs=64,device="cpu")
        night_worker.install_bank(env, groups)
        with patch.object(night_worker,"reset_mixed"):
            night_worker.reset_train(env,torch.arange(64))
            self.assertTrue((env.mixed_pose[:,0] < -34).all())
            self.assertTrue((env.mixed_pose[:10,2] - .51857).abs().max() < .001)
            before=env.mixed_pose.clone()
            night_worker.reset_train(env,torch.tensor([1,12]))
            torch.testing.assert_close(env.mixed_pose[13:],before[13:])
        self.assertEqual(night.schedule(3000)[:2],(6,10))

    def test_restore(self):
        metrics=dict(passed=60,flat=15,obstacles=15,contact=25,fall=0,xy=.13,yaw=.09)
        base=night.decide(0,"init",metrics,None)
        self.assertEqual(base["next_weights"],night.DEFAULT)
        better=night.decide(200,"better",dict(metrics,passed=65),base)
        self.assertEqual(better["next_weights"]["foot_clearance"],.525)
        worse=night.decide(300,"bad",dict(metrics,passed=48),better)
        self.assertTrue(worse["rollback"])
        self.assertEqual(worse["source"],"better")
        self.assertEqual(worse["next_weights"],night.DEFAULT)

    def test_trial_penalties(self):
        flags = dict(tile_exit=torch.tensor([False, True, True, False]),
                     map_exit=torch.tensor([False, False, True, True]))
        robot = SimpleNamespace(data=SimpleNamespace(joint_acc=torch.tensor([[3., 90., 4.]])))
        env = SimpleNamespace(termination_manager=SimpleNamespace(get_term=flags.get), scene={"robot":robot})
        torch.testing.assert_close(night_worker.boundary_failure(env), torch.tensor([0., 1., 1., 1.]))
        cfg = SimpleNamespace(name="robot", joint_ids=[0,2])
        torch.testing.assert_close(night_worker.selected_joint_acc(env,cfg), torch.tensor([5.]))

    def test_trial_recovery(self):
        m = dict(passed=60,flat=15,obstacles=17,contact=15,fall=0,xy=.14,yaw=.1)
        old = night.decide(0,"initial",m,None,trial=True)
        bad = dict(m,passed=61,contact=21)
        for n in (100,200,300):
            old = night.decide(n,str(n),bad,old,trial=True)
            self.assertEqual(old["best_path"],"initial")
            self.assertEqual(old["rollback"],n==300)
            self.assertEqual(old["source"],"initial" if n==300 else str(n))
        good = night.decide(400,"good",dict(m,passed=63),old,trial=True)
        self.assertEqual(good["best_path"],"good")
        self.assertEqual(night.decide(600,"bad",bad,good,trial=True)["source"],"good")
        legacy = night.decide(100,"bad",bad,old)
        self.assertTrue(legacy["rollback"])
        self.assertEqual(legacy["best_path"],"initial")

    def test_flow(self):
        def mock_launch(root,folder,phase,n,model,world,marker):
            if phase=="train":
                marker.touch()
                return
            rows = [dict(completed=i<60+(n>0), kind="F" if i<15 else "C",
                         reason="completed" if i<60+(n>0) else "body_contact",
                         first_foot_step=1,error_xy_mps=.1,error_yaw_radps=.07) for i in range(100)]
            night.write(marker,rows)
        with TemporaryDirectory() as d, patch.object(night,"preflight",return_value={}), \
                patch.object(night,"launch",side_effect=mock_launch) as launch, contextlib.redirect_stdout(io.StringIO()):
            root=Path(d)
            night.run(root)
            self.assertEqual(launch.call_count,63)
            self.assertEqual(night.read(root/"best.json")["best_n"],100)
            self.assertEqual(night.read(root/"final.json")["selected"]["passed"],61)
            night.run(root)
            self.assertEqual(launch.call_count,65)
            trial = root/night.TRIAL_DIR
            trial.mkdir()
            launch.reset_mock()
            night.run(trial)
            self.assertEqual(launch.call_count,17)
            self.assertTrue(night.read(trial/"round_0100/settings.json")["trial"])
            self.assertEqual(night.read(trial/"state.json")["n"],800)
            self.assertFalse(night.read(trial/"final.json")["holdout"])
            night.run(trial)
            self.assertEqual(launch.call_count,17)


if __name__=="__main__":
    unittest.main()
