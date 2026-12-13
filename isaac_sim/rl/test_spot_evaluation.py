"""시뮬레이터 없이 Spot 평가의 궤적, 정지·외란 응답, 보고서를 검증한다.
spot_evaluation, spot_metrics, spot_report를 가상 물리 상태 및 임시 로그로 시험한다.
Isaac Sim Python의 unittest로 실행한다.
"""
import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import torch
from torch.utils.tensorboard import SummaryWriter

from spot_evaluation import Measurements, REASONS, checkpoints, response_scenarios, rollout, scenarios
from spot_metrics import PUSH_DELTA_MPS, reference_pose, response_metrics, tracking_metrics
from spot_report import aggregate, save_report, terrain_diagnostics_html
from spot_terrain_evaluation import ContactDiagnostics, contact_records, diagnostic_contact, obstacle_metrics, turn_metrics


class EvaluationTest(unittest.TestCase):
    def test_contact_diagnostics_delays_only_leg_contact(self):
        data = NS(net_forces_w_history=torch.zeros(2, 3, 2, 3))
        data.net_forces_w_history[:, 0, 1, 2] = 2.0
        data.net_forces_w_history[1, 1, 0, 2] = 4.0
        sensor = NS(body_names=["body", "fl_lleg"], data=data)
        class Scene(dict):
            sensors = {"contact_forces": sensor}

        env = NS(num_envs=2, device="cpu", step_dt=0.1, max_episode_length=20,
                 episode_length_buf=torch.ones(2, dtype=torch.long),
                 scene=Scene(robot=NS(data=NS(projected_gravity_b=torch.tensor([[0., 0., -1.]] * 2)))))
        cfg = NS(name="contact_forces", body_ids=[0, 1])
        self.assertEqual(diagnostic_contact(env, 1.0, cfg).tolist(), [True, True])
        env.fd_contact_diagnostics = ContactDiagnostics(env)
        self.assertEqual(diagnostic_contact(env, 1.0, cfg).tolist(), [False, True])
        data.net_forces_w_history.zero_()
        for tick in range(2, 11):
            env.episode_length_buf.fill_(tick)
            self.assertFalse(diagnostic_contact(env, 1.0, cfg)[0])
        env.episode_length_buf.fill_(11)
        self.assertTrue(diagnostic_contact(env, 1.0, cfg)[0])

        case = dict(step=0, band=20, trial=1, command="forward", x=0, y=0, slope=20)
        trials = [dict(case, seconds=1.1, reason="body_contact"), dict(case, trial=2, seconds=0.1, reason="body_contact")]
        rows = env.fd_contact_diagnostics.records(trials, 0.1)
        self.assertEqual([row["outcome"] for row in rows], ["window_complete", "body_contact", "body_contact"])
        self.assertTrue(rows[0]["recovered"])
        self.assertAlmostEqual(rows[0]["contact_s"], 0.1)
        self.assertEqual(rows[1]["max_force_n"], 4.0)

        force = np.array([[0., 2.], [0., 3.], [0., 0.], [0., 2.]])
        rows = contact_records(dict(case, reason="time_out"), force, np.zeros(4), sensor.body_names, 0, 1., 0.02, 50)
        self.assertEqual(rows[0]["outcome"], "window_truncated")
        self.assertIsNone(rows[0]["recovered"])
        self.assertAlmostEqual(rows[0]["longest_contact_s"], 0.04)
        self.assertAlmostEqual(rows[0]["contact_s"], 0.06)

    def test_obstacle_crossing_requires_crossing_in_corridor_before_termination(self):
        case = dict(obstacle_x=0., obstacle_y=0., radius_m=0.3, yaw=0., obstacle_kind="rocks")
        path = np.array([[-1., 0.], [-0.2, 0.], [0.2, 0.], [1., 0.]])
        self.assertTrue(obstacle_metrics(path, case, 0.02, True)["crossed"])
        self.assertFalse(obstacle_metrics(path, case, 0.02, False)["crossed"])
        path[1:3, 1] = 0.4
        self.assertFalse(obstacle_metrics(path, case, 0.02, True)["crossed"])

    def test_turn_axes_must_be_within_tolerance_simultaneously(self):
        samples = np.zeros((4, 14))
        samples[:, 6] = 0.4
        samples[:, 7:10] = [[0.0, 0.0, 0.4], [0.2, 0.0, 0.4], [0.0, 0.2, 0.4], [0.0, 0.0, 0.1]]
        self.assertEqual(turn_metrics(samples, 10), {"within_pct": 25., "within_20s_pct": 10.})

    def test_diagnostic_report_counts_trials_with_multiple_contact_links_once(self):
        row = dict(step=500, band=20, trial=1, first_s=0.2, outcome="window_complete", recovered=True)
        data = {
            "obstacle_trials": [dict(step=500, obstacle_kind="logs", crossed=True, crossing_s=6.0)],
            "turn_trials": [dict(step=500, band=20, command="spin_left", within_pct=52.0, within_20s_pct=45.0)],
            "contact_diagnostics": [dict(row, link="fl_lleg"), dict(row, link="fr_lleg")],
        }
        html = terrain_diagnostics_html(data)
        contact = html.split("다리 접촉 후 회복 진단")[1]
        self.assertIn("<td>500회</td><td>19~20°</td><td>1</td><td>1</td><td>0</td><td>1</td><td>0</td>", contact)

    def test_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            run = p / "resume"
            run.mkdir()
            for i in (499, 999, 1999):
                (p / f"model_{i}.pt").touch()
            (run / "training.json").write_text(json.dumps({"resume": str(p / "model_999.pt"), "final": 1500}))
            (run / "model_1499.pt").touch()
            self.assertEqual(list(checkpoints(run)), [500, 1000, 1500])

    def test_conditions(self):
        points = [{"x": 1., "y": 2., "max_slope_deg": v} for v in (10, 14.1, 15, 17, 19.8)]
        cases = scenarios(points, 100, 116)
        self.assertEqual(cases, scenarios(points, 100, 116))
        self.assertEqual(len(cases), 200)
        self.assertEqual(sum(r["band"] == 15 for r in cases), 100)
        self.assertTrue(all(0 <= r["band"] - r["slope"] <= 1 for r in cases))
        responses = response_scenarios(cases)
        self.assertEqual(len(responses), len(cases))
        self.assertEqual({r["command"] for r in responses}, {"stop_forward", "stop_backward", "push"})
        self.assertEqual([r["spawn"] for r in cases], [r["spawn"] for r in responses])

    def test_tracking_geometry_and_quantiles(self):
        times = np.arange(1, 5) * 0.25
        start = (2., 3., np.pi - 0.1)
        command = (-0.3, 0., 1.0)
        np.testing.assert_allclose(reference_pose((0., 0., 0.), (1., 0., 1.), [np.pi / 2]),
                                   [[1., 1., np.pi / 2]])
        samples = np.zeros((4, 14))
        samples[:, :3] = reference_pose(start, command, times)
        samples[:, 2] -= 2 * np.pi  # ±π 경계에서 같은 방향
        samples[:, 3] = (1, 1, 1, 9)
        samples[:, 4:7] = command
        samples[:, 7:10] = (0.1, 0.2, 0.5)
        samples[:, 10:] = np.nan
        samples[:, 10] = (0.1, 0.1, 0.1, 0.5)
        metrics, trace = tracking_metrics(samples, start, 0.25, trace=True)
        self.assertAlmostEqual(metrics["mae_vx"], 0.4)
        self.assertAlmostEqual(metrics["bias_vy"], 0.2)
        self.assertAlmostEqual(metrics["bias_wz"], -0.5)
        self.assertAlmostEqual(metrics["cross_track_max_m"], 0.)
        self.assertAlmostEqual(metrics["heading_error_max_deg"], 0.)
        self.assertAlmostEqual(metrics["tilt_p95_deg"], 7.8)
        self.assertAlmostEqual(metrics["slip_p95_mps"], 0.44)
        self.assertEqual(trace[-1][0], 1.)

        samples[:, 4:7] = (-0.3, 0., 0.)
        samples[:, :3] = reference_pose((0., 0., 0.), samples[0, 4:7], times)
        samples[-1, :2] += (0.7, 0.2)  # 전후 방향 오차는 횡오차에 포함하지 않는다.
        metrics, _ = tracking_metrics(samples, (0., 0., 0.), 0.25)
        self.assertAlmostEqual(metrics["cross_track_max_m"], 0.2)

    def test_response_requires_continuous_tracking_and_survival(self):
        samples = np.zeros((200, 14))
        samples[51, 7] = 0.5  # 첫 안정 구간을 두 번째 표본에서 끊음
        samples[50:55, 0] = 0.3
        samples[150:, 1] = np.linspace(0., 0.2, 50)
        result = response_metrics(samples, 50, 0.1, True, "stop_forward")
        self.assertTrue(result["response_success"])
        self.assertAlmostEqual(result["response_s"], 0.3)
        self.assertAlmostEqual(result["stop_distance_m"], 0.3)
        self.assertAlmostEqual(result["final_drift_m"], 0.2)
        self.assertFalse(response_metrics(samples[:50], 50, 0.1, False, "push")["event_applied"])
        failed = response_metrics(samples[:60], 50, 0.1, False, "push")
        self.assertFalse(failed["response_success"])
        self.assertIsNone(failed["stop_distance_m"])
        self.assertIsNotNone(failed["response_s"])

    def test_rollout_applies_response_before_observation(self):
        written = []
        calls = []
        command = torch.zeros(3, 3)
        data = NS(root_pos_w=torch.zeros(3, 3), root_lin_vel_b=torch.zeros(3, 3),
                  root_ang_vel_b=torch.zeros(3, 3), heading_w=torch.tensor([0., 0., torch.pi / 2]),
                  root_vel_w=torch.zeros(3, 6), projected_gravity_b=torch.tensor([[0., 0., -1.]] * 3),
                  body_lin_vel_w=torch.zeros(3, 4, 3))
        names = ["fl_foot", "fr_foot", "hl_foot", "hr_foot"]

        def feet(*args, **kwargs):
            return list(range(4)), names

        def write(velocity, env_ids):
            written.append((velocity.clone(), env_ids.tolist()))

        class Scene(dict):
            sensors = {"contact_forces": NS(find_bodies=feet, data=NS(net_forces_w=torch.zeros(3, 4, 3)))}

        done = {k: torch.zeros(3, dtype=torch.bool) for k in REASONS}
        base = NS(num_envs=3, device="cpu", max_episode_length=20, step_dt=1., reset=lambda seed: None,
                  scene=Scene(robot=NS(data=data, find_bodies=feet, write_root_velocity_to_sim=write)),
                  command_manager=NS(get_command=lambda name: command), termination_manager=NS(get_term=done.get))

        def step(_actions):
            base.fd_measurements.measure(base)
            calls.append(command.clone())
            done["body_contact"][1] = len(calls) == 2
            done["time_out"][:] = len(calls) == base.max_episode_length
            return command.clone(), torch.zeros(3), None, None

        env = NS(unwrapped=base, get_observations=lambda: command.clone(), step=step)
        cases = [dict(command=name) for name in ("stop_forward", "stop_backward", "push")]
        rows, _ = rollout(env, lambda obs: obs, cases, torch.full((3, 3), 0.1), 0, 116,
                          NS(is_running=lambda: True), response=True)
        self.assertEqual([r["event_applied"] for r in rows], [True, False, True])
        torch.testing.assert_close(calls[4][0], torch.full((3,), 0.1))
        torch.testing.assert_close(calls[5][0], torch.zeros(3))
        self.assertEqual(written[0][1], [2])
        self.assertAlmostEqual(written[0][0][0, 0].item(), -PUSH_DELTA_MPS, places=6)

    def test_first_episode_and_report(self):
        names = ["fl_foot", "fr_foot", "hl_foot", "hr_foot"]
        def feet(*args, **kwargs):
            return list(range(4)), names

        data = NS(root_pos_w=torch.zeros(4, 3), root_lin_vel_b=torch.zeros(4, 3),
                  root_ang_vel_b=torch.zeros(4, 3), projected_gravity_b=torch.tensor([[0., 0., -1.]] * 4),
                  body_lin_vel_w=torch.zeros(4, 4, 3), heading_w=torch.zeros(4))
        data.root_lin_vel_b[0, 0] = 0.4
        data.body_lin_vel_w[:, :, 0] = 0.1
        sensor = NS(find_bodies=feet, data=NS(net_forces_w=torch.ones(4, 4, 3)))
        class Scene(dict):
            sensors = {"contact_forces": sensor}

        env = NS(num_envs=4, device="cpu", max_episode_length=2, scene=Scene(robot=NS(data=data, find_bodies=feet)),
                 command_manager=NS(get_command=lambda name: torch.tensor([[0.4, 0., 0.]] * 4)))
        meter = Measurements(env)
        done = {k: torch.zeros(4, dtype=torch.bool) for k in REASONS}
        manager = NS(get_term=done.get)
        for i in range(2):
            data.root_pos_w[0, 0] += 0.4
            meter.measure(env)
            done["body_contact"][1] = i == 0
            done["terrain_out_of_bounds"][2] = i == 1
            done["time_out"][:] = i == 1
            meter.finish_step(manager, torch.ones(4))
            data.root_pos_w[1, 0] = 500.0  # 자동 리셋 이동은 거리에서 제외
        cases = [dict(band=b, trial=i, command="backward") for i, b in enumerate((15, 15, 20, 20), 1)]
        rows, traces = meter.records(cases, 0, 1.0)
        self.assertEqual([r["reason"] for r in rows], ["time_out", "body_contact", "terrain_out_of_bounds", "time_out"])
        self.assertEqual(rows[1]["distance_m"], 0)
        self.assertEqual(rows[1]["reward"], 1)
        self.assertAlmostEqual(rows[0]["slip_mps"], 0.1)
        self.assertAlmostEqual(rows[0]["distance_m"], 0.8)
        total = aggregate(rows)[0]
        self.assertEqual(total["success_pct"], 25)
        self.assertEqual(total["survival_pct"], 50)
        self.assertEqual(total["outside_pct"], 25)
        self.assertEqual(total["failure_pct"], 25)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            out = p / "evaluation"
            out.mkdir()
            with SummaryWriter(str(p)) as writer:
                writer.add_scalar("Train/mean_reward", 0.25, 0)
                writer.add_scalar("Train/mean_reward", 0.75, 1)
            test_responses = [dict(step=5, band=15, command="stop_backward", event_applied=True,
                                   response_success=True, response_s=0.2, stop_distance_m=0.3, final_drift_m=0.)]
            final_traces = {(5, b, t): samples for (_, b, t), samples in traces.items()}
            save_report(out, p, rows + [dict(r, step=5) for r in rows], 116, {0: "base", 5: "final"},
                        test_responses, traces | final_traces)
            report = (out / "report.html").read_text()
            self.assertIn("polyline", report)
            self.assertIn("같은 후진 시험의 정책별 궤적", report)
            self.assertTrue((out / "response_summary.csv").is_file())
            self.assertTrue((out / "command_summary.csv").is_file())
            self.assertTrue((out / "backward_traces.csv").is_file())
            with (out / "summary.csv").open(encoding="utf-8-sig") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 6)
            values = EventAccumulator(str(out)).Reload().Scalars("Evaluation/all/success_pct")
            self.assertEqual([(v.step, v.value) for v in values], [(0, 25), (5, 25)])
            response_values = EventAccumulator(str(out)).Reload().Scalars("Evaluation_Response/15/stop_backward/success_pct")
            self.assertEqual([(v.step, v.value) for v in response_values], [(5, 100)])


if __name__ == "__main__":
    unittest.main()
