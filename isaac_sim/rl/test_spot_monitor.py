"""Spot 모니터의 학습 추세 판정, 보상 분해, 건강 판정 회귀 시험이다.
학습 앱 없이 spot_monitor의 구간 선택과 지표 해석을 검사한다.
예열, 커리큘럼 변경, 로그 누락, 비유한 값과 서로 엇갈리는 지표를 다룬다.
"""

import unittest

from spot_monitor import (BREAKDOWN_WINDOW, TREND_WINDOW, reward_breakdown, stage_changes, training_health,
                          training_trend)


class TrainingTrendTest(unittest.TestCase):
    first = 500
    latest = first + 2 * TREND_WINDOW - 1

    def samples(self, **changes):
        baseline = {"stage": 1, "outside": 0.2, "velocity": 0.3, "yaw": 0.4, "length": 500, "reward": 100}
        return {
            key: {step: baseline_value if step < self.first + TREND_WINDOW else changes.get(key, baseline_value)
                  for step in range(self.first, self.latest + 1)}
            for key, baseline_value in baseline.items()
        }

    def test_reward_and_length_alone_do_not_indicate_tracking_improvement(self):
        trend = training_trend(self.samples(reward=125, length=560), self.latest, self.first)
        self.assertEqual(trend["state"], "steady")
        self.assertEqual(trend["rows"]["reward"]["state"], "improving")
        self.assertEqual(trend["rows"]["length"]["state"], "improving")
        self.assertEqual(trend["windows"], [[501, 530], [531, 560]])

    def test_primary_changes_can_disagree(self):
        trend = training_trend(self.samples(outside=0.25, yaw=0.3, reward=125), self.latest, self.first)
        self.assertEqual(trend["state"], "mixed")
        self.assertEqual(trend["rows"]["yaw"]["state"], "improving")
        self.assertEqual(trend["rows"]["outside"]["state"], "worsening")

    def test_reward_gain_does_not_override_regression(self):
        trend = training_trend(self.samples(yaw=0.5, reward=125), self.latest, self.first)
        self.assertEqual(trend["state"], "worsening")

    def test_improving_with_shorter_episodes_is_mixed(self):
        self.assertEqual(training_trend(self.samples(yaw=0.3), self.latest, self.first)["state"], "improving")
        self.assertEqual(training_trend(self.samples(yaw=0.3, length=420), self.latest, self.first)["state"], "mixed")

    def test_change_smaller_than_floor_is_steady(self):
        trend = training_trend(self.samples(outside=0.21, velocity=0.31, yaw=0.39), self.latest, self.first)
        self.assertEqual(trend["state"], "steady")

    def test_same_conditions_and_post_warmup_only(self):
        samples = self.samples(stage=2, yaw=0.3)
        trend = training_trend(samples, self.latest, self.first)
        self.assertEqual((trend["reason"], trend["available"]), ("short", TREND_WINDOW))
        trend = training_trend(self.samples(), self.latest, self.first + 10)
        self.assertEqual((trend["reason"], trend["available"]), ("short", 50))
        self.assertEqual(training_trend(samples, self.latest, self.latest + 1)["reason"], "warmup")

    def test_missing_and_nonfinite_values_require_attention(self):
        samples = self.samples(yaw=0.3)
        del samples["yaw"][self.latest]
        trend = training_trend(samples, self.latest, self.first)
        self.assertEqual((trend["state"], trend["reason"]), ("pending", "missing"))
        samples["yaw"][self.latest] = None
        trend = training_trend(samples, self.latest, self.first)
        self.assertEqual(trend["state"], "invalid")
        self.assertEqual(trend["rows"]["yaw"]["state"], "invalid")

    def test_slope_fallback_handles_legacy_logs(self):
        samples = self.samples(yaw=0.3)
        samples["slope"] = {step: 18 for step in samples.pop("stage")}
        self.assertEqual(training_trend(samples, self.latest, self.first)["state"], "improving")


STAGE = "Curriculum/stage/stage"


class RewardBreakdownTest(unittest.TestCase):
    def test_compares_with_start_of_current_stage_only(self):
        # 0~99 예열(1단계), 100~299 1단계, 300~ 2단계. 2단계 처음 50회와 최근 50회를 비교한다.
        latest = 499
        values = {
            STAGE: {step: 0 if step < 300 else 1 for step in range(latest + 1)},
            "Episode_Reward/foot_slip": {step: -1.0 if step < 300 else (-0.6 if step < 350 else -0.4)
                                         for step in range(latest + 1)},
            "Episode_Reward/base_linear_velocity": {step: 2.0 for step in range(latest + 1)},
        }
        result = reward_breakdown(values, latest, 100)
        self.assertEqual(result["stage_start"], 301)
        self.assertEqual(result["baseline_window"], [301, 350])
        self.assertEqual(result["window"], [latest - BREAKDOWN_WINDOW + 2, latest + 1])
        self.assertEqual([term["name"] for term in result["terms"]], ["base_linear_velocity", "foot_slip"])
        slip = result["terms"][1]
        self.assertAlmostEqual(slip["baseline"], -0.6)
        self.assertAlmostEqual(slip["recent"], -0.4)

    def test_no_baseline_until_two_windows_fit(self):
        values = {STAGE: {step: 1 for step in range(60)}, "Episode_Reward/gait": {step: 1.0 for step in range(60)}}
        result = reward_breakdown(values, 59, 0)
        self.assertIsNone(result["baseline_window"])
        self.assertIsNone(result["terms"][0]["baseline"])
        self.assertIsNone(reward_breakdown(values, None, 0))

    def test_stage_changes(self):
        self.assertEqual(stage_changes({0: 0, 1: 0, 2: 1, 3: 1, 4: 2}), [3, 5])
        self.assertEqual(stage_changes({}), [])


class TrainingHealthTest(unittest.TestCase):
    def values(self, noise=0.5, warmup_noise=None, loss_tail=1.0, fell=0.0):
        values = {
            "Policy/mean_noise_std": {step: (warmup_noise if warmup_noise is not None and step == 5 else noise)
                                      for step in range(60)},
            "Loss/value_function": {step: 1.0 if step < 50 else loss_tail for step in range(60)},
            "Episode_Termination/fell_through": {step: fell for step in range(60)},
        }
        return values

    def states(self, health):
        return {item["key"]: item["state"] for item in health["checks"]}

    def test_healthy_run(self):
        health = training_health(self.values(), [], 59, 10, 10, None)
        self.assertEqual(self.states(health), {"nonfinite": "ok", "fell_through": "ok", "noise_std": "ok",
                                               "value_loss": "ok", "warmup_frozen": "ok", "actor_delta": "pending"})
        self.assertEqual(health["state"], "pending")
        self.assertEqual(training_health(self.values(), [], 59, 10, 10, 0.3)["state"], "ok")

    def test_problems(self):
        states = self.states(training_health(self.values(noise=0.01, warmup_noise=0.02, loss_tail=20.0, fell=1.0),
                                             ["Loss/entropy"], 59, 10, 10, 0.0))
        self.assertEqual(states, {"nonfinite": "error", "fell_through": "error", "noise_std": "warn",
                                  "value_loss": "warn", "warmup_frozen": "error", "actor_delta": "error"})

    def test_missing_logs_are_pending(self):
        health = training_health({}, [], None, 0, 0, None)
        self.assertEqual(health["state"], "pending")
        self.assertNotIn("warmup_frozen", self.states(health))


if __name__ == "__main__":
    unittest.main()
