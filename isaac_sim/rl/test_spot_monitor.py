"""Spot 모니터의 학습 추세 판정 회귀 시험이다.
학습 앱 없이 spot_monitor의 구간 선택과 지표 해석을 검사한다.
예열, 커리큘럼 변경, 로그 누락과 서로 엇갈리는 지표를 다룬다.
"""

import unittest

from spot_monitor import TREND_WINDOW, training_trend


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


if __name__ == "__main__":
    unittest.main()
