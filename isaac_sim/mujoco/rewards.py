"""PostFire의 Spot 보상 14항을 정책 스텝마다 계산한다 (SPEC 7.9, PC A 대조 전).
PolicyIO의 물리 콜백에서 접촉 시간과 관절 가속도를 갱신한다.
contacts.ContactJudge의 공통 종료까지와 이후 유예 구간을 나누어 누적한다.
학습 프로필별 가중치와 선속도·회전 추종 척도를 환경별로 적용한다.
"""

from dataclasses import dataclass
from functools import lru_cache
import json
import math

import mujoco
import numpy as np

from contacts import CONTACT_N, FOOT0, LEGS, STEP_S, ContactJudge, Decision, LinkContacts
from spawn import WORLD_DIR, terrain_z

# Isaac Lab v2.3.2 flat_env_cfg.py:187–277, train_postfire.py:178–188
WEIGHTS = {
    "air_time": 5.0, "base_angular_velocity": 5.0, "base_linear_velocity": 5.0,
    "foot_clearance": 0.5, "gait": 10.0, "action_smoothness": -1.0,
    "air_time_variance": -1.0, "base_motion": -2.0, "base_orientation": -3.0,
    "foot_slip": -0.5, "joint_acc": -1e-4, "joint_pos": -0.7,
    "joint_torques": -5e-4, "joint_vel": -1e-2,
}


def tracking_stds(profile, linear_tracking_std=None, yaw_tracking_std=None):
    """환경 설정 기록과 실제 보상 계산에 동일한 프로필 기본값을 적용한다."""
    if profile not in ("spot", "tracking", "rough"):
        raise ValueError(f"알 수 없는 보상 프로필: {profile}")
    linear, yaw = (.6, 1.) if profile == "tracking" else (1., 2.)
    if linear_tracking_std is not None:
        linear = linear_tracking_std
    if yaw_tracking_std is not None:
        yaw = yaw_tracking_std
    for key, value in (("linear_tracking_std", linear), ("yaw_tracking_std", yaw)):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key}는 양의 유한값이어야 합니다.")
    return linear, yaw


def reward_weights(profile, overrides=None):
    weights = WEIGHTS.copy()
    if profile == "tracking":
        weights["gait"] = 5.
    for key, value in (overrides or {}).items():
        if key not in weights or not math.isfinite(value):
            raise ValueError(f"잘못된 보상 가중치 {key}={value}")
        weights[key] = value
    return weights


@dataclass(frozen=True)
class RewardStep:
    raw: dict[str, float]
    weighted: dict[str, float]
    contribution: dict[str, float]
    decision: Decision

    @property
    def total(self):
        return sum(self.contribution.values())

    @property
    def reason(self):
        return self.decision.reason


def _gait(air, stance):
    # 같은 대각선의 두 쌍은 동상, 나머지 네 쌍은 역상이다.
    error = 0.0
    for i, j in ((0, 3), (1, 2), (0, 1), (0, 2), (3, 1), (3, 2)):
        a, b = (air[j], stance[j]) if i + j == 3 else (stance[j], air[j])
        error += min((air[i] - a)**2, 0.2**2) + min((stance[i] - b)**2, 0.2**2)
    return math.exp(-error / 0.1)


@lru_cache(maxsize=1)
def _footprints():
    world = json.loads((WORLD_DIR / "world_gt.json").read_text())
    rows = []
    for group in ("rocks", "logs", "stumps", "litter"):
        for item in world[group]:
            yaw = math.radians(item.get("yaw_deg", 0))
            rows.append((item["x"], item["y"], math.cos(yaw), math.sin(yaw),
                         item.get("length_m", 0) / 2, item["radius_m"]))
    return np.asarray(rows).reshape(-1, 6)


def _rough_context(data, body, cmd, flat):
    """rough_rewards.py:19–65,99–107의 지지면 방향과 장애물까지의 수평 거리."""
    x, y = data.xpos[body, :2]
    normal = np.array([0., 0., 1.])
    distance = math.inf
    if not flat:
        normal[0] = (terrain_z(x - 0.3, y) - terrain_z(x + 0.3, y)) / 0.6
        normal[1] = (terrain_z(x, y - 0.3) - terrain_z(x, y + 0.3)) / 0.6
        obstacles = _footprints()
        if len(obstacles):
            offset = np.array([x, y]) - obstacles[:, :2]
            axis, half = obstacles[:, 2:4], obstacles[:, 4]
            along = np.clip((offset * axis).sum(axis=1), -half, half)
            distance = float((np.linalg.norm(offset - along[:, None] * axis, axis=1) - obstacles[:, 5]).min())
    slope = math.degrees(math.atan(math.hypot(*normal[:2])))
    ease = min((math.hypot(*cmd[:2]) - 0.1) / 0.25, 1 - abs(cmd[2]) / 0.45,
               (15 - slope) / 7, (distance - 0.55) / 0.40)
    local = data.xmat[body].reshape(3, 3).T @ normal
    return 0.35 + 0.65 * min(1., max(0., ease)), math.atan2(math.hypot(*local[:2]), local[2])


def _compute(obs, *, prev_action, acc, torque, height, speed, planted, air, stance,
             last_air, last_stance, profile, yaw_std, decision, linear_std=None,
             gait_scale=1., relative=0., weights=None):
    v, w, g, cmd = obs[:3], obs[3:6], obs[6:9], obs[9:12]
    moving = bool(cmd.any()) or math.hypot(*v[:2]) > 0.5
    if linear_std is None:
        linear_std, _ = tracking_stds(profile)
    phase = np.maximum(air, stance)
    duration = np.where(phase < 0.3, phase, 0.) if moving else np.clip(stance - air, -0.3, 0.3)
    delta = height - 0.1
    squared = delta**2
    orientation = math.hypot(*g[:2])
    if profile == "rough":
        squared[delta > 0] *= 0.25
        upright = math.atan2(orientation, -g[2])
        orientation = max(0., min(relative - math.radians(15), upright - math.radians(6)))
        if moving:
            target = cmd * [1., 1., 0.4]
            actual = np.array([v[0], v[1], 0.4 * w[2]])
            progress = np.clip((target @ actual) / max(0.5 * (target @ target), 1e-6), 0., 1.)
            duration = phase * np.exp(1 - phase / 0.3) * progress
    ramp = 1 + 0.5 * max(0., math.hypot(*cmd[:2]) - 1)
    variance = sum(np.var(np.minimum(times, 0.5), ddof=1) for times in (last_air, last_stance))
    raw = dict(
        air_time=duration.sum(),
        base_angular_velocity=math.exp(-abs(cmd[2] - w[2]) / yaw_std),
        base_linear_velocity=ramp * math.exp(-math.hypot(*(cmd[:2] - v[:2])) / linear_std),
        foot_clearance=math.exp(-np.dot(squared, np.tanh(2 * speed)) / 0.05),
        gait=gait_scale * _gait(air, stance) if moving else 0.,
        action_smoothness=np.linalg.norm(obs[36:] - prev_action),
        air_time_variance=gait_scale * variance,
        base_motion=0.8 * v[2]**2 + 0.2 * (abs(w[0]) + abs(w[1])),
        base_orientation=orientation,
        foot_slip=speed[planted].sum(),
        # Spot mdp/rewards.py:254–284는 asset_cfg.joint_ids로 슬라이싱하지 않는다.
        joint_acc=np.linalg.norm(acc),
        joint_pos=np.linalg.norm(obs[12:24]) * (1 if moving else 5),
        joint_torques=np.linalg.norm(torque),
        joint_vel=np.linalg.norm(obs[24:36]),
    )
    raw = {k: float(value) for k, value in raw.items()}
    if weights is None:
        weights = reward_weights(profile)
    weighted = {k: raw[k] * weight for k, weight in weights.items()}
    return RewardStep(raw, weighted, {k: value * STEP_S for k, value in weighted.items()}, decision)


class Rewards:
    """io.reset 직후 reset, 물리 콜백에서 update, 정책 스텝 끝에 step을 한 번씩 호출한다."""

    def __init__(self, io, *, flat=False, profile="spot", linear_tracking_std=None, yaw_tracking_std=None,
                 contacts=None, weights=None):
        self.io, self.flat, self.profile = io, flat, profile
        self.weights = reward_weights(profile, weights)
        self.linear_std, self.yaw_std = tracking_stds(profile, linear_tracking_std, yaw_tracking_std)
        self.contacts = LinkContacts(io.model) if contacts is None else contacts
        self.judge = ContactJudge(flat=flat)
        self.feet = [io.model.geom(f"{leg}_foot_0").id for leg in LEGS]
        self.body = io.model.body("body").id
        self.dt = io.model.opt.timestep
        self.reset()

    def reset(self):
        self.contacts.reset()
        self.judge.reset()
        self.common = dict.fromkeys(WEIGHTS, 0.)
        self.grace = dict.fromkeys(WEIGHTS, 0.)
        self.prev_action = self.io.a_prev.copy()
        self._velocity = self.io.data.qvel[self.io.dof_ids].copy()
        self._samples = 0
        # 정수 물리 스텝으로 세어 0.3초 경계에서 누적 반올림 오차를 피한다.
        self._times = np.zeros((4, 4), dtype=np.int64)

    def update(self, model, data):
        """마지막 물리 스텝의 속도 차분과 ContactSensor의 발별 시간 이력을 유지한다."""
        force = self.contacts.update(model, data)
        on = np.linalg.norm(force[FOOT0:], axis=1) > CONTACT_N
        air, stance, last_air, last_stance = self._times
        land, lift = on & (air > 0), ~on & (stance > 0)
        last_air[land] = air[land] + 1
        last_stance[lift] = stance[lift] + 1
        air[:] = (air + 1) * ~on
        stance[:] = (stance + 1) * on
        velocity = data.qvel[self.io.dof_ids]
        self._acc = (velocity - self._velocity) / self.dt
        self._velocity = velocity
        self._samples += 1
        return force

    def step(self, obs) -> RewardStep:
        if self._samples != round(STEP_S / self.dt):
            raise RuntimeError("정책 스텝마다 물리 콜백 10회가 필요합니다.")
        obs = np.asarray(obs, dtype=float).reshape(48)
        io, data = self.io, self.io.data
        peak = self.contacts.peak
        tilt = math.degrees(math.atan2(math.hypot(*obs[6:8]), -obs[8]))
        decision = self.judge.step(peak, data.xpos[self.body], tilt)
        height, speed, velocity = np.empty(4), np.empty(4), np.empty(6)
        for i, foot in enumerate(self.feet):
            x, y, z = data.geom_xpos[foot]
            height[i] = z if self.flat else z - terrain_z(x, y)
            mujoco.mj_objectVelocity(io.model, data, mujoco.mjtObj.mjOBJ_GEOM, foot, velocity, 0)
            speed[i] = math.hypot(velocity[3], velocity[4])
        scale, relative = (1., 0.)
        if self.profile == "rough":
            scale, relative = _rough_context(data, self.body, obs[9:12], self.flat)
        air, stance, last_air, last_stance = self._times * self.dt
        result = _compute(
            obs, prev_action=self.prev_action, acc=self._acc, torque=data.ctrl[io.motor_ids],
            height=height, speed=speed, planted=peak[FOOT0:] > CONTACT_N, air=air, stance=stance,
            last_air=last_air, last_stance=last_stance, profile=self.profile, yaw_std=self.yaw_std,
            decision=decision, linear_std=self.linear_std, gait_scale=scale, relative=relative, weights=self.weights,
        )
        self.prev_action = obs[36:].copy()
        self._samples = 0
        totals = self.grace if decision.stop_step and self.judge.tick > decision.stop_step else self.common
        for name, value in result.contribution.items():
            totals[name] += value
        return result


def check_fixed_state():
    """SPEC 7.9의 고정 표본. 무릎 성분과 0.5초를 넘긴 직전 접지 시간을 포함한다."""
    obs = np.zeros(48)
    obs[:12] = [0.3, 0.4, 0.5, 0.3, -0.4, 0.6, 0.3, 0.4, -math.sqrt(0.75), 0.6, 0, 0.2]
    obs[[12, 20, 24, 32, 36, 44]] = [0.3, 0.4, 3., 4., 3., 4.]
    judge = ContactJudge()
    peak = np.zeros(13)
    peak[[5, 10, 11]] = [2, 20, 20]
    state = dict(
        prev_action=np.zeros(12), acc=obs[24:36] * 10, torque=obs[24:36] * 2,
        height=np.array([0.2, 0.1, 0.1, 0.1]), speed=np.array([0.5, 0.2, 0.3, 0.]),
        planted=peak[FOOT0:] > 1., air=np.array([0.1, 0., 0., 0.1]), stance=np.array([0., 0.2, 0.2, 0.]),
        last_air=np.array([0.1, 0.1, 0.3, 0.3]), last_stance=np.array([0.3, 0.5, 0.3, 0.6]),
        yaw_std=2., decision=judge.step(peak, (0, 0, 0.4), 30.),
    )
    result = _compute(obs, profile="spot", **state)
    expected = {
        "air_time": (0.6, 3.), "base_angular_velocity": (math.exp(-0.2), 5 * math.exp(-0.2)),
        "base_linear_velocity": (math.exp(-0.5), 5 * math.exp(-0.5)),
        "foot_clearance": (math.exp(-0.2 * math.tanh(1)), 0.5 * math.exp(-0.2 * math.tanh(1))),
        "gait": (math.exp(-0.4), 10 * math.exp(-0.4)), "action_smoothness": (5., -5.),
        "air_time_variance": (0.08 / 3, -0.08 / 3), "base_motion": (0.34, -0.68),
        "base_orientation": (0.5, -1.5), "foot_slip": (0.5, -0.25), "joint_acc": (50., -0.005),
        "joint_pos": (0.5, -0.35), "joint_torques": (10., -0.005), "joint_vel": (5., -0.05),
    }
    if result.reason != "body_contact" or result.raw.keys() != expected.keys():
        raise AssertionError(result)
    errors = []
    for name, (raw, weighted) in expected.items():
        actual = np.array([result.raw[name], result.weighted[name], result.contribution[name]])
        errors.append(np.abs(actual - [raw, weighted, weighted / 50]))
        print(f"{name:24s} {actual[0]:.9f} {actual[1]:+.9f} {actual[2]:+.9f}")
    np.testing.assert_allclose(errors, 0., atol=1e-12)
    print(f"통과 {len(expected)}항, 최대 절대 오차 {np.max(errors):.3g}, 합계 {result.total:.12f}, {result.reason}")

    # SPEC 7.10의 C1·C2. 같은 표본에서 각 후보의 변경 항목만 손계산과 대조한다.
    rough = _compute(obs, profile="rough", gait_scale=.35, **state)
    c1 = _compute(obs, profile="rough", gait_scale=.35, linear_std=.6, **state)
    c2 = _compute(obs, profile="rough", gait_scale=.35, weights=reward_weights("rough", {"gait": 5.}), **state)
    for label, candidate, key, raw in (
        ("C1 std=0.6", c1, "base_linear_velocity", math.exp(-.5 / .6)),
        ("C2 gait=5", c2, "gait", .35 * math.exp(-.4)),
    ):
        values = [candidate.raw[key], candidate.weighted[key], candidate.contribution[key]]
        np.testing.assert_allclose(values, [raw, raw * 5, raw * 5 / 50], rtol=0., atol=1e-12)
        if {k for k in WEIGHTS if candidate.contribution[k] != rough.contribution[k]} != {key}:
            raise AssertionError(f"{label} 변경 항목 확인 필요")
        print(f"통과 {label} {key} 원값 {values[0]:.9f}, 가중값 {values[1]:.9f}, 기여 {values[2]:.9f}")


if __name__ == "__main__":
    check_fixed_state()
