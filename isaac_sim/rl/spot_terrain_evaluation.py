"""Spot Play에서 장애물 횡단, 제자리 회전과 다리 접촉 후 회복을 측정한다.
고정 명령 평가와 같은 PostFire 스폰·속도·접촉 센서 및 첫 에피소드 표본을 사용한다.
장애물 횡단은 world_gt.json의 수평 위치와 크기를 사용한다.
"""

import math

import numpy as np
import torch

from spot_metrics import SETTLE_LINEAR_MPS, SETTLE_YAW_RAD_S

CONTACT_WINDOW_S = 1.0
RECOVERY_HOLD_S = 0.30
RECOVERY_TILT_DEG = 30.0


def turn_scenarios(cases):
    return [
        dict(case, vx=0.0, vy=0.0, wz=0.4 if case["trial"] % 2 else -0.4,
             command="spin_left" if case["trial"] % 2 else "spin_right")
        for case in cases
    ]


def turn_metrics(samples, full_steps):
    error = np.abs(samples[:, 7:10] - samples[:, 4:7])
    within = (error[:, :2] <= SETTLE_LINEAR_MPS).all(axis=1) & (error[:, 2] <= SETTLE_YAW_RAD_S)
    return dict(within_pct=100 * float(within.mean()), within_20s_pct=100 * int(within.sum()) / full_steps)


def _distance_to_footprint(point, obj):
    dx, dy = point - (obj["x"], obj["y"])
    yaw = math.radians(obj.get("yaw_deg", 0.0))
    axis = np.array((math.cos(yaw), math.sin(yaw)))
    half_length = obj.get("length_m", 0.0) / 2
    along = np.clip(dx * axis[0] + dy * axis[1], -half_length, half_length)
    return np.linalg.norm((dx, dy) - along * axis) - obj["radius_m"]


def obstacle_scenarios(points, world, count, seed, map_limit):
    """기존 스폰에서 돌·통나무 중심을 향하는 횡단 경로를 고른다."""
    obstacles = [obj for group in ("rocks", "logs", "stumps", "litter") for obj in world[group]]
    candidates = []
    for group in ("rocks", "logs"):
        for obj in world[group]:
            center = np.array((obj["x"], obj["y"]))
            target_radius = obj["radius_m"]
            best = {}
            for i, point in enumerate(points):
                start = np.array((point["x"], point["y"]))
                delta = center - start
                distance = np.linalg.norm(delta)
                if not target_radius + 0.75 <= distance <= 3.0:
                    continue
                axis = delta / distance
                if group == "logs":
                    yaw = math.radians(obj["yaw_deg"])
                    log_axis = np.array((math.cos(yaw), math.sin(yaw)))
                    if abs(axis @ log_axis) > 0.40:
                        continue
                side = math.atan2(axis[1], axis[0]) // (math.pi / 2)
                finish = center + (target_radius + 0.65) * axis
                if (np.abs(finish) >= map_limit).any():
                    continue
                if any(_distance_to_footprint(p, other) < 0.45
                       for other in obstacles if other is not obj for p in np.linspace(start, finish, 25)):
                    continue
                if side not in best or distance < best[side][0]:
                    best[side] = (distance, dict(
                        obstacle_id=obj["id"], obstacle_kind=group, obstacle_x=float(center[0]),
                        obstacle_y=float(center[1]), radius_m=target_radius, spawn=i, x=point["x"], y=point["y"],
                        slope=point["max_slope_deg"], yaw=math.atan2(axis[1], axis[0]), vx=0.4, vy=0.0, wz=0.0,
                        command="obstacle",
                    ))
            candidates.extend(case for _, case in best.values())
    if not candidates:
        raise ValueError("PostFire 월드에서 돌·통나무를 직접 횡단할 스폰을 찾지 못했습니다.")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(candidates))
    return [dict(candidates[order[i % len(order)]], trial=i + 1) for i in range(count)]


def obstacle_metrics(samples, case, dt, timed_out):
    pos = samples[:, :2] - (case["obstacle_x"], case["obstacle_y"])
    yaw, radius = case["yaw"], case["radius_m"]
    along = pos @ (math.cos(yaw), math.sin(yaw))
    cross = pos @ (-math.sin(yaw), math.cos(yaw))
    # 통나무는 중앙을 가로지르고, 돌은 반경 안의 중심부를 통과해야 한다.
    corridor = 0.35 if case["obstacle_kind"] == "logs" else min(0.35, radius * 0.8)
    usable = along if timed_out else along[:-1]
    finish = np.flatnonzero(usable >= radius + 0.65)
    if finish.size:
        end = int(finish[0])
        on_obstacle = np.abs(along[:end + 1]) <= radius
        if on_obstacle.any() and (np.abs(cross[:end + 1][on_obstacle]) <= corridor).all():
            return dict(crossed=True, crossing_s=(end + 1) * dt)
    return dict(crossed=False, crossing_s=None)


def diagnostic_contact(env, threshold, sensor_cfg):
    """공통 평가는 기존 판정과 동일하고, 진단에서만 다리 접촉을 유예한다."""
    sensor = env.scene.sensors[sensor_cfg.name]
    force = sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids].norm(dim=-1).amax(dim=1)
    meter = getattr(env, "fd_contact_diagnostics", None)
    if meter is None:
        return (force > threshold).any(dim=1)
    if meter.count == 0:
        names = sensor.body_names
        meter.start(force, threshold, [names[i] for i in sensor_cfg.body_ids], env.max_episode_length)
    return meter.measure(env, force)


class ContactDiagnostics:
    def __init__(self, env):
        self.first_leg = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.count = 0
        self.window_steps = math.ceil(CONTACT_WINDOW_S / env.step_dt)

    def start(self, force, threshold, names, episode_steps):
        self.names = names
        self.body = names.index("body")
        self.threshold = threshold
        self.forces = force.new_empty((episode_steps, *force.shape))
        self.tilts = force.new_empty((episode_steps, force.shape[0]))

    def measure(self, env, force):
        self.forces[self.count].copy_(force)
        gravity = env.scene["robot"].data.projected_gravity_b
        self.tilts[self.count].copy_(torch.rad2deg(torch.atan2(gravity[:, :2].norm(dim=1), -gravity[:, 2])))
        self.count += 1
        tick = env.episode_length_buf
        hit = force > self.threshold
        leg = hit.sum(dim=1) > hit[:, self.body].long()
        self.first_leg.masked_fill_(tick == 1, 0)
        self.first_leg.copy_(torch.where((self.first_leg == 0) & leg, tick, self.first_leg))
        elapsed = (self.first_leg > 0) & (tick - self.first_leg >= self.window_steps)
        return hit[:, self.body] | elapsed

    def records(self, trials, dt):
        forces = self.forces[:self.count].cpu().numpy()
        tilts = self.tilts[:self.count].cpu().numpy()
        rows = []
        for i, trial in enumerate(trials):
            stop = round(trial["seconds"] / dt)
            rows.extend(contact_records(trial, forces[:stop, i], tilts[:stop, i],
                                        self.names, self.body, self.threshold, dt, self.window_steps))
        return rows


def contact_records(trial, force, tilt, names, body, threshold, dt, window_steps):
    hit = force > threshold
    first = np.flatnonzero(hit.any(axis=1))
    begin = int(first[0]) if first.size else len(force) - 1
    final = trial["reason"]
    recovered = None
    if first.size:
        if hit[:, body].any():
            final, recovered = "body_contact", False
        elif final in ("fell_through", "terrain_out_of_bounds"):
            recovered = False
        elif len(force) - begin - 1 >= window_steps:
            hold = math.ceil(RECOVERY_HOLD_S / dt)
            recovered = bool(not hit[-hold:].any() and (tilt[-hold:] <= RECOVERY_TILT_DEG).all())
            final = "window_complete"
        else:
            final = "window_truncated"
    else:
        final = "no_contact" if final == "time_out" else final
    source = {key: trial[key] for key in ("step", "band", "trial", "command", "x", "y", "slope")}
    row = dict(**source, outcome=final, recovered=recovered, first_s=(begin + 1) * dt if first.size else None,
               observed_s=(len(force) - begin - 1) * dt if first.size else None)
    columns = np.flatnonzero(hit.any(axis=0))
    if not columns.size:
        return [dict(row, link="", first_link_s=None, max_force_n=None, contact_s=0.0, longest_contact_s=0.0)]
    rows = []
    for j in columns:
        indices = np.flatnonzero(hit[:, j])
        spans = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
        rows.append(dict(row, link=names[j], first_link_s=(int(indices[0]) + 1) * dt,
                         max_force_n=float(force[:, j].max()), contact_s=len(indices) * dt,
                         longest_contact_s=max(map(len, spans)) * dt))
    return rows
