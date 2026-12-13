"""Spot 보행의 축별 명령 추종, 기준 궤적과 정지·외란 응답을 계산한다.
spot_evaluation이 수집한 첫 에피소드의 위치, 속도, 발 접촉 표본을 사용한다.
Isaac Sim 없이 NumPy로 지표와 후진 궤적을 계산할 수 있다.
"""
import math

import numpy as np


RESPONSE_MODES = ("stop_forward", "stop_backward", "push")
RESPONSE_AT_S = 5.0
PUSH_DELTA_MPS = 0.35
SETTLE_HOLD_S = 0.5
SETTLE_LINEAR_MPS = 0.10
SETTLE_YAW_RAD_S = 0.20
TRACE_COLUMNS = ("seconds", "x", "y", "reference_x", "reference_y", "vx", "vy", "wz",
                 "command_vx", "command_vy", "command_wz", "heading_deg", "reference_heading_deg")
TRACK_KEYS = ("mae_vx", "mae_vy", "mae_wz", "bias_vx", "bias_vy", "bias_wz", "cross_track_max_m",
              "heading_error_max_deg", "tilt_p95_deg", "slip_p95_mps")


def reference_pose(start, command, times):
    """몸통 기준 일정 속도 명령을 적분해 월드 좌표의 위치와 방향을 구한다."""
    times = np.asarray(times)
    x, y, heading = start
    vx, vy, wz = command
    half_turn = wz * times / 2
    mid_heading = heading + half_turn
    distance_factor = times * np.sinc(half_turn / np.pi)
    dx = distance_factor * (vx * np.cos(mid_heading) - vy * np.sin(mid_heading))
    dy = distance_factor * (vx * np.sin(mid_heading) + vy * np.cos(mid_heading))
    return np.column_stack((x + dx, y + dy, heading + 2 * half_turn))


def gait_metrics(samples):
    slip = samples[:, 10:]
    contact_speed = slip[np.isfinite(slip)]
    return dict(tilt_p95_deg=float(np.percentile(samples[:, 3], 95)),
                slip_p95_mps=float(np.percentile(contact_speed, 95)) if contact_speed.size else None)


def tracking_metrics(samples, start, dt, trace=False):
    times = np.arange(1, len(samples) + 1) * dt
    command, velocity = samples[:, 4:7], samples[:, 7:10]
    errors = velocity - command
    target = reference_pose(start, command[0], times)
    heading_error = samples[:, 2] - target[:, 2]
    heading_error = np.arctan2(np.sin(heading_error), np.cos(heading_error))
    direction = target[:, 2] + np.arctan2(command[0, 1], command[0, 0])
    offset = samples[:, :2] - target[:, :2]
    cross_track = -offset[:, 0] * np.sin(direction) + offset[:, 1] * np.cos(direction)
    metrics = dict(zip(TRACK_KEYS[:6], [*np.abs(errors).mean(axis=0).tolist(), *errors.mean(axis=0).tolist()]))
    metrics.update(cross_track_max_m=float(np.abs(cross_track).max()),
                   heading_error_max_deg=float(np.rad2deg(np.abs(heading_error)).max()), **gait_metrics(samples))
    if not trace:
        return metrics, None
    stride = max(1, round(0.1 / dt))
    indices = np.unique(np.r_[0:len(samples):stride, len(samples) - 1])
    series = np.column_stack((times, samples[:, :2], target[:, :2], velocity, command,
                              np.rad2deg(samples[:, 2]), np.rad2deg(target[:, 2])))
    return metrics, series[indices].round(5).tolist()


def response_metrics(samples, event_step, dt, survived, mode):
    """event_step은 정지 명령 또는 외란 직전에 완료한 물리 스텝 수다."""
    reached = len(samples) > event_step
    result = dict(event_applied=reached, response_success=False, response_s=None,
                  stop_distance_m=None, final_drift_m=None)
    if not reached:
        return result

    after = samples[event_step:]
    error = after[:, 7:10] - after[:, 4:7]
    within = (np.linalg.norm(error[:, :2], axis=1) <= SETTLE_LINEAR_MPS) & (np.abs(error[:, 2]) <= SETTLE_YAW_RAD_S)
    hold_steps = math.ceil(SETTLE_HOLD_S / dt)
    if len(within) >= hold_steps:
        windows = np.lib.stride_tricks.sliding_window_view(within, hold_steps)
        hits = np.flatnonzero(windows.all(axis=1))
        if hits.size:
            result.update(response_s=float((hits[0] + 1) * dt), response_success=survived)
    if mode != "push":
        displacement = after[:, :2] - samples[event_step - 1, :2]
        result["stop_distance_m"] = float(np.linalg.norm(displacement, axis=1).max())
        if survived:
            late = samples[-round(5 / dt) - 1:, :2]
            result["final_drift_m"] = float(np.linalg.norm(late - late[0], axis=1).max())
    return result
