"""Spot 모니터와 MuJoCo 기록기가 공유하는 PPO 태그와 판정 기준이다.
TensorBoard에서 읽은 값과 실행별 목표 KL을 사용한다.
예열 이후 최근 구간만 비교하고 값이 없는 항목은 미기록으로 남긴다.
"""

import math
from statistics import median

import numpy as np

TAGS = {
    "value_loss": ("Value loss", "Loss/value_function", "train/value_loss", "Loss/value_loss"),
    "approx_kl": ("Approx KL", "Loss/approx_kl", "train/approx_kl", "Policy/approx_kl"),
    "clip_fraction": ("Clip 비율", "Loss/clip_fraction", "train/clip_fraction", "Policy/clip_fraction"),
    "entropy": ("엔트로피", "Loss/entropy", "Policy/entropy", "train/entropy_loss"),
    "explained_variance": ("설명 분산", "Loss/explained_variance", "train/explained_variance", "Policy/explained_variance"),
    "policy_loss": ("정책 손실", "Loss/surrogate", "train/policy_gradient_loss", "Loss/policy_loss"),
    "grad_norm": ("기울기 노름", "Loss/grad_norm", "train/grad_norm", "Policy/grad_norm"),
    "learning_rate": ("학습률", "Loss/learning_rate", "train/learning_rate"),
    "noise_std": ("탐색 표준편차", "Policy/mean_noise_std", "train/std"),
    "reward": ("평균 보상", "Train/mean_reward", "rollout/ep_rew_mean"),
    "target_kl": ("목표 KL", "Policy/target_kl", "train/target_kl"),
}


def batch_metrics(old_log_prob, new_log_prob, returns, values, clip_range):
    """행동 차원 합산 후 표본별 로그 확률과 같은 순서의 반환·가치 추정 배열을 받는다."""
    old, new, target, estimate = [np.asarray(x, dtype=float).reshape(-1)
                                  for x in (old_log_prob, new_log_prob, returns, values)]
    if not len(old) or len({len(x) for x in (old, new, target, estimate)}) != 1 or not 0 < clip_range < 1:
        raise ValueError("같은 수의 PPO 표본과 0~1 사이의 clip_range가 필요합니다.")
    with np.errstate(invalid="ignore", over="ignore"):
        log_ratio = new - old
        shift = np.expm1(log_ratio)
        variance = np.var(target)
        return dict(approx_kl=float(np.mean(shift - log_ratio)),
                    clip_fraction=float(np.mean(abs(shift) > clip_range)) if np.isfinite(shift).all() else math.nan,
                    explained_variance=float(1 - np.var(target - estimate) / variance) if variance != 0 else None)


def judge(name, value, recent, before, target):
    if name in ("value_loss", "grad_norm", "noise_std", "approx_kl", "learning_rate") and value < 0:
        return "error", "음수 기록 확인"
    if name == "approx_kl":
        if not target:
            return "pending", "목표 KL 미기록"
        return ("warn" if recent > 2 * target else "ok"), f"최근 중앙값이 목표 {target:.4g}의 2배 초과"
    if name == "clip_fraction":
        if not 0 <= value <= 1:
            return "error", "비율 범위 0~1 초과"
        return ("warn" if recent > .3 else "ok"), "최근 중앙값 30% 초과"
    if name == "explained_variance":
        if value > 1:
            return "error", "상한 1 초과"
        return ("warn" if recent < 0 else "ok"), "최근 중앙값 0 미만"
    if name == "noise_std":
        return ("warn" if value < .05 else "ok"), "최신값 0.05 미만"
    if name == "learning_rate":
        return ("warn" if value == 0 else "ok"), "최신값 0"
    if before is None:
        return "pending", "비교할 PPO 기록 20회 필요"
    if name == "entropy":
        return ("warn" if recent < before - 1 else "ok"), "직전보다 1 초과 하락"
    if name == "reward":
        return ("warn" if recent < before - max(2., .05 * abs(before)) else "ok"), "직전보다 2점 및 5% 초과 하락"
    spike = recent > 10 * max(before, 1e-10)
    return ("warn" if spike else "ok"), "직전 절댓값 중앙값의 10배 초과"


def ppo_health(values, floor, desired_kl, latest):
    def history(key):
        tag = next((t for t in TAGS[key][1:] if values.get(t)), TAGS[key][1])
        samples = [(i, x) for i, x in sorted(values.get(tag, {}).items()) if i >= floor]
        return tag, samples

    targets = history("target_kl")[1]
    target = targets[-1][1] if targets else desired_kl
    if not isinstance(target, (int, float)) or not math.isfinite(target) or target <= 0:
        target = None
    rows = []
    for key, (title, *_) in TAGS.items():
        if key == "target_kl":
            continue
        tag, samples = history(key)
        row = dict(key=key, title=title, tag=tag, state="missing", rule="기록 없음")
        rows.append(row)
        if not samples:
            continue
        if any(x is None or not math.isfinite(x) for _, x in samples[-20:]):
            row.update(state="error", rule="최근 20개 기록에 NaN·Inf")
            continue
        data = [-x if tag == "train/entropy_loss" else x for _, x in samples[-20:]]
        trend = list(map(abs, data)) if key == "policy_loss" else data
        recent = median(trend[-10:])
        before = median(trend[:10]) if len(data) == 20 else None
        state, rule = judge(key, data[-1], recent, before, target)
        if latest is not None and samples[-1][0] < latest and state == "ok":
            state, rule = "pending", f"{samples[-1][0]+1}회 이후 기록 없음"
        row.update(last=data[-1], recent=recent, before=before, state=state, rule=rule)
    return rows
