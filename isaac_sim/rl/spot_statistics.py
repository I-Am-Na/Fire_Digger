"""Spot 정책 비교용 이항 비율, 짝 검정, 출발점 군집 재표집을 계산한다.
spot_monitor_eval에서 검증된 동일 시나리오 쌍만 입력받는다.
모든 차이는 선택 정책에서 비교 정책을 뺀 값이다.
"""

from collections import defaultdict
import math

import numpy as np

BINARY = {
    "success": "주행 성공", "time_out": "20초 생존", "body_contact": "접촉 종료",
    "terrain_out_of_bounds": "맵 이탈", "fell_through": "추락",
}
CONTINUOUS = {
    "error_xy": "선속도 오차 (m/s)", "error_yaw": "회전 오차 (rad/s)",
    "slip_mps": "미끄럼 (m/s)", "tilt_deg": "기울기 (°)", "seconds": "생존 시간 (s)",
    "distance_m": "이동 거리 (m)", "cross_track_max_m": "최대 횡오차 (m)",
    "heading_error_max_deg": "최대 방향 오차 (°)", "slip_p95_mps": "시행 내 미끄럼 P95 (m/s)",
    "tilt_p95_deg": "시행 내 기울기 P95 (°)", "mae_vx": "vx MAE (m/s)",
    "mae_vy": "vy MAE (m/s)", "mae_wz": "wz MAE (rad/s)",
    "bias_vx": "vx 편향 (m/s)", "bias_vy": "vy 편향 (m/s)", "bias_wz": "wz 편향 (rad/s)",
    "reward": "보상", "cot": "이동 비용 CoT", "stability_margin_m": "안정 여유 (m)", "gait_cv": "보행 주기 CV",
}
HIGHER = {"time_out", "success", "seconds", "reward", "stability_margin_m"}
DRAWS = 9999
BOOT = 3000


def numeric(value):
    try:
        x = float(value)
    except (ValueError, TypeError):
        return None
    return x if math.isfinite(x) else None


def flag(value):
    return {"true": True, "1": True, "false": False, "0": False}.get(str(value).strip().lower())


def measure(row, key):
    if key == "success":
        return flag(row.get(key))
    if key in BINARY:
        reason = row.get("reason")
        return reason == key if reason in BINARY and reason != "success" else None
    return numeric(row.get(key))


def wilson(count, n):
    if not n:
        return None
    z = 1.959963984540054
    center = (count + z*z / 2) / (n + z*z)
    half = z * math.sqrt(count * (1 - count / n) + z*z / 4) / (n + z*z)
    return [100 * (center - half) if count else 0., 100 * (center + half) if count < n else 100.]


def mcnemar(up, down):
    n = up + down
    tail = sum(math.comb(n, i) for i in range(min(up, down) + 1))
    return min(1., (2 * tail) / (1 << n))


def holm(rows, field):
    order = sorted((r for r in rows if r.get(field) is not None), key=lambda r: r[field])
    adjusted = 0.
    for i, row in enumerate(order):
        adjusted = max(adjusted, min(1., row[field] * (len(order) - i)))
        row[field + "_holm"] = adjusted


def sign_test(sums):
    """양측 평균차 순열 검정. 0이 아닌 합 15개까지 전수 조사한다."""
    sums = sums[sums != 0]
    n = len(sums)
    if not n:
        return 1.
    observed = abs(sums.sum())
    tolerance = 1e-12 * np.abs(sums).sum()
    exact = n <= 15
    total = 2**n if exact else DRAWS
    rng = np.random.default_rng(116)
    extreme = 0
    for start in range(0, total, 512):
        end = min(total, start + 512)
        if exact:
            bits = (np.arange(start, end)[:, None] >> np.arange(n)) & 1
        else:
            bits = rng.integers(0, 2, (end - start, n), dtype=np.int8)
        sample = np.einsum("ij,j->i", bits * 2 - 1, sums)
        extreme += int(np.count_nonzero(abs(sample) >= observed - tolerance))
    return extreme / total if exact else (extreme + 1) / (total + 1)


def signed_rank(diff):
    """Wilcoxon 양측 검정. 0 제외, 동률 평균 순위. 소표본은 부호 전수 조사."""
    x = diff[diff != 0]
    _, index, counts = np.unique(abs(x), return_inverse=True, return_counts=True)
    ranks = (counts.cumsum() - (counts - 1) / 2)[index]
    return sign_test(np.sign(x) * ranks)


def clustered(keys, diff):
    # 경사별 시행 수 가중치는 고정하고, 각 출발점에서의 반복을 함께 뽑는다.
    groups = defaultdict(lambda: defaultdict(list))
    for (band, spawn), delta in zip(keys, diff):
        groups[band][spawn].append(delta)
    n = sum(map(len, groups.values()))
    if any(len(group) < 2 for group in groups.values()):
        return {"sites": n, "cluster_p": None, "ci": None}
    rng = np.random.default_rng(116)
    means = np.zeros(BOOT)
    totals = []
    for sites in groups.values():
        sums = np.array([sum(x) for x in sites.values()])
        sizes = np.array([len(x) for x in sites.values()])
        totals.extend(sums)
        for start in range(0, BOOT, 256):
            batch = means[start:start+256]
            draw = rng.integers(len(sites), size=(len(batch), len(sites)))
            batch += sums[draw].sum(1) / sizes[draw].sum(1) * sizes.sum()
    return {"sites": n, "cluster_p": sign_test(np.array(totals)),
            "ci": np.quantile(means / len(diff), [.025, .975]).tolist()}


def rate(rows, key):
    values = [x for row in rows if (x := measure(row, key)) is not None]
    count, n = sum(values), len(values)
    return dict(key=key, label=BINARY[key], count=count, n=n,
                pct=100 * count / n if n else None, ci=wilson(count, n))


def distribution(rows, key):
    data = [x for row in rows if (x := measure(row, key)) is not None]
    result = dict(key=key, label=CONTINUOUS[key], n=len(data))
    if data:
        x = np.array(data)
        q1, mid, q3, p95 = np.quantile(x, [.25, .5, .75, .95])
        # 편향은 절댓값이 큰 순서로 집계한다. 이동 거리는 목표 방향이 없어 꼬리 해석을 생략한다.
        order = np.sort(abs(x) if key.startswith("bias_") else x)
        tail = order if key in HIGHER else order[::-1]
        result.update(mean=float(x.mean()), median=float(mid), p95=float(p95), iqr=float(q3 - q1),
                      worst=None if key == "distance_m" else float(tail[:math.ceil(len(x)/10)].mean()))
    return result


def paired(pairs):
    rows = []
    for key in [*BINARY, *CONTINUOUS, "error_xy_complete", "error_yaw_complete"]:
        field = key.removesuffix("_complete")
        binary = key in BINARY
        valid = []
        sites = []
        for left, right in pairs:
            if field != key and not (left["reason"] == right["reason"] == "time_out"):
                continue
            a, b = measure(left, field), measure(right, field)
            if a is not None and b is not None:
                valid.append((a, b))
                sites.append((left["band"], left["spawn"]))
        if not valid:
            continue
        a, b = np.asarray(valid, dtype=float).T
        diff = (a - b) * (100 if binary else 1)
        up, down = int((diff > 0).sum()), int((diff < 0).sum())
        label = BINARY[key] + " (%p)" if binary else CONTINUOUS[field] + (" · 모두 완주" if field != key else "")
        item = dict(key=key, label=label, n=len(diff), delta=float(diff.mean()),
                    p=mcnemar(up, down) if binary else sign_test(diff),
                    wilcoxon=None if binary else signed_rank(diff), **clustered(sites, diff))
        if not binary and field != "distance_m":
            gain = abs(b) - abs(a) if field.startswith("bias_") else diff if field in HIGHER else -diff
            item.update(wins=int((gain > 0).sum()), ties=int((gain == 0).sum()))
        if binary:
            item.update(up=up, down=down, baseline=int(b.sum()),
                        wins=up if key in HIGHER else down, ties=len(diff) - up - down)
        rows.append(item)
    for field in ("p", "cluster_p", "wilcoxon"):
        holm(rows, field)
    changes = []
    for a, b in pairs:
        if flag(a["success"]) != flag(b["success"]):
            changes.append([a["band"], a["trial"], a["spawn"], a["command"], b["reason"], a["reason"],
                            flag(a["success"])])
    return {"metrics": rows, "changes": changes}
