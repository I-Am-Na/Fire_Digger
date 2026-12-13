"""Spot 자동 평가 결과를 CSV, TensorBoard, 오프라인 HTML로 저장한다.
고정 명령, 정지·외란 응답과 험지 횡단·회전·접촉 진단을 비교한다.
후진 궤적과 명령 추종 그래프를 그리고 학습 추이는 기존 이벤트에서 읽는다.
"""
import csv
import json
import math
from html import escape
from statistics import fmean

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.tensorboard import SummaryWriter

from spot_metrics import (PUSH_DELTA_MPS, RESPONSE_AT_S, SETTLE_HOLD_S, SETTLE_LINEAR_MPS,
                          SETTLE_YAW_RAD_S, TRACE_COLUMNS, TRACK_KEYS)

COMMAND_LABELS = {"forward": "전진", "backward": "후진", "turn_left": "좌회전 주행", "turn_right": "우회전 주행",
                  "diagonal": "대각선", "stop_forward": "전진 → 정지", "stop_backward": "후진 → 정지", "push": "측면 외란"}
BAND_LABELS = {"all": "전체", 15: "14~15°", 20: "19~20°"}
TRACK_COLUMNS = ("vx MAE m/s", "vy MAE m/s", "wz MAE rad/s", "vx 편차 m/s", "vy 편차 m/s", "wz 편차 rad/s",
                 "최대 횡오차 m", "최대 방향 오차 °", "기울기 P95 °", "발 미끄럼 P95 m/s")
COLORS = ("#08746c", "#a43c20", "#4156a2", "#805500", "#872b76", "#1a6586")

# 팀 확정값이 아닌 초기 검토용 제안 기준. 각 쌍은 1차·최종 목표다.
TARGETS = {
    "survival_pct": ("20초 생존율", "%", 85, 95, True),
    "failure_pct": ("충돌·추락률", "%", 15, 5, False),
    "error_xy": ("이동속도 오차", "m/s", 0.25, 0.15, False),
    "error_yaw": ("회전속도 오차", "rad/s", 0.30, 0.20, False),
    "success_15_pct": ("14~15° 주행 성공률", "%", 85, 95, True),
    "success_20_pct": ("19~20° 주행 성공률", "%", 70, 90, True),
}
TRAIN_TAGS = {
    "Train/mean_reward": "평균 보상",
    "Train/mean_episode_length": "평균 생존 스텝",
    "Episode_Termination/body_contact": "몸통·다리 접촉",
    "Episode_Termination/time_out": "시간 만료",
    "Episode_Termination/terrain_out_of_bounds": "맵 이탈",
    "Episode_Termination/fell_through": "지형 추락",
    "Metrics/base_velocity/error_vel_xy": "이동속도 오차 지표",
    "Metrics/base_velocity/error_vel_yaw": "회전속도 오차 지표",
    "Episode_Reward/foot_slip": "미끄러짐 보상",
    "Episode_Reward/base_orientation": "기울기 보상",
    "Loss/value_function": "Critic 손실",
    "Perf/total_fps": "처리 속도 FPS",
    "Curriculum/stage/max_slope_deg": "스폰 경사 상한",
    "Policy/mean_noise_std": "탐색 표준편차",
    "Loss/learning_rate": "학습률",
}


def mean(rows, key):
    valid = [row[key] for row in rows if row.get(key) is not None]
    return fmean(valid) if valid else None


def summarize(rows):
    def percent(test):
        return 100 * sum(test(row) for row in rows) / len(rows)

    return dict(
        trials=len(rows),
        success_count=sum(row["success"] for row in rows),
        survival_pct=percent(lambda r: r["reason"] == "time_out"),
        failure_pct=percent(lambda r: r["reason"] in ("body_contact", "fell_through")),
        contact_pct=percent(lambda r: r["reason"] == "body_contact"),
        fall_through_pct=percent(lambda r: r["reason"] == "fell_through"),
        outside_pct=percent(lambda r: r["reason"] == "terrain_out_of_bounds"),
        success_pct=percent(lambda r: r["success"]),
        **{key: mean(rows, key) for key in
           ("seconds", "distance_m", "error_xy", "error_yaw", "tilt_deg", "slip_mps", "reward", *TRACK_KEYS)},
    )


def aggregate(rows):
    for r in rows:
        r["success"] = (r["reason"] == "time_out" and r["error_xy"] <= TARGETS["error_xy"][2]
                        and r["error_yaw"] <= TARGETS["error_yaw"][2])
    summaries = []
    for step in sorted({r["step"] for r in rows}):
        batch = [r for r in rows if r["step"] == step]
        bands = {b: summarize([r for r in batch if r["band"] == b]) for b in (15, 20)}
        total = summarize(batch)
        total.update({f"success_{b}_pct": group["success_pct"] for b, group in bands.items()})
        summaries.append(dict(step=step, band="all", **total))
        summaries.extend(dict(step=step, band=b, **group) for b, group in bands.items())
    return summaries


def group_trials(rows):
    groups = {}
    for row in rows:
        key = (row["step"], row["band"], row["command"])
        groups.setdefault(key, []).append(row)
    return groups.items()


def summarize_responses(rows):
    results = []
    for (step, band, command), group in group_trials(rows):
        applied = sum(row["event_applied"] for row in group)
        succeeded = sum(row["response_success"] for row in group)
        settled = [row for row in group if row["response_success"]]
        results.append(dict(step=step, band=band, command=command, trials=len(group), event_count=applied,
                            success_count=succeeded, success_pct=100 * succeeded / len(group),
                            response_s=mean(settled, "response_s"), stop_distance_m=mean(group, "stop_distance_m"),
                            final_drift_m=mean(group, "final_drift_m")))
    return results


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_traces(path, traces):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("step", "band", "trial", *TRACE_COLUMNS))
        for key, samples in sorted(traces.items()):
            writer.writerows((*key, *sample) for sample in samples)


def step_label(step):
    return f"{step:,}회" if step else "원본"


def table_html(headers, rows):
    heading = "".join(f"<th>{label}</th>" for label in headers)
    body = []
    for row in rows:
        cells = ["—" if value is None else f"{value:.3f}" if isinstance(value, float) else str(value) for value in row]
        body.append("<tr>" + "".join(f"<td>{escape(cell)}</td>" for cell in cells) + "</tr>")
    return f"<section><table><thead><tr>{heading}</tr></thead><tbody>{''.join(body)}</tbody></table></section>"


def line_chart(title, axis_x, axis_y, series, equal_axes=False):
    bounds_x = [x for _, _, _, points in series for x, _ in points]
    bounds_y = [y for _, _, _, points in series for _, y in points]
    min_x, max_x = min(bounds_x), max(bounds_x)
    min_y, max_y = min(bounds_y), max(bounds_y)
    span_x = max(0.02, (max_x - min_x) * 1.08)
    span_y = max(0.02, (max_y - min_y) * 1.08)
    width, height = 284, 128
    if equal_axes:
        scale = max(span_x / width, span_y / height)
        span_x, span_y = width * scale, height * scale
    lo_x = (min_x + max_x - span_x) / 2
    lo_y = (min_y + max_y - span_y) / 2
    lines, legend = [], []
    for label, color, dashed, points in series:
        coords = " ".join(f"{46 + width * (x - lo_x) / span_x:.1f},{150 - height * (y - lo_y) / span_y:.1f}"
                          for x, y in points)
        dash = ' stroke-dasharray="5 4"' if dashed else ""
        lines.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="1.5"{dash}/>')
        if len(points) == 1:
            cx, cy = coords.split(",")
            lines.append(f'<circle cx="{cx}" cy="{cy}" r="2" fill="{color}"/>')
        legend.append(f'<span style="color:{color}">{"┄" if dashed else "━"} {escape(label)}</span>')
    ticks = []
    for fraction in (0, 0.5, 1):
        x, y = 46 + width * fraction, 150 - height * fraction
        ticks.append(f'<text x="{x}" y="164" text-anchor="middle">{lo_x + span_x * fraction:.2f}</text>')
        ticks.append(f'<text x="42" y="{y + 3}" text-anchor="end">{lo_y + span_y * fraction:.2f}</text>')
    return f'<article><strong>{title}</strong><svg viewBox="0 0 352 186" role="img" aria-label="{title}">' \
           f'<g fill="#49606c" font-size="9">{"".join(ticks)}<text x="46" y="12">{axis_y}</text>' \
           f'<text x="188" y="179" text-anchor="middle">{axis_x}</text></g>' \
           f'<path d="M46 22V150H330" stroke="#afbfc2" fill="none"/>{"".join(lines)}</svg>' \
           f'<small class="legend">{"".join(legend)}</small></article>'


def backward_charts(records, traces, final_step):
    charts = []
    for band in (15, 20):
        candidates = [r for r in records if r["step"] == final_step and r["band"] == band and r["command"] == "backward"]
        if not candidates:
            continue
        trial = max(candidates, key=lambda r: (r["reason"] == "terrain_out_of_bounds", r["cross_track_max_m"]))["trial"]
        policies = [(step, samples) for (step, b, t), samples in sorted(traces.items()) if b == band and t == trial]
        if not policies:
            continue
        reference = max((samples for _, samples in policies), key=len)

        def plot(title, unit_x, unit_y, reference_x, reference_y, actual_x, actual_y, equal=False):
            lines = [("기준", "#303b3d", True, [(r[reference_x], r[reference_y]) for r in reference])]
            for index, (step, samples) in enumerate(policies):
                lines.append((step_label(step), COLORS[index % len(COLORS)], False,
                              [(r[actual_x], r[actual_y]) for r in samples]))
            return line_chart(title, unit_x, unit_y, lines, equal_axes=equal)

        charts.append(f"<h3>{BAND_LABELS[band]} · 시행 {trial}</h3><main>" +
                      plot("후진 궤적", "x (m)", "y (m)", 3, 4, 1, 2, equal=True) +
                      plot("전후 속도 vx", "시간 (s)", "m/s", 0, 8, 0, 5) +
                      plot("좌우 속도 vy", "시간 (s)", "m/s", 0, 9, 0, 6) +
                      plot("회전 속도 wz", "시간 (s)", "rad/s", 0, 10, 0, 7) + "</main>")
    return "".join(charts) or "<p>이번 평가에는 후진 표본이 없습니다.</p>"


def curves(directory):
    if not list(directory.glob("events.out.tfevents.*")):
        return "<p>이 실행에 학습 이벤트 파일이 없습니다.</p>"
    events = EventAccumulator(str(directory), size_guidance={"scalars": 0}).Reload()
    cards = []
    for tag, title in TRAIN_TAGS.items():
        if tag not in events.Tags()["scalars"]:
            continue
        values = events.Scalars(tag)
        if not values:
            continue
        if any(not math.isfinite(p.value) for p in values):
            cards.append(f"<article>{title} · 비정상 값 감지</article>")
            continue
        low, high = min(p.value for p in values), max(p.value for p in values)
        x0, x1 = values[0].step, values[-1].step
        coords = []
        for p in values:
            x = 2 + 296 * (p.step - x0) / max(1, x1 - x0)
            y = 45 if high == low else 86 - 82 * (p.value - low) / (high - low)
            coords.append(f"{x:.2f},{y:.2f}")
        cards.append(f"""<article><strong>{title}</strong> · 마지막 {values[-1].value:.4g}
        <svg viewBox="0 0 300 90"><polyline points="{' '.join(coords)}" fill="none" stroke="#08746c" stroke-width="1.6"/></svg>
        <small>반복 {x0 + 1}–{x1 + 1} · 범위 {low:.4g}–{high:.4g}<br>{tag}</small></article>""")
    return "".join(cards)


def terrain_diagnostics_html(data):
    if not data:
        return ""
    crossings = {}
    for row in data["obstacle_trials"]:
        crossings.setdefault((row["step"], row["obstacle_kind"]), []).append(row)
    obstacle_rows = [
        (step_label(step), {"rocks": "돌", "logs": "통나무"}[kind],
         f'{sum(r["crossed"] for r in rows)}/{len(rows)}', mean(rows, "crossing_s"))
        for (step, kind), rows in sorted(crossings.items())
    ]
    turns = [
        (step_label(step), BAND_LABELS[band], "좌회전" if command == "spin_left" else "우회전",
         len(rows), mean(rows, "within_pct"), mean(rows, "within_20s_pct"))
        for (step, band, command), rows in group_trials(data["turn_trials"])
    ]
    trials = {(r["step"], r["band"], r["trial"]): r for r in data["contact_diagnostics"]}
    groups = {}
    for (step, band, _), row in trials.items():
        groups.setdefault((step, band), []).append(row)
    recoveries = [
        (step_label(step), BAND_LABELS[band], len(rows), sum(r["first_s"] is not None for r in rows),
         sum(r["outcome"] == "body_contact" for r in rows), sum(r["recovered"] is True for r in rows),
         sum(r["outcome"] == "window_truncated" for r in rows))
        for (step, band), rows in sorted(groups.items())
    ]
    return (
        '<h2>장애물 횡단</h2><p><a href="obstacle_trials.csv">횡단 시행 CSV</a> · '
        '돌과 통나무를 향해 전진하고, 장애물 중앙 부근을 지나 반대편 종료선을 넘은 경우를 셉니다.</p>'
        + table_html(("정책", "장애물", "통과 건수", "통과 시간 s"), obstacle_rows)
        + '<h2>제자리 회전</h2><p><a href="turn_trials.csv">회전 시행 CSV</a> · '
        f'세 축의 절대 오차가 동시에 vx·vy 각각 {SETTLE_LINEAR_MPS:g} m/s, wz {SETTLE_YAW_RAD_S:g} rad/s 이내인 시간 비율입니다.</p>'
        + table_html(("정책", "경사", "방향", "시행", "관찰 시간 대비 %", "20초 대비 %"), turns)
        + '<h2>다리 접촉 후 회복 진단</h2><p><a href="contact_diagnostics.csv">링크별 접촉 CSV</a> · '
        '첫 다리 접촉 후 최대 1초를 관찰합니다. 마지막 0.3초간 몸통·다리의 1 N 초과 표본이 없고 '
        '몸통 기울기가 30° 이하면 회복으로 집계합니다. 지속시간은 20 ms 제어 주기에서 관측한 값입니다.</p>'
        + table_html(("정책", "경사", "시행", "접촉 관측", "몸통 접촉", "회복", "관찰 시간 부족"), recoveries)
    )


def report_html(directory, summaries, seed, commands=(), responses=(), charts="", diagnostics=None):
    totals = [r for r in summaries if r["band"] == "all"]
    first, last = totals[0], totals[-1]
    warning = "소규모 점검입니다. 각 구간 100회 이상 평가 후 판단하세요." if last["trials"] < 200 else ""
    criteria = []
    for key, (title, unit, initial, final, higher) in TARGETS.items():
        v = last[key]
        sign = "≥" if higher else "≤"
        level = sum((v >= t if higher else v <= t) for t in (initial, final))
        badge = ("미달", "1차 충족", "최종 충족")[level]
        criteria.append(f"""<tr><td>{title} ({unit})</td><td>{first[key]:.3f}</td><td>{v:.3f}</td>
        <td>{v - first[key]:+.3f}</td><td>{sign} {initial}</td><td>{sign} {final}</td>
        <td class="level{level}">{badge}</td></tr>""")
    table = []
    for row in summaries:
        step = step_label(row["step"])
        group = BAND_LABELS[row["band"]]
        cells = [step, group, str(row["trials"])]
        for key in ("survival_pct", "success_pct", "contact_pct", "fall_through_pct", "outside_pct",
                    "seconds", "distance_m", "error_xy", "error_yaw", "tilt_deg", "slip_mps", "reward"):
            cells.append("—" if row[key] is None else f"{row[key]:.3f}".rstrip("0").rstrip("."))
        table.append(f'<tr class="g{row["band"]}">' + "".join(f"<td>{val}</td>" for val in cells) + "</tr>")
    details = ""
    if commands:
        rows = ([step_label(r["step"]), BAND_LABELS[r["band"]], COMMAND_LABELS[r["command"]],
                 f'{r["success_count"]}/{r["trials"]}', r["outside_pct"], *(r[key] for key in TRACK_KEYS)] for r in commands)
        details += '<h2>명령별 추종과 경로 이탈</h2><p><a href="command_summary.csv">명령별 CSV</a> · ' \
                   '편차는 실측 − 명령입니다. 각 시행의 최대 오차와 P95를 구한 후 시행별 값을 평균합니다.</p>'
        details += table_html(("정책", "경사", "명령", "성공 건수", "이탈 %", *TRACK_COLUMNS), rows)
    if responses:
        rows = ([step_label(r["step"]), BAND_LABELS[r["band"]], COMMAND_LABELS[r["command"]],
                 f'{r["event_count"]}/{r["trials"]}', f'{r["success_count"]}/{r["trials"]}', r["response_s"],
                 r["stop_distance_m"], r["final_drift_m"]] for r in responses)
        details += f'<h2>정지와 외란 응답</h2><p><a href="response_summary.csv">응답 요약 CSV</a> · ' \
                   f'<a href="response_trials.csv">응답 시행 CSV</a> · {RESPONSE_AT_S:g}초에 정지하거나 몸통 왼쪽으로 ' \
                   f'{PUSH_DELTA_MPS:g} m/s의 속도 변화를 줍니다. 수평 속도 오차 {SETTLE_LINEAR_MPS:g} m/s 이하, ' \
                   f'회전 오차 {SETTLE_YAW_RAD_S:g} rad/s 이하를 {SETTLE_HOLD_S:g}초 연속 유지하고 20초 생존하면 성공입니다. ' \
                   '정착 시간은 성공 시행에서 조건을 처음 만족한 구간의 시작까지입니다. ' \
                   '정지 이동은 명령 직후부터의 최대 변위이며 마지막 5초 밀림은 완주 시행에서 집계합니다.</p>'
        details += table_html(("정책", "경사", "시험", "이벤트 적용", "성공 건수", "정착 시간 s", "정지 후 이동 m", "마지막 5초 밀림 m"), rows)
    if charts:
        details += '<h2>같은 후진 시험의 정책별 궤적</h2><p><a href="backward_traces.csv">전체 후진 시계열 CSV</a> · ' \
                   '마지막 정책의 맵 이탈 사례를 우선해 경사별로 최대 횡오차가 큰 시행을 표시합니다.</p>' + charts
    return f"""<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>PostFire Spot 보행 평가</title>
<style>
body{{font:15px/1.6 system-ui,sans-serif;margin:3% auto;width:94%;max-width:1440px;color:#17343a;background:#f4f7f8}}
h1,h2{{letter-spacing:-.04em;line-height:1.3}} h2{{margin-top:2em}} a,.level2{{color:#08746c}}
.level0{{color:#be3e21}}.level1{{color:#896009}}strong,a,td:last-child{{font-weight:650}}small{{color:#49606c}}
section{{overflow-x:auto;border-radius:10px}}table{{width:100%;border-collapse:collapse;background:white}}
td,th{{padding:9px;text-align:right;white-space:nowrap;border-bottom:1px solid #dae5e8;font-variant-numeric:tabular-nums}}
th{{background:#183c45;color:white}}td:first-child,th:first-child{{text-align:left}}.gall{{background:#daf0ec;font-weight:650}}
main{{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(295px,1fr))}}
article{{background:white;padding:14px;border-radius:10px}}svg{{display:block;width:100%;background:#f3f9f9;margin:10px 0}}
.legend{{display:flex;gap:10px;flex-wrap:wrap}}
</style><body><small>FIRE DIGGER　/　POSTFIRE　·　{escape(directory.name)}　·　시드 {seed}</small>
<h1>Spot 보행 평가 · {last['step']:,}회 학습</h1>
<p>정책 {len(totals)}개 · 각 {last['trials']}회 · 시행당 최대 20초　<strong class="level0">{warning}</strong></p>
<a href="summary.csv">요약 CSV</a>　<a href="trials.csv">시행별 CSV</a>　<a href="models.json">체크포인트 목록</a>
<h2>원본 대비 마지막 정책</h2>
<p>목표는 프로젝트 검토용 제안값입니다. 비율의 변화량은 퍼센트포인트입니다.</p>
<section><table><tr><th>지표</th><th>원본</th><th>마지막</th><th>변화</th><th>1차 목표</th><th>최종 목표</th><th>판정</th></tr>
{''.join(criteria)}</table></section>
<h2>정책과 출발 지형별 비교</h2>
<section><table><tr><th>정책</th><th>구간</th><th>횟수</th><th>생존 %</th><th>성공 %</th><th>접촉 %</th><th>추락 %</th><th>이탈 %</th>
<th>시간 s</th><th>거리 m</th><th>속도 오차 m/s</th><th>회전 오차 rad/s</th><th>기울기 °</th><th>미끄럼 m/s</th><th>보상</th></tr>
{''.join(table)}</table></section>
<p>생존은 중도 종료 없이 20초를 채운 경우입니다. 주행 성공은 생존하면서 평균 이동속도 오차 ≤ 0.25 m/s, 회전속도 오차 ≤ 0.30 rad/s인 경우입니다.
경사는 출발점 반경 0.5 m의 최대값이며 주행 내내 일정하지 않습니다. 학습과 같은 맵에서 비교했습니다.</p>
<p>각 시행의 첫 종료까지 측정해 같은 가중치로 평균했습니다. 거리는 수평 누적 이동거리, 기울기는 중력 기준 몸통 기울기,
미끄럼은 접촉력 1 N 초과 시 발의 수평 속도입니다. 접촉 표본이 없으면 미끄럼 평균에서 제외합니다.
종료 사유가 겹치면 지형 추락, 몸통·다리 접촉, 맵 이탈, 시간 만료 순으로 집계합니다.</p>
{details}{terrain_diagnostics_html(diagnostics)}
<h2>이번 실행의 학습 추이</h2><p>그래프마다 세로축 범위가 다릅니다. 학습 중 오차와 종료 지표의 집계 방식은 위 고정 시험과 다릅니다.</p>
<main>{curves(directory)}</main></body></html>"""


def save_report(out, directory, records, seed, models, response_records=(), traces=None, diagnostics=None):
    summaries = aggregate(records)
    command_rows = [dict(step=step, band=band, command=command, **summarize(group))
                    for (step, band, command), group in group_trials(r for r in records if "command" in r)]
    response_rows = summarize_responses(response_records)
    write_csv(out / "trials.csv", records)
    write_csv(out / "summary.csv", summaries)
    if command_rows:
        write_csv(out / "command_summary.csv", command_rows)
    if response_rows:
        write_csv(out / "response_trials.csv", response_records)
        write_csv(out / "response_summary.csv", response_rows)
    for name, rows in (diagnostics or {}).items():
        write_csv(out / f"{name}.csv", rows)
    charts = ""
    if traces:
        write_traces(out / "backward_traces.csv", traces)
        charts = backward_charts(records, traces, max(models))
    paths = {step: str(path) for step, path in models.items()}
    (out / "models.json").write_text(json.dumps({"seed": seed, "models": paths}, indent=2))
    with SummaryWriter(log_dir=str(out)) as writer:
        for row in summaries:
            for key, value in row.items():
                if key not in ("band", "step") and value is not None:
                    writer.add_scalar(f"Evaluation/{row['band']}/{key}", value, row["step"])
        for namespace, rows in (("Evaluation_Command", command_rows), ("Evaluation_Response", response_rows)):
            for row in rows:
                for key, value in row.items():
                    if key not in ("step", "band", "command") and value is not None:
                        writer.add_scalar(f"{namespace}/{row['band']}/{row['command']}/{key}", value, row["step"])
    (out / "report.html").write_text(
        report_html(directory, summaries, seed, command_rows, response_rows, charts, diagnostics), encoding="utf-8"
    )
    for row in summaries:
        if row["band"] == "all":
            print(f"[결과] {row['step']:4}회 | 생존 {row['survival_pct']:.1f}% | 성공 {row['success_pct']:.1f}% "
                  f"| 이동 오차 {row['error_xy']:.3f} m/s | 회전 오차 {row['error_yaw']:.3f} rad/s")
