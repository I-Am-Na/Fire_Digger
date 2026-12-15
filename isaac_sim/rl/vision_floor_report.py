"""원본과 평활화 맵의 같은 출발 조건을 짝지어 완주·실패·보행 지표를 비교한다.
vision_floor_worker의 배치별 JSON과 MP4를 검사하고 CSV와 로컬 HTML로 묶는다.
장애물 직접 횡단과 18초 일반 주행은 서로 다른 분모로 계산한다.
"""
import csv
from html import escape
import math
from pathlib import Path
from statistics import mean
import sys

from vision_floor_plan import COUNT, MAPS, check, read, save


def load(folder, plan):
    rows = []
    seconds = ticks = 0
    for label, cases in plan["batches"].items():
        data = read(folder/f"{label}.json")
        check((folder/f"{label}.mp4").stat().st_size > 0, f"{label} 빈 영상")
        check(len(cases) == len(data["rows"]), f"{label} 누락")
        seconds += data["wall_s"]
        ticks += data["steps"]
        for case, row in zip(cases, data["rows"]):
            check(all(row[k] == case[k] for k in ("id", "spawn", "x", "y", "yaw")), "시험 조건 불일치")
            obstacle = label == "obstacles"
            check(row["obstacle_id"] == case.get("obstacle_id") and row["direction"] == case.get("direction"),
                  "장애물 또는 방향 불일치")
            limit = 12 if obstacle else 18
            check(0 < row["seconds"] <= limit and row["completed"] == (row["reason"] == "completed")
                  and (not row["completed"] or row["seconds"] == limit), "잘못된 완주 판정")
            check(all(math.isfinite(v) for v in row.values() if isinstance(v, float)), "측정값 오류")
            rows.append(row)
    check(len({r["id"] for r in rows}) == len(rows), "시험 ID 중복")
    gpu = []
    for pair in csv.reader((folder/"gpu.csv").read_text().splitlines()):
        if len(pair) == 2 and all(x.strip().isdigit() for x in pair):
            gpu.append(tuple(map(int, pair)))
    return rows, dict(wall_s=seconds, steps_s=ticks/seconds,
                      gpu_pct=mean(x for x, _ in gpu) if gpu else None,
                      memory_mib=max(y for _, y in gpu) if gpu else None)


def stats(rows, perf):
    main = [r for r in rows if r["obstacle_id"] is None]
    targets = [r for r in rows if r["obstacle_id"] is not None]
    check(len(main) == COUNT*8 and targets, "시험 수 확인 필요")
    result = dict(perf, completed=sum(r["completed"] for r in main),
                  stand_fail=sum(r["failed_command"] == "stand" for r in main),
                  crossed=sum(bool(r["crossed"]) for r in targets), target_count=len(targets))
    for term in ("body_contact", "terrain_out_of_bounds", "fell_through"):
        result[term] = sum(term in r["reason"].split("+") for r in main)
    for key in ("mean_tilt", "tilt_std", "slip_mps", "error_xy", "error_yaw", "distance_m"):
        values = [r[key] for r in main if r[key] is not None]
        result[key] = mean(values) if values else None
    for angle in range(0, 360, 45):
        group = [r for r in main if r["direction"] == angle]
        check(len({r["spawn"] for r in group}) == COUNT, "방향별 스폰 누락")
        result[f"d{angle}"] = sum(r["completed"] for r in group)
    return result


def html_report(summary, plan):
    a, b = (summary[k] for k in MAPS)
    total = COUNT*8
    def bars(title, key, denom):
        parts = [f"<section><b>{title}</b>"]
        for label, obj in (("원본", a), ("Smooth", b)):
            pct = obj[key]*100/denom
            parts.append(f'<div>{label}<meter min="0" max="100" value="{pct}"></meter>'
                         f'<span>{obj[key]}/{denom} · {pct:.2f}%</span></div>')
        return "".join(parts)+"</section>"
    charts = bars("18초 완주", "completed", total) + bars("별도 장애물 횡단", "crossed", a["target_count"])
    directions = "".join(bars(f"{d}°", f"d{d}", COUNT) for d in range(0, 360, 45))
    labels = dict(stand_fail="첫 3초 실패 (건)", body_contact="몸체·다리 접촉 종료 (건)",
                  terrain_out_of_bounds="경계 이탈 (건)", fell_through="지면 추락 (건)",
                  distance_m="이동 거리 (m)", error_xy="이동 오차 (m/s)", error_yaw="회전 오차 (rad/s)",
                  mean_tilt="평균 기울기 (°)", tilt_std="기울기 표준편차 (°)", slip_mps="접지 중 발 속도 (m/s)",
                  wall_s="영상 포함 전체 배치 시간 (초)", steps_s="영상 포함 제어 스텝/초",
                  gpu_pct="GPU 0 평균 사용률 (%)", memory_mib="GPU 0 최대 사용 메모리 (MiB)")
    def fmt(x):
        return "미측정" if x is None else f"{x:,.4f}".rstrip("0").rstrip(".")
    table = "".join(f"<tr><td>{title}</td><td>{fmt(a[k])}</td><td>{fmt(b[k])}</td></tr>"
                    for k, title in labels.items())
    options = ""
    for key, cases in plan["batches"].items():
        case = cases[0]
        label = case.get("obstacle_id") or f'{case["direction"]}°'
        options += f'<option value="{escape(key)}">{escape(label)} · 스폰 {case["spawn"]}</option>'
    return f"""<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Vision 지면 비교</title>
<style>body{{background:#10171c;color:#eef5fa;font:15px/1.6 system-ui;margin:auto;max-width:1080px;padding:3vw}}
p,a{{color:#aac7d9}} .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:14px}}
section,table{{background:#19262e;padding:16px;border-radius:10px}}section div{{display:flex;align-items:center;gap:10px}}
meter{{flex:1;height:20px;min-width:50px}}meter::-webkit-meter-optimum-value{{background:#6cafff}}
div+div meter::-webkit-meter-optimum-value{{background:#55dfb5}}table,video{{width:100%}}
td,th{{text-align:right;padding:6px;border-bottom:1px solid #31434f}}td:first-child,th:first-child{{text-align:left}}
select,button{{font:inherit;padding:6px;margin:0 8px 12px 0}}</style>
<h1>Spot Vision 150회 · 지면 비교</h1>
<p>동일 좌표·방향 {total}쌍 · 시드 {plan["seed"]} · 추가 학습 없음 · <a href="trials.csv">원자료 CSV</a></p>
<div class="grid">{charts}</div>
<p>두 맵 모두 완주 {summary['both']}건 · 원본만 {summary['refined_only']}건 · Smooth만 {summary['smooth_only']}건 ·
양쪽 실패 {summary['neither']}건</p>
<h2>대표 영상</h2><select id="pick">{options}</select><button id="play">함께 처음부터 재생</button>
<div class="grid"><section>원본<video controls muted playsinline></video></section>
<section>Smooth<video controls muted playsinline></video></section></div>
<p>각 배치 0번 로봇의 첫 종료 전까지 기록. 장애물 시험은 12초 전진 중 몸체 중심이 돌·통나무 중앙을 지나 반대편 0.65 m 여유선에 도달하면 횡단으로 기록합니다.</p>
<h2>출발 방향별 완주</h2><p>0°는 각 출발점에서 맵 중심을 바라보는 방향입니다.</p><div class="grid">{directions}</div>
<h2>측정값</h2><table><tr><th>항목</th><th>원본</th><th>Smooth</th></tr>{table}</table>
<p>일반 주행은 서기·전진·좌회전·우회전·후진·정지 각 3초입니다. 첫 종료까지만 집계하며 동시 종료 사유는 중복될 수 있습니다.
주행 지표는 각 시험의 유효 구간 평균을 동일 가중치로 집계합니다. 접지 표본이 없는 시험은 발 속도 평균에서 제외합니다.
GPU 수치는 다른 프로세스를 포함하며 처리 속도에는 영상 저장과 장애물 배치가 포함됩니다.</p>
<script>const v=[...document.querySelectorAll('video')],pick=document.querySelector('#pick');
pick.onchange=()=>v.forEach((x,i)=>x.src=(i?'smooth/':'refined/')+pick.value+'.mp4');pick.onchange();
document.querySelector('#play').onclick=()=>v.forEach(x=>{{x.currentTime=0;x.play()}});</script></html>"""


def report(root):
    plan = read(root/"plan.json")
    results, summary = {}, {}
    for key in MAPS:
        results[key], perf = load(root/key, plan)
        summary[key] = stats(results[key], perf)
    for key in ("both", "refined_only", "smooth_only", "neither"):
        summary[key] = 0
    for a, b in zip(*results.values()):
        check(a["id"] == b["id"], "원본·평활화 순서 불일치")
        if a["obstacle_id"] is None:
            key = ("neither", "smooth_only", "refined_only", "both")[2*int(a["completed"])+int(b["completed"])]
            summary[key] += 1
    with (root/"trials.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["map", *results["refined"][0], "crossing_s"])
        writer.writeheader()
        for rows in zip(*results.values()):
            for key, row in zip(MAPS, rows):
                writer.writerow(dict(row, map=key))
    save(root/"summary.json", summary)
    (root/"index.html").write_text(html_report(summary, plan), encoding="utf-8")
    print(f"[보고서] {(root/'index.html').resolve().as_uri()}")


if __name__ == "__main__":
    report(Path(sys.argv[1]))
