"""2단계 진단 2번: 출발점 151개 전부 × 명령 5개 × 반복으로 원본 정책의 지점별 실패 지도를 만든다.
evaluate.py의 시행 실행기(run_trial)·조건 추출(conditions)을 그대로 쓰고, 출발 yaw 규칙도 scenarios와 같다.
결과: results/<run>/{trials.csv, points.csv, causes.csv, map.png, meta.json}. 종료 원인은 첫 접촉 상대 geom으로 지형/장애물을 가른다.
"""

import argparse
import csv
import json
import math
import multiprocessing as mp
import random
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "rl")]
import evaluate as ev  # noqa: E402
import spawn  # noqa: E402

EARLY_S = 1.0   # 이 시간 안의 종료는 출발 착지 실패로 따로 센다


def cases_all_points(points, repeats, seed, cmd_scale=1.0):
    rng = random.Random(seed)
    rows, trial = [], 0
    for index, p in enumerate(points):
        for rep in range(repeats):
            for (vx, vy, wz), name in zip(ev.COMMANDS, ev.COMMAND_NAMES):
                trial += 1
                yaw = math.atan2(-p["y"], -p["x"]) - math.atan2(vy, vx)
                if wz:
                    yaw -= math.copysign(math.pi / 2, wz)
                yaw += rng.uniform(-0.25, 0.25)
                rows.append(dict(band=math.ceil(p["max_slope_deg"]), trial=trial, spawn=index, rep=rep,
                                 x=p["x"], y=p["y"], slope=p["max_slope_deg"], yaw=yaw,
                                 vx=vx * cmd_scale, vy=vy * cmd_scale, wz=wz * cmd_scale, command=name))
    return rows


def cause(row):
    """종료를 겹치지 않는 원인 하나로 분류한다."""
    if row["reason"] == "time_out":
        return "survived"
    if row["reason"] == "terrain_out_of_bounds":
        return "map_edge"
    if row["reason"] == "fell_through":
        return "fell_through"
    geom = row.get("first_contact_geom") or ""
    where = "terrain" if geom == "terrain" else geom.split("_")[0].lower() or "unknown"
    when = "early" if row["seconds"] <= EARLY_S else "walk"
    return f"{when}_{where}"     # early_terrain, walk_terrain, walk_rock, walk_log, walk_stump, walk_litter …


def draw_map(path, rows, points, scale=40):
    """지형 음영 위에 출발점(평균 버틴 시간 색)과 종료 지점(원인 색)을 그린다. 1 m = scale px."""
    from PIL import Image, ImageDraw
    H, _ = spawn.terrain()
    n = H.shape[0]
    norm = (H - H.min()) / (H.max() - H.min())
    shade = (60 + 140 * norm).astype(np.uint8)[::-1]                  # 위쪽이 +y
    img = Image.fromarray(shade).convert("RGB").resize((20 * scale, 20 * scale), Image.NEAREST)
    d = ImageDraw.Draw(img)

    def px(x, y):
        return (x + 10) * scale, (10 - y) * scale

    gt = json.loads((spawn.WORLD_DIR / "world_gt.json").read_text())
    for group, color in (("rocks", (90, 90, 90)), ("stumps", (110, 70, 30)), ("litter", (200, 160, 60))):
        for o in gt[group]:
            r = o["radius_m"] * scale
            cx, cy = px(o["x"], o["y"])
            d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=color, width=3)
    for o in gt["logs"]:
        yaw, half = math.radians(o["yaw_deg"]), o["length_m"] / 2
        a = px(o["x"] - half * math.cos(yaw), o["y"] - half * math.sin(yaw))
        b = px(o["x"] + half * math.cos(yaw), o["y"] + half * math.sin(yaw))
        d.line((a, b), fill=(80, 50, 20), width=max(2, int(2 * o["radius_m"] * scale)))
    colors = {"survived": (40, 200, 60), "map_edge": (60, 120, 255), "early_terrain": (255, 0, 255),
              "walk_terrain": (255, 40, 40)}
    for r in rows:                                                     # 종료 지점
        c = colors.get(r["cause"], (255, 160, 0))                      # 장애물 접촉은 주황
        x, y = px(r["end_x"], r["end_y"])
        d.ellipse((x - 3, y - 3, x + 3, y + 3), fill=c)
    by_point = {}
    for r in rows:
        by_point.setdefault(r["spawn"], []).append(r["seconds"])
    for i, p in enumerate(points):                                     # 출발점: 검정 테두리, 안쪽 색 = 평균 버틴 시간 (빨강 0 s → 초록 20 s)
        t = min(1.0, np.mean(by_point.get(i, [0])) / 20)
        x, y = px(p["x"], p["y"])
        d.rectangle((x - 6, y - 6, x + 6, y + 6), fill=(int(255 * (1 - t)), int(255 * t), 0), outline=(0, 0, 0), width=2)
    img.save(path)


def main():
    parser = argparse.ArgumentParser(description="2단계 진단 2번: 지점별 실패 지도")
    parser.add_argument("--repeats", type=int, default=2, help="출발점·명령당 반복 수")
    parser.add_argument("--seed", type=int, default=116)
    parser.add_argument("--cmd-scale", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=max(1, min(8, (mp.cpu_count() or 2) - 1)))
    parser.add_argument("--friction", choices=("dynamic", "static"), default="dynamic")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    import mujoco
    points = [dict(p) for p in spawn.spawn_points()]
    cases = cases_all_points(points, args.repeats, args.seed, args.cmd_scale)
    model = mujoco.MjModel.from_xml_path(str(ev.SCENE))
    from policy_io import JOINT_NAMES
    joints = [model.joint(name).id for name in JOINT_NAMES]
    q0 = model.key_qpos[model.key("home").id, model.jnt_qposadr[joints]]
    conds = [ev.conditions(c, args.seed, q0, model.jnt_range[joints]) for c in cases]
    if args.friction == "static":
        ev.set_friction_mode(conds, "static")
    out = args.out or HERE / "results" / datetime.now().strftime("diag2_map_%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)

    jobs = [(c, k, points[c["spawn"]]["z"]) for c, k in zip(cases, conds)]
    print(f"[실패 지도] {len(jobs)}건 · 작업자 {args.workers} → {out}", flush=True)
    began, rows = time.time(), []
    with mp.get_context("spawn").Pool(args.workers, initializer=ev._init_worker,
                                      initargs=(str(ev.SCENE), str(ev.POLICY), 0.0)) as pool:
        for row in pool.imap_unordered(ev.run_trial, jobs, chunksize=4):
            row["cause"] = cause(row)
            row["end_slope_deg"] = spawn.slope_deg(row["end_x"], row["end_y"])
            rows.append(row)
            if len(rows) % 100 == 0 or len(rows) == len(jobs):
                print(f"  {len(rows)}/{len(jobs)} ({time.time() - began:.0f} s)", flush=True)
    rows.sort(key=lambda r: r["trial"])
    ev.write_csv(out / "trials.csv", rows)

    per_point = []
    for i, p in enumerate(points):
        sel = [r for r in rows if r["spawn"] == i]
        c = Counter(r["cause"] for r in sel)
        per_point.append(dict(spawn=i, x=p["x"], y=p["y"], slope=p["max_slope_deg"], trials=len(sel),
                              mean_s=float(np.mean([r["seconds"] for r in sel])),
                              survived=c["survived"], early=sum(v for k, v in c.items() if k.startswith("early")),
                              obstacle=sum(v for k, v in c.items() if k.startswith("walk_") and k != "walk_terrain"),
                              walk_terrain=c["walk_terrain"], map_edge=c["map_edge"]))
    ev.write_csv(out / "points.csv", per_point)
    total = Counter(r["cause"] for r in rows)
    ev.write_csv(out / "causes.csv", [dict(cause=k, n=v, pct=100 * v / len(rows)) for k, v in total.most_common()])
    draw_map(out / "map.png", rows, points)
    (out / "meta.json").write_text(json.dumps(dict(
        created=datetime.now().isoformat(timespec="seconds"), elapsed_s=round(time.time() - began, 1),
        args={k: str(v) for k, v in vars(args).items()}, early_s=EARLY_S,
        legend="map.png: 사각형 = 출발점(빨강 0 s → 초록 20 s 평균 버틴 시간), 점 = 종료 위치 "
               "(초록 생존, 파랑 맵 이탈, 자홍 1초 내 지형 접촉, 빨강 보행 중 지형 접촉, 주황 장애물 접촉)"),
        ensure_ascii=False, indent=1))
    for k, v in total.most_common():
        print(f"  {k:16s} {v:5d} ({100 * v / len(rows):.1f}%)")


if __name__ == "__main__":
    main()
