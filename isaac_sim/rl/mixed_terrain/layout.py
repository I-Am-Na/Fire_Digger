"""혼합 훈련장 설계의 구역 수와 난이도별 제한을 검사한다.
plan.json을 읽어 Isaac Lab의 행·열 순서대로 구역 중심과 목표값을 계산한다.
앱 없이 CSV와 오프라인 배치도를 내보내며 기존 지형과 학습 설정은 변경하지 않는다.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def layout(plan):
    kinds, levels = plan["terrain"], plan["levels"]
    assert [x["id"] for x in levels] == list(range(1, 11))
    assert sum(k["envs"] for k in kinds.values()) == 64
    assert not set(plan["seeds"]["train"]) & set(plan["seeds"]["validation"])
    cfg = plan["map"]
    size = cfg["tile_m"]
    assert size == 10 and size / cfg["resolution_m"] == 200
    cells = []
    for level in levels:
        row = level["id"]
        codes = level["tiles"]
        assert len(codes) == 10 and "F" in codes
        for col, key in enumerate(codes, 1):
            base = plan["low_friction_reference"][str(row)] if key == "W" else key
            cap = 0 if base in plan["flat_base_types"] else level["slope_cap_deg"]
            if key == "H":
                cap = min(cap, plan["max_hill_deg"])
            if key == "W":
                cap = min(cap, plan["max_low_friction_deg"])
            rock = level["rock_cm"] if key in ("R", "C") else 0
            log = level["log_cm"] if key in ("L", "C") else 0
            cells.append(dict(tile=f"L{row:02}-{col:02}", level=row, column=col,
                              x_m=cfg["center_m"][0] + (row-5.5)*size,
                              y_m=cfg["center_m"][1] + (col-5.5)*size,
                              kind=key, name=kinds[key]["name"], base=base,
                              slope_cap_deg=cap, rock_max_cm=rock, log_max_cm=log))
    assert Counter(c["kind"] for c in cells) == {k:v["tiles"] for k,v in kinds.items()}
    assert len({(c["x_m"], c["y_m"]) for c in cells}) == 100
    return cells


def export(out):
    plan = json.loads((HERE / "plan.json").read_text(encoding="utf-8"))
    cells = layout(plan)
    out.mkdir(exist_ok=True, parents=True)
    with (out / "layout.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(cells[0]))
        writer.writeheader()
        writer.writerows(cells)
    data = json.dumps(dict(plan=plan, cells=cells), ensure_ascii=False)
    template = (HERE / "preview.html").read_text(encoding="utf-8")
    (out / "index.html").write_text(template.replace("/*LAYOUT*/null", data), encoding="utf-8")
    print(f"100개 구역 · 64대 배분 검사 통과 · {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    export(parser.parse_args().output)
