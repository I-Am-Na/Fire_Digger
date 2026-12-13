"""Spot 모니터에서 Isaac Lab·MuJoCo 고정 명령 평가 CSV를 읽는다.
실행 폴더와 evaluation/<시각>을 구분하고 정책·경사·명령별 행을 보존한다.
브라우저에는 요약 수치와 실험 조건만 전달한다.
"""

import csv
import json
import math
from pathlib import Path

FIELDS = ("trials", "success_pct", "survival_pct", "contact_pct", "outside_pct", "fall_through_pct",
          "error_xy", "error_yaw", "seconds", "bias_vx", "bias_vy", "bias_wz", "tilt_deg", "slip_mps")


def evaluation_dirs(root):
    """사용자가 선택할 수 있는 경로를 서버에서 직접 열거한다."""
    if not root.is_dir():
        return {}
    paths = []
    for pattern in ("*/summary.csv", "*/evaluation/*/summary.csv"):
        for summary in root.glob(pattern):
            if summary.is_file() and summary.resolve() == summary:
                paths.append(summary.parent)
    paths.sort(key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True)
    return {str(p.relative_to(root)): p for p in paths}


def _metadata(path):
    if not path.is_file() or path.is_symlink():
        return {}
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return {}
    return obj if isinstance(obj, dict) else {}


def _number(value):
    try:
        n = float(value)
    except (ValueError, TypeError):
        return None
    return n if math.isfinite(n) else None


def evaluation(name, directory):
    meta = _metadata(directory / "meta.json")
    models = _metadata(directory / "models.json")
    args = meta.get("args") or {}
    policy = Path(args.get("policy") or "").name
    seed = models.get("seed", args.get("seed"))
    default_step = "0" if policy == "spot_policy.pt" else "policy"
    data = {}
    for filename in ("summary.csv", "command_summary.csv"):
        path = directory / filename
        if path.is_symlink() or not path.is_file():
            continue
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if not row.get("band") or _number(row.get("trials")) is None:
                    continue
                key = row.get("step") or default_step
                entry = {k: _number(row.get(k)) for k in FIELDS}
                entry.update(band=row["band"], command=row.get("command") or "")
                data.setdefault(key, []).append(entry)
    scene = meta.get("scene_meta") or {}
    return {
        "name": name, "steps": data, "seed": _number(seed), "policy": policy,
        "scale": _number(args.get("cmd_scale", 1)), "trim": _number(args.get("shin_trim_mm", 0)),
        "overrides": args.get("set") if args.get("set") not in ("[]", "None") else None,
        "contact": (scene.get("approx") or {}).get("rigid_contact"),
    }
