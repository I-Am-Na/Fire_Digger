"""10×20 장기 학습의 저장 주기와 2116 검증을 관리한다.
최초 3,000회는 500회 단위로 검증하고, 7,000회까지 연장할 때는 셸이 학습 종료 후 검증한다.
검증 실패는 따로 기록하고 학습 모델을 자동으로 되돌리지 않는다.
"""
import json
from pathlib import Path
import subprocess
import sys

RL = Path(__file__).resolve().parent
WORLD = Path.home() / "Documents/Fire_Digger_공유/Spot_Mixed_100_v1/validation_2116"
WORKER = RL / "mixed_terrain/night_worker.py"


def schedule(step, iterations, *, extending=False):
    if extending:
        return step % 100 == 0 or step == iterations, False
    interval = 100 if iterations == 3000 else 50
    return step % interval == 0 or step == iterations, iterations == 3000 and step % 500 == 0


def summarize(rows):
    if str(WORKER.parent) not in sys.path:
        sys.path.append(str(WORKER.parent))
    from night import metrics, validation

    expected = [(r["case"], r["kind"]) for r in validation(WORLD)]
    if len(rows) != 100 or [(r["case"], r["kind"]) for r in rows] != expected:
        raise ValueError("2116 검증 사례 누락 또는 순서 변경")
    result = metrics(rows)
    n, z = len(rows), 1.96
    p = result["passed"] / n
    mid = (p + z*z/(2*n))/(1 + z*z/n)
    half = z*(p*(1-p)/n + z*z/(4*n*n))**.5/(1+z*z/n)
    result["wilson95_pct"] = [round(100 * v, 2) for v in (mid-half, mid+half)]
    return result


def validate(folder, step, launch_env):
    out = folder / f"validation_2116_{step:04d}"
    out.mkdir()
    model = folder / f"model_{step-1}.pt"
    record = dict(step=step, model=str(model))
    print(f"[2116 검증 시작] {step}회 · {out}", flush=True)
    try:
        cmd = [sys.executable, str(WORKER), "validate", str(out), str(model), str(WORLD), str(step), "--headless"]
        with (out / "eval.log").open("x") as log:
            subprocess.run(cmd, env=launch_env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=900)
        result = summarize(json.loads((out / "validate.json").read_text()))
        record.update(result)
        print(f"[2116 검증] {step}회 · 완주 {result['passed']}/100 · 평지 {result['flat']}/15 · "
              f"접촉 {result['contact']} · 이탈 {result['exit']} · Wilson 95% {result['wilson95_pct']}%", flush=True)
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as exc:
        record["error"] = str(exc)
        print(f"[검증 실패] {out}/eval.log · {exc} · 현재 모델로 계속 학습", flush=True)
    with (folder / "validation_2116.jsonl").open("a", encoding="utf-8") as stream:
        print(json.dumps(record, ensure_ascii=False, allow_nan=False), file=stream)
    return record
