"""평지 → 경사 0~25° → 혼합 지형 → 평활화 산지(지형) → 평활화 산지(장애물) 커리큘럼 자동 진행기 (일반 python3, Isaac 불필요).
각 단계: [학습 + 실시간 뷰어] → [best/last 고정 평가] → 게이트 판정 → [MP4 녹화] → [결과 보고서].
게이트 미달이면 다음 단계로 넘어가지 않고 같은 단계를 이어서 재학습(최대 --max_attempts 회), 그래도 미달이면 중단·보고.
연동: scripts/curriculum_train.py (isaaclab.sh -p), curriculum_dashboard/server.py (웹 진행 현황),
     reports/curriculum/<session>/ (보고서), videos/ (MP4), checkpoints/curriculum_phase{N}_best.pt
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

RL_DIR = Path(__file__).resolve().parents[1]
LAB = Path(os.environ.get("ISAACLAB_PATH", Path.home() / "IsaacLab"))
TRAIN = RL_DIR / "scripts" / "curriculum_train.py"
LOG_ROOT = Path.home() / "fire_digger_rl_logs" / "curriculum"

PHASES = {
    1: {"name": "평지", "iters": 300, "min_iters": 150,
        "gate": {"survival": 0.97, "vel_err": 0.15, "yaw_err": 0.20}},
    2: {"name": "경사 0~25° (레벨당 2.5°)", "iters": 1200, "min_iters": 400,
        "gate": {"survival": 0.92, "top_survival": 0.85, "vel_err": 0.22, "train_level": 5.0}},
    3: {"name": "혼합 지형 (경사+잔요철·굴곡 언덕·요철)", "iters": 1000, "min_iters": 300,
        "gate": {"survival": 0.90, "top_survival": 0.80, "vel_err": 0.25, "train_level": 5.0}},
    4: {"name": "평활화 산지 맵 (지형만)", "iters": 600, "min_iters": 200,
        "gate": {"survival": 0.90, "vel_err": 0.25}},
    5: {"name": "평활화 산지 맵 (넘을 수 있는 장애물 ≤30 cm: 돌·통나무 + 낙엽)", "iters": 1000, "min_iters": 300,
        "gate": {"survival": 0.85, "vel_err": 0.30}},
}
GATE_LABEL = {
    "survival": ("전체 생존율", ">="), "top_survival": ("최고 난이도(상위 2레벨) 생존율", ">="),
    "vel_err": ("선속도 추종 오차 (m/s)", "<="), "yaw_err": ("회전 추종 오차 (rad/s)", "<="),
}


def atomic_json(path: Path, data) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def isaac_env() -> dict:
    env = dict(os.environ)
    for k in ("PYTHONPATH", "ROS_DISTRO", "AMENT_PREFIX_PATH", "COLCON_PREFIX_PATH"):
        env.pop(k, None)
    return env


def run_isaac(args: list[str], log: Path) -> int:
    with log.open("a", encoding="utf-8") as f:
        f.write(f"\n$ isaaclab.sh -p {TRAIN.name} {' '.join(args)}\n")
        f.flush()
        proc = subprocess.Popen(["./isaaclab.sh", "-p", str(TRAIN), *args], cwd=LAB, env=isaac_env(),
                                stdout=f, stderr=subprocess.STDOUT)
        return proc.wait()


def start_viewer(phase: int, session: Path) -> subprocess.Popen | None:
    env = isaac_env()
    env.setdefault("DISPLAY", ":1")
    log = (session / f"viewer_phase{phase}.log").open("a", encoding="utf-8")
    return subprocess.Popen(
        ["./isaaclab.sh", "-p", str(TRAIN), "--mode", "viewer", "--phase", str(phase), "--session_dir", str(session)],
        cwd=LAB, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
    )


def stop_proc(p: subprocess.Popen | None) -> None:
    if p is None or p.poll() is not None:
        return
    try:
        os.killpg(p.pid, signal.SIGINT)
        p.wait(timeout=30)
    except Exception:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except Exception:
            pass


def ensure_dashboard(port: int) -> None:
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", port)) == 0:
            return
    log = (LOG_ROOT / "dashboard.log").open("a")
    subprocess.Popen([sys.executable, str(RL_DIR / "curriculum_dashboard" / "server.py"), "--port", str(port)],
                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def judge(ev: dict, gate: dict) -> dict:
    o = ev.get("overall") or {}
    vals = {"survival": o.get("survival"), "vel_err": o.get("vel_err"), "yaw_err": o.get("yaw_err"),
            "top_survival": (ev.get("top_levels") or {}).get("survival")}
    checks = []
    for k, thr in gate.items():
        if k not in GATE_LABEL:
            continue
        v = vals.get(k)
        name, op = GATE_LABEL[k]
        ok = v is not None and (v >= thr if op == ">=" else v <= thr)
        checks.append({"key": k, "name": name, "value": v, "op": op, "threshold": thr, "pass": bool(ok)})
    passed = all(c["pass"] for c in checks)
    s = (vals["survival"] or 0) * math.exp(-(vals["vel_err"] or 1) / 0.25) * (0.5 + 0.5 * (vals["top_survival"] if vals["top_survival"] is not None else 1))
    return {"pass": passed, "checks": checks, "score": round(s, 4)}


def plot_curves(attempt_dir: Path, out_png: Path) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        live = json.loads((attempt_dir / "live_snapshot.json").read_text())
        h = live["history"]
        it = h["it"]
        fig, ax = plt.subplots(2, 2, figsize=(11, 6.5))
        for a, key, title in ((ax[0, 0], "reward", "Episode return"), (ax[0, 1], "survival", "Survival (rolling)"),
                              (ax[1, 0], "vel_err", "Lin-vel tracking error (m/s)"), (ax[1, 1], "level", "Mean terrain level")):
            ys = [y if y is not None else float("nan") for y in h[key]]
            a.plot(it, ys, lw=1.2, color="#2f6fdf")
            a.set_title(title, fontsize=10)
            a.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_png, dpi=110)
        plt.close(fig)
        return True
    except Exception as exc:  # 그림은 부가 정보
        print(f"[pipeline] 학습 곡선 생성 실패: {exc}", flush=True)
        return False


def fmt(v, nd=3):
    return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def write_report(state: dict, ph: int, att: dict, report_dir: Path) -> Path:
    spec = PHASES[ph]
    ev = att["eval"]
    o = ev["overall"]
    j = att["judge"]
    ts = att["train_summary"]
    lines = [
        f"# Phase {ph} — {spec['name']} | 시도 {att['attempt']} → **{'PASS' if j['pass'] else 'FAIL'}**",
        "",
        f"- 세션: `{state['session']}` · 작성: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 초기 가중치: `{ts['init_ckpt']}`",
        f"- 학습: {ts['iterations_done']} iter · {ts['train_time_s'] / 60:.1f} 분 · 종료 사유 `{ts['stop_reason']}` · 병렬 환경 {state['num_envs']}",
        f"- 평가 체크포인트: `{att['chosen']}` ({att['chosen_kind']}) → 복사본 `{att.get('published_ckpt', '-')}`",
        f"- 로봇: Spot + 접힌 팔·갈퀴 (몸통 링크 {ts['payload']['body_default_kg']} kg) + 랜덤 하중 "
        f"{ts['payload']['payload_min_kg']}~{ts['payload']['payload_max_kg']} kg (평균 {ts['payload']['payload_mean_kg']} kg), "
        f"전체 평균 {ts['payload']['robot_total_mean_kg']} kg",
        f"- 영상: `{att.get('video', '-')}`",
        "",
        "## 게이트 판정 (커리큘럼 OFF · 결정적 정책 · 모든 레벨 균등 배치 · 20 s 에피소드)",
        "",
        "| 지표 | 측정값 | 기준 | 판정 |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for c in j["checks"]:
        lines.append(f"| {c['name']} | `{fmt(c['value'])}` | `{c['op']} {c['threshold']}` | {'✅ PASS' if c['pass'] else '❌ FAIL'} |")
    lines += [
        "",
        f"- 평가 로봇 {o['n']}대 · 평균 속도 {fmt(o['mean_speed'])} m/s · 평균 이동거리 {fmt(o['distance_m'], 2)} m · "
        f"경험한 최대 지면 경사(평균) {fmt(o['max_slope_deg'], 1)}°",
        f"- 실패 원인: 몸통 접촉 {ev['terminations']['body']} · 허벅지 충돌 {ev['terminations']['thigh']} · 전복 {ev['terminations']['tilt']}",
    ]
    ps = ev.get("payload_split") or {}
    if ps.get("light_2_3kg") and ps.get("heavy_3_4kg"):
        lines.append(f"- 하중별 생존율: 2~3 kg `{fmt(ps['light_2_3kg']['survival'])}` / 3~4 kg `{fmt(ps['heavy_3_4kg']['survival'])}` · "
                     f"추종 오차 {fmt(ps['light_2_3kg']['vel_err'])} / {fmt(ps['heavy_3_4kg']['vel_err'])} m/s")
    if ev.get("by_level"):
        lines += ["", "## 레벨별 결과", "", "| 레벨 | 경사(대표) | 로봇 수 | 생존율 | 추종 오차 | 경험 최대 경사 |", "| :---: | :---: | :---: | :---: | :---: | :---: |"]
        for r in ev["by_level"]:
            lines.append(f"| {r['level']} | {r.get('nominal_slope_deg', '-')}{'°' if 'nominal_slope_deg' in r else ''} | {r['n']} | "
                         f"{fmt(r['survival'])} | {fmt(r['vel_err'])} | {fmt(r['max_slope_deg'], 1)}° |")
    if ev.get("by_type"):
        lines += ["", "## 지형 유형별 결과", "", "| 유형 | 로봇 수 | 생존율 | 추종 오차 |", "| :--- | :---: | :---: | :---: |"]
        for k, r in ev["by_type"].items():
            lines.append(f"| {k} | {r['n']} | {fmt(r['survival'])} | {fmt(r['vel_err'])} |")
    if att.get("eval_other"):
        eo = att["eval_other"]
        lines += ["", f"참고: 다른 후보 `{eo['kind']}` 생존율 {fmt(eo['overall']['survival'])} · 추종 오차 {fmt(eo['overall']['vel_err'])}"]
    if att.get("curve_png"):
        lines += ["", "## 학습 곡선", "", f"![curves]({Path(att['curve_png']).name})"]
    lines += ["", "## 결정", "", att["decision"], ""]
    path = report_dir / f"phase{ph}_a{att['attempt']}.md"
    path.write_text("\n".join(lines), encoding="utf-8")

    # 저장소 공통 학습 보고서에도 요약 추가
    with (RL_DIR / "TRAINING_REPORT.md").open("a", encoding="utf-8") as f:
        f.write(f"\n\n## [Curriculum Phase {ph}] {spec['name']} 시도 {att['attempt']} — **{'PASS' if j['pass'] else 'FAIL'}** "
                f"({time.strftime('%Y-%m-%d %H:%M:%S')})\n- 상세 보고서: `{path}`\n- 영상: `{att.get('video', '-')}`\n\n"
                "| 지표 | 측정값 | 기준 | 판정 |\n| :--- | :---: | :---: | :---: |\n")
        for c in j["checks"]:
            f.write(f"| {c['name']} | `{fmt(c['value'])}` | `{c['op']} {c['threshold']}` | **{'PASS' if c['pass'] else 'FAIL'}** |\n")
        f.write(f"\n> {att['decision']}\n\n---\n")
    with (RL_DIR / "TRAINING_REPORT.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"kind": "curriculum", "session": state["session"], "phase": ph, "attempt": att["attempt"],
                            "pass": j["pass"], "checks": j["checks"], "report": str(path), "video": att.get("video"),
                            "ts": time.time()}, ensure_ascii=False) + "\n")
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start_phase", type=int, default=1, choices=list(PHASES))
    ap.add_argument("--end_phase", type=int, default=max(PHASES), choices=list(PHASES))
    ap.add_argument("--init_ckpt", type=str, default=None, help="start_phase 초기 가중치 (기본: Phase1 은 model_8k.pt)")
    ap.add_argument("--max_attempts", type=int, default=3)
    ap.add_argument("--num_envs", type=int, default=4096)
    ap.add_argument("--iter_scale", type=float, default=1.0, help="단계별 반복 수 배율")
    ap.add_argument("--no_viewer", action="store_true")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--session", type=str, default=None)
    a = ap.parse_args()

    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    session_name = a.session or time.strftime("%Y%m%d_%H%M%S")
    session = LOG_ROOT / session_name
    session.mkdir(parents=True, exist_ok=True)
    report_dir = RL_DIR / "reports" / "curriculum" / session_name
    report_dir.mkdir(parents=True, exist_ok=True)
    (LOG_ROOT / "CURRENT").write_text(session_name)
    ensure_dashboard(a.port)
    log = session / "pipeline.log"

    state_path = session / "pipeline_state.json"
    state = json.loads(state_path.read_text()) if state_path.is_file() else {
        "session": session_name, "started_at": time.time(), "num_envs": a.num_envs, "status": "running",
        "report_dir": str(report_dir),
        "phases": [{"phase": p, "name": PHASES[p]["name"], "gate": PHASES[p]["gate"], "status": "pending", "attempts": []}
                   for p in PHASES],
        "current": None,
    }
    state["status"] = "running"
    # 이어하기: 단계 구성이 바뀌었으면 기존 시도 기록은 보존하고 이름·기준만 갱신, 새 단계 추가
    by_phase = {p_["phase"]: p_ for p_ in state["phases"]}
    state["phases"] = []
    for p, spec_ in PHASES.items():
        e = by_phase.get(p) or {"phase": p, "status": "pending", "attempts": []}
        if e["status"] != "passed" and not e["attempts"]:
            e["status"] = "pending"
        e.update(name=spec_["name"], gate=spec_["gate"])
        state["phases"].append(e)

    def save_state():
        state["updated_at"] = time.time()
        atomic_json(state_path, state)

    def set_cur(ph, att, stage):
        state["current"] = {"phase": ph, "attempt": att, "stage": stage, "since": time.time()}
        save_state()
        print(f"[pipeline] Phase {ph} 시도 {att}: {stage}", flush=True)

    init = Path(a.init_ckpt) if a.init_ckpt else None
    if init is None and a.start_phase > 1:
        prev = RL_DIR / "checkpoints" / f"curriculum_phase{a.start_phase - 1}_best.pt"
        init = prev if prev.is_file() else None

    for ph in range(a.start_phase, a.end_phase + 1):
        spec = PHASES[ph]
        pst = state["phases"][ph - 1]
        pst["status"] = "running"
        ph_init = init
        passed = False
        for attempt in range(len(pst["attempts"]) + 1, a.max_attempts + 1):
            iters = int(spec["iters"] * a.iter_scale * (1.0 if attempt == 1 else 0.8))
            args = ["--mode", "train", "--phase", str(ph), "--attempt", str(attempt), "--session_dir", str(session),
                    "--iterations", str(iters), "--min_iterations", str(int(spec["min_iters"] * a.iter_scale * (1.0 if attempt == 1 else 0.5))),
                    "--num_envs", str(a.num_envs), "--gate", json.dumps(spec["gate"]), "--seed", str(42 + attempt)]
            if ph_init is not None:
                args += ["--ckpt", str(ph_init)]
            if attempt > 1:
                # 재학습: 같은 단계를 이어서, 더 낮은 학습률·약간 높은 탐색으로 정체 탈출
                args += ["--critic_warmup", "5", "--lr", "2e-4", "--entropy_coef", "0.006"]
            attempt_dir = session / f"phase{ph}_a{attempt}"
            train_proc_log = session / f"phase{ph}_a{attempt}_train.log"
            if (attempt_dir / "train_summary.json").is_file():
                print(f"[pipeline] Phase {ph} 시도 {attempt}: 학습 결과가 이미 있어 평가부터 이어서 진행", flush=True)
                proc = subprocess.Popen(["true"])
                proc.wait()
            else:
                set_cur(ph, attempt, "train")
                with train_proc_log.open("a", encoding="utf-8") as f:
                    f.write(f"$ train {' '.join(args)}\n")
                proc = subprocess.Popen(["./isaaclab.sh", "-p", str(TRAIN), *args], cwd=LAB, env=isaac_env(),
                                        stdout=train_proc_log.open("a", encoding="utf-8"), stderr=subprocess.STDOUT, start_new_session=True)
                viewer, viewer_next = None, time.time() + 90  # 학습 초기화(GPU) 후 뷰어 시작
                while proc.poll() is None:
                    if not a.no_viewer and viewer is None and time.time() > viewer_next and (session / "latest_policy.pt").is_file():
                        viewer = start_viewer(ph, session)
                    if viewer is not None and viewer.poll() is not None:
                        viewer, viewer_next = None, time.time() + 120  # 창을 닫았거나 오류 → 2분 뒤 재시작
                    time.sleep(5)
                stop_proc(viewer)
            summ_path = attempt_dir / "train_summary.json"
            if proc.returncode != 0 or not summ_path.is_file():
                state["status"] = f"error: Phase {ph} 학습 프로세스 실패 (로그 {train_proc_log})"
                save_state()
                print(state["status"], flush=True)
                sys.exit(1)
            ts = json.loads(summ_path.read_text())
            if (session / "live.json").is_file():
                shutil.copy(session / "live.json", attempt_dir / "live_snapshot.json")

            # 평가: best / last 두 후보
            evals = {}
            for kind in ("best", "last"):
                set_cur(ph, attempt, f"eval_{kind}")
                out = attempt_dir / f"eval_{kind}.json"
                rc = run_isaac(["--mode", "eval", "--phase", str(ph), "--session_dir", str(session), "--ckpt", ts[kind],
                                "--out", str(out), "--num_envs", "1024" if ph < 4 else "512"], session / f"phase{ph}_a{attempt}_eval.log")
                if rc == 0 and out.is_file():
                    evals[kind] = json.loads(out.read_text())
            if not evals:
                state["status"] = f"error: Phase {ph} 평가 실패"
                save_state()
                sys.exit(1)
            judged = {k: judge(v, spec["gate"]) for k, v in evals.items()}
            chosen = max(judged, key=lambda k: (judged[k]["pass"], judged[k]["score"]))
            other = next((k for k in evals if k != chosen), None)
            att = {
                "attempt": attempt, "iterations": iters, "train_summary": ts, "chosen_kind": chosen, "chosen": ts[chosen],
                "eval": evals[chosen], "judge": judged[chosen],
                "eval_other": ({"kind": other, **evals[other]} if other else None),
            }
            published = RL_DIR / "checkpoints" / f"curriculum_phase{ph}_a{attempt}.pt"
            published.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ts[chosen], published)
            att["published_ckpt"] = str(published)

            set_cur(ph, attempt, "video")
            video = RL_DIR / "videos" / f"curriculum_{session_name}_phase{ph}_a{attempt}.mp4"
            rc = run_isaac(["--mode", "video", "--phase", str(ph), "--session_dir", str(session), "--ckpt", ts[chosen],
                            "--out", str(video)], session / f"phase{ph}_a{attempt}_video.log")
            att["video"] = str(video) if rc == 0 and video.is_file() else None
            png = report_dir / f"phase{ph}_a{attempt}_curves.png"
            att["curve_png"] = str(png) if plot_curves(attempt_dir, png) else None

            passed = att["judge"]["pass"]
            if passed:
                best_pub = RL_DIR / "checkpoints" / f"curriculum_phase{ph}_best.pt"
                shutil.copy(ts[chosen], best_pub)
                att["decision"] = (f"✅ 게이트 통과 → `{best_pub.name}` 저장, " +
                                   (f"Phase {ph + 1}({PHASES[ph + 1]['name']})로 진행." if ph < a.end_phase else "모든 단계 완료."))
            elif attempt < a.max_attempts:
                fails = ", ".join(c["name"] for c in att["judge"]["checks"] if not c["pass"])
                att["decision"] = (f"❌ 미달 항목: {fails}. 다음 단계로 넘어가지 않고 Phase {ph} 를 "
                                   f"`{chosen}` 가중치에서 이어서 재학습 (시도 {attempt + 1}/{a.max_attempts}, lr 2e-4).")
            else:
                att["decision"] = (f"⛔ {a.max_attempts}회 시도 후에도 게이트 미달. 파이프라인을 중단합니다. "
                                   "보상/게이트/반복 수 조정이 필요합니다 (보고서의 레벨별·실패 원인 표 참고).")
            att["report"] = str(write_report(state, ph, att, report_dir))
            pst["attempts"].append(att)
            save_state()
            ph_init = Path(ts[chosen])
            if passed:
                break
        pst["status"] = "passed" if passed else "failed"
        save_state()
        if not passed:
            state["status"] = f"stopped: Phase {ph} 게이트 미달"
            state["current"] = None
            save_state()
            print(f"[pipeline] {state['status']}", flush=True)
            return
        init = RL_DIR / "checkpoints" / f"curriculum_phase{ph}_best.pt"

    state["status"] = "completed"
    state["current"] = None
    save_state()
    print("[pipeline] 모든 단계 완료", flush=True)


if __name__ == "__main__":
    main()
