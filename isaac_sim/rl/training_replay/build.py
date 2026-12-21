"""당시 학습 기록(live_snapshot·pipeline_state·eval)과 원본 대시보드 index.html 로 발표용 data.js, index.html 을 만든다.
수치는 모두 records/ 의 원본 기록에서 읽으며 합성하지 않는다. 영상·곡선은 ../videos, ../reports 를 참조한다.
실행: python3 build.py (표준 라이브러리만 사용)
"""
import copy, json, re
from pathlib import Path
OUT = Path(__file__).resolve().parent
RL = OUT.parent
S = OUT / "records"
J = lambda p: json.loads(Path(p).read_text())
final = J(S / "pipeline_state.json")
recs = [json.loads(l) for l in (RL / "TRAINING_REPORT.jsonl").read_text().splitlines()]
inv4 = next(r for r in recs if r.get("kind") == "curriculum" and r["phase"] == 4)   # 첫 기록 = 넘침(무효) 회차
md5 = (RL / "reports/curriculum/20261215_110358/phase5_a1_overflow_invalid.md").read_text()
old5 = re.search(r"# Phase 5 — (.+?) \| 시도", md5).group(1)
md4 = (RL / "reports/curriculum/20261215_110358/phase4_a1_overflow_invalid.md").read_text()
d4 = S / "phase4_a1_overflow_invalid"
kind4 = re.search(r"평가 체크포인트.*?\((best|last)\)", md4).group(1)
att4 = {"attempt": 1, "train_summary": J(d4 / "train_summary.json"), "chosen_kind": kind4,
        "eval": J(d4 / f"eval_{kind4}.json"), "judge": {"pass": inv4["pass"], "checks": inv4["checks"]},
        "decision": md4.split("## 결정")[1].strip(), "report": None,
        "video": "curriculum_20261215_110358_phase4_a1_overflow_invalid.mp4", "curve_png": "phase4_a1_curves_overflow_invalid.png"}
assert abs(att4["eval"]["overall"]["survival"] - inv4["checks"][0]["value"]) < 1e-3

def scene(live_dir, phase=None, attempt=1, upto=None, inject4=False, name5=None):
    """phase: 학습 중이던 단계, upto: {단계: 그 시점까지 끝난 시도 수}. phase=None 이면 완료 화면."""
    p, L = copy.deepcopy(final), J(S / live_dir / "live_snapshot.json")
    if phase:
        for ph in p["phases"]:
            n = upto.get(ph["phase"], 0)
            ph["attempts"] = ph["attempts"][:n]
            ph["status"] = "running" if ph["phase"] == phase else "passed" if n else "pending"
        if inject4:
            p["phases"][3].update(attempts=[copy.deepcopy(att4)], status="passed")
        if name5: p["phases"][4]["name"] = name5
        p.update(status="running", current={"phase": phase, "attempt": attempt, "stage": "train"})
    now = L["updated_at"] if phase else final["updated_at"]
    for ph in p["phases"]:
        for a in ph["attempts"]:
            a["train_summary"] = {k: a["train_summary"][k] for k in ("iterations_done", "train_time_s", "stop_reason")}
            a["eval"] = {"overall": a["eval"]["overall"], "by_level": a["eval"].get("by_level")}
            a["report"] = None
            a["video"] = a["video"] and "../videos/" + Path(a["video"]).name
            a["curve_png"] = a["curve_png"] and "../reports/curriculum/20261215_110358/" + Path(a["curve_png"]).name
            for k in ("chosen", "eval_other", "published_ckpt", "iterations"): a.pop(k, None)
    p.pop("report_dir", None)
    return {"now": now, "sessions": [p["session"]], "session": p["session"], "pipeline": p, "live": L}

scenes = [
    scene("phase2_a1", 2, 1, {1: 1}, name5=old5),
    scene("phase2_a2", 2, 2, {1: 1, 2: 1}, name5=old5),
    scene("phase5_a1_overflow_invalid", 5, 1, {1: 1, 2: 2, 3: 1}, inject4=True, name5=old5),
    scene("phase4_a1", 4, 1, {1: 1, 2: 2, 3: 1}, name5=old5),
    scene("phase5_a1"),
]
data = json.dumps(scenes, ensure_ascii=False, separators=(",", ":"))
data = re.sub(r'"[\w./-]+/([\w-]+\.pt)"', r'"\1"', data)   # 체크포인트 경로는 파일명만 남김
assert "/home/" not in data
(OUT / "data.js").write_text("window.SCENES=" + data.replace("</", "<\\/") + ";\n")

# ── 원본 화면: 스타일·render 코드를 그대로 가져와 데이터 공급부만 교체 ──
src = (RL / "curriculum_dashboard/index.html").read_text()
css = re.search(r"<style>(.*?)</style>", src, re.S).group(1)
body = re.search(r"<body>(.*?)<script>", src, re.S).group(1)
js = re.search(r"<script>(.*?)async function tick", src, re.S).group(1)
def sub(t, a, b, n=1):
    assert t.count(a) == n, (a, t.count(a)); return t.replace(a, b)
js = sub(js, "Date.now()/1000", "s.now", 2)                                   # 시계를 기록 시점에 고정
js = sub(js, ".toLocaleString()}", '.toLocaleString("ko-KR",{timeZone:"Asia/Seoul"})}')
js = sub(js, "`/files${x}`", "x")
js = sub(js, "`<a href=\"${f(a.report)}\" target=\"_blank\">보고서(.md)</a>`", '""')
js = sub(js, ' · <a href="${f(a.curve_png)}"', '<a href="${f(a.curve_png)}"')
js = sub(js, '${a.video?` · <a href="${f(a.video)}" download>영상 다운로드</a>`:""}', "")
js = sub(js, '<video src="${f(a.video)}"', '<video src="${f(a.video)}#t=0.5"')   # 첫 프레임이 검은색
css = sub(css, "@media (prefers-color-scheme: dark) { :root {", '@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {')
dark = re.search(r':root:not\(\[data-theme="light"\]\) \{(.*?)\}', css).group(1)
css += f'  :root[data-theme="dark"] {{{dark}}}\n'
css = sub(css, "position:sticky; top:0; z-index:2;", "")
t = (OUT / "template.html").read_text()
for k, v in (("/*CSS*/", css), ("<!--DASH-->", body), ("/*RENDER*/", js)): t = sub(t, k, v)
(OUT / "index.html").write_text(t)
for s in scenes: 
    h=s["live"]["history"]; print(s["pipeline"]["status"], h["it"][-1], "lvl", h["level"][0], max(h["level"]), h["level"][-1], "surv", h["survival"][0], h["survival"][-1], "ep", h["ep_len"][-1])
