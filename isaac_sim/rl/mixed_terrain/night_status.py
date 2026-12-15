"""Vision 야간 학습의 현황을 터미널과 Codex Remote에서 읽는다.
학습 프로세스 잠금과 로그 갱신 시각을 함께 보여 중단과 대기를 구분한다.
서버나 외부 포트를 열지 않고 GPU의 현재 값과 저장된 지표만 조회한다.
v2의 800회 검증 결과와 v1의 독립 평가를 구분한다.
"""
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time


def load(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def status(root):
    trial = root.name == "Spot_Vision_Night_v2"
    limit = 800 if trial else 3000
    state = load(root/"state.json")
    best = load(root/"best.json")
    final = load(root/"final.json")
    busy = False
    if (root/"job.lock").is_file():
        with (root/"job.lock").open() as f:
            try:
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                busy = True
    print("Vision 야간 학습", "완료" if final else "실행 중" if busy else "중단" if state else "시작 전")
    if state and not final:
        log = Path(state["log"])
        info = load(log.parent/"progress.json")
        n = info.get("n",state["n"]-100) if state["phase"]=="train" else state["n"]
        print(f"{state['phase']} · {state['world']} · 추가 {n}/{limit}회")
        print("로그",log)
        if log.is_file():
            print("로그 갱신",int(time.time()-log.stat().st_mtime),"초 전")
        if info:
            print("평균 보상",info["reward"],"평균 에피소드 길이",info["length"])
            print("보상·종료 지표",info["terms"])
        cfg = load(log.parent/"settings.json")
        if cfg:
            print("단계",cfg["stage"],"적용 가중치",cfg["weights"])
        markers = sorted(root.glob("round_*/decision.json"))
        if len(markers)>=2 and state["n"]<=limit and state["phase"]!="holdout":
            avg=(markers[-1].stat().st_mtime-markers[0].stat().st_mtime)/(len(markers)-1)
            print("구간 검증 종료까지 약",round((limit//100+1-len(markers))*avg/60),"분")
    if best:
        print("최근 검증",best["n"],best["metrics"])
        print("최고 후보",best["best_n"],best["best"],best["best_path"])
        print("다음 구간",best["reason"])
    if final:
        print("구간 검증(독립 평가 생략)" if trial else "독립 검증",final)
    if not busy and not final and (root/"failure.json").is_file():
        print("최근 오류",load(root/"failure.json")["error"])
    try:
        print("GPU 사용률, 메모리 사용량, 온도",subprocess.check_output(
            ["nvidia-smi","--query-gpu=utilization.gpu,memory.used,temperature.gpu","--format=csv,noheader"],
            text=True,timeout=4).strip())
    except (OSError,subprocess.SubprocessError):
        print("GPU 조회 실패")


if __name__=="__main__":
    status(Path(sys.argv[1]))
