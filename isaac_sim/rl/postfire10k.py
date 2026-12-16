"""NVIDIA 지형 Spot Vision 야간 학습과 V3 전이 학습을 순차 실행하고 실패 시 저장점에서 재개한다.
하나의 잠금 아래 학습·2116·Smooth를 분리하고 GPU 온도와 사용량을 기록한다.
postfire10k_worker의 저장본을 검증하고 postfire10k_report로 아침 결과를 만든다.
"""
import argparse
from datetime import datetime, timedelta, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

from postfire10k_report import CASES, report, score
from postfire10k_worker import LABEL, LR, SMOKE, SMOOTH, SMOOTH_INTERVAL, TARGET, V3, VERSION, digest, inputs
from rough_validation import WORLD, WORKER, summarize
from spot_run_status import process_token
from vision_floor_plan import FILES, check, read, save

RL = Path(__file__).resolve().parent
LAB = Path(os.environ.get("ISAACLAB_PATH", Path.home()/"IsaacLab"))
ROOT = Path.home()/"fire_digger_rl_logs/rsl_rl/spot_vision_rough"
JOB = ROOT/("nvidia_traverse_v3" if V3 else "nvidia_10000_v2")
KST = timezone(timedelta(hours=9))
BLOCK = 500
INTERVAL = 100
EVAL_EVERY = {"mixed": 500, "smooth": SMOOTH_INTERVAL}


def now():
    return datetime.now(KST)


def evening(t):
    return max(t, t.replace(hour=22, minute=0, second=0, microsecond=0))


def event(job, phase, **details):
    rec = dict(time=now().isoformat(timespec="seconds"), phase=phase, **details)
    print(json.dumps(rec, ensure_ascii=False), flush=True)
    with (job/"events.jsonl").open("a") as f:
        print(json.dumps(rec, ensure_ascii=False), file=f)
    save(job/"status.json", dict(rec, pid=os.getpid(), token=process_token(os.getpid())))


def status(job):
    print(f"훈련 지형 {LABEL} · 목표 {TARGET:,}회")
    print(f"결과 폴더 {job}")
    if not (job/"status.json").exists():
        print("아직 시작되지 않았습니다.")
        return
    state = read(job/"status.json")
    alive = bool(state["token"] and process_token(state["pid"]) == state["token"])
    print(state["time"], state["phase"], "실행 중" if alive else "프로세스 종료",
          {k:v for k,v in state.items() if k not in ("phase","time","pid","token")})
    if (job/"progress.json").exists():
        print("최근 학습 회차", read(job/"progress.json")["step"])
    if (job/"결과.md").exists():
        print((job/"결과.md").read_text())


def manifest():
    files = [RL/name for name in ("run_postfire10k.sh", "postfire10k.py", "postfire10k_env.py",
             "postfire10k_worker.py", "postfire10k_report.py", "rough_validation.py",
             "vision_floor_plan.py", "smooth_spawn.py", "spot_metrics.py", "spot_terrain_evaluation.py",
             "vision_rough.py", "vision_smooth.py", "vision150_terrain.py", "train_vision_rough.py",
             "train_blind_rough_flat.py", "spot_vision_flat.py", "vision_floor_worker.py",
             "mixed_terrain/evaluate.py", "mixed_terrain/night_worker.py", "mixed_terrain/night.py")]
    if V3:
        files += [RL/"postfire_v3_env.py", LAB/"source/isaaclab/isaaclab/terrains/sub_terrain_cfg.py"]
    terrain = LAB/"source/isaaclab/isaaclab/terrains"
    files += [terrain/name for name in ("config/rough.py", "terrain_importer.py", "terrain_generator.py",
              "height_field/hf_terrains.py", "trimesh/mesh_terrains.py")]
    files += [CASES, *(SMOOTH/name for name in FILES), WORLD/"tile_colliders.usd", WORLD/"spawn_poses.json"]
    return dict(version=VERSION, terrain=LABEL if V3 else "ROUGH_TERRAINS_CFG", target=TARGET,
                num_envs=256, seed=42, lr=LR, interval=INTERVAL,
                validation=EVAL_EVERY, hashes={**inputs(), **{str(p):digest(p) for p in files}})


def checkpoint(job, step):
    model = job/f"model_{step-1}.pt"
    record = read(model.with_suffix(".json"))
    check(record["step"] == step and digest(model) == record["sha256"], f"저장본 확인 실패 {model}")
    return model, record["sha256"]


def latest(job):
    paths = sorted(job.glob("model_[0-9]*.pt"), key=lambda m:int(m.stem.split("_")[1]), reverse=True)
    for path in paths:
        step = int(path.stem.split("_")[1])+1
        check(step % INTERVAL == 0 and step <= TARGET, f"예상 밖 회차 {step}")
        try:
            checkpoint(job, step)
            return step
        except (OSError, ValueError, KeyError) as exc:
            # 손상 파일은 보존하고 그 저장본의 평가만 분리한다.
            dest = Path(tempfile.mkdtemp(prefix=f"damaged_{step}_", dir=job))
            for src in [path, path.with_suffix(".json"), *(job/f"{k}_{step:05}.json" for k in EVAL_EVERY)]:
                if src.exists():
                    src.rename(dest/src.name)
            event(job, "손상 저장본 격리", step=step, reason=str(exc))
    return 0


def sample_gpu():
    data = subprocess.check_output(["nvidia-smi", "--query-gpu=index,temperature.gpu,memory.used,memory.total",
                                    "--format=csv,noheader,nounits"], timeout=10, text=True)
    return [line.replace(" ", "") for line in data.splitlines() if line.strip()]


def monitor(job, stop):
    with (job/"gpu.csv").open("a", buffering=1) as f:
        if not f.tell():
            print("kst,index,temp_c,used_mib,total_mib", file=f)
        while not stop.is_set():
            try:
                for row in sample_gpu():
                    print(now().isoformat(timespec="seconds"), row, sep=",", file=f)
            except (OSError, subprocess.SubprocessError) as e:
                print(f"GPU 기록 실패 {e}", flush=True)
            stop.wait(15)


def invoke(job, kind, start, end, lock_fd):
    out = Path(tempfile.mkdtemp(prefix=f"{kind}_{end:05}_", dir=job))
    if kind == "mixed":
        model, _ = checkpoint(job, end)
        args = [WORKER, "validate", out, model, WORLD, end]
    else:
        args = [RL/"postfire10k_worker.py", kind, job, out, start, end]
    command = [str(LAB/"isaaclab.sh"), "-p", *map(str, args), "--headless"]
    event(job, kind, start=start, end=end, log=str(out/"run.log"))
    with (out/"run.log").open("x") as f:
        proc = subprocess.Popen(command, cwd=LAB, stdout=f, stderr=subprocess.STDOUT,
                                pass_fds=(lock_fd,), start_new_session=True)
        try:
            code = proc.wait(timeout={"train":3600, "mixed":900, "smooth":1800}[kind])
        except BaseException:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
            raise
    if code:
        raise RuntimeError(f"{kind} 종료 코드 {code} · {out}/run.log")
    return out


def train_block(job, end, fd):
    for attempt in range(2):
        start = latest(job)
        if start >= end:
            return
        try:
            invoke(job, "train", start, end, fd)
            for step in range(start+INTERVAL, end+1, INTERVAL):
                checkpoint(job, step)
            return
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
            event(job, "학습 중단", end=end, reason=str(exc))
            if latest(job) >= end:
                return
            if attempt:
                raise
            time.sleep(15)


def validate(job, kind, end, fd):
    result = job/f"{kind}_{end:05}.json"
    model, sha = checkpoint(job, end)
    if result.is_file():
        check(read(result)["sha256"] == sha, f"이전 결과와 모델 불일치 {result}")
        return True
    for attempt in range(2):
        try:
            out = invoke(job, kind, end, end, fd)
            if kind == "mixed":
                metrics = summarize(read(out/"validate.json"))
            else:
                plan = read(out/"plan.json")
                check(plan["files"][str(model)] == sha, "Smooth 평가 모델 불일치")
                metrics = score(out)
            save(result, dict(step=end, sha256=sha, **metrics, **{kind+"_dir":str(out)}))
            return True
        except (OSError, ValueError, RuntimeError, KeyError, subprocess.TimeoutExpired) as exc:
            event(job, "검증 오류", kind=kind, step=end, reason=str(exc), attempt=attempt+1)
    return False


def run(job, fd):
    config = manifest()
    if (job/"config.json").exists():
        check(config == read(job/"config.json"), "코드·모델·지형이 변경돼 같은 실험으로 재개할 수 없습니다.")
    else:
        save(job/"config.json", config)
    check(shutil.disk_usage(job).free > 3*1024**3, "최소 3 GiB 여유 공간 필요")
    stop = threading.Event()
    sampler = threading.Thread(target=monitor, args=(job, stop), daemon=True)
    sampler.start()
    try:
        missing = []
        latest(job)
        for end in range(BLOCK, TARGET+1, BLOCK):
            if not (job/f"model_{end-1}.pt").exists():
                train_block(job, end, fd)
            for kind, interval in EVAL_EVERY.items():
                if end % interval == 0 and not validate(job, kind, end, fd):
                    missing.append((kind, end))
            report(job, f"{end:,}회 평가 종료")
        phase = "검증 일부 누락" if missing else "완료"
        best = report(job, phase)
        if not missing:
            save(job/"final.json", dict(step=TARGET, best=best, finished=now().isoformat()))
        event(job, phase, step=TARGET, missing=missing)
    finally:
        stop.set()
        sampler.join(timeout=12)


def execute(job, mode):
    job.mkdir(parents=True, exist_ok=True)
    with (job/"job.lock").open("a") as exclusive:
        try:
            fcntl.flock(exclusive, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("같은 야간 작업이 이미 대기 또는 실행 중입니다.")
        if (job/"final.json").exists():
            print("이미 완료된 실행입니다.")
            return
        try:
            if mode == "tonight":
                due = evening(now())
                event(job, "22시 시작 대기", due=due.isoformat())
                while now() < due:
                    if (job/"cancel_wait").exists():
                        (job/"cancel_wait").unlink()
                        event(job, "대기 취소")
                        return
                    time.sleep(min(3, max(0, (due-now()).total_seconds())))
            with (ROOT/".lock").open("a") as guard:
                try:
                    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise RuntimeError("다른 Spot 험지 학습·평가 실행 중") from None
                if mode == "smoke":
                    invoke(job, "train", 0, SMOKE, guard.fileno())
                    checkpoint(job, SMOKE)
                    event(job, "점검 완료")
                else:
                    event(job, "야간 작업 시작")
                    run(job, guard.fileno())
        except BaseException as exc:
            event(job, "중단", reason=repr(exc))
            if mode != "smoke":
                report(job, "중단 · start로 재개 가능")
            raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["status", "start", "tonight", "smoke", "cancel-wait"])
    mode = parser.parse_args().mode
    if mode == "status":
        status(JOB)
    elif mode == "cancel-wait":
        state = read(JOB/"status.json")
        check(state["phase"] == "22시 시작 대기" and process_token(state["pid"]) == state["token"],
              "실행 대기 중에만 취소할 수 있습니다.")
        (JOB/"cancel_wait").touch()
    elif mode == "smoke":
        ROOT.mkdir(parents=True, exist_ok=True)
        execute(Path(tempfile.mkdtemp(prefix="pf10k_smoke_", dir=ROOT)), mode)
    else:
        execute(JOB, mode)


if __name__ == "__main__":
    main()
