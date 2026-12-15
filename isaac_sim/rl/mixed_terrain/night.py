"""장착형 Spot Vision 150회 모델의 야간 학습과 검증 순서를 관리한다.
훈련 맵을 순환하고 동일한 검증 구역에서 100회마다 후보를 비교한다.
모델과 평가 기록은 별도 폴더에 남기며 마지막 50회 저장점에서 재개한다.
v2는 최고 후보를 매번 보존하고 300회마다 복구를 판단하는 800회 비교 실험이다.
"""
import argparse
import os
import random
import subprocess
import time
from pathlib import Path
from statistics import mean

from trials import RUNS, ROBOT, batches, read, sha, table, write

SHARED = Path.home() / "Documents/Fire_Digger_공유"
MAPS = SHARED / "Spot_Mixed_100_v1"
INITIAL = RUNS["vision"] / "model_149.pt"
LAB = Path(os.environ.get("ISAACLAB_PATH") or Path.home() / "IsaacLab").resolve()
STAGES = [(200,2), (500,4), (1000,6), (1500,8), (2200,8), (3000,10)]
TRIAL_DIR = "Spot_Vision_Night_v2"
TRIAL_LIMIT = 800
DEFAULT = dict(base_linear_velocity=5., base_angular_velocity=5., foot_clearance=.5,
               load_support=1., foot_slip=-.5)


def schedule(n):
    stage, level = next((i, level) for i,(end,level) in enumerate(STAGES,1) if n <= end)
    return stage, level, MAPS / f"train_{116+(n//100-1)%3}"


def pools(world, level, stage):
    choices = [r for g in batches(world, "full") for r in g if r["level"] <= level]
    flat = [r for r in choices if r["kind"] == "F"]
    rough = [r for r in choices if r["kind"] != "F"]
    if stage == 5:
        rough += [r for r in rough if r["kind"] in "RLC"] * 2
    return flat, rough


def validation(world):
    groups = batches(world, "full")
    # 모든 후보가 타일별로 동일한 방향을 사용한다.
    directions = list(range(8))*13
    random.Random(116).shuffle(directions)
    return [groups[directions[i]][i] for i in range(100)]


def network(path, device):
    import torch
    from rsl_rl.networks import MLP
    from spot_vision_flat import INPUTS, HIDDEN

    data = torch.load(path, weights_only=True, map_location="cpu")
    if not data["optimizer_state_dict"]["state"] or (path == INITIAL and data["iter"] != 149):
        raise ValueError(path)
    net = MLP(INPUTS, 12, HIDDEN, "elu")
    net.load_state_dict({k[6:]:v for k,v in data["model_state_dict"].items() if k.startswith("actor.")})
    if not all(torch.isfinite(p).all() for p in data["model_state_dict"].values()):
        raise ValueError(f"모델 수치 오류 {path}")
    return net.eval().to(device)


def preflight(limit=3000):
    import torch
    status = read(INITIAL.parent/"run_status.json")
    if not (status["vision"] and status["load_support"] and Path(status["robot"]) == ROBOT):
        raise ValueError("Vision 장착 모델 확인 필요")
    net = network(INITIAL, "cpu")
    with torch.no_grad():
        y = net(torch.zeros(64,235))
        if tuple(y.shape) != (64,12) or not torch.isfinite(y).all():
            raise ValueError("정책 출력 오류")
    inputs = {str(p):sha(p) for p in (INITIAL, ROBOT, ROBOT.parent/"spot.usd", ROBOT.parent/"spot_with_arm.usd")}
    for ref in read(MAPS/"verification.json"):
        world = MAPS / ref["world"]
        split = read(world/"tile_colliders.json")
        if split["tiles"] != 100 or split["source"] != ref["sha256"]["collision_mesh.usd"]:
            raise ValueError(world)
        for name, expected in dict(ref["sha256"], **{"tile_colliders.usd":split["usd"]}).items():
            if sha(world/name) != expected:
                raise ValueError(world/name)
        inputs[world.name] = split["usd"]
        validation(world)
    if not all(k in inputs for k in ("train_116","train_117","train_118","validation_2116","validation_2117")):
        raise ValueError("맵 누락")
    for n in range(100,limit+1,100):
        stage, level, world = schedule(n)
        if not all(pools(world, level, stage)):
            raise ValueError(world)
    print(f"[입력 통과] Vision 150회 · CPU 64대 · 맵 5개 · {limit//100}개 구간", flush=True)
    return inputs


def metrics(rows):
    flat = [r for r in rows if r["kind"]=="F"]
    obstacle = [r for r in rows if r["kind"] in "RLC"]
    if not flat or not obstacle or sum(r["first_foot_step"] is None for r in rows) > len(rows)*.2:
        raise ValueError("검증 지형 또는 발 접촉 이상")
    return dict(trials=len(rows), passed=sum(r["completed"] for r in rows),
                flat=sum(r["completed"] for r in flat), obstacles=sum(r["completed"] for r in obstacle),
                contact=sum("body_contact" in r["reason"] for r in rows),
                exit=sum("tile_exit" in r["reason"] for r in rows),
                fall=sum("fell_through" in r["reason"] for r in rows),
                xy=round(mean(r["error_xy_mps"] for r in rows),5),
                yaw=round(mean(r["error_yaw_radps"] for r in rows),5))


def decide(n, path, m, old, *, trial=False):
    # 우선 완주, 동률이면 접촉 감소와 속도 추종을 비교한다.
    def rank(x):
        return x["passed"], -x["contact"], -x["xy"]-.25*x["yaw"]
    best = old["best"] if old else m
    safe = (m["flat"] >= best["flat"]-1 and m["fall"] <= best["fall"]
            and m["xy"] <= best["xy"]+.025 and m["yaw"] <= best["yaw"]+.04)
    rejected = not safe or m["passed"] < best["passed"]-3 or m["contact"] > best["contact"]+5
    improved = not old or (not rejected and rank(m)>rank(best))
    weights = old["next_weights"].copy() if old else DEFAULT.copy()
    rollback = rejected and (not trial or n % 300 == 0)
    if rollback:
        weights = old["best_weights"].copy()
    used = old["next_weights"] if old else DEFAULT
    reason = "최고 설정 복구" if rollback else "유지"
    if trial and n == TRIAL_LIMIT:
        reason = "실험 종료 · 최고 모델 보존"
    elif rejected and not rollback:
        reason = "복구 보류 · 후보 연속 학습"
    if n >= 200 and not rejected and n < (TRIAL_LIMIT if trial else 3000):
        key = None
        if m["xy"] > .15:
            key, reason = "base_linear_velocity", "이동 오차 0.15 초과"
        elif m["yaw"] > .12:
            key, reason = "base_angular_velocity", "회전 오차 0.12 초과"
        elif m["obstacles"] < 18 and m["contact"] >= 10:
            key, reason = "foot_clearance", "장애물 완주 저조 및 접촉 다수"
        if key:
            weights[key] = round(min(DEFAULT[key]*1.25,weights[key]*1.05),6)
            reason += " · "+key
    return dict(n=n, model=str(path), metrics=m, best=m if improved else best,
                best_path=str(path) if improved else old["best_path"],
                best_n=n if improved else old["best_n"], rollback=rollback,
                source=old["best_path"] if rollback else str(path),
                best_weights=used if improved else old["best_weights"],
                used=used, next_weights=weights, reason=reason)


def launch(root, folder, phase, n, model, world, marker):
    if marker.is_file():
        return
    log = folder / (phase+".log")
    write(root/"state.json", dict(phase=phase, n=n, log=str(log), time=time.time(), world=world.name))
    cmd = [str(LAB/"isaaclab.sh"), "-p", str(Path(__file__).with_name("night_worker.py").resolve()),
           phase, str(folder), str(model), str(world), str(n), "--headless"]
    print(f"[{phase}] {n} · {world.name} · {log}",flush=True)
    with log.open("a") as stream:
        result = subprocess.run(cmd, cwd=LAB, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode or not marker.is_file():
        raise RuntimeError(f"{phase} 실패 · {log}")


def run(root):
    trial = root.name == TRIAL_DIR
    limit = TRIAL_LIMIT if trial else 3000
    inputs = preflight(limit)
    if (root/"inputs.json").exists() and inputs != read(root/"inputs.json"):
        raise ValueError("입력 파일 변경. 기존 작업 보호를 위해 중단")
    write(root/"inputs.json", inputs)
    old, history = None, []
    for n in range(0,limit+1,100):
        folder = root/f"round_{n:04d}"
        folder.mkdir(exist_ok=True)
        if (folder/"decision.json").exists():
            old = read(folder/"decision.json")
        else:
            path = INITIAL
            if n:
                stage, level, world = schedule(n)
                path = folder/"model_99.pt"
                write(folder/"settings.json", dict(stage=stage, level=level, weights=old["next_weights"], trial=trial,
                      source=old["source"], world=str(world)))
                launch(root, folder, "train", n, old["source"], world, path)
            launch(root, folder, "validate", n, path, MAPS/"validation_2116", folder/"validate.json")
            old = decide(n, path, metrics(read(folder/"validate.json")), old, trial=trial)
            write(folder/"decision.json",old)
        write(root/"best.json",old)
        history.append(dict(n=n, **old["metrics"], best_n=old["best_n"], rollback=old["rollback"],
                            **old["used"], reason=old["reason"]))
        table(root/"history.csv",history)
        print(history[-1],flush=True)
    if trial:
        write(root/"final.json", dict(validation="validation_2116", holdout=False,
              initial=history[0], selected=old["best"], best_path=old["best_path"], best_n=old["best_n"]))
        write(root/"state.json",dict(phase="completed",n=limit,time=time.time()))
        return
    final = {}
    for key, model in (("initial",str(INITIAL)),("selected",old["best_path"])):
        folder = root/key
        folder.mkdir(exist_ok=True)
        if key=="selected" and model==str(INITIAL):
            final[key]=final["initial"]
            continue
        launch(root,folder,"holdout",3000,model,MAPS/"validation_2117",folder/"holdout.json")
        final[key]=metrics(read(folder/"holdout.json"))
    write(root/"final.json",final)
    write(root/"state.json",dict(phase="completed",n=3000,time=time.time()))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["check","run"])
    parser.add_argument("root",type=Path)
    args=parser.parse_args()
    if args.mode=="check":
        preflight(TRIAL_LIMIT if args.root.name == TRIAL_DIR else 3000)
    else:
        try:
            run(args.root)
        except BaseException as exc:
            write(args.root/"failure.json",dict(error=str(exc),time=time.time()))
            raise
