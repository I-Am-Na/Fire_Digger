"""Spot Vision 150회와 Blind Rough 150회의 PostFire 시험 조건과 결과를 대조한다.
출발 위치·방향을 확인하고 같은 RayCaster 메시에서 장애물 중심의 높이를 검사한다.
별도 진단용 물체 좌표는 정책 입력에 추가하지 않는다.
"""
import csv
import json

from blind_postfire_test import spawn_cases

LABELS = {b: f"step_150_slope_{b-1}_{b}" for b in (15,20)}


def check_inputs(baseline, world, robot, seed, count):
    settings = json.loads((baseline / "comparison.json").read_text())
    required = dict(world=str(world), robot=str(robot), seed=seed, num_envs=count,
                    fixed_initial_joints=True, load_support=True, steps=[150])
    if any(settings.get(k) != v for k,v in required.items()) or settings.get("vision"):
        raise ValueError("Blind Rough 비교 조건 불일치")
    for band,label in LABELS.items():
        prior = json.loads((baseline / f"{label}_starts.json").read_text())
        if prior != spawn_cases(world,band,count,seed):
            raise ValueError(f"{label} 출발 위치 또는 방향 불일치")
    print(f"[조건 일치] Blind Rough와 같은 {count*2}개 출발 위치·방향", flush=True)


def inspect_mesh(base, world, output):
    import torch
    from isaaclab.utils.warp import raycast_mesh
    from fire_digger_rl.mdp import ground_height

    objects = json.loads((world / "world_gt.json").read_text())
    targets = [o for k in ("rocks","logs","stumps") for o in objects[k]]
    scanner = base.scene.sensors["height_scanner"]
    mesh = scanner.meshes[scanner.cfg.mesh_prim_paths[0]]
    starts = torch.tensor([[[o["x"],o["y"],20.] for o in targets]], device=base.device)
    directions = torch.zeros_like(starts)
    directions[...,2] = -1.
    hits = raycast_mesh(starts,directions,mesh=mesh)[0]
    if not torch.isfinite(hits).all():
        raise RuntimeError("장애물 중심의 수직 광선이 충돌 메시를 벗어났습니다.")
    ground = ground_height(base,starts[...,:2],str(world))
    delta = (hits[...,2]-ground)[0].tolist()
    with (output / "obstacle_scan.csv").open("w",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id","x","y","height_above_ground_m"])
        for obj,h in zip(targets,delta):
            writer.writerow([obj["id"],obj["x"],obj["y"],h])
    print(f"[메시 점검] 지면보다 2cm 이상 높은 장애물 중심 {sum(h>=.02 for h in delta)}/{len(delta)}",flush=True)


def report(baseline, output):
    def read(folder, name):
        with (folder / name).open(newline="") as stream:
            return list(csv.DictReader(stream))
    rows = []
    for band,label in LABELS.items():
        with_baseline = []
        for folder in (baseline,output):
            summary = read(folder, label+".csv")
            failed = {int(row["env_id"]) for row in read(folder,label+"_failures.csv")}
            n = int(summary[0]["started"])
            passed = set(range(n)) - failed
            if len(passed) != int(summary[-1]["completed"]) or (passed and summary[-1]["command"] != "stop"):
                raise ValueError(f"{label} 종료 집계 불일치")
            with_baseline.append(passed)
        blind, vision = with_baseline
        rows.append(dict(band=f"{band-1}~{band}", trials=n, blind_completed=len(blind),
                         vision_completed=len(vision), both=len(blind & vision),
                         vision_only=len(vision-blind), blind_only=len(blind-vision)))
        print(f"[{band-1}~{band}° 완주] Blind {len(blind)}/{n} · Vision {len(vision)}/{n}", flush=True)
    with (output / "blind_vs_vision.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows
