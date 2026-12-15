"""공개 Spot Vision 원본의 2116 평가 계획과 첫 종료 기록을 확인한다.
기존 evaluate.measure로 같은 방향의 100대를 함께 재실행하고 선택한 로봇만 촬영한다.
자동 리셋 이후 화면을 제외하고 원본 결과와 재실행 결과를 별도 폴더에 기록한다.
"""
import argparse
from datetime import datetime
import math
from pathlib import Path
import sys
import traceback
from tempfile import mkdtemp

from evaluate import configure, measure
from trials import DT, SEED, actor, fingerprint, read, write


def prepare(source, names):
    plan = read(source / "plan.json")
    world = Path(plan["world"])
    if not plan.get("original") or fingerprint(world, "full", original=True) != plan:
        raise ValueError("공개 Vision 원본, 로봇 또는 2116 입력이 기존 시험과 다릅니다.")
    records = read(source / "original.json")
    cases = [case for group in plan["groups"] for case in group]
    if [r["case"] for r in records] != [c["case"] for c in cases]:
        raise ValueError("평가 기록과 출발 계획 불일치")
    lookup = {r["case"]: r for r in records}
    selected = []
    for name in dict.fromkeys(names):
        row = lookup[name]
        group = next(g for g in plan["groups"] if g[0]["angle"] == row["angle"])
        if group[row["env_id"]]["case"] != name:
            raise ValueError("로봇 인덱스 불일치")
        selected.append((group, row))
        print(f"[촬영 대상] {name} · 기존 {row['reason']} {row['elapsed_s']}초", flush=True)
    return world, selected


def record(args, app, world, selected):
    import gymnasium as gym
    import imageio.v2 as imageio
    import torch
    from train_blind_rough_flat import TASK

    dest = Path(mkdtemp(prefix=datetime.now().strftime("replay_%Y%m%d_%H%M%S_"), dir=args.source))
    print(f"[영상 폴더] {dest}", flush=True)
    cfg = configure(world, args.device, len(selected[0][0]), True)
    cfg.viewer.resolution = (960, 544)
    raw = gym.make(TASK, cfg=cfg, render_mode="rgb_array")
    try:
        env = raw.unwrapped
        net = actor("original", env.device)
        if abs(env.step_dt - DT) > 1e-6:
            raise ValueError("제어 주기 불일치")
        for group, original in selected:
            index = original["env_id"]
            name = original["case"]
            w, x, y, z = group[index]["pose"][3:]
            yaw = math.atan2(2*(w*z + x*y), 1-2*(y*y + z*z))
            dx = -1.4*math.cos(yaw) - 2.1*math.sin(yaw)
            dy = -1.4*math.sin(yaw) + 2.1*math.cos(yaw)
            temp = dest / f"{name}.part.mp4"
            frames = 0

            def capture(base, alive):
                nonlocal frames
                if not alive[index]:
                    return
                px, py, pz = base.scene["robot"].data.root_pos_w[index].tolist()
                base.sim.set_camera_view((px+dx, py+dy, pz+.8), (px, py, pz-.14),
                                         base.cfg.viewer.cam_prim_path)
                for _ in range(30 if frames == 0 else 3):
                    frame = base.render()
                    if frame is not None and frame.any():
                        break
                else:
                    raise RuntimeError("카메라 영상이 비어 있습니다.")
                writer.append_data(frame)
                frames += 1

            print(f"[녹화] {name}", flush=True)
            with torch.inference_mode(), imageio.get_writer(
                str(temp), fps=1/(2*DT), codec="libx264", pixelformat="yuv420p", macro_block_size=2
            ) as writer:
                replay = measure(env, net, app, group, True, on_frame=capture)[index]
            if frames == 0 or not temp.stat().st_size:
                raise RuntimeError("영상 저장 실패")
            temp.rename(dest / f"{name}.mp4")
            write(dest / f"{name}.json", dict(original=original, replay=replay, frames=frames))
            print(f"[저장] {name} · {replay['reason']} {replay['elapsed_s']}초 · {frames}장", flush=True)
    finally:
        raw.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--cases", nargs="+", default=["L03-08_000", "L06-02_000", "L01-04_000", "L10-08_000"])
    parser.add_argument("--check", action="store_true")
    if "--check" in sys.argv:
        args = parser.parse_args()
        prepare(args.source, args.cases)
    else:
        from isaaclab.app import AppLauncher
        AppLauncher.add_app_launcher_args(parser)
        args = parser.parse_args()
        world, selected = prepare(args.source, args.cases)
        app = AppLauncher(args).app
        try:
            record(args, app, world, selected)
        except Exception:
            traceback.print_exc()
            raise
        finally:
            app.close()
