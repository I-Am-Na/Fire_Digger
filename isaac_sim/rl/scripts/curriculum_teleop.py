"""커리큘럼 강화학습 Spot(+팔·갈퀴)을 Isaac Sim 창에서 키보드로 조종하는 테스트 스크립트 (무작위 속도 명령 → 키 입력).
키: ↑/↓ 전후진, ←/→ 좌우 이동, Z/X 좌/우회전, -/= 속도 배율, L 다시 스폰, C 추적 카메라 켬/끔 (키를 떼면 정지).
연동: scripts/curriculum_train.py (정책 로더), fire_digger_rl.curriculum (학습과 같은 환경), checkpoints/curriculum_phase{N}_best.pt
실행: ./run_spot.sh curriculum-play [--phase 5] [--ckpt 경로] [--payload 3.0] / --self_test: 키 입력을 흉내 내 자동 점검 후 종료
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from curriculum_train import RL_DIR, build_actor, load_actor, payload_stats  # noqa: E402

# 학습 명령 범위와 같음 (env_cfg.CommandsCfg): 벗어나면 정책이 배우지 않은 속도가 된다.
LIMITS = ((-0.5, 0.8), (-0.3, 0.3), (-0.8, 0.8))  # vx [m/s], vy [m/s], wz [rad/s]
MOVE_KEYS = {  # 키 → (축, 방향)
    "UP": (0, 1), "DOWN": (0, -1), "LEFT": (1, 1), "RIGHT": (1, -1), "Z": (2, 1), "X": (2, -1),
}
HELP = "↑↓ 전후진 | ←→ 좌우 이동 | Z/X 회전 | -/= 속도 | L 다시 스폰 | C 카메라"
# Isaac Sim 기본 글꼴에 한글이 없을 수 있어 창 안의 글자는 영문만 쓴다.
HUD_HELP = "Arrows: move | Z/X: turn | -/=: speed | L: respawn | C: camera"
FAIL_NAMES = {"body_contact": "몸통 접촉", "thigh_contact": "허벅지 충돌", "rollover": "전복", "out_of_bounds": "맵 끝 도달"}


class Teleop:
    """누르고 있는 키 집합으로 속도 명령을 계산한다."""

    def __init__(self):
        self.pressed: set[str] = set()
        self.scale = 1.0
        self.respawn = False
        self.follow = True

    def on_key(self, name: str, down: bool) -> None:
        if not down:
            self.pressed.discard(name)
        elif name in MOVE_KEYS:
            self.pressed.add(name)
        elif name in ("MINUS", "NUMPAD_SUBTRACT"):
            self.scale = max(0.2, round(self.scale - 0.2, 1))
        elif name in ("EQUAL", "NUMPAD_ADD"):
            self.scale = min(1.0, round(self.scale + 0.2, 1))
        elif name == "L":
            self.respawn = True
        elif name == "C":
            self.follow = not self.follow

    def command(self) -> list[float]:
        direction = [0, 0, 0]
        for key in self.pressed:
            axis, sign = MOVE_KEYS[key]
            direction[axis] += sign
        return [self.scale * (hi if d > 0 else -lo if d < 0 else 0.0) * d for d, (lo, hi) in zip(direction, LIMITS)]


def make_env(args):
    import gymnasium as gym

    import fire_digger_rl  # noqa: F401  (태스크 등록)
    from fire_digger_rl.curriculum import PHASE_META
    from fire_digger_rl.curriculum import env_cfg as ec

    task, cls_name, _ = PHASE_META[args.phase]
    cfg = ec.make_eval_cfg(getattr(ec, cls_name)())
    cfg.scene.num_envs = 1
    cfg.seed = args.seed
    cfg.terminations.time_out = None  # 20 s 마다 초기화되지 않게
    cfg.viewer.origin_type = "world"  # 카메라는 이 스크립트가 직접 움직인다
    if args.payload is not None:
        cfg.events.payload_mass.params["mass_distribution_params"] = (args.payload, args.payload)
    return gym.make(task, cfg=cfg)


def make_hud():
    """명령과 실제 속도를 보여주는 작은 창. 화면이 없으면 None."""
    try:
        import omni.ui as ui

        window = ui.Window("Spot Teleop", width=430, height=110)
        with window.frame:
            label = ui.Label("", alignment=ui.Alignment.LEFT_TOP, word_wrap=True)
        return window, label
    except Exception as exc:
        print(f"[teleop] 상태 창 없이 진행: {exc}", flush=True)
        return None


def self_test_events(t: float, done: set, teleop: Teleop) -> bool:
    """(시각, 키, 누름) 을 순서대로 넣는다. 끝나면 True."""
    plan = [(1, "UP", 1), (6, "UP", 0), (8, "DOWN", 1), (11, "DOWN", 0), (12, "LEFT", 1), (15, "LEFT", 0),
            (16, "Z", 1), (19, "Z", 0), (20, "MINUS", 1), (20, "UP", 1), (20, "X", 1), (23, "UP", 0), (23, "X", 0),
            (24, "L", 1)]
    for i, (when, key, down) in enumerate(plan):
        if t >= when and i not in done:
            done.add(i)
            teleop.on_key(key, bool(down))
    return t >= 26


def run(args, simulation_app) -> None:
    import torch

    env = make_env(args)
    raw = env.unwrapped
    dev = raw.device
    robot = raw.scene["robot"]
    actor = build_actor(dev)
    iteration = load_actor(actor, args.ckpt, dev)
    teleop = Teleop()

    # 무작위 명령 생성을 끄고 키보드 명령만 쓴다 (초기화 직후 관측에도 같은 값이 들어간다).
    term = raw.command_manager.get_term("base_velocity")

    def apply_command(*_):
        term.vel_command_b[:] = torch.tensor(teleop.command(), device=dev)

    term._resample_command = apply_command
    term._update_command = apply_command

    keyboard = subscription = input_iface = hud = None
    if not args.headless:
        import carb.input
        import omni.appwindow

        keyboard = omni.appwindow.get_default_app_window().get_keyboard()
        input_iface = carb.input.acquire_input_interface()

        def on_event(event, *_):
            if event.type == carb.input.KeyboardEventType.KEY_PRESS:
                teleop.on_key(event.input.name, True)
            elif event.type == carb.input.KeyboardEventType.KEY_RELEASE:
                teleop.on_key(event.input.name, False)
            return True

        subscription = input_iface.subscribe_to_keyboard_events(keyboard, on_event)
        hud = make_hud()

    payload = payload_stats(raw)["payload_mean_kg"]
    print(f"[teleop] Phase {args.phase} | {args.ckpt} (iter {iteration}) | 하중 +{payload:.2f} kg", flush=True)
    print(f"[teleop] Isaac Sim 화면을 한 번 클릭한 뒤 조종하세요. {HELP}", flush=True)

    obs = env.reset()[0]["policy"]
    cam_yaw, step, last_log, note = None, 0, -1, ""
    tested: set[int] = set()
    try:
        while simulation_app.is_running():
            start = time.time()
            if args.self_test and self_test_events(step * raw.step_dt, tested, teleop):
                print("[teleop] 자동 점검 완료", flush=True)
                break
            if teleop.respawn:
                teleop.respawn = False
                obs = env.reset()[0]["policy"]
                cam_yaw, note = None, "respawned"
                print("[teleop] 다시 스폰", flush=True)
            with torch.no_grad():
                obs_dict, _, terminated, truncated, _ = env.step(actor(obs))
            obs = obs_dict["policy"]
            step += 1
            if bool(terminated[0]) or bool(truncated[0]):
                tm = raw.termination_manager
                names = [n for n in tm.active_terms if bool(tm.get_term(n)[0])]
                note, cam_yaw = "reset: " + ", ".join(names), None
                print(f"[teleop] 초기화: {', '.join(FAIL_NAMES.get(n, n) for n in names)} → 새 위치에서 다시 시작", flush=True)

            x, y, z = robot.data.root_pos_w[0].tolist()
            yaw = float(robot.data.heading_w[0])
            if teleop.follow and not args.headless:
                if cam_yaw is None:
                    cam_yaw = yaw
                cam_yaw += 0.05 * math.remainder(yaw - cam_yaw, math.tau)  # 부드럽게 뒤따름
                raw.sim.set_camera_view((x - 3.0 * math.cos(cam_yaw), y - 3.0 * math.sin(cam_yaw), z + 1.5), (x, y, z))

            if step % 10 == 0:
                cmd = teleop.command()
                v, w = robot.data.root_lin_vel_b[0].tolist(), float(robot.data.root_ang_vel_b[0, 2])
                text = (f"명령 vx {cmd[0]:+.2f} vy {cmd[1]:+.2f} wz {cmd[2]:+.2f} | 실제 vx {v[0]:+.2f} vy {v[1]:+.2f} wz {w:+.2f}"
                        f" | 위치 ({x:+.1f}, {y:+.1f}) | 속도 {teleop.scale:.0%}")
                if hud:
                    hud[1].text = (f"cmd  vx {cmd[0]:+.2f}  vy {cmd[1]:+.2f}  wz {cmd[2]:+.2f}   speed {teleop.scale:.0%}\n"
                                   f"real vx {v[0]:+.2f}  vy {v[1]:+.2f}  wz {w:+.2f}   pos ({x:+.1f}, {y:+.1f})\n{HUD_HELP}\n{note}")
                second = int(step * raw.step_dt)
                if second != last_log and (any(cmd) or args.self_test):
                    last_log = second
                    print(f"[teleop] {text}", flush=True)
            if not args.headless:
                time.sleep(max(0.0, raw.step_dt - (time.time() - start)))
    except KeyboardInterrupt:
        pass
    finally:
        if subscription is not None:
            input_iface.unsubscribe_to_keyboard_events(keyboard, subscription)
        env.close()


def main() -> None:
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser(description="커리큘럼 정책 키보드 조종")
    p.add_argument("--phase", type=int, choices=[1, 2, 3, 4, 5], default=5, help="지형 단계 (5: 산지 맵 + 장애물)")
    p.add_argument("--ckpt", type=Path, default=None, help="기본: checkpoints/curriculum_phase{phase}_best.pt")
    p.add_argument("--payload", type=float, default=None, help="추가 하중 kg 고정 (기본: 학습과 같은 2~4 kg 무작위)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--self_test", action="store_true", help="키 입력을 흉내 내 26초 점검 후 종료")
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    args.ckpt = (args.ckpt or RL_DIR / "checkpoints" / f"curriculum_phase{args.phase}_best.pt").expanduser().resolve()
    if not args.ckpt.is_file():
        p.error(f"체크포인트 없음: {args.ckpt}")
    simulation_app = AppLauncher(args).app
    try:
        run(args, simulation_app)
    except Exception:
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        os._exit(1)
    simulation_app.close()


if __name__ == "__main__":
    main()
