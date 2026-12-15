"""10×20 학습 체크포인트를 Isaac Sim에서 Spot 한 대로 관찰한다.
기본은 2116 평지 전진 재현이며 rough는 훈련 지형 6종을 순환한다.
접촉 종료 직전 부위와 힘을 출력한다. 단일 로봇 관찰은 공식 검증에 포함하지 않는다.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import configure, install_starts
from night import MAPS, network, validation
from trials import COMMANDS, DT, ROBOT, STEPS, read, sha
from train_blind_rough_flat import TASK
import vision_rough

WORLD = MAPS / "validation_2116"
ROOT = Path.home() / "fire_digger_rl_logs/rsl_rl/spot_vision_rough"
COLUMNS = (13, 16, 18, 8, 0, 4)


def select(args):
    if args.run is None:
        runs = sorted(ROOT.glob("*_train_*/run_status.json"), reverse=True)
        args.run = next((p.parent for p in runs if read(p)["phase"] == "completed"), None)
    if not args.run:
        raise FileNotFoundError("완료된 10×20 학습 폴더가 없습니다.")
    status = read(args.run / "run_status.json")
    if status["hashes"].get(str(ROBOT)) != sha(ROBOT):
        raise ValueError("학습 당시 로봇과 다릅니다.")
    args.robot, args.seed, args.num_envs = ROBOT, status["seed"], 1
    args.long_run = status.get("match_eval_contacts", False)
    step = args.step or status["final"]
    path = (args.run / f"model_{step-1}.pt").resolve(strict=True)
    print(f"[재생 모델] {path}", flush=True)
    return path


def contact(env, sensor_cfg, threshold):
    from isaaclab.envs.mdp import illegal_contact

    sensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_forces_w_history[0].norm(dim=-1).amax(dim=0)
    env.replay_forces = forces
    return illegal_contact(env, threshold=threshold, sensor_cfg=sensor_cfg)


def play(args, app, path):
    import gymnasium as gym
    import torch

    rough = args.mode == "rough"
    if rough:
        cfg = vision_rough.configure(args)
        cfg.curriculum.terrain_levels = None
        cfg.events.add_base_mass = None
        cfg.events.push_robot = None
        cfg.events.physics_material = None
        cfg.events.reset_base.params["pose_range"] = {}
        cfg.events.reset_robot_joints.params.update(position_range=(0., 0.), velocity_range=(0., 0.))
        cfg.commands.base_velocity.resampling_time_range = (30., 30.)
        cfg.commands.base_velocity.rel_standing_envs = 0.
        cfg.observations.policy.enable_corruption = False
        cases = COLUMNS
    else:
        cfg = configure(WORLD, args.device, 1, True)
        cases = [c for c in validation(WORLD) if c["kind"] == "F"]
    cfg.terminations.body_contact.func = contact
    cfg.viewer.origin_type = "asset_root"
    cfg.viewer.asset_name = "robot"
    cfg.viewer.eye = (-1.55, -2.1, .70)
    cfg.viewer.lookat = (0., 0., -.12)
    raw = gym.make(TASK, cfg=cfg)
    try:
        env = raw.unwrapped
        net = network(path, env.device)
        names = env.scene.sensors["contact_forces"].body_names
        if abs(env.step_dt - DT) > 1e-6:
            raise ValueError("제어 주기 오류")
        with torch.inference_mode():
            for case in cases:
                if not app.is_running():
                    return
                if rough:
                    terrain = env.scene.terrain
                    terrain.env_origins[0] = terrain.terrain_origins[args.level-1, case]
                    label = f"L{args.level} 열 {case+1}"
                else:
                    install_starts(env, [case])
                    label = case["case"]
                print(f"[관찰] {label}", flush=True)
                env.reset()
                cmd = env.command_manager.get_command("base_velocity")
                instructions = COMMANDS if not rough else [COMMANDS[0]] + [COMMANDS[1]] * 3
                for name, *target in instructions:
                    cmd[:] = cmd.new_tensor(target)
                    obs = env.observation_manager.compute()
                    print(f"[명령] {name}", flush=True)
                    for _ in range(STEPS):
                        if not app.is_running():
                            return
                        start = time.monotonic()
                        obs, _, terminated, truncated, _ = env.step(net(obs["policy"]))
                        if terminated.item() or truncated.item():
                            forces = zip(names, env.replay_forces.tolist())
                            hits = [f"{n} {f:.1f} N" for n, f in forces if f > 1 and not n.endswith("_foot")]
                            print("[종료] 발 제외 접촉", hits, flush=True)
                            break
                        time.sleep(max(0., DT / args.speed - (time.monotonic() - start)))
                    if terminated.item() or truncated.item():
                        break
    finally:
        raw.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["flat", "rough"], nargs="?", default="flat")
    parser.add_argument("--run", type=Path)
    parser.add_argument("--step", type=int)
    parser.add_argument("--level", type=int, choices=range(1, 11), default=2)
    parser.add_argument("--speed", type=float, default=.5)
    parser.add_argument("--check", action="store_true")
    if "--check" in sys.argv:
        args = parser.parse_args()
        import torch
        model = network(select(args), "cpu")
        with torch.no_grad():
            y = model(torch.zeros(1, 235))
            if y.shape != (1, 12) or not torch.isfinite(y).all():
                raise ValueError("모델 출력 오류")
        print("[CPU 확인] 평지", sum(c["kind"] == "F" for c in validation(WORLD)), "건, 험지", len(COLUMNS), "종")
    else:
        from isaaclab.app import AppLauncher
        AppLauncher.add_app_launcher_args(parser)
        args = parser.parse_args()
        if not 0 < args.speed <= 1:
            parser.error("재생 배속은 0 초과 1 이하여야 합니다.")
        path = select(args)
        app = AppLauncher(args).app
        try:
            play(args, app, path)
        finally:
            app.close()
