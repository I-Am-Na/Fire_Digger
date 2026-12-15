"""PC A에서 MuJoCo 학습으로 내보낸 TorchScript를 Isaac Lab 고정 시나리오로 평가한다.
spot_evaluation의 reset·rollout과 spot_report를 재사용해 선택한 원본과 후보를 한 폴더에 저장한다.
Isaac Lab 2.3.2 환경에서 사람이 실행하며 기존 체크포인트와 원본 정책은 변경하지 않는다.
"""

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

RL_DIR = Path(__file__).resolve().parents[1] / "rl"


def evaluate_jit(args, app):
    # Isaac 및 Torch 모듈은 AppLauncher 실행 뒤 가져온다.
    import gymnasium as gym
    import torch
    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils import parse_env_cfg
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    sys.path.insert(0, str(RL_DIR))
    from fire_digger_rl import TASK_PLAY
    from fire_digger_rl.postfire_env_cfg import WORLD_DIR
    from spot_evaluation import measured_timeout, prepare_trials, reset_trial, rollout, scenarios
    from spot_report import save_report

    points = json.loads((Path(WORLD_DIR) / "spawn_points.json").read_text())["points"]
    cases = scenarios(points, args.trials, args.seed)
    cfg = parse_env_cfg(TASK_PLAY, device=args.device, num_envs=len(cases))
    cfg.seed = args.seed
    cfg.episode_length_s = 20.
    cfg.events.reset_base.func = reset_trial
    cfg.events.reset_base.params = {}
    cfg.terminations.time_out.func = measured_timeout
    cfg.commands.base_velocity.resampling_time_range = (25., 25.)
    cfg.commands.base_velocity.rel_standing_envs = 0.
    cfg.commands.base_velocity.debug_vis = False
    models = {args.step: args.policy.resolve()}
    if args.baseline:
        models = {0: args.baseline.resolve(), **models}
    records = []
    raw = gym.make(TASK_PLAY, cfg=cfg)
    try:
        base = raw.unwrapped
        prepare_trials(base, cases, WORLD_DIR)
        env = RslRlVecEnvWrapper(raw, clip_actions=None)
        for step, path in models.items():
            actor = torch.jit.load(str(path), map_location=base.device).eval()
            commands = prepare_trials(base, cases, WORLD_DIR)
            rows, _ = rollout(env, lambda obs: actor(obs["policy"]), cases, commands, step, args.seed, app)
            records.extend(rows)
        out = args.out / "evaluation" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out.mkdir(parents=True)
        save_report(out, args.out, records, args.seed, models)
        print(out.resolve())
    finally:
        raw.close()


if __name__ == "__main__":
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--step", type=int, required=True, help="후보의 실제 누적 반복 수")
    parser.add_argument("--baseline", type=Path, help="원본 spot_policy.pt도 0회로 함께 평가")
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--seed", type=int, default=116)
    parser.add_argument("--out", type=Path, required=True)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.step <= 0 or args.trials <= 0:
        parser.error("누적 반복 수와 구간당 평가 횟수는 양수여야 합니다.")
    if not args.policy.is_file() or (args.baseline and not args.baseline.is_file()):
        parser.error("TorchScript 파일 경로를 확인하세요.")
    launcher = AppLauncher(args)
    try:
        evaluate_jit(args, launcher.app)
    finally:
        launcher.app.close()
