"""Spot PostFire MuJoCo 학습의 명령행과 정지마찰 기준 실험 조건을 정의한다.
vec_env의 spawn 작업자에는 PyTorch를 로드하지 않는다.
주 프로세스에서만 train_ppo로 RSL-RL 학습과 내보내기를 시작한다.
"""

import argparse
from datetime import datetime
import math
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENV_DEFAULTS = dict(seed=42, reward_profile="spot", linear_tracking_std=None, yaw_tracking_std=None, map_exit="timeout",
                    friction="static", friction_range=None, mass_range=[-2.5, 2.5],
                    reward_weight={}, contact_grace=False, split_curriculum=False,
                    spawn_height=.55, curriculum="iter")


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run_name", default=datetime.now().strftime("ppo_%Y%m%d_%H%M%S_%f"))
    p.add_argument("--log_root", type=Path, default=HERE / "results")
    p.add_argument("--max_iterations", type=int, default=3000, help="예열 포함 이번 실행 반복 수")
    p.add_argument("--critic_warmup", type=int, default=100)
    p.add_argument("--learning_rate", type=float, help="초기 학습률 또는 재개 시 덮어쓸 학습률 (기본 3e-4)")
    p.add_argument("--save_interval", type=int, default=100)
    p.add_argument("--resume", type=Path, help="model_*.pt에서 다음 반복부터 재개")
    p.add_argument("--num_envs", type=int, help="기본 8, 재개 시 기존 환경 수")
    p.add_argument("--workers", type=int, help="기본 최대 4, 환경 수 이하")
    p.add_argument("--seed", type=int)
    p.add_argument("--reward_profile", choices=["spot", "tracking", "rough"])
    p.add_argument("--linear_tracking_std", type=float, help="선속도 추종 오차 척도 (m/s), 프로필 기본값을 덮어쓴다")
    p.add_argument("--yaw_tracking_std", type=float)
    p.add_argument("--map_exit", choices=["timeout", "failure"])
    p.add_argument("--friction", choices=["dynamic", "static"],
                   help="생략 시 새 학습은 static, 재개는 체크포인트의 마찰 모드 유지")
    p.add_argument("--friction_range", type=float, nargs=2, metavar=("LO", "HI"), help="유효 지면 마찰계수")
    p.add_argument("--mass_range", type=float, nargs=2, metavar=("LO", "HI"), help="몸통 질량 편차 kg")
    p.add_argument("--reward_weight", action="append", metavar="NAME=VALUE")
    p.add_argument("--curriculum", choices=["iter", "samples"])
    p.add_argument("--contact_grace", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--split_curriculum", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--spawn_height", type=float, help="최고 지면 위 여유 m (기본 0.55)")
    args = p.parse_args(argv)
    if args.max_iterations < 1 or args.critic_warmup < 0 or args.save_interval < 1:
        p.error("반복 수와 저장 주기는 양수, 예열은 0 이상이어야 합니다.")
    if args.seed is not None and not 0 <= args.seed < 2**32:
        p.error("seed는 0~2^32-1 범위입니다.")
    for val in (args.num_envs, args.workers, args.linear_tracking_std, args.yaw_tracking_std,
                args.spawn_height, args.learning_rate):
        if val is not None and (not math.isfinite(val) or val <= 0):
            p.error("환경 수, 작업자 수, 선속도·회전 std, 출발 높이, 학습률은 양의 유한값이어야 합니다.")
    for bounds in (args.friction_range, args.mass_range):
        if bounds and (not all(map(math.isfinite, bounds)) or bounds[0] > bounds[1]):
            p.error("유한한 하한과 상한을 순서대로 지정하세요.")
    if args.friction_range and args.friction_range[0] < 0:
        p.error("마찰계수는 음수일 수 없습니다.")
    if args.reward_weight:
        from rewards import WEIGHTS
        overrides = {}
        for item in args.reward_weight:
            key, _, raw = item.partition("=")
            try:
                value = float(raw)
            except ValueError:
                p.error(f"NAME=VALUE 형식이 필요합니다. {item}")
            if key not in WEIGHTS or key in overrides or not math.isfinite(value):
                p.error(f"중복 또는 잘못된 보상 항목 {item}")
            overrides[key] = value
        args.reward_weight = overrides
    return args


def configure(args, checkpoint):
    from vec_env import environment_config
    saved = checkpoint.get("options", {})
    options = {}
    for key, fallback in ENV_DEFAULTS.items():
        value = getattr(args, key)
        options[key] = saved.get(key, fallback) if value is None else value
    if args.reward_weight:
        options["reward_weight"] = {**saved.get("reward_weight", {}), **args.reward_weight}
    args.num_envs = args.num_envs or checkpoint.get("num_envs", 8)
    args.workers = args.workers or min(4, args.num_envs)
    if args.workers > args.num_envs:
        raise ValueError("작업자 수는 환경 수 이하여야 합니다.")
    return options, environment_config(options)


if __name__ == "__main__":
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[variable] = "1"
    arguments = parse()
    from train_ppo import train
    train(arguments, configure)
