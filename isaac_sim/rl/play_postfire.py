"""PostFire 험지 Spot 학습 결과 재생·평가 + Isaac Sim 배포용 TorchScript 내보내기. 사람이 직접 실행한다.
체크포인트(model_*.pt)를 불러 Play 태스크(32 환경, 최종 명령 범위, 밀기 없음)에서 걷게 하고, 넘어짐 비율을 출력한다.
내보낸 <체크포인트 폴더>/exported/policy.pt 는 spot_policy.pt 와 같은 48차원 입력 → spot_goto.py 정책 경로만 바꾸면 됨.
실행: cd ~/IsaacLab && ./isaaclab.sh -p ~/rokey3_ws/Fire_Digger/isaac_sim/rl/play_postfire.py --checkpoint <model_*.pt>
"""

import argparse
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

RL_DIR = Path(__file__).resolve().parent

parser = argparse.ArgumentParser(description="Fire_Digger PostFire Spot 재생·평가")
parser.add_argument("--checkpoint", type=str, required=True, help="rsl_rl 체크포인트 model_*.pt 경로")
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--steps", type=int, default=3000, help="재생 스텝 수 (50 Hz → 3000 = 60 s)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, export_policy_as_jit  # noqa: E402

import isaaclab_tasks  # noqa: E402, F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

sys.path.insert(0, str(RL_DIR))
from fire_digger_rl import TASK_PLAY  # noqa: E402


def main():
    env_cfg = parse_env_cfg(TASK_PLAY, device=args_cli.device, num_envs=args_cli.num_envs)
    agent_cfg = load_cfg_from_registry(TASK_PLAY, "rsl_rl_cfg_entry_point")
    if args_cli.device is not None:
        agent_cfg.device = args_cli.device

    env = gym.make(TASK_PLAY, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args_cli.checkpoint)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    export_dir = os.path.join(os.path.dirname(os.path.abspath(args_cli.checkpoint)), "exported")
    policy_nn = runner.alg.policy
    normalizer = getattr(policy_nn, "actor_obs_normalizer", None)
    export_policy_as_jit(policy_nn, normalizer=normalizer, path=export_dir, filename="policy.pt")
    print(f"[INFO] TorchScript 내보냄: {export_dir}/policy.pt")

    base = env.unwrapped
    obs = env.get_observations()
    falls = timeouts = 0
    for _ in range(args_cli.steps):
        if not simulation_app.is_running():
            break
        with torch.inference_mode():
            actions = policy(obs)
            obs, _, dones, extras = env.step(actions)
        if dones.any():
            tout = extras.get("time_outs", torch.zeros_like(dones)).bool()
            timeouts += int((dones.bool() & tout).sum())
            falls += int((dones.bool() & ~tout).sum())
    total = falls + timeouts
    print(f"[평가] 에피소드 종료 {total} (넘어짐·충돌 {falls}, 시간초과·맵밖 {timeouts}), 환경 {base.num_envs}개")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
