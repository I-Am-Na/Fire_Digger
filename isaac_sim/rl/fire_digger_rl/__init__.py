"""fire_digger_rl: Fire_Digger 험지 보행 RL 태스크 gym 등록 (Isaac Lab 2.3, rsl_rl).
FireDigger-Velocity-PostFire-Spot-v0 (학습) / -Play-v0 (평가). 설정은 postfire_env_cfg.py, PPO 는 agents/.
isaac_sim/rl/train_postfire.py · play_postfire.py 가 AppLauncher 실행 뒤 이 패키지를 import 한다.
"""

import gymnasium as gym

from . import agents

TASK = "FireDigger-Velocity-PostFire-Spot-v0"
TASK_PLAY = "FireDigger-Velocity-PostFire-Spot-Play-v0"

gym.register(
    id=TASK,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.postfire_env_cfg:SpotPostFireEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:SpotPostFirePPORunnerCfg",
    },
)

gym.register(
    id=TASK_PLAY,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.postfire_env_cfg:SpotPostFireEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:SpotPostFirePPORunnerCfg",
    },
)
