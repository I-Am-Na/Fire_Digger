"""fire_digger_rl: Fire_Digger 험지 보행 RL 태스크 gym 등록 (Isaac Lab 2.3, rsl_rl).
FireDigger-Velocity-PostFire-Spot-v0 (학습) / -Play-v0 (평가). 설정은 postfire_env_cfg.py, PPO 는 agents/.
isaac_sim/rl/train_postfire.py · play_postfire.py 가 AppLauncher 실행 뒤 이 패키지를 import 한다.
"""

try:
    import gymnasium as gym
except ImportError:  # Isaac Lab/gymnasium 없는 CPU 검증·배포 환경 호환
    gym = None

from . import agents
from . import curriculum  # noqa: F401  평지→경사→혼합→실제맵 커리큘럼 태스크 등록
from .mountain import (
    TASK_HIGH_NAV,
    TASK_LEVEL7_EVAL,
    TASK_PHASE1,
    TASK_PHASE2,
    TASK_PHASE3,
    TASK_REAL_POSTFIRE_EVAL,
)

TASK = "FireDigger-Velocity-PostFire-Spot-v0"
TASK_PLAY = "FireDigger-Velocity-PostFire-Spot-Play-v0"

if gym is not None:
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

    # ── 산지 계층적 RL 태스크 (Spot + 접힌 팔/갈퀴, Phase 1~5) ──
    for _tid, _entry in (
        (TASK_PHASE1, f"{__name__}.mountain.low_level_env_cfg:SpotMountainPhase1EnvCfg"),
        (TASK_PHASE2, f"{__name__}.mountain.low_level_env_cfg:SpotMountainPhase2EnvCfg"),
        (TASK_PHASE3, f"{__name__}.mountain.low_level_env_cfg:SpotMountainPhase3EnvCfg"),
        (TASK_LEVEL7_EVAL, f"{__name__}.mountain.low_level_env_cfg:SpotMountainLevel7EvalEnvCfg"),
        (TASK_REAL_POSTFIRE_EVAL, f"{__name__}.mountain.low_level_env_cfg:SpotMountainRealPostFireEvalEnvCfg"),
        (TASK_HIGH_NAV, f"{__name__}.mountain.high_level_nav_cfg:SpotMountainHighLevelEnvCfg"),
        ("FireDigger-SpotVision-Phase1-v0", f"{__name__}.spot_vision_env_cfg:SpotVisionPhase1EnvCfg"),
        ("FireDigger-SpotVision-Phase2-v0", f"{__name__}.spot_vision_env_cfg:SpotVisionPhase2EnvCfg"),
    ):
        gym.register(
            id=_tid,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={"env_cfg_entry_point": _entry},
        )
