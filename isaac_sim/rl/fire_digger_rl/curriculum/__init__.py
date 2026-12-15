"""평지→경사→혼합→실제맵 커리큘럼 태스크 gym 등록 (Spot+팔·갈퀴, 2~4 kg 하중, spot_vision 235D).
태스크 ID 와 단계 이름은 PHASE_META 한 곳에서 관리하며 scripts/curriculum_train.py 가 사용한다.
"""

try:
    import gymnasium as gym
except ImportError:  # Isaac Lab 없는 CPU 환경 호환
    gym = None

PHASE_META = {
    1: ("FireDigger-Curriculum-Flat-v0", "SpotCurriculumFlatEnvCfg", "평지"),
    2: ("FireDigger-Curriculum-Slope-v0", "SpotCurriculumSlopeEnvCfg", "경사 0~25°"),
    3: ("FireDigger-Curriculum-Mixed-v0", "SpotCurriculumMixedEnvCfg", "혼합 지형"),
    4: ("FireDigger-Curriculum-RealMap-v0", "SpotCurriculumRealEnvCfg", "실제 산불 맵 지형"),
}

if gym is not None:
    for _task, _cls, _ in PHASE_META.values():
        gym.register(
            id=_task,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={"env_cfg_entry_point": f"{__name__}.env_cfg:{_cls}"},
        )
