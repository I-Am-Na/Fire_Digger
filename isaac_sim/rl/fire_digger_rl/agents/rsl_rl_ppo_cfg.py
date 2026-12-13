"""PostFire 험지 Spot 파인튜닝 rsl_rl PPO 설정.
신경망 크기는 Isaac Lab SpotFlatPPORunnerCfg 와 같게 둔다 ([512, 256, 128] elu) → spot_policy.pt actor 가중치 이식 가능.
파인튜닝이라 탐색 노이즈·학습률을 낮춘다. num_steps_per_env 는 postfire_env_cfg.STEPS_PER_ITERATION 과 같아야 한다.
"""

from isaaclab.utils import configclass

from isaaclab_tasks.manager_based.locomotion.velocity.config.spot.agents.rsl_rl_ppo_cfg import SpotFlatPPORunnerCfg


@configclass
class SpotPostFirePPORunnerCfg(SpotFlatPPORunnerCfg):
    def __post_init__(self):
        if hasattr(super(), "__post_init__"):
            super().__post_init__()
        self.num_steps_per_env = 24
        self.max_iterations = 3000
        self.save_interval = 100
        self.experiment_name = "spot_postfire"
        # 파인튜닝: 처음부터 큰 노이즈를 주면 이식한 걸음새가 무너짐
        self.policy.init_noise_std = 0.3
        self.algorithm.learning_rate = 3.0e-4
        self.algorithm.entropy_coef = 0.001
