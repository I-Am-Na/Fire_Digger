"""ANYmal-C 험지 설정을 참고한 PostFire Spot 비교 학습 환경이다.
SpotPostFireEnvCfg를 상속해 기존 로봇·관측·지형과 같은 조건에서 학습한다.
보행 패턴, 몸통 기울기, 몸통과 다리의 접촉 처리만 실험에서 바꾼다.
"""

from isaaclab.envs import mdp
from isaaclab.managers import RewardTermCfg as RewardTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab_tasks.manager_based.locomotion.velocity.config.spot.flat_env_cfg import SpotRewardsCfg

from .postfire_env_cfg import SpotPostFireEnvCfg


@configclass
class SpotPostFireAnymalCRewardsCfg(SpotRewardsCfg):
    # ANYmal-C의 undesired_contacts 방식을 기존 Spot 종료 조건의 다리 링크에 적용한다.
    leg_contact = RewardTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*leg"), "threshold": 1.0},
    )


@configclass
class SpotPostFireAnymalCEnvCfg(SpotPostFireEnvCfg):
    rewards: SpotPostFireAnymalCRewardsCfg = SpotPostFireAnymalCRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.terminations.body_contact.params["sensor_cfg"].body_names = "body"
        self.rewards.base_orientation.weight = 0.0
        self.rewards.gait.weight = 5.0
