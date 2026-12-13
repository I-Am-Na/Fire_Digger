"""Spot TorchScript 정책의 48차원 관측과 다리 12축 제어를 MuJoCo에 연결한다.
robot.py의 home 자세와 관절·모터 이름을 기준으로 환경별 지연 PD를 계산한다.
evaluate.py는 reset으로 초기 조건을 지정하고 step의 물리 스텝 콜백에서 접촉을 수집한다.
vec_env.py는 policy_path=None으로 Torch 없이 외부 actor의 행동만 실행한다.
"""

from collections.abc import Callable
from pathlib import Path

import mujoco
import numpy as np
from numpy.typing import ArrayLike

POLICY_PATH = Path(__file__).resolve().parent / ".assets" / "spot_policy.pt"
JOINT_NAMES = tuple(f"{leg}_{axis}" for axis in ("hx", "hy", "kn") for leg in ("fl", "fr", "hl", "hr"))
DECIMATION = 10
MAX_DELAY = 4
Substep = Callable[[mujoco.MjModel, mujoco.MjData], None]


def _vector(values, size, name):
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f"{name}: 유한한 값 {size}개가 필요합니다.")
    return array


def knee_limit(angle_rad: ArrayLike) -> np.ndarray:
    """현재 무릎 각도에 따른 최대 토크(N·m). 표 바깥에서는 끝값을 유지한다."""
    return np.interp(angle_rad, KNEE_TABLE[:, 0], KNEE_TABLE[:, 1])


class PolicyIO:
    """인스턴스 한 개가 환경 한 대의 MjData와 정책 입력 이력을 소유한다."""

    def __init__(self, model: mujoco.MjModel, policy_path: Path | None = POLICY_PATH, *,
                 rng: np.random.Generator | None = None):
        if not np.isclose(model.opt.timestep, 0.002):
            raise ValueError("Spot 정책은 물리 주기 0.002초를 사용합니다.")
        self.model = model
        self.data = mujoco.MjData(model)
        self.rng = rng if rng is not None else np.random.default_rng()
        self._body = model.body("body").id
        root = model.joint("freejoint")
        self._pose = slice(root.qposadr[0], root.qposadr[0] + 7)
        self._velocity = slice(root.dofadr[0], root.dofadr[0] + 6)
        self._home = model.key("home").id

        joints = np.array([model.joint(name).id for name in JOINT_NAMES])
        self.qpos_ids = model.jnt_qposadr[joints]
        self.dof_ids = model.jnt_dofadr[joints]
        self.motor_ids = np.array([model.actuator(name).id for name in JOINT_NAMES])
        if not np.array_equal(model.actuator_trnid[self.motor_ids, 0], joints):
            raise ValueError("정책 관절과 모터의 연결이 다릅니다.")
        self.q0 = model.key_qpos[self._home, self.qpos_ids].copy()
        self.a_prev = np.zeros(12, dtype=np.float32)
        self._targets = np.empty((MAX_DELAY + 1, 12))
        self.policy = None
        if policy_path is not None:
            import torch
            self.policy = torch.jit.load(str(policy_path), map_location="cpu").eval()
        self.reset(delays=(0, 0))

    def reset(self, *, delays: tuple[int, int] | None = None, q: ArrayLike | None = None,
              dq: ArrayLike | None = None, root_pose: ArrayLike | None = None) -> None:
        """지연은 (hip, knee) 물리 스텝 수, q와 dq는 정책 순서의 절대값이다."""
        if delays is None:
            delays = self.rng.integers(0, MAX_DELAY + 1, size=2)
        lag = np.asarray(delays)
        if lag.shape != (2,) or lag.dtype.kind not in "iu" or np.any((lag < 0) | (lag > MAX_DELAY)):
            raise ValueError("delays는 0~4 범위의 정수 (hip, knee)입니다.")
        # 호출자가 현재 data의 뷰를 넘겨도 mj_resetDataKeyframe 이전 값을 쓴다.
        if q is not None:
            q = _vector(q, 12, "q").copy()
        if dq is not None:
            dq = _vector(dq, 12, "dq").copy()
        if root_pose is not None:
            root_pose = _vector(root_pose, 7, "root_pose").copy()
            norm = np.linalg.norm(root_pose[3:])
            if not np.isfinite(norm) or norm == 0:
                raise ValueError("root_pose의 쿼터니언이 유효하지 않습니다.")
            root_pose[3:] /= norm

        mujoco.mj_resetDataKeyframe(self.model, self.data, self._home)
        if root_pose is not None:
            self.data.qpos[self._pose] = root_pose
        if q is not None:
            self.data.qpos[self.qpos_ids] = q
        if dq is not None:
            self.data.qvel[self.dof_ids] = dq
        self.delays = (int(lag[0]), int(lag[1]))
        self.a_prev.fill(0)
        self._cursor = None
        mujoco.mj_forward(self.model, self.data)

    def observe(self, command: ArrayLike) -> np.ndarray:
        """현재 상태를 float32[1,48]로 반환한다. 명령은 몸통 기준 (vx, vy, wz)."""
        obs = np.empty(48, dtype=np.float32)
        rotation = self.data.xmat[self._body].reshape(3, 3)
        velocity = self.data.qvel[self._velocity]
        # 자유 관절의 선속도는 world 기준 원점 속도, 각속도는 몸통 기준이다.
        obs[:3] = rotation.T @ velocity[:3] + np.cross(velocity[3:], self.model.body_ipos[self._body])
        obs[3:6] = velocity[3:]
        obs[6:9] = -rotation[2]
        obs[9:12] = _vector(command, 3, "command")
        obs[12:24] = self.data.qpos[self.qpos_ids] - self.q0
        obs[24:36] = self.data.qvel[self.dof_ids]
        obs[36:] = self.a_prev
        return obs[None, :]

    def infer(self, obs: np.ndarray) -> np.ndarray:
        """이력을 갱신하지 않고 TorchScript 원출력 [1,12]를 얻는다."""
        if self.policy is None:
            raise RuntimeError("외부 actor 모드에서는 observe와 advance를 사용하세요.")
        import torch
        with torch.inference_mode():
            action = self.policy(torch.from_numpy(obs)).numpy()
        if action.shape != (1, 12) or not np.isfinite(action).all():
            raise ValueError("정책 출력은 유한한 [1,12] 배열이어야 합니다.")
        return action

    def target_angles(self, action: ArrayLike) -> np.ndarray:
        return self.q0 + 0.2 * _vector(action, 12, "action")

    def apply_pd(self, target: np.ndarray) -> None:
        """물리 한 스텝의 목표를 지연 버퍼에 넣고 모터 토크를 설정한다."""
        if self._cursor is None:
            self._targets[:] = target
            self._cursor = 0
        self._targets[self._cursor] = target
        hip_delay, knee_delay = self.delays
        delayed = self._targets[self._cursor - hip_delay].copy()
        delayed[8:] = self._targets[self._cursor - knee_delay, 8:]
        self._cursor = (self._cursor + 1) % len(self._targets)

        q = self.data.qpos[self.qpos_ids]
        dq = self.data.qvel[self.dof_ids]
        torque = 60.0 * (delayed - q) - 1.5 * dq
        torque[:8] = np.clip(torque[:8], -45.0, 45.0)
        limit = knee_limit(q[8:])
        torque[8:] = np.clip(torque[8:], -limit, limit)
        self.data.ctrl[self.motor_ids] = torque

    def advance(self, action: ArrayLike, *, on_substep: Substep | None = None) -> None:
        """지정한 원행동 하나로 물리 10스텝을 진행한다. 기립 검사에서도 같은 경로를 쓴다."""
        target = self.target_angles(action)
        self.a_prev[:] = action
        for _ in range(DECIMATION):
            self.apply_pd(target)
            mujoco.mj_step(self.model, self.data)
            if on_substep is not None:
                on_substep(self.model, self.data)
        # mj_step 직후의 xmat 등은 적분 전 기준이다. 다음 관측 전에 갱신한다.
        mujoco.mj_forward(self.model, self.data)

    def step(self, command: ArrayLike, *, on_substep: Substep | None = None) -> np.ndarray:
        """정책 1회와 물리 10스텝을 실행하고 갱신된 관측 [1,48]을 반환한다."""
        action = self.infer(self.observe(command))
        self.advance(action[0], on_substep=on_substep)
        return self.observe(command)


# Isaac Lab v2.3.2, isaaclab_assets/robots/spot.py:20–122의 실측 각도(rad)와 토크(N·m).
# Boston Dynamics AI Institute 데이터. 배포 spot_env.yaml에는 이 표가 비어 있다.
# Copyright (c) 2022-2026, The Isaac Lab Project Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
KNEE_TABLE = np.array([
    (-2.792900, 37.165077),
    (-2.767442, 39.435162),
    (-2.741984, 41.690054),
    (-2.716526, 43.928996),
    (-2.691068, 46.151304),
    (-2.665610, 48.356134),
    (-2.640152, 50.542751),
    (-2.614694, 52.710331),
    (-2.589236, 54.858078),
    (-2.563778, 56.985128),
    (-2.538320, 59.090595),
    (-2.512862, 61.173609),
    (-2.487404, 63.233231),
    (-2.461946, 65.268557),
    (-2.436488, 67.278557),
    (-2.411030, 69.262310),
    (-2.385572, 71.218735),
    (-2.360114, 73.146824),
    (-2.334656, 75.045502),
    (-2.309198, 76.913641),
    (-2.283740, 78.750154),
    (-2.258282, 80.553881),
    (-2.232824, 82.323664),
    (-2.207366, 84.058290),
    (-2.181908, 85.756542),
    (-2.156450, 87.417200),
    (-2.130992, 89.038971),
    (-2.105534, 90.620607),
    (-2.080076, 92.160793),
    (-2.054618, 93.658218),
    (-2.029160, 95.111538),
    (-2.003702, 96.519402),
    (-1.978244, 97.880505),
    (-1.952786, 99.193417),
    (-1.927328, 100.456764),
    (-1.901870, 101.669186),
    (-1.876412, 102.829296),
    (-1.850954, 103.935677),
    (-1.825496, 104.986988),
    (-1.800038, 105.981812),
    (-1.774580, 106.918785),
    (-1.749122, 107.796478),
    (-1.723664, 108.613632),
    (-1.698206, 109.368851),
    (-1.672748, 110.060806),
    (-1.647290, 110.688194),
    (-1.621832, 111.249767),
    (-1.596374, 111.744221),
    (-1.570916, 112.170376),
    (-1.545458, 112.526997),
    (-1.520000, 112.812984),
    (-1.494542, 113.027172),
    (-1.469084, 113.168530),
    (-1.443626, 113.236015),
    (-1.418168, 113.228657),
    (-1.392710, 113.145515),
    (-1.367252, 112.985744),
    (-1.341794, 112.748531),
    (-1.316336, 112.433109),
    (-1.290878, 112.038826),
    (-1.265420, 111.565041),
    (-1.239962, 111.011215),
    (-1.214504, 110.376869),
    (-1.189046, 109.661613),
    (-1.163588, 108.865128),
    (-1.138130, 107.987183),
    (-1.112672, 107.027561),
    (-1.087214, 105.986229),
    (-1.061756, 104.863220),
    (-1.036298, 103.658581),
    (-1.010840, 102.372505),
    (-0.985382, 101.005291),
    (-0.959924, 99.557270),
    (-0.934466, 98.028923),
    (-0.909008, 96.420799),
    (-0.883550, 94.733540),
    (-0.858092, 92.967882),
    (-0.832634, 91.124662),
    (-0.807176, 89.204767),
    (-0.781718, 87.209255),
    (-0.756260, 85.139231),
    (-0.730802, 82.995924),
    (-0.705344, 80.780594),
    (-0.679886, 78.494694),
    (-0.654428, 76.139643),
    (-0.628970, 73.717049),
    (-0.603512, 71.228605),
    (-0.578054, 68.676006),
    (-0.552596, 66.061146),
    (-0.527138, 63.385900),
    (-0.501680, 60.652325),
    (-0.476222, 57.862421),
    (-0.450764, 55.018473),
    (-0.425306, 52.122648),
    (-0.399848, 49.177254),
    (-0.374390, 46.184715),
    (-0.348932, 43.147428),
    (-0.323474, 40.067954),
    (-0.298016, 36.948864),
    (-0.272558, 33.792821),
    (-0.247100, 30.602500),
])
