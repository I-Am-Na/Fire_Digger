"""Spot 로봇과 환경 사이의 법선력을 13개 논리 링크별로 합산한다.
PolicyIO의 물리 콜백과 evaluate.py에서 LinkContacts를 사용한다.
정책 주기마다 공통 종료와 다리 접촉 유예 진단을 독립적으로 판정한다.
"""

from collections import deque
from dataclasses import dataclass
import math

import mujoco
import numpy as np

LEGS = ("fl", "fr", "hl", "hr")
LINKS = ("body", *(f"{leg}_{part}" for part in ("uleg", "lleg", "foot") for leg in LEGS))
FOOT0 = LINKS.index("fl_foot")
CONTACT_N = 1.0
CONTACT_HISTORY = 3
STEP_S = 0.02
EPISODE_STEPS = 1000
WINDOW_STEPS = math.ceil(1.0 / STEP_S)
HOLD_STEPS = math.ceil(0.3 / STEP_S)


class LinkContacts:
    """update의 반환 배열은 다음 물리 스텝에서 재사용한다. 보관할 때 복사한다."""

    def __init__(self, model):
        root = model.body("body").id
        self.link_of = np.full(model.ngeom, -1)
        for g in range(model.ngeom):
            if model.body_rootid[model.geom_bodyid[g]] != root:
                continue
            if not (model.geom_contype[g] or model.geom_conaffinity[g]):
                continue
            name = model.geom(g).name
            part, _, index = name.rpartition("_")
            if part == "rake":
                part = "body"
            if part not in LINKS or not index.isdecimal():
                raise ValueError(f"분류하지 못한 로봇 충돌 geom {g}: {name!r}")
            self.link_of[g] = LINKS.index(part)
        self.force = np.zeros((len(LINKS), 3))
        self._wrench = np.empty(6)
        self._history = np.zeros((CONTACT_HISTORY, len(LINKS)))
        self.reset()

    def reset(self):
        self.force.fill(0)
        self._history.fill(0)
        self._index = 0
        self.first_contact_link = None

    def update(self, model, data):
        """mj_step 직후 호출. 접촉 좌표계의 +법선은 geom1에서 geom2를 향한다."""
        self.force.fill(0)
        for i in range(data.ncon):
            g1, g2 = data.contact.geom[i]
            a, b = self.link_of[g1], self.link_of[g2]
            if (a < 0) == (b < 0):
                continue
            mujoco.mj_contactForce(model, data, i, self._wrench)
            normal = data.contact.frame[i, :3] * self._wrench[0]
            if b >= 0:
                self.force[b] += normal
            else:
                self.force[a] -= normal
        norms = np.linalg.norm(self.force, axis=1)
        self._history[self._index] = norms
        self._index = (self._index + 1) % CONTACT_HISTORY
        if self.first_contact_link is None and (norms[:FOOT0] > CONTACT_N).any():
            self.first_contact_link = LINKS[int(np.argmax(norms[:FOOT0]))]
        return self.force

    @property
    def peak(self):
        """최근 물리 3스텝의 링크별 합력 크기 최댓값(N)."""
        return self._history.max(axis=0)


@dataclass(frozen=True)
class Decision:
    reason: str | None
    stop_step: int | None
    diagnostic: str | None
    first_leg_step: int | None
    recovered: bool | None


class ContactJudge:
    """정책 스텝 번호는 1부터 센다. 공통 종료 이후에도 진단 종료까지 호출할 수 있다."""

    def __init__(self, *, flat=False):
        self.flat = flat
        self.reset()

    def reset(self):
        self.tick = 0
        self.reason = self.stop_step = self.first_leg_step = None
        self.diagnostic = self.recovered = None
        self._stable = deque(maxlen=HOLD_STEPS)

    def step(self, peak, xyz, tilt_deg) -> Decision:
        """spot_terrain_evaluation.py의 유예 관찰 창을 공통 종료와 병행한다."""
        if self.diagnostic is not None:
            raise RuntimeError("진단이 끝났습니다. 새 시행 전에 reset()을 호출하세요.")
        self.tick += 1
        hit = np.asarray(peak)[:FOOT0] > CONTACT_N
        x, y, z = xyz
        fell = z < -3.59
        outside = not self.flat and max(abs(x), abs(y)) > 9.4
        timeout = self.tick >= EPISODE_STEPS
        if self.reason is None:
            if fell:
                self.reason = "fell_through"
            elif hit.any():
                self.reason = "body_contact"
            elif outside:
                self.reason = "terrain_out_of_bounds"
            elif timeout:
                self.reason = "time_out"
            if self.reason:
                self.stop_step = self.tick

        if self.first_leg_step is None and hit[1:].any():
            self.first_leg_step = self.tick
        self._stable.append(not hit.any() and float(tilt_deg) <= 30.0)
        if fell or hit[0] or outside:
            if fell:
                self.diagnostic = "fell_through"
            elif hit[0]:
                self.diagnostic = "body_contact"
            else:
                self.diagnostic = "terrain_out_of_bounds"
            if self.first_leg_step is not None or hit[0]:
                self.recovered = False
        elif self.first_leg_step is not None and self.tick - self.first_leg_step >= WINDOW_STEPS:
            self.diagnostic = "window_complete"
            self.recovered = all(self._stable)
        elif timeout:
            self.diagnostic = "window_truncated" if self.first_leg_step is not None else "no_contact"
        return Decision(self.reason, self.stop_step, self.diagnostic, self.first_leg_step, self.recovered)
