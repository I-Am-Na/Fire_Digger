"""spray_controller 상태 흐름 단위 시험 (Isaac 불필요).
연동: spray_controller.py. 실행: python3 -m pytest isaac_sim/test_spray_controller.py
"""
import numpy as np

import spray_controller as sc
from water_spray import NozzleAim


class FakeSpray:
    def __init__(self):
        self.target, self.on = None, False

    def start(self, target):
        self.target, self.on = target, True

    def stop(self):
        self.on = False

    def clear(self):
        self.target, self.on = None, False

    def update(self, dt, origin, direction):
        if not self.on:
            self.target = None


class FakeBridge:
    def __init__(self, stow):
        self.arm_cur = stow.copy()

    def _arm_pose(self):
        return np.array([0.0, 0.0, 0.55]), np.eye(3), 0.0

    def _apply_arm_angles(self):
        pass


def make():
    # 실제 Spot 팔과 비슷한 치수
    aim = NozzleAim([(0.29, 0, 0.19), (0, 0, 0), (0.34, 0, 0), (0.04, 0, 0), (0.36, 0, 0), (0, 0, 0)],
                    ["Z", "Y", "Y", "X", "Y", "X"], (0.15, 0.0, 0.05), (1.0, 0.0, 0.0))
    stow = np.radians([0.0, -160.0, 167.0, 0.0, -7.0, 0.0, 0.0]).astype(np.float32)
    ready = np.radians([sc.READY_DEG[k] for k in ("sh0", "sh1", "el0", "el1", "wr0", "wr1", "f1x")])
    sent = []
    spray = FakeSpray()
    return sc.SprayController(aim, spray, stow, ready, sent.append), FakeBridge(stow), sent


def run(ctl, bridge, seconds, dt=0.02):
    for _ in range(int(seconds / dt)):
        ctl.step(bridge, dt)


def start(ctl, target, arm_state="STOWED", request_id="r1"):
    ctl.on_command({"cmd": "START", "request_id": request_id, "target_map_xyz": target}, arm_state)


def test_aims_sprays_and_stows():
    ctl, bridge, sent = make()
    start(ctl, [1.5, 0.2, 0.0])
    run(ctl, bridge, 15)
    states = [s["state"] for s in sent]
    assert states[0] == "AIMING" and "SPRAYING" in states and states[-1] == "DONE"
    assert sent[-1]["miss_m"] < sc.AIM_TOL_M and not ctl.active
    assert np.allclose(bridge.arm_cur, ctl.stow, atol=0.03)


def test_target_behind_robot_fails_to_aim():
    ctl, bridge, sent = make()
    start(ctl, [-1.0, 0.0, 0.0])
    run(ctl, bridge, 15)
    assert sent[-1]["state"] == "FAILED" and sent[-1]["message"].startswith("AIM_FAILED")


def test_far_target_is_rejected():
    ctl, bridge, sent = make()
    start(ctl, [6.0, 0.0, 0.0])
    run(ctl, bridge, 3)
    assert sent[-1]["message"].startswith("OUT_OF_RANGE")


def test_busy_arm_and_bad_target():
    ctl, _, sent = make()
    start(ctl, [1.5, 0.0, 0.0], arm_state="PLANTED")
    assert sent[-1]["message"].startswith("ARM_BUSY")
    start(ctl, [1.5, 0.0], request_id="r2")
    assert sent[-1]["message"].startswith("BAD_TARGET")


def test_stop_cancels_and_same_request_is_ignored():
    ctl, bridge, sent = make()
    start(ctl, [1.5, 0.0, 0.0])
    run(ctl, bridge, 2)
    ctl.on_command({"cmd": "STOP", "request_id": "r1"}, "STOWED")
    run(ctl, bridge, 5)
    assert sent[-1]["state"] == "FAILED" and sent[-1]["message"].startswith("CANCELED")
    start(ctl, [1.5, 0.0, 0.0])
    assert not ctl.active


class FakeField:
    def __init__(self, center):
        self.center, self.off = center, []

    def embers(self):
        return [("Ember_00", self.center, 0.075)]

    def extinguish(self, name):
        self.off.append(name)

    def restore(self):
        self.off = []


def spray_at(commanded, ember):
    ctl, bridge, sent = make()
    ctl.field = FakeField(ember)
    start(ctl, commanded)
    run(ctl, bridge, 15)
    return ctl.field, sent[-1]


def test_water_inside_ember_extinguishes_it():
    field, last = spray_at([1.5, 0.0, 0.0], (1.54, 0.0, 0.0))     # 좌표 오차 4 cm
    assert last["state"] == "DONE" and field.off == ["Ember_00"]
    assert last["extinguished"] == [[1.54, 0.0, 0.0]]


def test_water_outside_ember_leaves_it_burning():
    field, last = spray_at([1.5, 0.0, 0.0], (1.5, 0.3, 0.0))      # 30 cm 옆
    assert last["state"] == "FAILED" and last["message"].startswith("MISSED")
    assert field.off == [] and last["extinguished"] == []
