"""SPEC 7절의 Spot 입출력 단위 검사, TorchScript 대조와 평지 관문을 재현한다.
policy_io.PolicyIO와 scene.py의 flat_scene.xml을 사용해 기립 변위와 접지점도 측정한다.
실행은 python check_policy.py, 한 항목이라도 실패하면 종료 코드 1을 반환한다.
"""

import argparse
from collections import deque
import math

import mujoco
import numpy as np
import torch

from policy_io import JOINT_NAMES, POLICY_PATH, PolicyIO, knee_limit

FLAT_SCENE = POLICY_PATH.parent / "generated" / "flat_scene.xml"
# ../rl/spot_evaluation.py:20–23의 고정 명령 중 SPEC 7절의 네 가지.
COMMANDS = {
    "forward": (0.4, 0.0, 0.0),
    "backward": (-0.3, 0.0, 0.0),
    "turn_left": (0.35, 0.0, 0.4),
    "turn_right": (0.35, 0.0, -0.4),
}
LEGS = ("fl", "fr", "hl", "hr")
ZERO_COMMAND = (0.0, 0.0, 0.0)


def close(actual, expected, atol=1e-6):
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=0, equal_nan=False)


def check_mapping(io):
    io.reset(delays=(0, 0))
    model, data = io.model, io.data
    close([model.nq, model.nv, model.nu], [19, 18, 12])
    close(io.q0, [0.1, -0.1, 0.1, -0.1, 0.9, 0.9, 1.1, 1.1, -1.5, -1.5, -1.5, -1.5])
    # 3절의 M 순서에서 독립적으로 P를 구성해 관측과 제어 양쪽을 검증한다.
    names = [f"{leg}_{axis}" for leg in LEGS for axis in ("hx", "hy", "kn")]
    p_to_m = [0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11]
    np.testing.assert_array_equal(JOINT_NAMES, [names[i] for i in p_to_m])
    for axis, action in enumerate(np.eye(12)):
        target = io.target_angles(action)
        close(target - io.q0, 0.2 * action)
        io.apply_pd(target)
        torques = np.array([data.ctrl[model.actuator(name).id] for name in names])
        close(torques[p_to_m], 12 * action)
        close(data.joint(names[p_to_m[axis]]).qpos, [io.q0[axis]])
    q = io.q0 + np.arange(12) / 100
    dq = np.arange(12) / 10
    io.reset(delays=(0, 0), q=q, dq=dq)
    for i, index in enumerate(p_to_m):
        joint = data.joint(names[index])
        close([joint.qpos[0], joint.qvel[0]], [q[i], dq[i]])
    obs = io.observe(COMMANDS["turn_right"])
    close(obs.shape, [1, 48])
    close(obs[0, 9:36], np.r_[COMMANDS["turn_right"], q - io.q0, dq])
    print("[통과] 12축 정·역변환, q/dq 주입, 단독 +1 목표 +0.2 rad, 해당 모터 +12 N·m")


def check_observation(io):
    io.reset(delays=(0, 0))
    close(io.observe(ZERO_COMMAND)[0, :9], [0, 0, 0, 0, 0, 0, 0, 0, -1])
    c = math.sqrt(0.5)
    io.reset(delays=(0, 0), root_pose=(0, 0, 0.55, c, 0, 0, c))
    io.data.joint("freejoint").qvel[1] = 1
    close(io.observe(ZERO_COMMAND)[0, :3], [1, 0, 0])
    io.reset(delays=(0, 0), root_pose=(0, 0, 0.55, c, c, 0, 0))
    close(io.observe(ZERO_COMMAND)[0, 6:9], [0, -1, 0])
    io.reset(delays=(0, 0))
    io.data.joint("freejoint").qvel[5] = 1
    close(io.observe(ZERO_COMMAND)[0, :6], [0.001131561, 0.09363215, 0, 0, 0, 1])
    print("[통과] 중력 z=-1, yaw +π/2에서 world +Y가 몸통 +X, roll +π/2에서 중력 y=-1")
    print("[통과] wz=1 rad/s일 때 몸통 CoM 속도 (0.001132, 0.093632, 0) m/s")


def check_drive(io):
    io.reset(delays=(0, 0))
    angles = [-2.7929, -1.52, -1.5, -0.2471]
    limits = [37.165077, 112.812984, 112.981251735, 30.6025]
    close(knee_limit(angles), limits)
    close(knee_limit([-3, 0]), [limits[0], limits[-1]])
    io.data.qpos[io.qpos_ids[8:]] = angles
    for sign in (-1, 1):
        io.apply_pd(io.q0 + sign * 10)
        close(io.data.ctrl[io.motor_ids], sign * np.r_[np.full(8, 45), limits])
    print("[통과] hip ±45, knee 양방향 포화 및 표 밖 끝값 고정 (N·m)", limits)

    io.reset(delays=(2, 4))
    io.apply_pd(io.q0 + 0.2)
    close(io.data.ctrl[io.motor_ids], np.full(12, 12))
    for tick in range(5):
        io.apply_pd(io.q0)
        hip = 12 if tick < 2 else 0
        knee = 12 if tick < 4 else 0
        close(io.data.ctrl[io.motor_ids], [hip] * 8 + [knee] * 4)
    other = PolicyIO(io.model)
    other.reset(delays=(4, 0))
    other.apply_pd(other.q0)
    io.advance(np.ones(12))
    close(io.observe(ZERO_COMMAND)[0, 36:], np.ones(12))
    close(other.observe(ZERO_COMMAND)[0, 36:], np.zeros(12))
    other.apply_pd(other.q0)
    close(other.data.ctrl, np.zeros(12))
    io.reset(delays=(4, 4))
    close(io.observe(ZERO_COMMAND)[0, 36:], np.zeros(12))
    io.apply_pd(io.q0)
    close(io.data.ctrl, np.zeros(12))
    print("[통과] 지연 hip 2 / knee 4스텝, 첫 목표 채움, 환경 2개 독립, 리셋 a_prev·토크 0")


def check_standing(io):
    io.reset(delays=(0, 0))
    model, data = io.model, io.data
    body = model.body("body")
    close([body.mass[0], model.body_mass.sum()], [24.77506065, 39.66741277])
    close(body.ipos, [0.09363215, -0.001131561, 0.08412543])
    close(body.inertia, [0.35683945, 1.4645237, 1.6941903])
    close(data.body("arm_link_wr1").xpos - data.body("body").xpos, [0.3833481, 0, 0.32906487])
    close(model.geom("rake_0").size, [0.14, 0.12, 0.0525])
    print("[통과] 고정 손목·갈퀴, 몸통 24.7751 kg, 전체 39.6674 kg, CoM·주관성")
    feet = {model.geom(f"{leg}_foot_0").id for leg in LEGS}
    floor = model.geom("floor").id
    positions = []

    def record(model, data):
        positions.append(data.joint("freejoint").qpos[:3].copy())
        for contact in data.contact:
            if floor not in contact.geom or not feet.intersection(contact.geom):
                raise AssertionError(f"기립 중 발 이외 접촉 {data.time:.3f} s")

    for tick in range(1, 1001):
        io.advance(np.zeros(12), on_substep=record)
        if tick in (50, 100, 250, 1000):
            contacts = {}
            for contact in data.contact:
                foot = next(iter(feet.intersection(contact.geom)))
                contacts.setdefault(foot, []).append(contact.pos[0])
            if contacts.keys() != feet:
                raise AssertionError(f"네 발 접지점 부족 {data.time:.3f} s")
            center = np.mean([np.mean(xs) for xs in contacts.values()])
            com = data.subtree_com[body.id, 0]
            print(f"{data.time:.0f}초 몸통 xyz={np.round(positions[-1], 6)}, 전체 CoM x={com:.6f}, "
                  f"접지점 중심 x={center:.6f}, 차이={com - center:+.6f} m")
    xyz = np.asarray(positions)
    dt = model.opt.timestep
    first = np.flatnonzero(xyz[:, 0] <= -0.001)
    if first.size:
        print(f"후방 1 mm 도달 {(first[0]+1)*dt:.3f} s")
    for axis, label in ((0, "x"), (2, "z")):
        index = np.argmin(xyz[:, axis])
        print(f"{label} 최솟값 {xyz[index, axis]:.6f} m @ {(index+1)*dt:.3f} s")
    print("[통과] 행동 0, 20초 기립, 발만 접촉")


def check_torchscript(io):
    reference = [-1.044954, 0.413732, -0.064446, 1.052343, 1.294894, 0.709368,
                 0.907891, -0.225898, -0.553128, -1.826702, -2.200563, -1.785132]
    obs = np.zeros((1, 48), dtype=np.float32)
    obs[0, 8:10] = [-1, 0.4]
    actual = io.infer(obs)[0]
    close(actual, reference, atol=1e-4)
    print(f"[통과] TorchScript 최대 절대 오차 {np.max(np.abs(actual - reference)):.9g}")


def flat_contact(model, data):
    """평면과 로봇 사이의 법선력을 논리 링크별로 합산한다. 발은 종료 판정에서 제외한다."""
    forces = {}
    local = np.empty(6)
    for index, contact in enumerate(data.contact):
        first, second = contact.geom
        names = (model.geom(first).name, model.geom(second).name)
        if all(name == "floor" or name.endswith("_foot_0") for name in names):
            continue
        mujoco.mj_contactForce(model, data, index, local)
        normal = contact.frame[:3] * local[0]
        for name, force in zip(names, (-normal, normal)):
            if name == "floor" or name.endswith("_foot_0"):
                continue
            link = "body" if name in ("body_0", "rake_0") else name
            forces[link] = forces.get(link, 0.0) + force
    return any(np.linalg.norm(f) > 1.0 for f in forces.values())


def flat_trial(io, command):
    io.reset(delays=(0, 0))
    history = deque(maxlen=3)
    errors = []
    samples = 0

    def record(model, data):
        nonlocal samples
        samples += 1
        history.append(flat_contact(model, data))

    reason = "time_out"
    for _ in range(1000):
        obs = io.step(command, on_substep=record)[0]
        errors.append((math.hypot(obs[0] - command[0], obs[1] - command[1]), abs(obs[5] - command[2])))
        if io.data.body("body").xpos[2] < -3.59:
            reason = "fell_through"
            break
        if any(history):
            reason = "body_contact"
            break
    pose = io.data.body("body")
    yaw = math.atan2(pose.xmat[3], pose.xmat[0])
    xy, wz = np.mean(errors, axis=0)
    close(samples, len(errors) * 10)
    close(io.data.time, len(errors) * 0.02)
    return reason, xy, wz, (*pose.xpos[:2], yaw)


def check_flat(io):
    passed = True
    for name, command in COMMANDS.items():
        reason, xy, wz, pose = flat_trial(io, command)
        ok = reason == "time_out" and xy <= 0.25 and wz <= 0.30
        print(f"[{'통과' if ok else '실패'}] {name} {io.data.time:.2f} s {reason} "
              f"xy={xy:.6f} yaw_rate={wz:.6f} pose={np.round(pose, 6)}")
        passed &= ok
    if not passed:
        raise AssertionError("평지 관문 실패")


def main():
    parser = argparse.ArgumentParser(description="Spot 1단계 검사")
    parser.add_argument("--only", choices=("unit", "torch", "flat"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    io = PolicyIO(mujoco.MjModel.from_xml_path(str(FLAT_SCENE)))
    if args.only in (None, "unit"):
        check_mapping(io)
        check_observation(io)
        check_drive(io)
        check_standing(io)
    if args.only in (None, "torch"):
        check_torchscript(io)
    if args.only in (None, "flat"):
        check_flat(io)


if __name__ == "__main__":
    main()
