"""Spot 전면 카메라와 OmniGraph ROS 2 센서 발행을 구성한다.
Phase 5, 굴착 브리지, 기본 주행 순으로 활성 Spot을 찾아 /odom·/tf를 발행한다.
카메라 영상·시맨틱 라벨과 /clock을 연결하며 임시 로봇은 /cmd_vel 또는 순찰 모드를 쓴다.
"""

# 센서 그래프 실행 및 토픽 상세
# 로봇(ROBOT="spot": /World/Spot 몸체 | "temp": 임시 base_link Xform)에 전면 카메라를 달고 OmniGraph ROS 2 센서 발행 구성. Script Editor 실행 (launch_isaac.sh로 띄운 Isaac).
# ROBOT="spot" 순서: Spot 생성 스크립트 → 이 스크립트 → Play. 2차 통합: spot_arm_excavate_bridge.py(/cmd_vel RL 보행) | 1차·단독: spot_goto.py(Shift+클릭·goto).
#   /odom·/tf 포즈는 builtins 핸들(Phase 5·굴착·기본 보행 순)에서 읽음.
# 발행(INTERFACE_SPEC 1.1/1.2): /camera/rgb·depth·semantic·camera_info (640×480, Sensor Data QoS, frame_id camera_optical_frame),
#   /camera/semantic_labels(시맨틱 영상과 같은 주기, RELIABLE+TRANSIENT_LOCAL: 별도 helper CamSemLabels, 보조 이미지 토픽 SEM_LABELS_AUX_TOPIC 함께 발행, 미사용), /tf(odom→base_link, Raw: 포즈 직접 입력), /tf_static(base_link→camera_link→camera_optical_frame, Raw), /clock,
#   /odom(nav_msgs/Odometry, GT, BEST_EFFORT, ODOM_STEP 게이트: 몸체 포즈 차분으로 속도 계산 → ROS2PublishOdometry 입력). /odom·/tf(odom→base_link)는 포즈를 읽은 프레임에만 발행(PoseValid).
# 구독(ROBOT="temp"만): /cmd_vel(Twist, RELIABLE) → CONTROL_MODE="cmd_vel"이면 임시 base_link 운동학 적분 이동(0.5s 무수신 시 정지),
#   CONTROL_MODE="patrol"이면 잔불 근처 자동 순찰(rosbag 녹화용).


import builtins
from datetime import datetime
import os
import math
import time

_builtin_print = builtins.print


def print(*args, **kwargs):  # noqa: A001
    """PC B/C ROS 로그와 시간축 대조를 위해 모듈 내 모든 출력에 타임스탬프를 붙인다."""
    ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    kwargs.setdefault("flush", True)
    _builtin_print(f"[{ts}]", *args, **kwargs)

import omni.graph.core as og
import omni.kit.app
import omni.timeline
import omni.usd
import usdrt.Sdf
from pxr import Gf, Sdf, Usd, UsdGeom

# ───────── 설정 ─────────
ROBOT = "spot"                                 # "spot": spot_goto.py / spot_drive_test.py 의 Spot 몸체 | "temp": 임시 Xform 로봇
ODOM_PATH = "/World/odom"                      # 월드 원점 = odom (= map, 명세 0.2)
BASE_PATH = "/World/base_link"                 # ROBOT="temp" 임시 로봇 prim
SPOT_PATH = "/World/Spot"                      # spot_arm_excavate_bridge.py · spot_goto.py · spot_drive_test.py 와 동일
SPOT_BODY_NAME = "body"                        # Spot 몸통 링크 prim 이름 (= base_link 프레임, 몸통 중심)
GRAPH_PATH = "/World/ROS_SensorGraph"
EMBER_ROOT = "/World/Embers"

BASE_HEIGHT_M = 0.35                           # 임시값 (로봇 미정)
CAM_OFFSET_M = (0.30, 0.0, 0.15)               # ROBOT="temp" base_link→camera_link 임시값 (카메라 높이 ≈ 0.5m)
SPOT_CAM_OFFSET_M = (0.45, 0.0, 0.05)          # ROBOT="spot" 몸통 중심→머리 앞 (수평, pitch 0). 자기 몸이 안 찍히는지 확인 후 조정
RES = (640, 480)                               # INTERFACE_SPEC
FOCAL_MM = 12.0                                # 임시값 (hFOV ≈ 82°, 명세 미정)
# 프레임 기준 주기. Spot World(rendering_dt 0.02)는 렌더 프레임이 다를 수 있음 → ros2 topic hz 실측 후 조정
FRAME_SKIP = 0                                 # 렌더 60fps 기준 15Hz → ros2 topic hz 로 실측 후 조정 (10~15Hz)
ODOM_STEP = 2                                  # 렌더 60fps 기준 30Hz → ros2 topic hz 로 실측 후 조정 (30~50Hz)
# 경량 모드에서도 기본 4프레임마다 전송한다. 실제 14 FPS 기준 약 3.5 Hz다.
# 전면 카메라만 실제 렌더 속도에 맞춰 조정한다. 0이면 매 프레임 전송한다.
FRAME_SKIP = int(os.environ.get("FIRE_DIGGER_CAMERA_SKIP", FRAME_SKIP))
if FRAME_SKIP < 0:
    raise ValueError("FIRE_DIGGER_CAMERA_SKIP은 0 이상의 정수여야 합니다.")
# 두 helper가 같은 SemanticSegmentationSDIsaacSimulationGate의 step을 설정한다.
# 라벨만 1 Hz로 낮추면 시맨틱 영상까지 느려질 수 있어 동일한 간격을 사용한다.
SEM_LABELS_FRAME_SKIP = FRAME_SKIP
# CameraHelper 는 이미지·labels 에 같은 QoS 를 써서, labels 전용 helper 가 내는 이미지는 보조 토픽으로 보냄 (Isaac이 앞 '_' 를 빼서 실제로는 숨겨지지 않음)
SEM_LABELS_AUX_TOPIC = "/_fire_digger/semantic_labels_aux"

CONTROL_MODE = "cmd_vel"                       # ROBOT="temp"만: "cmd_vel": PC B /cmd_vel 로 이동 | "patrol": 자동 순찰(rosbag 녹화용)
CMD_VEL_TOPIC = "/cmd_vel"
CMD_LIMITS = {"vx": (-0.5, 0.8), "vy": (-0.3, 0.3), "wz": (-0.8, 0.8)}   # spot_drive_test.py 와 동일 (1차 평지 안전 범위)
CMD_TIMEOUT_S = 0.5                            # 이 시간(실제 시간) 동안 명령이 없으면 정지
PATROL_SPEED_MPS = 0.5                         # /cmd_vel 안전범위 이내
APPROACH_DIST_M = 2.0                          # 각 잔불 앞 정지점 거리

# camera_link(X전방,Z상방) → camera_optical_frame(Z전방,X우측,Y하방), IJKR(x,y,z,w)
OPTICAL_QUAT_XYZW = (-0.5, 0.5, -0.5, 0.5)


def _set_matrix(prim, m):
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTransformOp().Set(m)


def _find_spot_body(stage):
    root = stage.GetPrimAtPath(SPOT_PATH)
    if not root.IsValid():
        return None
    for p in Usd.PrimRange(root):
        if p.GetName() == SPOT_BODY_NAME:
            return p
    return None


def _spot_view_path(base_path):
    return f"{base_path}/camera_link/SpotFrontView"


def _build_robot(stage):
    """odom prim + 로봇 몸체(base_link) + camera_link/Camera 구성. (base_path, camera_path, cam_offset) 또는 None."""
    u = 1.0 / UsdGeom.GetStageMetersPerUnit(stage)
    for p in (BASE_PATH, ODOM_PATH):
        if stage.GetPrimAtPath(p).IsValid():
            stage.RemovePrim(p)
    UsdGeom.Xform.Define(stage, ODOM_PATH)
    if ROBOT == "spot":
        body = _find_spot_body(stage)
        if body is None:
            print(f"[sensor_graph] 중단: {SPOT_PATH} 아래 '{SPOT_BODY_NAME}' prim 없음 → spot_arm_excavate_bridge.py"
                  f"(2차) 또는 spot_goto.py(1차)를 먼저 실행한 뒤 다시 실행하세요.")
            return None
        base_path, offset = str(body.GetPath()), SPOT_CAM_OFFSET_M
    else:
        base = UsdGeom.Xform.Define(stage, BASE_PATH)
        _set_matrix(base.GetPrim(), Gf.Matrix4d().SetTranslate(Gf.Vec3d(0, 0, BASE_HEIGHT_M * u)))
        base_path, offset = BASE_PATH, CAM_OFFSET_M
    cam_link_path = f"{base_path}/camera_link"
    if stage.GetPrimAtPath(cam_link_path).IsValid():
        stage.RemovePrim(cam_link_path)
    link = UsdGeom.Xform.Define(stage, cam_link_path)
    _set_matrix(link.GetPrim(), Gf.Matrix4d().SetTranslate(Gf.Vec3d(*[v * u for v in offset])))

    camera_path = f"{cam_link_path}/Camera"
    # USD 카메라(-Z 전방, +Y 상방)를 camera_link X 전방·Z 상방에 정렬. 행 = 카메라 축의 link 좌표
    rot = Gf.Matrix4d(0, -1, 0, 0,
                      0, 0, 1, 0,
                      -1, 0, 0, 0,
                      0, 0, 0, 1)
    # 뷰포트 조작이 ROS·열화상 센서 자세를 바꾸지 않도록 카메라 prim만 분리한다.
    paths = [camera_path]
    if ROBOT == "spot":
        paths.append(_spot_view_path(base_path))
    for path in paths:
        cam = UsdGeom.Camera.Define(stage, path)
        cam.CreateProjectionAttr(UsdGeom.Tokens.perspective)
        cam.CreateFocalLengthAttr(FOCAL_MM)
        cam.CreateHorizontalApertureAttr(20.955)
        cam.CreateVerticalApertureAttr(20.955 * RES[1] / RES[0])
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.05 * u, 100.0 * u))
        _set_matrix(cam.GetPrim(), rot)
        if ROBOT == "spot":
            cam.GetPrim().CreateAttribute("omni:kit:cameraLock", Sdf.ValueTypeNames.Bool).Set(True)
    return base_path, camera_path, offset


def _build_graph(camera_path, cam_offset):
    # 통합 보행·굴착은 렌더링 매 프레임 odom을 발행한다.
    integrated = ROBOT == "spot" and any(
        getattr(getattr(builtins, name, None), "spot", None) is not None
        for name in ("_fire_digger_phase5_drive", "_fire_digger_arm_bridge")
    )
    if omni.usd.get_context().get_stage().GetPrimAtPath(GRAPH_PATH).IsValid():
        omni.usd.get_context().get_stage().RemovePrim(GRAPH_PATH)
    keys = og.Controller.Keys
    cam_nodes = [("CamRGB", "rgb", "/camera/rgb"),
                 ("CamDepth", "depth", "/camera/depth"),
                 ("CamSemantic", "semantic_segmentation", "/camera/semantic")]
    create = [
        ("Tick", "omni.graph.action.OnPlaybackTick"),
        ("Context", "isaacsim.ros2.bridge.ROS2Context"),
        ("SimTime", "isaacsim.core.nodes.IsaacReadSimulationTime"),
        ("SensorQoS", "isaacsim.ros2.bridge.ROS2QoSProfile"),
        ("LabelsQoS", "isaacsim.ros2.bridge.ROS2QoSProfile"),
        ("CamSemLabels", "isaacsim.ros2.bridge.ROS2CameraHelper"),   # /camera/semantic_labels 전용 (QoS 분리)
        ("Clock", "isaacsim.ros2.bridge.ROS2PublishClock"),
        ("RenderProduct", "isaacsim.core.nodes.IsaacCreateRenderProduct"),
        ("CamInfo", "isaacsim.ros2.bridge.ROS2CameraInfoHelper"),
        ("TFOdomBase", "isaacsim.ros2.bridge.ROS2PublishRawTransformTree"),   # 포즈는 _start_odom 이 매 프레임 입력
        ("TFBaseCam", "isaacsim.ros2.bridge.ROS2PublishRawTransformTree"),
        ("TFCamOptical", "isaacsim.ros2.bridge.ROS2PublishRawTransformTree"),
        ("PoseValid", "omni.graph.action.Branch"),           # _start_odom 이 이번 프레임 포즈를 읽었을 때만 True → /odom·/tf 발행
        ("OdomGate", "isaacsim.core.nodes.IsaacSimulationGate"),
        ("PubOdom", "isaacsim.ros2.bridge.ROS2PublishOdometry"),
        ("SubCmdVel", "isaacsim.ros2.bridge.ROS2SubscribeTwist"),
        ("CmdVelCount", "omni.graph.action.Counter"),        # 새 메시지 수신 횟수 → 무수신 타임아웃 판단용
    ] + [(n, "isaacsim.ros2.bridge.ROS2CameraHelper") for n, _, _ in cam_nodes]

    connect = [
        ("Tick.outputs:tick", "Clock.inputs:execIn"),
        ("Tick.outputs:tick", "RenderProduct.inputs:execIn"),
        ("Tick.outputs:tick", "PoseValid.inputs:execIn"),
        ("PoseValid.outputs:execTrue", "TFOdomBase.inputs:execIn"),
        ("Tick.outputs:tick", "TFBaseCam.inputs:execIn"),
        ("Tick.outputs:tick", "TFCamOptical.inputs:execIn"),
        ("SimTime.outputs:simulationTime", "Clock.inputs:timeStamp"),
        ("SimTime.outputs:simulationTime", "TFOdomBase.inputs:timeStamp"),
        ("SimTime.outputs:simulationTime", "TFBaseCam.inputs:timeStamp"),
        ("SimTime.outputs:simulationTime", "TFCamOptical.inputs:timeStamp"),
        ("SensorQoS.outputs:qosProfile", "Clock.inputs:qosProfile"),
        ("RenderProduct.outputs:execOut", "CamInfo.inputs:execIn"),
        ("RenderProduct.outputs:renderProductPath", "CamInfo.inputs:renderProductPath"),
        ("SensorQoS.outputs:qosProfile", "CamInfo.inputs:qosProfile"),
        ("PoseValid.outputs:execTrue", "OdomGate.inputs:execIn"),
        ("OdomGate.outputs:execOut", "PubOdom.inputs:execIn"),
        ("SimTime.outputs:simulationTime", "PubOdom.inputs:timeStamp"),
        ("SensorQoS.outputs:qosProfile", "PubOdom.inputs:qosProfile"),
        ("Tick.outputs:tick", "SubCmdVel.inputs:execIn"),
        ("SubCmdVel.outputs:execOut", "CmdVelCount.inputs:execIn"),   # qosProfile 미연결 = 기본 RELIABLE
        ("RenderProduct.outputs:execOut", "CamSemLabels.inputs:execIn"),
        ("RenderProduct.outputs:renderProductPath", "CamSemLabels.inputs:renderProductPath"),
        ("LabelsQoS.outputs:qosProfile", "CamSemLabels.inputs:qosProfile"),
    ]
    for n in ("Clock", "CamSemLabels", "CamInfo", "TFOdomBase", "TFBaseCam", "TFCamOptical", "PubOdom", "SubCmdVel") + tuple(c[0] for c in cam_nodes):
        connect.append(("Context.outputs:context", f"{n}.inputs:context"))
    for n, _, _ in cam_nodes:
        connect += [
            ("RenderProduct.outputs:execOut", f"{n}.inputs:execIn"),
            ("RenderProduct.outputs:renderProductPath", f"{n}.inputs:renderProductPath"),
            ("SensorQoS.outputs:qosProfile", f"{n}.inputs:qosProfile"),
        ]

    values = [
        ("Context.inputs:useDomainIDEnvVar", True),          # launch_isaac.sh 의 ROS_DOMAIN_ID=116
        ("SensorQoS.inputs:createProfile", "Sensor Data"),    # BEST_EFFORT, VOLATILE, KEEP_LAST(5)
        ("LabelsQoS.inputs:createProfile", "Custom"),         # 명세 1.2: RELIABLE + TRANSIENT_LOCAL (Latch)
        ("LabelsQoS.inputs:history", "keepLast"),
        ("LabelsQoS.inputs:depth", 1),
        ("LabelsQoS.inputs:reliability", "reliable"),
        ("LabelsQoS.inputs:durability", "transientLocal"),
        ("Clock.inputs:topicName", "clock"),
        ("RenderProduct.inputs:cameraPrim", [usdrt.Sdf.Path(camera_path)]),
        ("RenderProduct.inputs:width", RES[0]),
        ("RenderProduct.inputs:height", RES[1]),
        ("CamInfo.inputs:topicName", "/camera/camera_info"),
        ("CamInfo.inputs:frameId", "camera_optical_frame"),
        ("CamInfo.inputs:frameSkipCount", FRAME_SKIP),
        ("TFOdomBase.inputs:parentFrameId", "odom"),
        ("TFOdomBase.inputs:childFrameId", "base_link"),
        ("TFOdomBase.inputs:topicName", "tf"),
        ("TFBaseCam.inputs:parentFrameId", "base_link"),
        ("TFBaseCam.inputs:childFrameId", "camera_link"),
        ("TFBaseCam.inputs:translation", [float(v) for v in cam_offset]),
        ("TFBaseCam.inputs:rotation", [0.0, 0.0, 0.0, 1.0]),
        ("TFBaseCam.inputs:topicName", "tf_static"),
        ("TFBaseCam.inputs:staticPublisher", True),
        ("TFCamOptical.inputs:parentFrameId", "camera_link"),
        ("TFCamOptical.inputs:childFrameId", "camera_optical_frame"),
        ("TFCamOptical.inputs:rotation", list(OPTICAL_QUAT_XYZW)),
        ("TFCamOptical.inputs:translation", [0.0, 0.0, 0.0]),
        ("TFCamOptical.inputs:topicName", "tf_static"),
        ("TFCamOptical.inputs:staticPublisher", True),
        ("PoseValid.inputs:condition", False),               # 첫 유효 포즈 전에는 발행 안 함
        ("OdomGate.inputs:step", 1 if integrated else ODOM_STEP),
        ("PubOdom.inputs:topicName", "/odom"),
        ("PubOdom.inputs:odomFrameId", "odom"),
        ("PubOdom.inputs:chassisFrameId", "base_link"),
        ("PubOdom.inputs:publishRawVelocities", True),   # _start_odom 이 base_link 기준 속도를 직접 넣음
        ("SubCmdVel.inputs:topicName", CMD_VEL_TOPIC),
    ]
    for n, typ, topic in cam_nodes:
        values += [
            (f"{n}.inputs:type", typ),
            (f"{n}.inputs:topicName", topic),
            (f"{n}.inputs:frameId", "camera_optical_frame"),
            (f"{n}.inputs:frameSkipCount", FRAME_SKIP),
        ]
    values += [
        ("CamSemantic.inputs:enableSemanticLabels", False),  # labels 는 CamSemLabels 가 발행 (QoS 분리)
        ("CamSemLabels.inputs:type", "semantic_segmentation"),
        ("CamSemLabels.inputs:topicName", SEM_LABELS_AUX_TOPIC),
        ("CamSemLabels.inputs:frameId", "camera_optical_frame"),
        ("CamSemLabels.inputs:frameSkipCount", SEM_LABELS_FRAME_SKIP),
        ("CamSemLabels.inputs:enableSemanticLabels", True),
        ("CamSemLabels.inputs:semanticLabelsTopicName", "/camera/semantic_labels"),
    ]

    og.Controller.edit(
        {"graph_path": GRAPH_PATH, "evaluator_name": "execution"},
        {keys.CREATE_NODES: create, keys.CONNECT: connect, keys.SET_VALUES: values},
    )


# ───────── 임시 순찰 (rosbag 녹화용) ─────────
def _patrol_points(stage):
    mpu = UsdGeom.GetStageMetersPerUnit(stage)
    root = stage.GetPrimAtPath(EMBER_ROOT)
    pts = []
    if root.IsValid():
        cache = UsdGeom.XformCache()
        for c in root.GetChildren():
            t = cache.GetLocalToWorldTransform(c).ExtractTranslation()
            x, y = t[0] * mpu, t[1] * mpu
            r = math.hypot(x, y)
            k = max(r - APPROACH_DIST_M, 0.0) / r if r > 1e-6 else 0.0  # 원점 쪽으로 당긴 정지점
            pts.append((x * k, y * k, math.atan2(y, x)))
    pts.sort(key=lambda p: p[2])
    return [(p[0], p[1]) for p in pts] + [(0.0, 0.0)]


def _start_patrol(stage, mode):
    old = getattr(builtins, "_fire_digger_patrol_sub", None)
    if old is not None:
        old.unsubscribe()
    if mode != "patrol":
        builtins._fire_digger_patrol_sub = None
        return
    pts = _patrol_points(stage)
    u = 1.0 / UsdGeom.GetStageMetersPerUnit(stage)
    timeline = omni.timeline.get_timeline_interface()
    st = {"pos": [0.0, 0.0], "yaw": 0.0, "i": 0}
    base = stage.GetPrimAtPath(BASE_PATH)

    def on_update(e):
        if not timeline.is_playing() or not base.IsValid():
            return
        dt = min(e.payload.get("dt", 1 / 60), 0.1)
        tx, ty = pts[st["i"] % len(pts)]
        dx, dy = tx - st["pos"][0], ty - st["pos"][1]
        dist = math.hypot(dx, dy)
        if dist < 0.05:
            st["i"] += 1
            return
        step = min(PATROL_SPEED_MPS * dt, dist)
        st["pos"][0] += dx / dist * step
        st["pos"][1] += dy / dist * step
        st["yaw"] = math.atan2(dy, dx)
        m = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), math.degrees(st["yaw"])))
        m.SetTranslateOnly(Gf.Vec3d(st["pos"][0] * u, st["pos"][1] * u, BASE_HEIGHT_M * u))
        _set_matrix(base, m)

    builtins._fire_digger_patrol_sub = (
        omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(on_update)
    )
    print(f"[sensor_graph] patrol 경로 {len(pts)}점: {[(round(x, 1), round(y, 1)) for x, y in pts]}")


# ───────── /cmd_vel 구동 (임시 base_link 운동학 적분) ─────────
def _start_cmd_vel(stage, mode):
    """SubCmdVel 출력(base_link 기준 vx, vy, wz)을 매 프레임 적분해 base_link 를 평면 이동.
    CmdVelCount 가 늘지 않은 채 CMD_TIMEOUT_S 가 지나면 정지. Spot 적용 시 spot_drive_test.py ros 모드로 대체."""
    old = getattr(builtins, "_fire_digger_cmd_vel_sub", None)
    if old is not None:
        old.unsubscribe()
    builtins._fire_digger_cmd_vel_sub = None
    if mode != "cmd_vel":
        return
    u = 1.0 / UsdGeom.GetStageMetersPerUnit(stage)
    timeline = omni.timeline.get_timeline_interface()
    base = stage.GetPrimAtPath(BASE_PATH)
    lin_attr = og.Controller.attribute(f"{GRAPH_PATH}/SubCmdVel.outputs:linearVelocity")
    ang_attr = og.Controller.attribute(f"{GRAPH_PATH}/SubCmdVel.outputs:angularVelocity")
    cnt_attr = og.Controller.attribute(f"{GRAPH_PATH}/CmdVelCount.outputs:count")
    st = {"x": 0.0, "y": 0.0, "yaw": 0.0, "count": None, "last_rx": 0.0, "active": False, "n": 0}

    def clip(v, lim):
        return max(lim[0], min(lim[1], float(v)))

    def on_update(e):
        if not timeline.is_playing() or not base.IsValid():
            return
        count = og.Controller.get(cnt_attr) or 0
        if st["count"] is not None and count != st["count"]:
            st["last_rx"] = time.monotonic()
            st["n"] += 1
        st["count"] = count
        active = time.monotonic() - st["last_rx"] <= CMD_TIMEOUT_S
        if active != st["active"]:
            st["active"] = active
            print(f"[sensor_graph] {CMD_VEL_TOPIC} {'수신 시작' if active else '끊김 → 정지'} (누적 {st['n']}개)")
        if not active:
            return
        lin, ang = og.Controller.get(lin_attr), og.Controller.get(ang_attr)
        vx, vy = clip(lin[0], CMD_LIMITS["vx"]), clip(lin[1], CMD_LIMITS["vy"])
        wz = clip(ang[2], CMD_LIMITS["wz"])
        dt = min(e.payload.get("dt", 1 / 60), 0.1)
        c, s = math.cos(st["yaw"]), math.sin(st["yaw"])
        st["x"] += (vx * c - vy * s) * dt
        st["y"] += (vx * s + vy * c) * dt
        st["yaw"] = math.atan2(math.sin(st["yaw"] + wz * dt), math.cos(st["yaw"] + wz * dt))
        m = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), math.degrees(st["yaw"])))
        m.SetTranslateOnly(Gf.Vec3d(st["x"] * u, st["y"] * u, BASE_HEIGHT_M * u))
        _set_matrix(base, m)

    builtins._fire_digger_cmd_vel_sub = (
        omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(on_update)
    )
    print(f"[sensor_graph] {CMD_VEL_TOPIC} 구독 대기 (RELIABLE, 제한 {CMD_LIMITS}, 타임아웃 {CMD_TIMEOUT_S}s)")


# ───────── /odom 입력 갱신 (GT 포즈 + 포즈 차분 속도) ─────────
def _spot_pose():
    """학습 보행·굴착·기본 보행 어댑터의 Spot 몸체 월드 포즈 (물리 값). odom = 월드 원점이므로 그대로 odom 기준."""
    for name in ("_fire_digger_phase5_drive", "_fire_digger_arm_bridge",
                 "_fire_digger_spot_goto", "_fire_digger_spot_test"):
        g = getattr(builtins, name, None)
        if g is None or not getattr(g, "ready", False) or getattr(g, "spot", None) is None:
            continue
        try:
            pos, q = g.spot.robot.get_world_pose()          # m, (w, x, y, z)
        except Exception:
            return None
        rot = Gf.Rotation(Gf.Quatd(float(q[0]), Gf.Vec3d(float(q[1]), float(q[2]), float(q[3]))))
        return Gf.Vec3d(float(pos[0]), float(pos[1]), float(pos[2])), rot
    return None


def _start_odom(stage, base_path):
    """몸체(base_link)의 odom 기준 포즈를 매 프레임 읽어 PubOdom · TFOdomBase 입력에 넣는다.
    spot: 물리 포즈(_spot_pose) / temp: Xform 포즈. 속도는 포즈 차분 (IsaacComputeOdometry 대신, 두 모드 공통)."""
    old = getattr(builtins, "_fire_digger_odom_sub", None)
    if old is not None:
        old.unsubscribe()
    mpu = UsdGeom.GetStageMetersPerUnit(stage)
    timeline = omni.timeline.get_timeline_interface()
    node = f"{GRAPH_PATH}/PubOdom"
    attrs = {k: og.Controller.attribute(f"{node}.inputs:{k}")
             for k in ("position", "orientation", "linearVelocity", "angularVelocity")}
    tf_attrs = {k: og.Controller.attribute(f"{GRAPH_PATH}/TFOdomBase.inputs:{k}") for k in ("translation", "rotation")}
    valid_attr = og.Controller.attribute(f"{GRAPH_PATH}/PoseValid.inputs:condition")
    st = {"t": None, "pos": None, "rot": None, "valid": False}

    def set_valid(v):
        # 포즈를 못 읽은 프레임에는 /odom·/tf(odom→base_link)를 내보내지 않는다 (옛 포즈를 새 시각으로 재발행 방지)
        if v != st["valid"]:
            st["valid"] = v
            og.Controller.set(valid_attr, v)
            print(f"[sensor_graph] /odom·/tf 발행 {'재개 (유효 포즈)' if v else '중단 (포즈 조회 실패)'}")

    def pose():
        if ROBOT == "spot":
            return _spot_pose()
        chassis = stage.GetPrimAtPath(base_path)
        odom = stage.GetPrimAtPath(ODOM_PATH)
        if not chassis.IsValid() or not odom.IsValid():
            return None
        cache = UsdGeom.XformCache()
        # USD 행벡터 규약: odom 기준 = chassis_world * inv(odom_world)
        m = cache.GetLocalToWorldTransform(chassis) * cache.GetLocalToWorldTransform(odom).GetInverse()
        xf = Gf.Transform(m)
        return Gf.Vec3d(xf.GetTranslation()) * mpu, xf.GetRotation()

    def on_update(e):
        if not timeline.is_playing():
            st["t"] = None
            set_valid(False)
            return
        p = pose()
        if p is None:
            st["t"] = None                                            # 복구 후 첫 샘플은 속도 0 (끊긴 구간 차분 금지)
            set_valid(False)
            return
        pos, rot = p
        t = timeline.get_current_time()
        lin, ang = Gf.Vec3d(0, 0, 0), Gf.Vec3d(0, 0, 0)
        if st["t"] is not None and t > st["t"]:
            dt = t - st["t"]
            inv = rot.GetInverse()
            lin = inv.TransformDir(pos - st["pos"]) / dt              # base_link 기준 선속도
            d = rot * st["rot"].GetInverse()                          # 이전→현재 회전 (Gf: a*b = a 후 b → 본체 기준)
            ang = d.GetAxis() * math.radians(d.GetAngle()) / dt
        st.update(t=t, pos=pos, rot=rot)
        q = rot.GetQuat()
        im = q.GetImaginary()
        og.Controller.set(attrs["position"], [pos[0], pos[1], pos[2]])
        og.Controller.set(attrs["orientation"], [im[0], im[1], im[2], q.GetReal()])   # IJKR
        og.Controller.set(attrs["linearVelocity"], [lin[0], lin[1], lin[2]])
        og.Controller.set(attrs["angularVelocity"], [ang[0], ang[1], ang[2]])
        og.Controller.set(tf_attrs["translation"], [pos[0], pos[1], pos[2]])
        og.Controller.set(tf_attrs["rotation"], [im[0], im[1], im[2], q.GetReal()])
        set_valid(True)                                               # 입력을 갱신한 뒤에만 발행 허용

    builtins._fire_digger_odom_sub = (
        omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(on_update)
    )


def main():
    stage = omni.usd.get_context().get_stage()
    built = _build_robot(stage)
    if built is None:
        return
    base_path, camera_path, cam_offset = built
    _build_graph(camera_path, cam_offset)
    mode = CONTROL_MODE if ROBOT == "temp" else "none"   # Spot 은 arm_bridge(/cmd_vel)·spot_goto.py 가 움직임 (이 스크립트는 /cmd_vel 미구독)
    _start_patrol(stage, mode)
    _start_cmd_vel(stage, mode)
    _start_odom(stage, base_path)
    print(f"[sensor_graph] 완료: ROBOT={ROBOT}, base_link={base_path}, 카메라 {camera_path} (offset {cam_offset}), "
          f"FRAME_SKIP={FRAME_SKIP}, 전면 영상·라벨 {FRAME_SKIP + 1}프레임마다, CONTROL_MODE={mode}. Play(▶) 시 발행 시작")
    arm = getattr(builtins, "_fire_digger_arm_bridge", None)
    if ROBOT == "spot" and getattr(arm, "spot", None) is not None:
        from omni.kit.viewport.utility import get_active_viewport
        viewport = get_active_viewport()
        if viewport is not None:
            viewport.camera_path = _spot_view_path(base_path)
        if getattr(arm, "publish_odom", False):
            arm.publish_odom = False
            if arm.odom_pub is not None:
                arm.node.destroy_publisher(arm.odom_pub)
                arm.odom_pub = None
        print(f"[sensor_graph] 굴착 브리지 · 전면 카메라 {camera_path} · /odom은 센서 그래프에서 발행")
    elif ROBOT == "spot":
        print("[sensor_graph] Spot 이동: 뷰포트 Shift+왼쪽 클릭 또는 builtins._fire_digger_spot_goto.goto(x, y). "
              "spot_goto.py 를 다시 실행하면 카메라가 지워지므로 이 스크립트도 다시 실행하세요.")


main()
