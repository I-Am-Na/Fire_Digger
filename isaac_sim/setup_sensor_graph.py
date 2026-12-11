"""임시 로봇(base_link+전면 카메라) + OmniGraph ROS 2 센서 발행 구성. Script Editor 실행 (launch_isaac.sh로 띄운 Isaac).
발행(INTERFACE_SPEC 1.1/1.2): /camera/rgb·depth·semantic(+semantic_labels)·camera_info (640×480, Sensor Data QoS,
  frame_id camera_optical_frame), /tf(odom→base_link), /tf_static(base_link→camera_link→camera_optical_frame), /clock.
AUTO_PATROL: Play 중 base_link를 잔불 근처 경로로 이동(rosbag 녹화용). Spot 적용 시 이 임시 로봇을 대체.
"""

import builtins
import math

import omni.graph.core as og
import omni.kit.app
import omni.timeline
import omni.usd
import usdrt.Sdf
from pxr import Gf, UsdGeom

# ───────── 설정 ─────────
ODOM_PATH = "/World/odom"                      # 프레임 이름 = prim 이름 (odom)
BASE_PATH = "/World/base_link"                 # 프레임 이름 base_link
CAM_LINK_PATH = f"{BASE_PATH}/camera_link"
CAMERA_PATH = f"{CAM_LINK_PATH}/Camera"
GRAPH_PATH = "/World/ROS_SensorGraph"
EMBER_ROOT = "/World/Embers"

BASE_HEIGHT_M = 0.35                           # 임시값 (로봇 미정)
CAM_OFFSET_M = (0.30, 0.0, 0.15)               # base_link→camera_link 임시값 (카메라 높이 ≈ 0.5m)
RES = (640, 480)                               # INTERFACE_SPEC
FOCAL_MM = 12.0                                # 임시값 (hFOV ≈ 82°, 명세 미정)
FRAME_SKIP = 3                                 # 렌더 60fps 기준 15Hz → ros2 topic hz 로 실측 후 조정 (10~15Hz)

AUTO_PATROL = True
PATROL_SPEED_MPS = 0.5                         # /cmd_vel 안전범위 이내
APPROACH_DIST_M = 2.0                          # 각 잔불 앞 정지점 거리

# camera_link(X전방,Z상방) → camera_optical_frame(Z전방,X우측,Y하방), IJKR(x,y,z,w)
OPTICAL_QUAT_XYZW = (-0.5, 0.5, -0.5, 0.5)


def _set_matrix(prim, m):
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTransformOp().Set(m)


def _build_robot(stage):
    u = 1.0 / UsdGeom.GetStageMetersPerUnit(stage)
    for p in (BASE_PATH, ODOM_PATH):
        if stage.GetPrimAtPath(p).IsValid():
            stage.RemovePrim(p)
    UsdGeom.Xform.Define(stage, ODOM_PATH)     # 월드 원점 = odom (= map, 명세 0.2)
    base = UsdGeom.Xform.Define(stage, BASE_PATH)
    _set_matrix(base.GetPrim(), Gf.Matrix4d().SetTranslate(Gf.Vec3d(0, 0, BASE_HEIGHT_M * u)))
    link = UsdGeom.Xform.Define(stage, CAM_LINK_PATH)
    _set_matrix(link.GetPrim(), Gf.Matrix4d().SetTranslate(Gf.Vec3d(*[v * u for v in CAM_OFFSET_M])))

    cam = UsdGeom.Camera.Define(stage, CAMERA_PATH)
    cam.CreateFocalLengthAttr(FOCAL_MM)
    cam.CreateHorizontalApertureAttr(20.955)
    cam.CreateVerticalApertureAttr(20.955 * RES[1] / RES[0])
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.05 * u, 100.0 * u))
    # USD 카메라(-Z 전방, +Y 상방)를 camera_link X 전방·Z 상방에 정렬. 행 = 카메라 축의 link 좌표
    rot = Gf.Matrix4d(0, -1, 0, 0,
                      0, 0, 1, 0,
                      -1, 0, 0, 0,
                      0, 0, 0, 1)
    _set_matrix(cam.GetPrim(), rot)


def _build_graph():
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
        ("Clock", "isaacsim.ros2.bridge.ROS2PublishClock"),
        ("RenderProduct", "isaacsim.core.nodes.IsaacCreateRenderProduct"),
        ("CamInfo", "isaacsim.ros2.bridge.ROS2CameraInfoHelper"),
        ("TFOdomBase", "isaacsim.ros2.bridge.ROS2PublishTransformTree"),
        ("TFBaseCam", "isaacsim.ros2.bridge.ROS2PublishTransformTree"),
        ("TFCamOptical", "isaacsim.ros2.bridge.ROS2PublishRawTransformTree"),
    ] + [(n, "isaacsim.ros2.bridge.ROS2CameraHelper") for n, _, _ in cam_nodes]

    connect = [
        ("Tick.outputs:tick", "Clock.inputs:execIn"),
        ("Tick.outputs:tick", "RenderProduct.inputs:execIn"),
        ("Tick.outputs:tick", "TFOdomBase.inputs:execIn"),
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
    ]
    for n in ("Clock", "CamInfo", "TFOdomBase", "TFBaseCam", "TFCamOptical") + tuple(c[0] for c in cam_nodes):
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
        ("Clock.inputs:topicName", "clock"),
        ("RenderProduct.inputs:cameraPrim", [usdrt.Sdf.Path(CAMERA_PATH)]),
        ("RenderProduct.inputs:width", RES[0]),
        ("RenderProduct.inputs:height", RES[1]),
        ("CamInfo.inputs:topicName", "/camera/camera_info"),
        ("CamInfo.inputs:frameId", "camera_optical_frame"),
        ("CamInfo.inputs:frameSkipCount", FRAME_SKIP),
        ("TFOdomBase.inputs:parentPrim", [usdrt.Sdf.Path(ODOM_PATH)]),
        ("TFOdomBase.inputs:targetPrims", [usdrt.Sdf.Path(BASE_PATH)]),
        ("TFOdomBase.inputs:topicName", "tf"),
        ("TFBaseCam.inputs:parentPrim", [usdrt.Sdf.Path(BASE_PATH)]),
        ("TFBaseCam.inputs:targetPrims", [usdrt.Sdf.Path(CAM_LINK_PATH)]),
        ("TFBaseCam.inputs:topicName", "tf_static"),
        ("TFBaseCam.inputs:staticPublisher", True),
        ("TFCamOptical.inputs:parentFrameId", "camera_link"),
        ("TFCamOptical.inputs:childFrameId", "camera_optical_frame"),
        ("TFCamOptical.inputs:rotation", list(OPTICAL_QUAT_XYZW)),
        ("TFCamOptical.inputs:translation", [0.0, 0.0, 0.0]),
        ("TFCamOptical.inputs:topicName", "tf_static"),
        ("TFCamOptical.inputs:staticPublisher", True),
    ]
    for n, typ, topic in cam_nodes:
        values += [
            (f"{n}.inputs:type", typ),
            (f"{n}.inputs:topicName", topic),
            (f"{n}.inputs:frameId", "camera_optical_frame"),
            (f"{n}.inputs:frameSkipCount", FRAME_SKIP),
        ]
    values += [
        ("CamSemantic.inputs:enableSemanticLabels", True),
        ("CamSemantic.inputs:semanticLabelsTopicName", "/camera/semantic_labels"),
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


def _start_patrol(stage):
    old = getattr(builtins, "_fire_digger_patrol_sub", None)
    if old is not None:
        old.unsubscribe()
    if not AUTO_PATROL:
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
    print(f"[sensor_graph] AUTO_PATROL 경로 {len(pts)}점: {[(round(x, 1), round(y, 1)) for x, y in pts]}")


def main():
    stage = omni.usd.get_context().get_stage()
    _build_robot(stage)
    _build_graph()
    _start_patrol(stage)
    print(f"[sensor_graph] 완료: {GRAPH_PATH}, 카메라 {CAMERA_PATH}, FRAME_SKIP={FRAME_SKIP}. Play(▶) 시 발행 시작")


main()
