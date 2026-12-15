"""Spot 몸체에 회피용 depth 카메라 4대(front/back/left/right)를 달고 /spot/<name>/depth·camera_info 를 ROS 2 로 발행. Script Editor 실행.
연동: ros2_ws/src/ember_navigation/config/depth_avoid_nav.yaml(C 파트 depth_avoid_nav_node)의 camera_names·cameras.*.xyz/rpy 와 같은 장착 자세.
  depth 32FC1(m, distance_to_image_plane → depth_is_range=false), Sensor Data QoS(BEST_EFFORT), 해상도 RES(기본 320×240, 노드가 camera_info로 처리).
순서: spot_goto.py → setup_sensor_graph.py → 이 스크립트 → Play. spot_goto.py 를 다시 실행하면 카메라가 지워지므로 다시 실행.
  회피 주행(depth_avoid_nav.launch.py)에는 setup_sensor_graph.py 필수(/odom·/clock 발행). depth 토픽만 확인할 때만 생략 가능.
INTERFACE_SPEC 미등록 토픽(하위 호환 추가) — 스펙 반영 필요. 기존 파일은 바꾸지 않음.
"""
import math

import omni.graph.core as og
import omni.usd
import usdrt.Sdf
from pxr import Gf, Usd, UsdGeom

# ---------------- 설정 ----------------
SPOT_PATH = "/World/Spot"
SPOT_BODY_NAME = "body"                # = base_link (setup_sensor_graph.py 와 동일)
GRAPH_PATH = "/World/ROS_AvoidDepthGraph"
# depth_avoid_nav.yaml 과 같은 값: (이름, xyz[m] base_link 기준, yaw[deg]). pitch·roll 0 (수평)
CAMERAS = [
    ("front", (0.45, 0.0, 0.05), 0.0),
    ("back", (-0.45, 0.0, 0.05), 180.0),
    ("left", (0.0, 0.15, 0.05), 90.0),
    ("right", (0.0, -0.15, 0.05), -90.0),
]
TOPIC_FMT = "/spot/{name}/depth"
INFO_TOPIC_FMT = "/spot/{name}/camera_info"
FRAME_ID_FMT = "spot_{name}_camera_optical_frame"   # 노드는 frame_id 대신 yaml xyz/rpy 를 씀 (참고용)
RES = (320, 240)                       # 640×480(1.2MB)은 4대면 DDS 손실 위험 → 0.3MB/장
FOCAL_MM = 8.0                         # hFOV ≈ 105° → 4대(90° 간격)가 겹치게
H_APERTURE_MM = 20.955
CLIP_M = (0.05, 20.0)
FRAME_SKIP = 5                         # 렌더 60fps 기준 ≈10Hz → ros2 topic hz 실측 후 조정 (노드 sensor_timeout 0.5s)
if "RENDER_HZ" in globals():
    FRAME_SKIP = max(0, round(RENDER_HZ / 11) - 1)

# USD 카메라(-Z 전방, +Y 상방) → 장착 링크(X 전방, Z 상방). 행 = 카메라 축의 링크 좌표 (setup_sensor_graph.py 와 동일)
CAM_ROT = Gf.Matrix4d(0, -1, 0, 0,
                      0, 0, 1, 0,
                      -1, 0, 0, 0,
                      0, 0, 0, 1)


def _set_matrix(prim, m):
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTransformOp().Set(m)


def _find_body(stage):
    root = stage.GetPrimAtPath(SPOT_PATH)
    if not root.IsValid():
        return None
    for p in Usd.PrimRange(root):
        if p.GetName() == SPOT_BODY_NAME:
            return p
    return None


def _build_cameras(stage, body_path):
    """body/avoid_cam_<name>(위치·yaw) / Camera 생성. {name: camera_path} 반환."""
    u = 1.0 / UsdGeom.GetStageMetersPerUnit(stage)
    paths = {}
    for name, xyz, yaw_deg in CAMERAS:
        link_path = f"{body_path}/avoid_cam_{name}"
        if stage.GetPrimAtPath(link_path).IsValid():
            stage.RemovePrim(link_path)
        link = UsdGeom.Xform.Define(stage, link_path)
        m = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw_deg))
        m.SetTranslateOnly(Gf.Vec3d(*[v * u for v in xyz]))
        _set_matrix(link.GetPrim(), m)
        cam = UsdGeom.Camera.Define(stage, f"{link_path}/Camera")
        cam.CreateFocalLengthAttr(FOCAL_MM)
        cam.CreateHorizontalApertureAttr(H_APERTURE_MM)
        cam.CreateVerticalApertureAttr(H_APERTURE_MM * RES[1] / RES[0])
        cam.CreateClippingRangeAttr(Gf.Vec2f(CLIP_M[0] * u, CLIP_M[1] * u))
        _set_matrix(cam.GetPrim(), CAM_ROT)
        paths[name] = f"{link_path}/Camera"
    return paths


def _build_graph(cam_paths):
    stage = omni.usd.get_context().get_stage()
    if stage.GetPrimAtPath(GRAPH_PATH).IsValid():
        stage.RemovePrim(GRAPH_PATH)
    keys = og.Controller.Keys
    create = [
        ("Tick", "omni.graph.action.OnPlaybackTick"),
        ("Context", "isaacsim.ros2.bridge.ROS2Context"),
        ("SensorQoS", "isaacsim.ros2.bridge.ROS2QoSProfile"),
    ]
    connect, values = [], [
        ("Context.inputs:useDomainIDEnvVar", True),       # launch_isaac.sh 의 ROS_DOMAIN_ID
        ("SensorQoS.inputs:createProfile", "Sensor Data"),  # BEST_EFFORT, VOLATILE, KEEP_LAST(5)
    ]
    for name, path in cam_paths.items():
        rp, dep, info = f"RP_{name}", f"Depth_{name}", f"Info_{name}"
        create += [
            (rp, "isaacsim.core.nodes.IsaacCreateRenderProduct"),
            (dep, "isaacsim.ros2.bridge.ROS2CameraHelper"),
            (info, "isaacsim.ros2.bridge.ROS2CameraInfoHelper"),
        ]
        connect += [("Tick.outputs:tick", f"{rp}.inputs:execIn")]
        for n in (dep, info):
            connect += [
                (f"{rp}.outputs:execOut", f"{n}.inputs:execIn"),
                (f"{rp}.outputs:renderProductPath", f"{n}.inputs:renderProductPath"),
                ("Context.outputs:context", f"{n}.inputs:context"),
                ("SensorQoS.outputs:qosProfile", f"{n}.inputs:qosProfile"),
            ]
        frame_id = FRAME_ID_FMT.format(name=name)
        values += [
            (f"{rp}.inputs:cameraPrim", [usdrt.Sdf.Path(path)]),
            (f"{rp}.inputs:width", RES[0]),
            (f"{rp}.inputs:height", RES[1]),
            (f"{dep}.inputs:type", "depth"),
            (f"{dep}.inputs:topicName", TOPIC_FMT.format(name=name)),
            (f"{dep}.inputs:frameId", frame_id),
            (f"{dep}.inputs:frameSkipCount", FRAME_SKIP),
            (f"{info}.inputs:topicName", INFO_TOPIC_FMT.format(name=name)),
            (f"{info}.inputs:frameId", frame_id),
            (f"{info}.inputs:frameSkipCount", FRAME_SKIP),
        ]
    og.Controller.edit(
        {"graph_path": GRAPH_PATH, "evaluator_name": "execution"},
        {keys.CREATE_NODES: create, keys.CONNECT: connect, keys.SET_VALUES: values},
    )


def main():
    stage = omni.usd.get_context().get_stage()
    body = _find_body(stage)
    if body is None:
        print(f"[avoid_sensors] 중단: {SPOT_PATH} 아래 '{SPOT_BODY_NAME}' 없음 → spot_goto.py 먼저 실행 (\"Spot 배치 완료\" 확인)")
        return
    cam_paths = _build_cameras(stage, str(body.GetPath()))
    _build_graph(cam_paths)
    hfov = math.degrees(2 * math.atan(H_APERTURE_MM / 2 / FOCAL_MM))
    print(f"[avoid_sensors] 완료: {GRAPH_PATH}, 카메라 {len(cam_paths)}대 {RES[0]}x{RES[1]} hFOV≈{hfov:.0f}°, "
          f"FRAME_SKIP={FRAME_SKIP}. Play(▶) 시 발행")
    for name, xyz, yaw in CAMERAS:
        print(f"[avoid_sensors]   {name:5s} {TOPIC_FMT.format(name=name)} · {INFO_TOPIC_FMT.format(name=name)}  "
              f"xyz={xyz} yaw={yaw:.0f}°")


main()
