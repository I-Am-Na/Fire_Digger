"""
depth_avoid_nav_node: Nav2 없이 사방 depth 카메라만으로 나무를 피해 목표까지 가는 국소 회피 노드.
구독: 카메라별 depth(32FC1)·camera_info, /odom, /goal_pose
바닥 제거 기준: ground_reference = fixed | robot | heightmap(isaac_sim terrain_height.npy, 경사 지형 2차 통합 기본)
발행: /cmd_vel (Goal 실행 중에만 주기 발행, 대기 시 전이 직후 정지 1회 — 굴착 서버와 단일 발행자 규약), /avoid/state, /avoid/polar, /avoid/heading
액션 서버: /follow_waypoints (순찰), /navigate_to_pose (Coarse 회피 → Fine 3자유도 정밀 정렬).
단일 스레드 executor로 실행하며, 웨이포인트·포즈 접근 진행은 15Hz 제어 루프가 처리한다.
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field, fields

import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped, Twist
from nav2_msgs.action import FollowWaypoints, NavigateToPose
from nav2_msgs.msg import MissedWaypoint
from nav_msgs.msg import Odometry
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.task import Future
from rclpy.qos import (
    DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data,
)
from rcl_interfaces.msg import SetParametersResult
from sensor_msgs.msg import CameraInfo, Image, LaserScan
from std_msgs.msg import String

from ember_navigation.avoid_planner import (
    ACTIVE_STATES, ARRIVED, FAILED, IDLE, AvoidPlanner, PlannerConfig, VelocityLimiter,
)
from ember_navigation.depth_projection import (
    GROUND_REFERENCES, CameraModel, TerrainHeightMap, base_to_world, filter_obstacle_height,
    find_terrain_file, ground_heights_for_points, quaternion_to_matrix,
    remove_self_points, voxel_downsample_xy, yaw_from_quaternion,
)
from ember_navigation.fine_align import (
    FineAlignConfig, can_direct_dock, step_fine_align,
)
from ember_navigation.polar_histogram import (
    ObstacleMemory, PolarGrid, build_histogram, world_to_robot,
)

SENSOR_TIMEOUT_STATE = 'SENSOR_TIMEOUT'
FINE_ALIGN_STATE = 'FINE_ALIGN'
ACCEPTED_GOAL_FRAMES = ('', 'map', 'odom')


@dataclass
class _WaypointRun:
    """실행 중인 /follow_waypoints goal 1건의 진행 상태."""

    goal_handle: object
    poses: list
    index: int
    loops_left: int
    done: Future
    missed: list = field(default_factory=list)


@dataclass
class _PoseRun:
    """실행 중인 /navigate_to_pose goal 1건의 진행 상태 (COARSE → FINE)."""

    goal_handle: object
    gx: float
    gy: float
    gyaw: float
    done: Future
    phase: str = 'COARSE'
    fine_start_t: float | None = None
    coarse_started: bool = False


class DepthAvoidNavNode(Node):

    def __init__(self):
        super().__init__('depth_avoid_nav_node')
        self._lock = threading.RLock()
        self._cb = ReentrantCallbackGroup()
        self._bridge = CvBridge()

        self._declare_parameters()
        p = self._p

        # ---- 플래너 / 히스토그램 / 메모리 / 정밀 정렬
        self.planner = AvoidPlanner(self._planner_config())
        self.fine_cfg = self._fine_align_config()
        self.grid = PolarGrid(self.planner.cfg.num_bins)
        self.limiter = VelocityLimiter(
            ax=p('accel_x'), ay=p('accel_y'), aw=p('accel_yaw'),
            vx_min=self.planner.cfg.vx_min, vx_max=self.planner.cfg.vx_max,
            vy_max=self.planner.cfg.vy_max, wz_max=self.planner.cfg.wz_max)
        self.memory = ObstacleMemory(p('memory_duration'))
        self.ground_mode, self.terrain = self._load_ground_reference()

        # ---- 런타임 상태
        self._odom = None            # (pos(3), rot(3x3), yaw)
        self._odom_rx: float | None = None
        self._cam_rx: dict[str, float] = {}
        self._last_tick: float | None = None
        self._published_state = None
        self._last_state_pub = -1e9
        self._sensor_ok = True
        self._run: _WaypointRun | None = None   # 실행 중인 /follow_waypoints goal
        self._pose_run: _PoseRun | None = None  # 실행 중인 /navigate_to_pose goal

        # ---- 카메라 구독
        self.cameras: dict[str, CameraModel] = {}
        for name in p('camera_names'):
            cam = CameraModel(
                name=name,
                xyz=np.array(p(f'cameras.{name}.xyz'), dtype=float),
                rpy=np.array(p(f'cameras.{name}.rpy'), dtype=float),
                stride=int(p('pixel_stride')),
                depth_is_range=bool(p('depth_is_range')))
            self.cameras[name] = cam
            self.create_subscription(
                Image, p(f'cameras.{name}.depth_topic'),
                lambda msg, n=name: self._on_depth(n, msg), qos_profile_sensor_data,
                callback_group=self._cb)
            self.create_subscription(
                CameraInfo, p(f'cameras.{name}.info_topic'),
                lambda msg, n=name: self._on_info(n, msg), qos_profile_sensor_data,
                callback_group=self._cb)
            self.get_logger().info(
                f'camera [{name}] depth={p(f"cameras.{name}.depth_topic")} '
                f'xyz={cam.xyz.tolist()} rpy={cam.rpy.tolist()}')
        if not self.cameras:
            raise RuntimeError('camera_names is empty')

        self.create_subscription(Odometry, p('odom_topic'), self._on_odom,
                                 qos_profile_sensor_data, callback_group=self._cb)
        self.create_subscription(PoseStamped, p('goal_topic'), self._on_goal_pose, 10,
                                 callback_group=self._cb)

        # ---- 발행
        reliable = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.cmd_pub = self.create_publisher(Twist, p('cmd_vel_topic'), reliable)
        self.state_pub = self.create_publisher(String, p('state_topic'), latched)
        self.polar_pub = self.create_publisher(LaserScan, p('polar_topic'), reliable)
        self.heading_pub = self.create_publisher(PoseStamped, p('heading_topic'), reliable)
        self.inflated_pub = (self.create_publisher(LaserScan, p('polar_inflated_topic'), reliable)
                             if p('publish_inflated') else None)

        # ---- 웨이포인트 / 정밀 접근 액션 서버
        if p('enable_waypoint_action'):
            self._action_server = ActionServer(
                self, FollowWaypoints, p('waypoint_action_name'),
                execute_callback=self._execute_waypoints,
                goal_callback=self._on_action_goal,
                handle_accepted_callback=self._on_action_accepted,
                cancel_callback=lambda _gh: CancelResponse.ACCEPT,
                callback_group=self._cb)
        if p('enable_pose_action'):
            self._pose_server = ActionServer(
                self, NavigateToPose, p('pose_action_name'),
                execute_callback=self._execute_pose,
                goal_callback=self._on_pose_goal,
                handle_accepted_callback=self._on_pose_accepted,
                cancel_callback=lambda _gh: CancelResponse.ACCEPT,
                callback_group=self._cb)

        # ---- 파라미터로 목표 지정 (기동 시 + 런타임 ros2 param set)
        self.add_on_set_parameters_callback(self._on_set_parameters)
        gx, gy = p('goal_x'), p('goal_y')
        if math.isfinite(gx) and math.isfinite(gy):
            self._set_single_goal(gx, gy, 'parameter')

        self.create_timer(1.0 / p('control_rate'), self._control_tick, callback_group=self._cb)
        self._publish_state(IDLE, force=True)
        self.get_logger().info('depth_avoid_nav_node ready')

    # ================================================================== 파라미터
    def _declare_parameters(self) -> None:
        d = self.declare_parameter
        # 토픽
        d('odom_topic', '/odom')
        d('goal_topic', '/goal_pose')
        d('cmd_vel_topic', '/cmd_vel')
        d('state_topic', '/avoid/state')
        d('polar_topic', '/avoid/polar')
        d('polar_inflated_topic', '/avoid/polar_inflated')
        d('heading_topic', '/avoid/heading')
        d('publish_inflated', False)
        d('robot_frame', 'base_link')
        # 목표
        d('goal_x', float('nan'))
        d('goal_y', float('nan'))
        d('enable_waypoint_action', True)
        d('waypoint_action_name', 'follow_waypoints')
        d('stop_on_failure', True)
        d('enable_pose_action', True)
        d('pose_action_name', 'navigate_to_pose')
        # 정밀 접근 (FineAlignConfig 필드명 그대로, fine_ 접두사)
        for f in fields(FineAlignConfig):
            d(f'fine_{f.name}', float(f.default))
        # 카메라
        d('camera_names', ['front', 'back', 'left', 'right'])
        defaults = {
            'front': ([0.45, 0.0, 0.05], [0.0, 0.0, 0.0]),
            'back': ([-0.45, 0.0, 0.05], [0.0, 0.0, math.pi]),
            'left': ([0.0, 0.15, 0.05], [0.0, 0.0, math.pi / 2.0]),
            'right': ([0.0, -0.15, 0.05], [0.0, 0.0, -math.pi / 2.0]),
        }
        for name in self.get_parameter('camera_names').value:
            xyz, rpy = defaults.get(name, ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]))
            d(f'cameras.{name}.depth_topic', f'/spot/{name}/depth')
            d(f'cameras.{name}.info_topic', f'/spot/{name}/camera_info')
            d(f'cameras.{name}.xyz', xyz)
            d(f'cameras.{name}.rpy', rpy)
        d('pixel_stride', 4)
        d('depth_is_range', False)
        # depth 전처리 / 바닥 제거
        d('min_depth', 0.15)
        d('max_depth', 15.0)
        d('obstacle_min_height', 0.1)
        d('obstacle_max_height', 1.5)
        d('ground_z', 0.0)              # ground_reference='fixed' 일 때의 지면 높이
        d('height_reference', 'odom')   # 'odom': odom z 사용 | 'fixed': base_height 고정값 사용
        d('ground_reference', 'fixed')  # 'fixed' | 'robot'(odom z - base_height) | 'heightmap'(지형 높이맵)
        d('terrain_height_file', '')    # heightmap 모드 .npy 경로. 비우면 저장소 isaac_sim/postfire_world_refined 자동 탐색
        d('base_height', 0.5)
        d('self_filter_margin', 0.1)
        d('memory_duration', 1.5)
        d('voxel_size', 0.05)
        d('hist_percentile', 0.05)
        d('hist_min_points', 2)
        # 제어 루프 / 안전
        d('control_rate', 15.0)
        d('sensor_timeout', 0.5)
        d('publish_zero_when_idle', False)   # True 면 대기 중에도 매 주기 정지 명령 → 굴착 서버 /cmd_vel 과 충돌
        d('accel_x', 0.6)
        d('accel_y', 0.6)
        d('accel_yaw', 1.5)
        # 플래너 (PlannerConfig 필드명 그대로)
        for f in fields(PlannerConfig):
            if f.name == 'max_range':
                continue  # max_depth와 동일하게 사용
            d(f.name, int(f.default) if isinstance(f.default, int) else float(f.default))

    def _p(self, name: str):
        return self.get_parameter(name).value

    def _load_ground_reference(self) -> tuple[str, TerrainHeightMap | None]:
        """ground_reference 파라미터 해석. heightmap 로드 실패 시 robot 기준으로 대체 (높이맵 없이도 실행 가능)."""
        mode = str(self._p('ground_reference')).strip().lower()
        if mode not in GROUND_REFERENCES:
            self.get_logger().warn(f'ground_reference "{mode}" 알 수 없음 → robot 사용 ({GROUND_REFERENCES})')
            mode = 'robot'
        if mode != 'heightmap':
            self.get_logger().info(f'ground reference: {mode}')
            return mode, None
        path = str(self._p('terrain_height_file')).strip()
        found = path or find_terrain_file()
        if not found:
            self.get_logger().warn('terrain_height.npy 를 찾지 못함 → robot 기준(odom z - base_height)으로 대체')
            return 'robot', None
        try:
            terrain = TerrainHeightMap.load(found)
        except (OSError, ValueError, KeyError) as exc:
            self.get_logger().warn(f'heightmap 로드 실패({found}): {exc} → robot 기준으로 대체')
            return 'robot', None
        ny, nx = terrain.heights.shape
        self.get_logger().info(
            f'ground reference: heightmap {found} ({nx}x{ny}, res={terrain.resolution} m, '
            f'origin=({terrain.origin_x}, {terrain.origin_y})); 맵 밖은 robot 기준')
        return 'heightmap', terrain

    def _planner_config(self) -> PlannerConfig:
        kwargs = {f.name: self._p(f.name) for f in fields(PlannerConfig) if f.name != 'max_range'}
        kwargs['max_range'] = float(self._p('max_depth'))
        return PlannerConfig(**kwargs)

    def _fine_align_config(self) -> FineAlignConfig:
        kwargs = {f.name: float(self._p(f'fine_{f.name}')) for f in fields(FineAlignConfig)}
        return FineAlignConfig(**kwargs)

    def _on_set_parameters(self, params) -> SetParametersResult:
        """런타임에 goal_x/goal_y가 바뀌면 둘 다 유한값일 때 새 목표로 사용."""
        changed = {prm.name: prm.value for prm in params}
        if 'goal_x' in changed or 'goal_y' in changed:
            gx = changed.get('goal_x', self._p('goal_x'))
            gy = changed.get('goal_y', self._p('goal_y'))
            if gx is not None and gy is not None and math.isfinite(gx) and math.isfinite(gy):
                # 콜백 반환 후 값이 확정되므로 타이머 스레드에서 적용해도 무방
                self._set_single_goal(float(gx), float(gy), 'parameter')
        return SetParametersResult(successful=True)

    # ================================================================== 센서 콜백
    def _on_info(self, name: str, msg: CameraInfo) -> None:
        k = msg.k
        if k[0] <= 0.0 or k[4] <= 0.0:
            return
        with self._lock:
            self.cameras[name].update_intrinsics(k[0], k[4], k[2], k[5], msg.width, msg.height)

    def _on_odom(self, msg: Odometry) -> None:
        q = msg.pose.pose.orientation
        pos = msg.pose.pose.position
        with self._lock:
            self._odom = (np.array([pos.x, pos.y, pos.z]),
                          quaternion_to_matrix(q.x, q.y, q.z, q.w),
                          yaw_from_quaternion(q.x, q.y, q.z, q.w))
            self._odom_rx = self._now()

    def _on_depth(self, name: str, msg: Image) -> None:
        """depth 1프레임 → 장애물 점(odom 좌표)으로 변환해 메모리에 저장."""
        cam = self.cameras[name]
        with self._lock:
            odom = self._odom
        if not cam.ready or odom is None:
            return
        depth = self._decode_depth(msg)
        if depth is None:
            return
        try:
            pts = cam.project(depth, self._p('min_depth'), self._p('max_depth'))
        except ValueError as exc:
            self.get_logger().warn(f'{exc} (camera_info와 이미지 해상도 불일치)',
                                   throttle_duration_sec=5.0)
            return
        cfg = self.planner.cfg
        pts = remove_self_points(pts, cfg.half_length, cfg.half_width,
                                 self._p('self_filter_margin'))
        pos, rot, _ = odom
        if self._p('height_reference') == 'fixed':
            pos = np.array([pos[0], pos[1], self._p('ground_z') + self._p('base_height')])
        world = base_to_world(pts, rot, pos)
        ground = ground_heights_for_points(
            world, self.ground_mode, self._p('ground_z'),
            robot_ground_z=float(pos[2]) - self._p('base_height'), terrain=self.terrain)
        world = filter_obstacle_height(world, ground,
                                       self._p('obstacle_min_height'),
                                       self._p('obstacle_max_height'))
        xy = voxel_downsample_xy(world[:, :2], self._p('voxel_size'))
        now = self._now()
        with self._lock:
            self.memory.add(name, now, xy)
            self._cam_rx[name] = now

    def _decode_depth(self, msg: Image):
        try:
            img = self._bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
        except Exception as exc:  # noqa: BLE001 - cv_bridge 예외 타입이 다양함
            self.get_logger().warn(f'depth decode failed: {exc}', throttle_duration_sec=5.0)
            return None
        if msg.encoding == '16UC1':      # mm 단위 depth 호환
            return img.astype(np.float32) * 0.001
        if msg.encoding != '32FC1':
            self.get_logger().warn(f'unsupported depth encoding {msg.encoding}',
                                   throttle_duration_sec=5.0)
            return None
        return img

    # ================================================================== 목표 입력
    def _on_goal_pose(self, msg: PoseStamped) -> None:
        if msg.header.frame_id not in ACCEPTED_GOAL_FRAMES:
            self.get_logger().warn(
                f'goal frame "{msg.header.frame_id}" is not map/odom; using coordinates as-is')
        self._set_single_goal(msg.pose.position.x, msg.pose.position.y, 'goal_pose')

    def _set_single_goal(self, x: float, y: float, source: str) -> None:
        with self._lock:
            self._finish_run('aborted', 'preempted by a single goal')   # 실행 중 액션 선점
            self._finish_pose_run('aborted', 'preempted by a single goal')
            self.planner.set_goal(x, y)
            self.limiter.reset()
        self.get_logger().info(f'new goal from {source}: ({x:.2f}, {y:.2f})')

    # ================================================================== 웨이포인트 액션
    # 단일 스레드 executor에서 동작하도록 execute 콜백은 코루틴으로 Future만 기다리고,
    # 웨이포인트 진행·취소 처리는 15Hz 제어 루프(_advance_waypoints)가 담당한다.
    def _on_action_goal(self, goal_request) -> GoalResponse:
        if not goal_request.poses:
            self.get_logger().warn('follow_waypoints rejected: empty poses')
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def _on_action_accepted(self, goal_handle) -> None:
        req = goal_handle.request
        with self._lock:
            self._finish_run('aborted', 'preempted by a newer follow_waypoints goal')
            self._finish_pose_run('aborted', 'preempted by a follow_waypoints goal')
            run = _WaypointRun(goal_handle=goal_handle, poses=list(req.poses),
                               index=min(int(req.goal_index), len(req.poses) - 1),
                               loops_left=int(req.number_of_loops), done=Future())
            self._run = run
            self._start_waypoint(run)
        goal_handle.execute()

    async def _execute_waypoints(self, goal_handle):
        run = self._run
        if run is None or run.goal_handle is not goal_handle:
            goal_handle.abort()
            return FollowWaypoints.Result()
        outcome, result = await run.done
        getattr(goal_handle, {'succeeded': 'succeed', 'canceled': 'canceled'}.get(outcome, 'abort'))()
        return result

    def _start_waypoint(self, run: '_WaypointRun') -> None:
        pos = run.poses[run.index].pose.position
        self.planner.set_goal(pos.x, pos.y)
        self.limiter.reset()
        fb = FollowWaypoints.Feedback()
        fb.current_waypoint = run.index
        run.goal_handle.publish_feedback(fb)
        self.get_logger().info(
            f'waypoint {run.index + 1}/{len(run.poses)}: ({pos.x:.2f}, {pos.y:.2f})')

    def _finish_run(self, outcome: str, msg: str = '', error_code: int = 0) -> None:
        """실행 중 액션을 종료 (outcome: succeeded | aborted | canceled)."""
        run, self._run = self._run, None
        if run is None or run.done.done():
            return
        result = FollowWaypoints.Result()
        result.missed_waypoints = run.missed
        result.error_code = error_code
        result.error_msg = msg
        if outcome == 'aborted' and not error_code:
            result.error_code = FollowWaypoints.Result.UNKNOWN
        run.done.set_result((outcome, result))
        text = f'follow_waypoints {outcome}' + (f': {msg}' if msg else '')
        if outcome == 'succeeded':
            self.get_logger().info(text)
        else:
            self.get_logger().warn(text)

    def _cancel_waypoint_run(self) -> None:
        """/follow_waypoints 취소: 즉시 정지 명령 1회 발행 후 canceled 로 종료.

        planner.clear_goal() 이 상태를 IDLE 로 바꿔 다음 틱에 '상태 전이 정지'가 나가지 않으므로 여기서 직접 정지시킨다.
        """
        self.planner.clear_goal('canceled')
        self.limiter.reset()
        self.cmd_pub.publish(Twist())
        self._finish_run('canceled')
        self._publish_state(IDLE)

    def _advance_waypoints(self) -> None:
        """제어 루프마다 호출: 취소 확인, ARRIVED/FAILED 시 다음 웨이포인트로 진행."""
        run = self._run
        if run is None:
            return
        if run.goal_handle.is_cancel_requested:
            self._cancel_waypoint_run()
            return
        state = self.planner.state
        if state == FAILED:
            run.missed.append(MissedWaypoint(
                index=run.index, goal=run.poses[run.index],
                error_code=FollowWaypoints.Result.TASK_EXECUTOR_FAILED))
            if self._p('stop_on_failure'):
                self._finish_run('aborted', f'waypoint {run.index} failed: {self.planner.reason}',
                                 FollowWaypoints.Result.TASK_EXECUTOR_FAILED)
                return
        if state not in (ARRIVED, FAILED):
            return
        run.index += 1
        if run.index >= len(run.poses):
            if run.loops_left <= 0:
                code = FollowWaypoints.Result.TASK_EXECUTOR_FAILED if run.missed else 0
                msg = f'{len(run.missed)} waypoint(s) missed' if run.missed else ''
                self._finish_run('succeeded', msg, code)
                return
            run.loops_left -= 1
            run.index = 0
        self._start_waypoint(run)

    # ================================================================== 정밀 접근 액션 (/navigate_to_pose)
    def _on_pose_goal(self, goal_request) -> GoalResponse:
        p = goal_request.pose.pose.position
        if not (math.isfinite(p.x) and math.isfinite(p.y)):
            self.get_logger().warn('navigate_to_pose rejected: non-finite position')
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def _on_pose_accepted(self, goal_handle) -> None:
        ps = goal_handle.request.pose
        if ps.header.frame_id not in ACCEPTED_GOAL_FRAMES:
            self.get_logger().warn(
                f'navigate_to_pose frame "{ps.header.frame_id}" is not map/odom; using coordinates as-is')
        pos = ps.pose.position
        q = ps.pose.orientation
        gyaw = yaw_from_quaternion(q.x, q.y, q.z, q.w)
        with self._lock:
            self._finish_run('aborted', 'preempted by navigate_to_pose')
            self._finish_pose_run('aborted', 'preempted by a newer navigate_to_pose goal')
            self.planner.clear_goal('new navigate_to_pose')
            self.limiter.reset()
            self._pose_run = _PoseRun(
                goal_handle=goal_handle,
                gx=float(pos.x),
                gy=float(pos.y),
                gyaw=float(gyaw),
                done=Future(),
            )
        self.get_logger().info(
            f'navigate_to_pose accepted: ({pos.x:.2f}, {pos.y:.2f}, yaw={math.degrees(gyaw):.1f}deg)')
        goal_handle.execute()

    async def _execute_pose(self, goal_handle):
        pr = self._pose_run
        if pr is None or pr.goal_handle is not goal_handle:
            goal_handle.abort()
            return NavigateToPose.Result()
        outcome, result = await pr.done
        getattr(goal_handle, {'succeeded': 'succeed', 'canceled': 'canceled'}.get(outcome, 'abort'))()
        return result

    def _finish_pose_run(self, outcome: str, msg: str = '') -> None:
        pr, self._pose_run = self._pose_run, None
        if pr is None or pr.done.done():
            return
        result = NavigateToPose.Result()
        pr.done.set_result((outcome, result))
        text = f'navigate_to_pose {outcome}' + (f': {msg}' if msg else '')
        if outcome == 'succeeded':
            self.get_logger().info(text)
        else:
            self.get_logger().warn(text)

    def _publish_pose_feedback(self, pr: '_PoseRun', pos: np.ndarray, yaw: float) -> None:
        fb = NavigateToPose.Feedback()
        fb.current_pose.header.stamp = self.get_clock().now().to_msg()
        fb.current_pose.header.frame_id = 'map'
        fb.current_pose.pose.position.x = float(pos[0])
        fb.current_pose.pose.position.y = float(pos[1])
        fb.current_pose.pose.position.z = float(pos[2])
        fb.current_pose.pose.orientation.z = math.sin(yaw * 0.5)
        fb.current_pose.pose.orientation.w = math.cos(yaw * 0.5)
        fb.distance_remaining = float(math.hypot(pr.gx - float(pos[0]), pr.gy - float(pos[1])))
        pr.goal_handle.publish_feedback(fb)

    def _step_pose_run(self, hist: np.ndarray, pos: np.ndarray, yaw: float, now: float, dt: float) -> bool:
        """활성 /navigate_to_pose 처리. True면 이번 틱의 /cmd_vel 발행을 직접 완료함."""
        pr = self._pose_run
        if pr is None:
            return False

        if pr.goal_handle.is_cancel_requested:
            self.planner.clear_goal('canceled')
            self.limiter.reset()
            self.cmd_pub.publish(Twist())
            self._finish_pose_run('canceled', 'canceled by client')
            self._publish_state(IDLE)
            return True

        rx, ry = float(pos[0]), float(pos[1])

        # 1) COARSE 단계: 근거리 직진 도킹 가능하면 바로 FINE 진입, 아니면 AvoidPlanner 실행
        if pr.phase == 'COARSE':
            if can_direct_dock(rx, ry, yaw, pr.gx, pr.gy, hist, self.grid, self.planner.extent, self.fine_cfg):
                pr.phase = 'FINE'
                pr.fine_start_t = now
                self.planner.clear_goal('entering fine align')
                self.limiter.reset()
                self.get_logger().info('navigate_to_pose: COARSE → FINE (direct dock)')
            elif not pr.coarse_started:
                pr.coarse_started = True
                self.planner.set_goal(pr.gx, pr.gy)
                self.limiter.reset()
                return False
            else:
                return False

        # 2) FINE 단계: 3자유도(vx, vy, wz) Closed-Loop 정밀 정렬
        elapsed = max(0.0, now - (pr.fine_start_t if pr.fine_start_t is not None else now))
        res = step_fine_align(
            rx, ry, yaw, pr.gx, pr.gy, pr.gyaw,
            hist, self.grid, self.planner.extent, self.fine_cfg, elapsed,
        )
        self._publish_pose_feedback(pr, pos, yaw)

        if res.done:
            self.limiter.reset()
            self.cmd_pub.publish(Twist())
            self._finish_pose_run('succeeded' if res.success else 'aborted', res.reason)
            self._publish_state(ARRIVED if res.success else FAILED)
            return True

        vx, vy, wz = self.limiter(res.vx, res.vy, res.wz, dt)
        self.cmd_pub.publish(self._twist(vx, vy, wz))
        self._publish_state(FINE_ALIGN_STATE)
        return True

    def _advance_pose_after_coarse(self, pos: np.ndarray, yaw: float, now: float) -> None:
        """COARSE 단계에서 AvoidPlanner 완료/실패 시 FINE 전환 또는 abort 처리."""
        pr = self._pose_run
        if pr is None or pr.phase != 'COARSE':
            return
        self._publish_pose_feedback(pr, pos, yaw)
        state = self.planner.state
        if state == ARRIVED:
            pr.phase = 'FINE'
            pr.fine_start_t = now
            self.planner.clear_goal('coarse arrived -> fine align')
            self.limiter.reset()
            self.get_logger().info('navigate_to_pose: COARSE arrived → FINE')
        elif state == FAILED:
            self._finish_pose_run('aborted', f'coarse nav failed: {self.planner.reason}')

    # ================================================================== 제어 루프 (15Hz)
    def _control_tick(self) -> None:
        now = self._now()
        with self._lock:
            dt = 0.0 if self._last_tick is None else max(now - self._last_tick, 0.0)
            self._last_tick = now

            # 센서 중단 상태에서도 액션 취소 요청이 영구 대기하지 않도록 선처리
            if self._pose_run is not None and self._pose_run.goal_handle.is_cancel_requested:
                self.planner.clear_goal('canceled')
                self.limiter.reset()
                self.cmd_pub.publish(Twist())
                self._finish_pose_run('canceled', 'canceled by client')
                self._publish_state(IDLE)
                return
            if self._run is not None and self._run.goal_handle.is_cancel_requested:
                self._cancel_waypoint_run()
                return

            stale = self._stale_sensors(now)
            if stale:
                # 안전: 센서가 sensor_timeout 이상 끊기면 즉시 정지 (가속 제한 무시)
                if self._sensor_ok:
                    never = [n for n in stale if (n == 'odom' and self._odom_rx is None)
                             or (n != 'odom' and n not in self._cam_rx)]
                    if len(never) == len(stale):   # 기동 직후: 한 번도 수신하지 못한 센서만 남음
                        self.get_logger().info(f'waiting for first data: {", ".join(stale)}')
                    else:
                        self.get_logger().warn(f'sensor timeout: {", ".join(stale)} → stop')
                self._sensor_ok = False
                self.limiter.reset()
                active = (self.planner.state in ACTIVE_STATES or self._pose_run is not None
                          or self._run is not None)
                # 실행 중 Goal 이 있을 때만 안전 정지 발행. 대기(IDLE) 중에는 발행하지 않는다:
                # 굴착 서버가 /cmd_vel 을 쥐고 후진 견인 중일 수 있음 (INTERFACE_SPEC 1.2 단일 발행자 규약)
                if active:
                    self.cmd_pub.publish(Twist())
                self._publish_state(SENSOR_TIMEOUT_STATE if active else self.planner.state)
                return
            if not self._sensor_ok:
                self.get_logger().info('sensors recovered')
                self._sensor_ok = True
                self.planner.reset_stall()

            pos, _, yaw = self._odom
            xy = world_to_robot(self.memory.points(now), pos[0], pos[1], yaw)
            hist = build_histogram(xy, self.grid, self.planner.cfg.max_range,
                                   self._p('hist_percentile'), self._p('hist_min_points'))

            if self._step_pose_run(hist, pos, yaw, now, dt):
                return

            prev_state = self.planner.state
            out = self.planner.step(hist, float(pos[0]), float(pos[1]), yaw, now)

            if out.state in ACTIVE_STATES:
                vx, vy, wz = self.limiter(out.vx, out.vy, out.wz, dt)
                self.cmd_pub.publish(self._twist(vx, vy, wz))
            else:
                # IDLE / ARRIVED / FAILED: 즉시 정지
                self.limiter.reset()
                if self._p('publish_zero_when_idle') or prev_state != out.state:
                    self.cmd_pub.publish(Twist())

            if out.state != prev_state:
                self.get_logger().info(f'{prev_state} → {out.state}: {out.reason}')
            self._advance_pose_after_coarse(pos, yaw, now)
            self._advance_waypoints()
            self._publish_state(out.state)
            self._publish_debug(hist, out)

    def _stale_sensors(self, now: float) -> list[str]:
        """sensor_timeout 이상 갱신되지 않은 입력 목록 (camera_info 미수신 카메라 포함)."""
        timeout = self._p('sensor_timeout')
        stale = [n for n in self.cameras
                 if n not in self._cam_rx or now - self._cam_rx[n] > timeout]
        if self._odom_rx is None or now - self._odom_rx > timeout:
            stale.append('odom')
        return stale

    # ================================================================== 발행 헬퍼
    def _publish_state(self, state: str, force: bool = False) -> None:
        """상태가 바뀌었거나 1초가 지났을 때만 발행 (TRANSIENT_LOCAL)."""
        now = time.monotonic()
        if force or state != self._published_state or now - self._last_state_pub > 1.0:
            self.state_pub.publish(String(data=state))
            self._published_state = state
            self._last_state_pub = now

    def _publish_debug(self, hist: np.ndarray, out) -> None:
        stamp = self.get_clock().now().to_msg()
        frame = self._p('robot_frame')
        self.polar_pub.publish(self._scan(hist, stamp, frame))
        if self.inflated_pub is not None and out.inflated is not None:
            self.inflated_pub.publish(self._scan(out.inflated, stamp, frame))
        if out.heading is not None:
            msg = PoseStamped()
            msg.header.stamp = stamp
            msg.header.frame_id = frame
            msg.pose.orientation.z = math.sin(out.heading / 2.0)
            msg.pose.orientation.w = math.cos(out.heading / 2.0)
            self.heading_pub.publish(msg)

    def _scan(self, ranges: np.ndarray, stamp, frame: str) -> LaserScan:
        """칸별 거리 → LaserScan. 관측 없는 칸(max_range)은 inf로 표시해 RViz에서 숨긴다."""
        max_range = self.planner.cfg.max_range
        msg = LaserScan()
        msg.header.stamp = stamp
        msg.header.frame_id = frame
        msg.angle_min = float(self.grid.centers[0])
        msg.angle_max = float(self.grid.centers[-1])
        msg.angle_increment = float(self.grid.increment)
        msg.range_min = 0.0
        msg.range_max = float(max_range)
        msg.ranges = [float('inf') if r >= max_range else float(r) for r in ranges]
        return msg

    @staticmethod
    def _twist(vx: float, vy: float, wz: float) -> Twist:
        t = Twist()
        t.linear.x, t.linear.y, t.angular.z = vx, vy, wz
        return t

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def stop_robot(self) -> None:
        self.cmd_pub.publish(Twist())


def main(args=None):
    rclpy.init(args=args)
    node = DepthAvoidNavNode()
    # rclpy MultiThreadedExecutor는 고빈도 콜백(/clock 100Hz + depth 4×15Hz)에서
    # 제어 루프가 4Hz 이하로 떨어지는 것이 확인되어 단일 스레드로 실행한다.
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            node.stop_robot()
        except Exception:  # noqa: BLE001 - 종료 중 컨텍스트 무효화 가능
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
