"""
fake_sim_node: Isaac Sim 없이 depth_avoid_nav_node를 폐루프 검증하기 위한 경량 2D 시뮬레이터 (테스트 전용).
/cmd_vel을 적분해 /clock·/odom·TF(odom→base_link)를 발행하고,
원기둥 나무+지면을 ray-casting해 카메라별 depth(32FC1)·camera_info를 만든다.
몸체가 나무와 겹치면 이동을 막고 /fake_sim/collision을 발행한다. RViz용 /fake_sim/trees 마커 제공.
"""
from __future__ import annotations

import json
import math
import time

import numpy as np
import rclpy
from builtin_interfaces.msg import Time
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

from ember_navigation.depth_projection import CameraModel


def _stamp(t: float) -> Time:
    sec = int(math.floor(t))
    return Time(sec=sec, nanosec=int((t - sec) * 1e9))


class FakeSimNode(Node):

    def __init__(self):
        # 이 노드가 /clock의 발행 주체이므로 sim time을 쓰지 않는다
        super().__init__('fake_sim_node',
                         parameter_overrides=[Parameter('use_sim_time', value=False)])
        d = self.declare_parameter
        d('physics_rate', 100.0)
        d('camera_rate', 15.0)
        d('odom_rate', 50.0)
        d('initial_x', 0.0)
        d('initial_y', 0.0)
        d('initial_yaw', 0.0)
        d('base_height', 0.5)
        d('cmd_timeout', 0.5)
        d('vel_time_constant', 0.15)       # 보행 정책의 속도 추종 지연 흉내 (1차 지연)
        d('half_length', 0.55)
        d('half_width', 0.25)
        d('trees_x', [0.0])
        d('trees_y', [0.0])
        d('trees_r', [0.0])
        d('tree_height', 6.0)
        d('image_width', 160)
        d('image_height', 120)
        d('hfov_deg', 90.0)
        d('max_depth', 15.0)
        d('depth_noise_std', 0.01)
        d('nan_ratio', 0.01)               # 무효 픽셀 비율 (NaN 필터 검증용)
        d('publish_cameras', True)         # 런타임 false → 센서 끊김(타임아웃 정지) 검증
        d('camera_names', ['front', 'back', 'left', 'right'])
        for name in self.get_parameter('camera_names').value:
            d(f'cameras.{name}.depth_topic', f'/spot/{name}/depth')
            d(f'cameras.{name}.info_topic', f'/spot/{name}/camera_info')
            d(f'cameras.{name}.xyz', [0.0, 0.0, 0.0])
            d(f'cameras.{name}.rpy', [0.0, 0.0, 0.0])
        p = lambda n: self.get_parameter(n).value  # noqa: E731

        # ---- 월드 (반지름 0 이하 나무는 무시: 빈 씬 기본값 처리)
        tx, ty, tr = (np.array(p(k), dtype=float) for k in ('trees_x', 'trees_y', 'trees_r'))
        if not (len(tx) == len(ty) == len(tr)):
            raise ValueError('trees_x / trees_y / trees_r length mismatch')
        keep = tr > 0.0
        self.trees = np.stack([tx[keep], ty[keep], tr[keep]], axis=1) if np.any(keep) \
            else np.empty((0, 3))
        self.tree_h = float(p('tree_height'))

        # ---- 로봇 상태
        self.x, self.y, self.yaw = p('initial_x'), p('initial_y'), p('initial_yaw')
        self.v = np.zeros(3)          # 실제 속도 (vx, vy, wz) - 로봇 좌표
        self.cmd = np.zeros(3)
        self.cmd_wall = -1e9
        self.sim_time = 0.0
        self.collisions = 0
        self._last_collision_log = -1e9
        self.hl, self.hw = p('half_length'), p('half_width')
        self.base_h = p('base_height')

        # ---- 카메라 모델 (stride 1로 전 픽셀 광선 사용)
        w, h = int(p('image_width')), int(p('image_height'))
        fx = (w / 2.0) / math.tan(math.radians(p('hfov_deg')) / 2.0)
        self.info_template = (w, h, fx, fx, (w - 1) / 2.0, (h - 1) / 2.0)
        self.cams = []
        for name in p('camera_names'):
            cam = CameraModel(name=name, xyz=np.array(p(f'cameras.{name}.xyz'), dtype=float),
                              rpy=np.array(p(f'cameras.{name}.rpy'), dtype=float), stride=1)
            cam.update_intrinsics(fx, fx, (w - 1) / 2.0, (h - 1) / 2.0, w, h)
            depth_pub = self.create_publisher(Image, p(f'cameras.{name}.depth_topic'),
                                              qos_profile_sensor_data)
            info_pub = self.create_publisher(CameraInfo, p(f'cameras.{name}.info_topic'),
                                             qos_profile_sensor_data)
            self.cams.append((cam, depth_pub, info_pub))
        self.rng = np.random.default_rng(0)

        # ---- 입출력
        self.create_subscription(Twist, '/cmd_vel', self._on_cmd, 10)
        self.clock_pub = self.create_publisher(Clock, '/clock', 10)
        self.odom_pub = self.create_publisher(Odometry, '/odom', qos_profile_sensor_data)
        self.collision_pub = self.create_publisher(String, '/fake_sim/collision', 10)
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.marker_pub = self.create_publisher(MarkerArray, '/fake_sim/trees', latched)
        self.tf_pub = TransformBroadcaster(self)

        self.dt = 1.0 / p('physics_rate')
        self._odom_every = max(1, int(round(p('physics_rate') / p('odom_rate'))))
        self._step_count = 0
        self.create_timer(self.dt, self._physics_step)
        self.create_timer(1.0 / p('camera_rate'), self._render_cameras)
        self._publish_markers()
        self.get_logger().info(
            f'fake sim: {len(self.trees)} trees, {len(self.cams)} cameras {w}x{h}, '
            f'start=({self.x:.1f}, {self.y:.1f}, {self.yaw:.2f})')

    # ------------------------------------------------------------------ 물리
    def _on_cmd(self, msg: Twist) -> None:
        self.cmd = np.array([msg.linear.x, msg.linear.y, msg.angular.z])
        self.cmd_wall = time.monotonic()

    def _physics_step(self) -> None:
        dt = self.dt
        target = self.cmd if time.monotonic() - self.cmd_wall < \
            self.get_parameter('cmd_timeout').value else np.zeros(3)
        tau = max(self.get_parameter('vel_time_constant').value, 1e-3)
        self.v += (target - self.v) * min(1.0, dt / tau)

        c, s = math.cos(self.yaw), math.sin(self.yaw)
        nx = self.x + (self.v[0] * c - self.v[1] * s) * dt
        ny = self.y + (self.v[0] * s + self.v[1] * c) * dt
        nyaw = math.atan2(math.sin(self.yaw + self.v[2] * dt), math.cos(self.yaw + self.v[2] * dt))
        hit = self._collides(nx, ny, nyaw)
        if hit is None:
            self.x, self.y, self.yaw = nx, ny, nyaw
        else:
            self._report_collision(hit)
            self.v[:] = 0.0

        self.sim_time += dt
        self.clock_pub.publish(Clock(clock=_stamp(self.sim_time)))
        self._step_count += 1
        if self._step_count % self._odom_every == 0:
            self._publish_odom()

    def _collides(self, x: float, y: float, yaw: float):
        """직사각형 몸체와 원기둥 나무의 겹침 검사. 겹친 나무 인덱스 또는 None."""
        if self.trees.shape[0] == 0:
            return None
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = self.trees[:, 0] - x, self.trees[:, 1] - y
        lx, ly = c * dx + s * dy, -s * dx + c * dy
        qx = np.clip(lx, -self.hl, self.hl)
        qy = np.clip(ly, -self.hw, self.hw)
        hit = np.hypot(lx - qx, ly - qy) < self.trees[:, 2]
        return int(np.argmax(hit)) if np.any(hit) else None

    def _report_collision(self, idx: int) -> None:
        now = time.monotonic()
        if now - self._last_collision_log < 1.0:
            return
        self._last_collision_log = now
        self.collisions += 1
        tx, ty, _ = self.trees[idx]
        info = {'tree': idx, 'tree_x': float(tx), 'tree_y': float(ty),
                'robot_x': self.x, 'robot_y': self.y, 'count': self.collisions}
        self.collision_pub.publish(String(data=json.dumps(info)))
        self.get_logger().error(f'COLLISION #{self.collisions} with tree {idx} at '
                                f'({tx:.2f}, {ty:.2f})')

    def _publish_odom(self) -> None:
        stamp = _stamp(self.sim_time)
        qz, qw = math.sin(self.yaw / 2.0), math.cos(self.yaw / 2.0)
        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = 'odom'
        odom.child_frame_id = 'base_link'
        odom.pose.pose.position.x, odom.pose.pose.position.y = self.x, self.y
        odom.pose.pose.position.z = self.base_h
        odom.pose.pose.orientation.z, odom.pose.pose.orientation.w = qz, qw
        odom.twist.twist.linear.x, odom.twist.twist.linear.y = float(self.v[0]), float(self.v[1])
        odom.twist.twist.angular.z = float(self.v[2])
        self.odom_pub.publish(odom)

        tf = TransformStamped()
        tf.header = odom.header
        tf.child_frame_id = 'base_link'
        tf.transform.translation.x, tf.transform.translation.y = self.x, self.y
        tf.transform.translation.z = self.base_h
        tf.transform.rotation.z, tf.transform.rotation.w = qz, qw
        self.tf_pub.sendTransform(tf)

    # ------------------------------------------------------------------ 렌더링
    def _render_cameras(self) -> None:
        if not self.get_parameter('publish_cameras').value:
            return
        stamp = _stamp(self.sim_time)
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        base = np.array([self.x, self.y, self.base_h])
        w, h, fx, fy, cx, cy = self.info_template
        for cam, depth_pub, info_pub in self.cams:
            origin = rot @ cam.xyz + base
            dirs = cam.rays_base @ rot.T       # 광축 거리 1 m 스케일 광선 → t가 곧 depth
            depth = self._raycast(origin, dirs).reshape(h, w).astype(np.float32)
            frame = f'{cam.name}_optical_frame'

            img = Image()
            img.header.stamp, img.header.frame_id = stamp, frame
            img.height, img.width = h, w
            img.encoding, img.is_bigendian, img.step = '32FC1', 0, w * 4
            img.data = depth.tobytes()
            depth_pub.publish(img)

            info = CameraInfo()
            info.header = img.header
            info.height, info.width = h, w
            info.distortion_model = 'plumb_bob'
            info.d = [0.0] * 5
            info.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
            info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
            info.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
            info_pub.publish(info)

    def _raycast(self, o: np.ndarray, dirs: np.ndarray) -> np.ndarray:
        """지면(z=0)과 원기둥 나무에 대한 최근접 교차 거리 t (광선 스케일 기준)."""
        max_d = self.get_parameter('max_depth').value
        t = np.full(dirs.shape[0], np.inf)
        down = dirs[:, 2] < -1e-9
        t[down] = -o[2] / dirs[down, 2]

        if self.trees.shape[0]:
            near = np.hypot(self.trees[:, 0] - o[0], self.trees[:, 1] - o[1]) < \
                max_d + self.trees[:, 2]
            trees = self.trees[near]
            if trees.shape[0]:
                ox, oy = o[0] - trees[:, 0], o[1] - trees[:, 1]           # (M,)
                dx, dy = dirs[:, 0:1], dirs[:, 1:2]                        # (N, 1)
                a = np.maximum(dx * dx + dy * dy, 1e-12)
                b = 2.0 * (dx * ox + dy * oy)                              # (N, M)
                cc = ox * ox + oy * oy - trees[:, 2] ** 2                  # (M,)
                disc = b * b - 4.0 * a * cc
                with np.errstate(invalid='ignore'):
                    tc = (-b - np.sqrt(disc)) / (2.0 * a)
                z = o[2] + tc * dirs[:, 2:3]
                ok = (disc >= 0.0) & (tc > 0.0) & (z >= 0.0) & (z <= self.tree_h) & (cc > 0.0)
                t = np.minimum(t, np.where(ok, tc, np.inf).min(axis=1))

        noise = self.get_parameter('depth_noise_std').value
        if noise > 0.0:
            t = t + self.rng.normal(0.0, noise, t.shape)
        t[t > max_d] = np.inf
        nan_ratio = self.get_parameter('nan_ratio').value
        if nan_ratio > 0.0:
            t[self.rng.random(t.shape) < nan_ratio] = np.nan
        return t

    def _publish_markers(self) -> None:
        arr = MarkerArray()
        for i, (tx, ty, tr) in enumerate(self.trees):
            m = Marker()
            m.header.frame_id = 'odom'
            m.ns, m.id, m.type, m.action = 'trees', i, Marker.CYLINDER, Marker.ADD
            m.pose.position.x, m.pose.position.y = float(tx), float(ty)
            m.pose.position.z = self.tree_h / 2.0
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = float(2.0 * tr)
            m.scale.z = self.tree_h
            m.color.r, m.color.g, m.color.b, m.color.a = 0.2, 0.6, 0.2, 0.8
            arr.markers.append(m)
        self.marker_pub.publish(arr)


def main(args=None):
    rclpy.init(args=args)
    node = FakeSimNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.get_logger().info(f'total collisions: {node.collisions}')
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
