"""PC B ROS 2 ↔ 개인 PC FastAPI 백엔드 실시간 브리지 노드 (api_bridge_node).

구독: /odom(BEST_EFFORT), /mission/state(TRANSIENT_LOCAL), /ember/detected(RELIABLE), /ember/suppression(RELIABLE), /vision/algorithm_status
발행: /mission/command(RELIABLE), /vision/set_algorithm(RELIABLE)
외부 연동: ws://<WEB_IP>:8000/ws/ros 양방향 중계(2초 heartbeat, 자동 재연결) 및 POST /api/embers·/api/embers/suppression 멀티파트 업로드.

설계 의도:
- 주행(15Hz 실시간)·비전(연산 집약)·미션 FSM과 네트워크 I/O(WS/JPEG 업로드)를 노드로 분리해
  네트워크 지연이 로봇 주행 제어에 영향을 주지 않도록 격리한다.
- ROS 콜백 스레드와 asyncio 네트워크 I/O 스레드를 분리해 스냅샷 업로드 중에도 토픽 수신이 밀리지 않는다.
"""
from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from typing import Any

from .bridge_core import (
    OutboundWsBuffer,
    build_suppression_upload_spec,
    build_suspect_upload_spec,
    build_ws_envelope,
    classify_ember_detected,
    derive_ws_url,
    format_robot_pose,
    parse_algorithm_status_for_ws,
    parse_mission_state_for_ws,
    translate_ws_to_ros,
    upload_confirmed_ember,
    upload_suppression,
)


def _create_node_class():
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from std_msgs.msg import String

    class ApiBridgeNode(Node):
        """ROS 2 토픽과 FastAPI WebSocket/REST 서버를 양방향 중계하는 노드."""

        def __init__(self) -> None:
            super().__init__('api_bridge_node')
            dp = self.declare_parameter
            env_http = os.getenv('FIRE_DIGGER_BACKEND_URL', 'http://10.10.0.3:8000')
            dp('backend_http_url', env_http)
            dp('backend_ws_url', '')
            dp('heartbeat_period_sec', 2.0)
            dp('pose_rate_hz', 8.0)
            dp('reconnect_delay_sec', 2.0)
            dp('upload_timeout_sec', 10.0)
            dp('upload_retries', 3)

            dp('odom_topic', '/odom')
            dp('mission_state_topic', '/mission/state')
            dp('mission_command_topic', '/mission/command')
            dp('ember_detected_topic', '/ember/detected')
            dp('set_algorithm_topic', '/vision/set_algorithm')
            dp('ember_suppression_topic', '/ember/suppression')
            dp('algorithm_status_topic', '/vision/algorithm_status')

            g = lambda n: self.get_parameter(n).value  # noqa: E731
            self.backend_http_url: str = str(g('backend_http_url')).rstrip('/')
            self.backend_ws_url: str = derive_ws_url(self.backend_http_url, str(g('backend_ws_url')))
            self.heartbeat_period_sec: float = max(0.5, float(g('heartbeat_period_sec')))
            pose_hz = max(1.0, float(g('pose_rate_hz')))
            self.pose_min_interval_sec: float = 1.0 / pose_hz
            self.reconnect_delay_sec: float = max(0.5, float(g('reconnect_delay_sec')))
            self.upload_timeout_sec: float = max(1.0, float(g('upload_timeout_sec')))
            self.upload_retries: int = max(1, int(g('upload_retries')))

            self._last_pose_sent_at: float = 0.0
            self._stop_event = threading.Event()
            self._loop: asyncio.AbstractEventLoop | None = None
            self._ws_buffer = OutboundWsBuffer()
            self._ws_wakeup: asyncio.Event | None = None
            self._upload_queue: asyncio.Queue[dict[str, Any]] | None = None
            self._loop_ready = threading.Event()

            reliable = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
            latched = QoSProfile(
                depth=1,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            )

            self.pub_mission_cmd = self.create_publisher(String, g('mission_command_topic'), reliable)
            self.pub_set_algo = self.create_publisher(String, g('set_algorithm_topic'), reliable)

            self.create_subscription(Odometry, g('odom_topic'), self._on_odom, qos_profile_sensor_data)
            self.create_subscription(String, g('mission_state_topic'), self._on_mission_state, latched)
            self.create_subscription(String, g('ember_detected_topic'), self._on_ember_detected, reliable)
            self.create_subscription(String, g('algorithm_status_topic'), self._on_algo_status, latched)
            self.create_subscription(String, g('ember_suppression_topic'), self._on_suppression, reliable)

            self._bg_thread = threading.Thread(target=self._run_async_loop, name='api_bridge_io', daemon=True)
            self._bg_thread.start()
            self._loop_ready.wait(timeout=5.0)

            self.get_logger().info(
                f'api_bridge_node 시작: WS={self.backend_ws_url}, HTTP={self.backend_http_url}, '
                f'pose={pose_hz:.1f}Hz, heartbeat={self.heartbeat_period_sec:.1f}s'
            )

        # ------------------------------------------------------------------
        # ROS 2 Subscriptions -> Backend
        # ------------------------------------------------------------------

        def _enqueue_ws(self, event_type: str, payload: dict[str, Any]) -> None:
            loop = self._loop
            wakeup = self._ws_wakeup
            if loop is None or wakeup is None or self._stop_event.is_set():
                return

            def _put() -> None:
                self._ws_buffer.push(event_type, payload)
                wakeup.set()

            try:
                loop.call_soon_threadsafe(_put)
            except RuntimeError:
                pass

        def _on_odom(self, msg: Odometry) -> None:
            now = time.monotonic()
            if now - self._last_pose_sent_at < self.pose_min_interval_sec:
                return
            p = msg.pose.pose.position
            q = msg.pose.pose.orientation
            pose = format_robot_pose(p.x, p.y, q.x, q.y, q.z, q.w)
            if pose is None:
                return
            self._last_pose_sent_at = now
            self._enqueue_ws('robot_pose', pose)

        def _on_mission_state(self, msg: String) -> None:
            payload = parse_mission_state_for_ws(msg.data)
            if payload is None:
                self.get_logger().warn(f'잘못된 /mission/state JSON 무시: {msg.data[:120]}')
                return
            self._enqueue_ws('mission_state', payload)

        def _on_suppression(self, msg: String) -> None:
            spec = build_suppression_upload_spec(msg.data)
            if spec is None:
                self.get_logger().warn(f'잘못된 /ember/suppression JSON 무시: {msg.data[:120]}')
                return
            self._enqueue_upload(spec)

        def _on_algo_status(self, msg: String) -> None:
            payload = parse_algorithm_status_for_ws(msg.data)
            if payload is None:
                self.get_logger().warn(f'잘못된 /vision/algorithm_status JSON 무시: {msg.data[:120]}')
                return
            self._enqueue_ws('algorithm_changed', payload)

        def _enqueue_upload(self, spec: dict[str, Any]) -> None:
            loop = self._loop
            queue = self._upload_queue
            if loop is None or queue is None or self._stop_event.is_set():
                return

            def _put() -> None:
                try:
                    queue.put_nowait(spec)
                except asyncio.QueueFull:
                    self.get_logger().error('열원 업로드 큐가 가득 차 요청을 폐기합니다.')

            try:
                loop.call_soon_threadsafe(_put)
            except RuntimeError:
                pass

        def _on_ember_detected(self, msg: String) -> None:
            kind, data = classify_ember_detected(msg.data)
            if kind == 'ignore' or data is None:
                self.get_logger().warn(f'잘못된 /ember/detected JSON 무시: {msg.data[:120]}')
                return
            if kind == 'suspect':
                self._enqueue_ws('suspect_detected', data)
                suspect_spec = build_suspect_upload_spec(msg.data)
                if suspect_spec is not None:
                    self._enqueue_upload(suspect_spec)
                return
            if kind == 'confirmed':
                self._enqueue_upload(data)

        # ------------------------------------------------------------------
        # Background asyncio I/O loop (WebSocket + REST Upload)
        # ------------------------------------------------------------------

        def _run_async_loop(self) -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._loop = loop
            self._ws_wakeup = asyncio.Event()
            self._upload_queue = asyncio.Queue(maxsize=200)
            self._loop_ready.set()
            try:
                loop.run_until_complete(self._run_io_tasks())
            finally:
                pending = asyncio.all_tasks(loop)
                for task in pending:
                    task.cancel()
                if pending:
                    loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                loop.close()

        async def _run_io_tasks(self) -> None:
            upload_task = asyncio.create_task(self._upload_worker())
            try:
                await self._ws_lifecycle()
            finally:
                upload_task.cancel()
                await asyncio.gather(upload_task, return_exceptions=True)

        async def _upload_worker(self) -> None:
            assert self._upload_queue is not None
            while not self._stop_event.is_set():
                try:
                    spec = await self._upload_queue.get()
                except asyncio.CancelledError:
                    break
                try:
                    await self._upload_ember_task(spec)
                finally:
                    self._upload_queue.task_done()

        async def _ws_lifecycle(self) -> None:
            import websockets

            while not self._stop_event.is_set():
                try:
                    async with websockets.connect(
                        self.backend_ws_url,
                        ping_interval=20,
                        ping_timeout=20,
                    ) as ws:
                        self.get_logger().info(f'Backend WebSocket 연결됨: {self.backend_ws_url}')
                        self._ws_buffer.on_reconnected()
                        if self._ws_wakeup is not None and self._ws_buffer.has_pending():
                            self._ws_wakeup.set()
                        send_task = asyncio.create_task(self._ws_sender(ws))
                        recv_task = asyncio.create_task(self._ws_receiver(ws))
                        hb_task = asyncio.create_task(self._heartbeat_loop(ws))
                        done, pending = await asyncio.wait(
                            {send_task, recv_task, hb_task},
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        for t in pending:
                            t.cancel()
                        await asyncio.gather(*pending, return_exceptions=True)
                        for t in done:
                            if not t.cancelled() and t.exception() is not None:
                                raise t.exception()
                except asyncio.CancelledError:
                    break
                except Exception as exc:  # noqa: BLE001
                    if not self._stop_event.is_set():
                        self.get_logger().warn(
                            f'Backend WS 연결 끊김/실패 ({exc}) — {self.reconnect_delay_sec:.1f}초 후 재연결'
                        )
                        await asyncio.sleep(self.reconnect_delay_sec)

        async def _heartbeat_loop(self, ws: Any) -> None:
            while not self._stop_event.is_set():
                sim_sec = round(self.get_clock().now().nanoseconds * 1e-9, 3)
                env = build_ws_envelope(
                    'heartbeat',
                    {'node': 'api_bridge_node', 'sim_time_sec': sim_sec},
                )
                await ws.send(json.dumps(env, ensure_ascii=False))
                await asyncio.sleep(self.heartbeat_period_sec)

        async def _ws_sender(self, ws: Any) -> None:
            assert self._ws_wakeup is not None
            while not self._stop_event.is_set():
                nxt = self._ws_buffer.peek_next()
                if nxt is None:
                    self._ws_wakeup.clear()
                    if self._ws_buffer.has_pending():
                        continue
                    await self._ws_wakeup.wait()
                    continue
                kind, msg = nxt
                await ws.send(json.dumps(msg, ensure_ascii=False))
                self._ws_buffer.ack_sent(kind, msg)

        async def _ws_receiver(self, ws: Any) -> None:
            async for raw in ws:
                if self._stop_event.is_set():
                    break
                try:
                    envelope = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                translated = translate_ws_to_ros(envelope)
                if translated is None:
                    continue
                target, payload_str = translated
                if target == 'mission_command':
                    self.pub_mission_cmd.publish(String(data=payload_str))
                    self.get_logger().info(f'/mission/command 발행: {payload_str}')
                elif target == 'set_algorithm':
                    self.pub_set_algo.publish(String(data=payload_str))
                    self.get_logger().info(f'/vision/set_algorithm 발행: {payload_str}')

        async def _upload_ember_task(self, spec: dict[str, Any]) -> None:
            if spec.get('kind') == 'suppression':
                ok, result = await upload_suppression(
                    self.backend_http_url, spec,
                    timeout_sec=self.upload_timeout_sec, retries=self.upload_retries)
                if ok:
                    self.get_logger().info(f"진압 결과 업로드 성공: {spec['status']}")
                else:
                    self.get_logger().error(f'진압 결과 업로드 실패: {result}')
                return
            ok, result = await upload_confirmed_ember(
                self.backend_http_url,
                spec,
                timeout_sec=self.upload_timeout_sec,
                retries=self.upload_retries,
            )
            stage_label = '의심' if spec.get('stage') == 'suspect' else '확정'
            if ok and isinstance(result, dict):
                self.get_logger().info(
                    f"{stage_label} 열원 업로드 성공: id={result.get('id')} stage={result.get('stage')} "
                    f"mission={result.get('mission_id')} pos=({result.get('x')}, {result.get('y')}, {result.get('z')})"
                )
            else:
                self.get_logger().error(f'{stage_label} 열원 업로드 실패: {result}')

        def shutdown(self) -> None:
            self._stop_event.set()
            loop = self._loop
            if loop is not None and loop.is_running():
                loop.call_soon_threadsafe(loop.stop)
            if self._bg_thread.is_alive():
                self._bg_thread.join(timeout=2.0)

    return ApiBridgeNode


def main(args=None) -> None:
    import rclpy
    from rclpy.executors import ExternalShutdownException

    rclpy.init(args=args)
    node_cls = _create_node_class()
    node = node_cls()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
