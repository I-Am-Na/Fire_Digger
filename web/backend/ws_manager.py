"""WebSocket 브로커(/ws/ros, /ws/client) 및 실시간 관제 런타임 상태 관리.

PC B(api_bridge_node)의 heartbeat(6초 타임아웃), robot_pose, mission_state를 처리하고,
DB 미션 종료 상태 갱신 및 연결된 모든 프론트엔드(/ws/client) 브로드캐스트를 담당한다.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from pathlib import Path
from typing import Any, Optional

from fastapi import WebSocket

import database
from config import HEARTBEAT_CHECK_INTERVAL_SEC, HEARTBEAT_TIMEOUT_SEC, utc_now_iso

logger = logging.getLogger("fire_digger.ws")

VALID_FSM_STATES = {"IDLE", "PATROL", "APPROACH", "EXCAVATE", "VERIFY", "SPRAY"}
VALID_END_REASONS = {"COMPLETED", "STOPPED", "FAILED"}
VALID_ALGORITHMS = {"opencv", "yolo"}


def build_envelope(
    event_type: str,
    payload: dict[str, Any],
    timestamp: Optional[str] = None,
) -> dict[str, Any]:
    """docs/INTERFACE_SPEC.md 4.2절 표준 WS Envelope을 생성한다."""
    return {
        "type": event_type,
        "timestamp": timestamp or utc_now_iso(),
        "payload": payload,
    }


class ConnectionManager:
    """ROS 브리지 단일 소켓과 다중 프론트엔드 소켓, 런타임 상태를 통합 관리한다."""

    def __init__(
        self,
        heartbeat_timeout_sec: float = HEARTBEAT_TIMEOUT_SEC,
        heartbeat_check_interval_sec: float = HEARTBEAT_CHECK_INTERVAL_SEC,
        client_send_timeout_sec: float = 1.0,
        db_path: Path | None = None,
    ) -> None:
        self.heartbeat_timeout_sec = heartbeat_timeout_sec
        self.heartbeat_check_interval_sec = heartbeat_check_interval_sec
        self.client_send_timeout_sec = min(client_send_timeout_sec, max(0.1, heartbeat_timeout_sec / 2.0))
        self.db_path = db_path

        self._ros_ws: Optional[WebSocket] = None
        self._clients: set[WebSocket] = set()
        self._heartbeat_task: Optional[asyncio.Task[None]] = None

        # Runtime state exposed via GET /api/system/status
        self.ros_connected: bool = False
        self.last_heartbeat_at: float = 0.0
        self.active_mission_id: Optional[str] = None
        self.fsm_state: str = "IDLE"
        self.current_waypoint_index: int = 0
        self.algorithm: str = "opencv"
        self.algorithm_ready: bool = True
        self.robot_pose: Optional[dict[str, float]] = None
        self.active_waypoints: list[dict[str, Any]] = []
        self._restored_from_db: bool = False
        self.visited_points: list[dict[str, float]] = []
        self._visited_min_step_m: float = 0.5
        self._visited_max_points: int = 5000

    def sync_from_db(self) -> None:
        """서버 재시작 시 DB에 남아있는 RUNNING 미션 정보를 메모리 상태에 복구한다."""
        running = database.get_running_mission(self.db_path)
        if running:
            self.active_mission_id = running["id"]
            self.active_waypoints = running["waypoints"]
            self.fsm_state = "PATROL"
            self.current_waypoint_index = 0
            self._restored_from_db = True
        else:
            self.active_mission_id = None
            self.active_waypoints = []
            self.fsm_state = "IDLE"
            self.current_waypoint_index = 0
            self._restored_from_db = False

    def record_visited_point(self, x: float, y: float) -> None:
        """주행 중 로봇 좌표를 일정 간격(0.5m)으로 기탐색 경로에 누적한다."""
        if self.visited_points:
            last = self.visited_points[-1]
            if math.hypot(x - last["x"], y - last["y"]) < self._visited_min_step_m:
                return
        self.visited_points.append({"x": round(float(x), 3), "y": round(float(y), 3)})
        if len(self.visited_points) > self._visited_max_points:
            self.visited_points = self.visited_points[-self._visited_max_points :]

    def clear_visited_points(self) -> None:
        """누적된 기탐색 경로 기록을 초기화한다."""
        self.visited_points.clear()

    def get_system_status(self) -> dict[str, Any]:
        """GET /api/system/status 응답용 스냅샷 딕셔너리를 반환한다."""
        return {
            "ros_connected": self.ros_connected,
            "active_mission_id": self.active_mission_id,
            "fsm_state": self.fsm_state,
            "current_waypoint_index": self.current_waypoint_index,
            "algorithm": self.algorithm,
            "algorithm_ready": self.algorithm_ready,
            "robot_pose": self.robot_pose,
            "active_waypoints": self.active_waypoints,
        }

    def start_heartbeat_monitor(self) -> None:
        """백그라운드 Heartbeat 타임아웃 감시 태스크를 시작한다."""
        if self._heartbeat_task is None or self._heartbeat_task.done():
            self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())

    async def stop_heartbeat_monitor(self) -> None:
        """백그라운드 Heartbeat 타임아웃 감시 태스크를 정리한다."""
        if self._heartbeat_task is not None and not self._heartbeat_task.done():
            self._heartbeat_task.cancel()
            try:
                await self._heartbeat_task
            except asyncio.CancelledError:
                pass
        self._heartbeat_task = None

    async def _heartbeat_loop(self) -> None:
        while True:
            await asyncio.sleep(self.heartbeat_check_interval_sec)
            await self.check_heartbeat_timeout()

    async def check_heartbeat_timeout(self) -> bool:
        """6초 이상 heartbeat 미수신 시 ros_connected=False로 전환하고 브로드캐스트한다."""
        if self.ros_connected and self._ros_ws is not None:
            elapsed = time.monotonic() - self.last_heartbeat_at
            if elapsed > self.heartbeat_timeout_sec:
                logger.warning("ROS heartbeat timeout (%.2fs > %.2fs)", elapsed, self.heartbeat_timeout_sec)
                self.ros_connected = False
                await self.broadcast_clients("ros_status", {"ros_connected": False})
                return True
        return False

    async def connect_ros(self, websocket: WebSocket) -> None:
        """/ws/ros 연결을 수락하고 기존 소켓이 있으면 안전하게 교체한다."""
        await websocket.accept()
        previous = self._ros_ws
        self._ros_ws = websocket
        self.last_heartbeat_at = time.monotonic()
        was_connected = self.ros_connected
        self.ros_connected = True

        if previous is not None and previous is not websocket:
            try:
                await previous.close(code=1000, reason="Replaced by new ROS bridge connection")
            except Exception:
                pass

        if not was_connected:
            logger.info("ROS bridge (/ws/ros) connected")
            await self.broadcast_clients("ros_status", {"ros_connected": True})
        else:
            logger.info("ROS bridge (/ws/ros) connection replaced")

    async def disconnect_ros(self, websocket: WebSocket) -> None:
        """현재 활성 /ws/ros 소켓 연결 해제 시 상태를 false로 전환하고 브로드캐스트한다."""
        if self._ros_ws is not websocket:
            return
        self._ros_ws = None
        was_connected = self.ros_connected
        self.ros_connected = False
        if was_connected:
            await self.broadcast_clients("ros_status", {"ros_connected": False})
            logger.warning("ROS bridge (/ws/ros) disconnected")

    async def connect_client(self, websocket: WebSocket) -> None:
        """/ws/client 프론트엔드 소켓을 등록한다."""
        await websocket.accept()
        self._clients.add(websocket)
        logger.info("Client (/ws/client) connected (total=%d)", len(self._clients))

    def disconnect_client(self, websocket: WebSocket) -> None:
        """/ws/client 프론트엔드 소켓을 목록에서 제거한다."""
        if websocket in self._clients:
            self._clients.discard(websocket)
            logger.info("Client (/ws/client) disconnected (total=%d)", len(self._clients))

    async def send_to_ros(self, event_type: str, payload: dict[str, Any]) -> bool:
        """Backend → PC B (/ws/ros)로 표준 Envelope 이벤트를 전송한다."""
        ws = self._ros_ws
        if not self.ros_connected or ws is None:
            return False
        message = build_envelope(event_type, payload)
        try:
            await ws.send_json(message)
            return True
        except Exception as exc:
            logger.error("Failed to send %s to /ws/ros: %s", event_type, exc)
            await self.disconnect_ros(ws)
            return False

    async def broadcast_clients(
        self,
        event_type: str,
        payload: dict[str, Any],
        timestamp: Optional[str] = None,
    ) -> None:
        """연결된 모든 /ws/client 소켓에 병렬·타임아웃 제한으로 브로드캐스트한다."""
        if not self._clients:
            return
        message = build_envelope(event_type, payload, timestamp=timestamp)
        clients = list(self._clients)

        async def _send_one(client: WebSocket) -> Optional[WebSocket]:
            try:
                await asyncio.wait_for(
                    client.send_json(message),
                    timeout=self.client_send_timeout_sec,
                )
                return None
            except Exception:
                return client

        results = await asyncio.gather(*(_send_one(c) for c in clients))
        dead_clients = [dead for dead in results if dead is not None]
        if dead_clients:
            logger.warning(
                "Closing %d unresponsive /ws/client connection(s) during '%s' broadcast",
                len(dead_clients),
                event_type,
            )
            for dead in dead_clients:
                self._clients.discard(dead)

            async def _close_one(client: WebSocket) -> None:
                try:
                    await asyncio.wait_for(
                        client.close(code=1011),
                        timeout=self.client_send_timeout_sec,
                    )
                except Exception:
                    pass

            await asyncio.gather(*(_close_one(c) for c in dead_clients))

    async def handle_ros_message(self, data: dict[str, Any]) -> None:
        """/ws/ros에서 수신한 이벤트를 해석해 상태·DB를 갱신하고 클라이언트에 중계한다."""
        event_type = data.get("type")
        payload = data.get("payload")
        timestamp = data.get("timestamp") if isinstance(data.get("timestamp"), str) else None

        if not isinstance(event_type, str) or not isinstance(payload, dict):
            logger.warning("Ignoring malformed /ws/ros message: %s", data)
            return

        if event_type == "heartbeat":
            self.last_heartbeat_at = time.monotonic()
            if not self.ros_connected:
                self.ros_connected = True
                await self.broadcast_clients("ros_status", {"ros_connected": True})
            return

        if event_type == "robot_pose":
            try:
                pose = {
                    "x": float(payload["x"]),
                    "y": float(payload["y"]),
                    "yaw": float(payload["yaw"]),
                }
            except (KeyError, TypeError, ValueError):
                logger.warning("Ignoring invalid robot_pose payload: %s", payload)
                return
            if not all(math.isfinite(v) for v in pose.values()):
                logger.warning("Ignoring non-finite robot_pose payload: %s", payload)
                return
            self.robot_pose = pose
            if self.fsm_state != "IDLE":
                self.record_visited_point(pose["x"], pose["y"])
            await self.broadcast_clients("robot_pose", pose, timestamp=timestamp)
            return

        if event_type == "mission_state":
            state = payload.get("state")
            if state not in VALID_FSM_STATES:
                logger.warning("Ignoring invalid mission_state value: %s", state)
                return

            mission_id = payload.get("mission_id")
            reason = payload.get("reason")
            current_wp = int(payload.get("current_waypoint_index", 0))
            total_wp = int(payload.get("total_waypoints", len(self.active_waypoints)))

            self.fsm_state = state
            self.current_waypoint_index = current_wp

            if state == "IDLE" and reason in VALID_END_REASONS:
                target_mission_id = mission_id or self.active_mission_id
                if target_mission_id:
                    database.update_mission_ended(
                        mission_id=target_mission_id,
                        status=reason,
                        ended_at=utc_now_iso(),
                        db_path=self.db_path,
                    )
                    logger.info("Mission ended: id=%s status=%s", target_mission_id, reason)
                self.active_mission_id = None
                self.active_waypoints = []
                self.current_waypoint_index = 0
                self._restored_from_db = False
            elif state == "IDLE" and not mission_id and self.active_mission_id and self._restored_from_db:
                stale_id = self.active_mission_id
                logger.warning(
                    "ROS reported IDLE(mission_id=None); auto-closing stale RUNNING mission '%s' as STOPPED",
                    stale_id,
                )
                database.update_mission_ended(
                    mission_id=stale_id,
                    status="STOPPED",
                    ended_at=utc_now_iso(),
                    db_path=self.db_path,
                )
                self.active_mission_id = None
                self.active_waypoints = []
                self.current_waypoint_index = 0
                self._restored_from_db = False
                reason = "STOPPED"
                mission_id = stale_id
            elif state != "IDLE" and isinstance(mission_id, str) and mission_id:
                self.active_mission_id = mission_id
                self._restored_from_db = False

            normalized_payload = {
                "mission_id": mission_id,
                "state": state,
                "reason": reason if reason in VALID_END_REASONS else None,
                "current_waypoint_index": current_wp,
                "total_waypoints": total_wp,
            }
            await self.broadcast_clients("mission_state", normalized_payload, timestamp=timestamp)
            return

        if event_type == "suspect_detected":
            await self.broadcast_clients("suspect_detected", payload, timestamp=timestamp)
            return

        if event_type == "algorithm_changed":
            algo = payload.get("algorithm")
            if algo in VALID_ALGORITHMS:
                self.algorithm = algo
            if isinstance(payload.get("ready"), bool):
                self.algorithm_ready = payload["ready"]
            await self.broadcast_clients("algorithm_changed", payload, timestamp=timestamp)
            return

        logger.debug("Unhandled /ws/ros event type: %s", event_type)
