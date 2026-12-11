"""PC A/B 없이 개인 PC 단독으로 Backend·Frontend를 E2E 검증하는 Mock ROS 브리지.

/ws/ros로 heartbeat(2초), robot_pose(8Hz), mission_state를 송신하고 mission_start/stop을
수신해 가상 주행을 시뮬레이션하며, 순찰 중 더미 RGB/열화상 JPEG를 POST /api/embers로 업로드한다.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import logging
import math
import random
import signal
import time
from datetime import datetime, timezone
from typing import Any, Optional
from urllib.parse import urlparse

import httpx
import websockets
from PIL import Image, ImageDraw

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("fire_digger.mock_bridge")


def utc_now_iso() -> str:
    """UTC 기준 ISO 8601 밀리초 타임스탬프 문자열을 반환한다."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def build_envelope(event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
    """docs/INTERFACE_SPEC.md 4.2절 표준 WS Envelope을 생성한다."""
    return {
        "type": event_type,
        "timestamp": utc_now_iso(),
        "payload": payload,
    }


def make_ws_url(backend_url: str) -> str:
    """HTTP Backend URL을 /ws/ros WebSocket URL로 변환한다."""
    parsed = urlparse(backend_url.rstrip("/"))
    scheme = "wss" if parsed.scheme == "https" else "ws"
    return f"{scheme}://{parsed.netloc}/ws/ros"


def generate_mock_snapshots(
    mission_id: str,
    x: float,
    y: float,
    max_temp_c: float,
) -> tuple[bytes, bytes]:
    """640x480 더미 RGB 및 가상 열화상(INFERNO 톤) JPEG 바이트를 생성한다."""
    width, height = 640, 480
    cx = width // 2 + random.randint(-90, 90)
    cy = height // 2 + random.randint(-50, 60)

    # 1) Mock RGB snapshot (forest ground + glowing ember)
    rgb = Image.new("RGB", (width, height), (46, 56, 42))
    draw_rgb = ImageDraw.Draw(rgb)
    # Subtle terrain patches
    for _ in range(18):
        px = random.randint(0, width)
        py = random.randint(0, height)
        r = random.randint(18, 55)
        draw_rgb.ellipse([(px - r, py - r), (px + r, py + r)], fill=(54, 62, 46))
    # Ash & exposed ember glow
    draw_rgb.ellipse([(cx - 42, cy - 30), (cx + 42, cy + 30)], fill=(52, 46, 44))
    draw_rgb.ellipse([(cx - 24, cy - 18), (cx + 24, cy + 18)], fill=(215, 72, 24))
    draw_rgb.ellipse([(cx - 12, cy - 9), (cx + 12, cy + 9)], fill=(255, 196, 64))
    draw_rgb.rectangle([(12, 12), (430, 56)], fill=(15, 20, 16))
    draw_rgb.text(
        (20, 20),
        f"MOCK RGB | {mission_id}",
        fill=(220, 235, 220),
    )
    draw_rgb.text(
        (20, 38),
        f"World ({x:.2f}, {y:.2f}) m | Temp {max_temp_c:.1f} C",
        fill=(255, 190, 120),
    )

    rgb_buf = io.BytesIO()
    rgb.save(rgb_buf, format="JPEG", quality=85)

    # 2) Mock Thermal snapshot (INFERNO-like palette)
    thermal = Image.new("RGB", (width, height), (18, 10, 48))
    draw_th = ImageDraw.Draw(thermal)
    # Concentric heat signature
    rings = [
        (78, (72, 18, 108)),
        (56, (150, 38, 102)),
        (38, (220, 82, 46)),
        (22, (252, 168, 28)),
        (11, (254, 248, 178)),
    ]
    for radius, color in rings:
        draw_th.ellipse(
            [(cx - radius, cy - int(radius * 0.78)), (cx + radius, cy + int(radius * 0.78))],
            fill=color,
        )
    draw_th.rectangle([(12, 12), (430, 56)], fill=(12, 8, 28))
    draw_th.text(
        (20, 20),
        f"MOCK THERMAL (INFERNO) | {mission_id}",
        fill=(255, 235, 170),
    )
    draw_th.text(
        (20, 38),
        f"MAX: {max_temp_c:.1f} C | Hotspot ({cx}, {cy})",
        fill=(255, 160, 80),
    )

    thermal_buf = io.BytesIO()
    thermal.save(thermal_buf, format="JPEG", quality=88)

    return rgb_buf.getvalue(), thermal_buf.getvalue()


class MockBridge:
    """Backend /ws/ros와 통신하며 가상 로봇 주행·열원 탐지를 시뮬레이션한다."""

    def __init__(
        self,
        backend_url: str = "http://127.0.0.1:8000",
        pose_hz: float = 8.0,
        speed_mps: float = 2.0,
        heartbeat_sec: float = 2.0,
        ember_every: int = 1,
        reconnect_sec: float = 2.0,
    ) -> None:
        self.backend_url = backend_url.rstrip("/")
        self.ws_url = make_ws_url(self.backend_url)
        self.pose_hz = max(1.0, pose_hz)
        self.speed_mps = max(0.2, speed_mps)
        self.heartbeat_sec = max(0.5, heartbeat_sec)
        self.ember_every = max(1, ember_every)
        self.reconnect_sec = max(0.5, reconnect_sec)

        self.start_monotonic = time.monotonic()
        self.pose = {"x": 0.0, "y": 0.0, "yaw": 0.0}
        self.algorithm = "opencv"

        self._ws: Any = None
        self._send_lock = asyncio.Lock()
        self._patrol_task: Optional[asyncio.Task[None]] = None
        self._active_patrol_info: Optional[tuple[str, int, int]] = None
        self._interrupted_patrol_info: Optional[tuple[str, int, int]] = None
        self._stop_requested = asyncio.Event()
        self._shutdown = asyncio.Event()

    def request_shutdown(self) -> None:
        self._shutdown.set()
        if self._ws is not None:
            asyncio.create_task(self._ws.close())

    async def _send_ws(self, event_type: str, payload: dict[str, Any]) -> None:
        if self._ws is None:
            return
        msg = json.dumps(build_envelope(event_type, payload), ensure_ascii=False)
        async with self._send_lock:
            if self._ws is not None:
                await self._ws.send(msg)

    async def _heartbeat_loop(self) -> None:
        while not self._shutdown.is_set():
            sim_time = round(time.monotonic() - self.start_monotonic, 2)
            await self._send_ws(
                "heartbeat",
                {"node": "api_bridge_node", "sim_time_sec": sim_time},
            )
            await asyncio.sleep(self.heartbeat_sec)

    async def _pose_loop(self) -> None:
        interval = 1.0 / self.pose_hz
        while not self._shutdown.is_set():
            await self._send_ws(
                "robot_pose",
                {
                    "x": round(self.pose["x"], 3),
                    "y": round(self.pose["y"], 3),
                    "yaw": round(self.pose["yaw"], 3),
                },
            )
            await asyncio.sleep(interval)

    async def _upload_mock_ember(
        self,
        mission_id: str,
        x: float,
        y: float,
    ) -> None:
        max_temp = round(random.uniform(260.0, 365.0), 1)
        confidence = round(random.uniform(0.88, 0.98), 2)
        rgb_bytes, thermal_bytes = generate_mock_snapshots(mission_id, x, y, max_temp)

        url = f"{self.backend_url}/api/embers"
        data = {
            "mission_id": mission_id,
            "x": f"{x:.3f}",
            "y": f"{y:.3f}",
            "z": "0.08",
            "max_temp_c": f"{max_temp:.1f}",
            "confidence": f"{confidence:.2f}",
            "algorithm": self.algorithm,
            "detected_at": utc_now_iso(),
        }
        files = {
            "rgb_file": ("rgb.jpg", rgb_bytes, "image/jpeg"),
            "thermal_file": ("thermal.jpg", thermal_bytes, "image/jpeg"),
        }

        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(url, data=data, files=files)
            if resp.status_code == 201:
                ember = resp.json()
                logger.info(
                    "Uploaded mock ember #%s for %s at (%.2f, %.2f), %.1f C",
                    ember["id"],
                    mission_id,
                    x,
                    y,
                    max_temp,
                )
            else:
                logger.error("POST /api/embers failed (%s): %s", resp.status_code, resp.text)
                raise RuntimeError(f"POST /api/embers failed ({resp.status_code}): {resp.text}")

    async def _run_patrol(
        self,
        mission_id: str,
        waypoints: list[dict[str, Any]],
    ) -> None:
        total = len(waypoints)
        current_idx = 0
        self._active_patrol_info = (mission_id, 0, total)

        logger.info("Starting mock patrol %s (%d waypoints)", mission_id, total)
        await self._send_ws(
            "mission_state",
            {
                "mission_id": mission_id,
                "state": "PATROL",
                "reason": None,
                "current_waypoint_index": 0,
                "total_waypoints": total,
            },
        )

        step_dt = 1.0 / self.pose_hz
        step_dist = self.speed_mps * step_dt

        try:
            for idx, wp in enumerate(waypoints):
                current_idx = idx
                self._active_patrol_info = (mission_id, current_idx, total)
                tx = float(wp["x"])
                ty = float(wp["y"])
                tyaw = wp.get("yaw")

                await self._send_ws(
                    "mission_state",
                    {
                        "mission_id": mission_id,
                        "state": "PATROL",
                        "reason": None,
                        "current_waypoint_index": idx,
                        "total_waypoints": total,
                    },
                )

                start_x, start_y = self.pose["x"], self.pose["y"]
                seg_len = math.hypot(tx - start_x, ty - start_y)
                ember_triggered = False
                should_emit_ember = (idx % self.ember_every == 0)

                while True:
                    if self._stop_requested.is_set() or self._shutdown.is_set():
                        logger.info("Mock patrol %s stopped at waypoint %d", mission_id, idx)
                        await self._send_ws(
                            "mission_state",
                            {
                                "mission_id": mission_id,
                                "state": "IDLE",
                                "reason": "STOPPED",
                                "current_waypoint_index": current_idx,
                                "total_waypoints": total,
                            },
                        )
                        return

                    dx = tx - self.pose["x"]
                    dy = ty - self.pose["y"]
                    rem = math.hypot(dx, dy)

                    if rem <= step_dist or rem < 1e-3:
                        self.pose["x"] = tx
                        self.pose["y"] = ty
                        if tyaw is not None:
                            self.pose["yaw"] = float(tyaw)
                        break

                    self.pose["yaw"] = math.atan2(dy, dx)
                    self.pose["x"] += (dx / rem) * step_dist
                    self.pose["y"] += (dy / rem) * step_dist

                    # Trigger a mock ember halfway through selected segments
                    if should_emit_ember and not ember_triggered and seg_len > 0.2:
                        traveled = math.hypot(self.pose["x"] - start_x, self.pose["y"] - start_y)
                        if traveled >= seg_len * 0.5:
                            ember_triggered = True
                            await self._upload_mock_ember(
                                mission_id=mission_id,
                                x=self.pose["x"] + random.uniform(-0.4, 0.4),
                                y=self.pose["y"] + random.uniform(-0.4, 0.4),
                            )

                    await asyncio.sleep(step_dt)

                # Fallback ember trigger for very short segments
                if should_emit_ember and not ember_triggered:
                    await self._upload_mock_ember(
                        mission_id=mission_id,
                        x=tx + random.uniform(-0.3, 0.3),
                        y=ty + random.uniform(-0.3, 0.3),
                    )

            logger.info("Mock patrol %s COMPLETED", mission_id)
            self._active_patrol_info = None
            await self._send_ws(
                "mission_state",
                {
                    "mission_id": mission_id,
                    "state": "IDLE",
                    "reason": "COMPLETED",
                    "current_waypoint_index": total,
                    "total_waypoints": total,
                },
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("Mock patrol %s FAILED: %s", mission_id, exc)
            self._active_patrol_info = None
            await self._send_ws(
                "mission_state",
                {
                    "mission_id": mission_id,
                    "state": "IDLE",
                    "reason": "FAILED",
                    "current_waypoint_index": current_idx,
                    "total_waypoints": total,
                },
            )
        finally:
            if self._stop_requested.is_set():
                self._active_patrol_info = None

    async def _handle_backend_message(self, raw: str) -> None:
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("Ignoring non-JSON backend message: %s", raw)
            return

        event_type = msg.get("type")
        payload = msg.get("payload", {})

        if event_type == "mission_start":
            mission_id = payload.get("mission_id")
            waypoints = payload.get("waypoints", [])
            if not mission_id or not waypoints:
                logger.warning("Invalid mission_start payload: %s", payload)
                return

            if self._patrol_task is not None and not self._patrol_task.done():
                self._stop_requested.set()
                self._patrol_task.cancel()
                try:
                    await self._patrol_task
                except asyncio.CancelledError:
                    pass

            self._stop_requested.clear()
            self._interrupted_patrol_info = None
            self._patrol_task = asyncio.create_task(self._run_patrol(mission_id, waypoints))
            return

        if event_type == "mission_stop":
            logger.info("Received mission_stop for %s", payload.get("mission_id"))
            self._stop_requested.set()
            return

        if event_type == "set_algorithm":
            algo = payload.get("algorithm")
            if algo in ("opencv", "yolo"):
                self.algorithm = algo
                await self._send_ws(
                    "algorithm_changed",
                    {
                        "algorithm": algo,
                        "ready": True,
                        "message": f"Mock switched algorithm to {algo}",
                    },
                )
            return

        logger.debug("Unhandled backend WS event: %s", event_type)

    async def run(self) -> None:
        """Backend /ws/ros에 접속하고 연결이 끊기면 자동 재연결한다."""
        while not self._shutdown.is_set():
            try:
                logger.info("Connecting to %s ...", self.ws_url)
                async with websockets.connect(self.ws_url) as ws:
                    self._ws = ws
                    logger.info("Connected to %s", self.ws_url)

                    if self._interrupted_patrol_info is not None:
                        int_mid, int_idx, int_total = self._interrupted_patrol_info
                        logger.info("Reporting interrupted mission %s as FAILED after reconnect", int_mid)
                        await self._send_ws(
                            "mission_state",
                            {
                                "mission_id": int_mid,
                                "state": "IDLE",
                                "reason": "FAILED",
                                "current_waypoint_index": int_idx,
                                "total_waypoints": int_total,
                            },
                        )
                        self._interrupted_patrol_info = None
                    else:
                        await self._send_ws(
                            "mission_state",
                            {
                                "mission_id": None,
                                "state": "IDLE",
                                "reason": None,
                                "current_waypoint_index": 0,
                                "total_waypoints": 0,
                            },
                        )

                    hb_task = asyncio.create_task(self._heartbeat_loop())
                    pose_task = asyncio.create_task(self._pose_loop())
                    try:
                        async for raw in ws:
                            if isinstance(raw, str):
                                await self._handle_backend_message(raw)
                    finally:
                        hb_task.cancel()
                        pose_task.cancel()
                        if self._patrol_task is not None and not self._patrol_task.done():
                            if self._active_patrol_info is not None:
                                self._interrupted_patrol_info = self._active_patrol_info
                                self._active_patrol_info = None
                            self._patrol_task.cancel()
                        await asyncio.gather(
                            hb_task,
                            pose_task,
                            *(
                                [self._patrol_task]
                                if self._patrol_task is not None
                                else []
                            ),
                            return_exceptions=True,
                        )
                        self._ws = None
            except Exception as exc:
                if self._shutdown.is_set():
                    break
                logger.warning(
                    "Connection to %s lost/failed (%s). Retrying in %.1fs...",
                    self.ws_url,
                    exc,
                    self.reconnect_sec,
                )
                try:
                    await asyncio.wait_for(self._shutdown.wait(), timeout=self.reconnect_sec)
                except asyncio.TimeoutError:
                    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fire_Digger Mock ROS 2 Bridge (simulates /ws/ros + POST /api/embers)"
    )
    parser.add_argument(
        "--backend-url",
        default="http://127.0.0.1:8000",
        help="FastAPI Backend base URL (default: http://127.0.0.1:8000)",
    )
    parser.add_argument(
        "--pose-hz",
        type=float,
        default=8.0,
        help="robot_pose publish frequency in Hz (default: 8.0)",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=2.0,
        help="Simulated robot speed in m/s (default: 2.0)",
    )
    parser.add_argument(
        "--heartbeat-sec",
        type=float,
        default=2.0,
        help="Heartbeat interval in seconds (default: 2.0)",
    )
    parser.add_argument(
        "--ember-every",
        type=int,
        default=1,
        help="Emit one mock ember every N waypoint segments (default: 1)",
    )
    return parser.parse_args()


async def _main() -> None:
    args = parse_args()
    bridge = MockBridge(
        backend_url=args.backend_url,
        pose_hz=args.pose_hz,
        speed_mps=args.speed,
        heartbeat_sec=args.heartbeat_sec,
        ember_every=args.ember_every,
    )

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, bridge.request_shutdown)
        except NotImplementedError:
            pass

    await bridge.run()


if __name__ == "__main__":
    asyncio.run(_main())
