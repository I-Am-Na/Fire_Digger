"""Fire_Digger REST API 및 WebSocket 공통 Pydantic 스키마 정의.

docs/INTERFACE_SPEC.md(0.3, 4.2, 4.3, 5.2, 5.3절)의 Enum·요청·응답 계약을
FastAPI 라우터와 WS 브로커에서 일관되게 검증하기 위해 사용한다.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, FiniteFloat

MissionStatus = Literal["RUNNING", "COMPLETED", "STOPPED", "FAILED"]
MissionState = Literal["IDLE", "PATROL", "APPROACH", "EXCAVATE", "VERIFY", "SPRAY"]
MissionEndReason = Optional[Literal["COMPLETED", "STOPPED", "FAILED"]]
VisionAlgorithm = Literal["opencv", "yolo"]
EmberStage = Literal["suspect", "confirmed"]
SuppressionStatus = Literal["SUPPRESSED", "MANUAL_REQUIRED"]


class Waypoint(BaseModel):
    x: FiniteFloat
    y: FiniteFloat
    yaw: Optional[FiniteFloat] = None


class RobotPose(BaseModel):
    x: FiniteFloat
    y: FiniteFloat
    yaw: FiniteFloat


class MapMeta(BaseModel):
    image_url: str
    width_px: int
    height_px: int
    resolution: float
    origin_x: float
    origin_y: float


class MissionCreateRequest(BaseModel):
    waypoints: list[Waypoint] = Field(default_factory=list)


class MissionResponse(BaseModel):
    id: str
    status: MissionStatus
    waypoints: list[Waypoint]
    created_at: str
    ended_at: Optional[str] = None


class MissionListItem(BaseModel):
    id: str
    status: MissionStatus
    waypoints: list[Waypoint]
    ember_count: int
    created_at: str
    ended_at: Optional[str] = None


class MissionListResponse(BaseModel):
    missions: list[MissionListItem]


class MissionStopResponse(BaseModel):
    mission_id: str
    requested: bool


class EmberResponse(BaseModel):
    id: int
    mission_id: str
    stage: EmberStage = "confirmed"
    x: float
    y: float
    z: float
    max_temp_c: float
    confidence: float
    algorithm: VisionAlgorithm
    rgb_url: str
    thermal_url: str
    before_rgb_url: Optional[str] = None
    before_thermal_url: Optional[str] = None
    detected_at: str
    suppression_status: Optional[SuppressionStatus] = None
    suppression_attempts: Optional[int] = None
    suppressed_rgb_url: Optional[str] = None
    suppressed_thermal_url: Optional[str] = None
    suppressed_temp_c: Optional[float] = None
    suppressed_at: Optional[str] = None


class EmberListResponse(BaseModel):
    embers: list[EmberResponse]


class SystemStatusResponse(BaseModel):
    ros_connected: bool
    active_mission_id: Optional[str] = None
    fsm_state: MissionState = "IDLE"
    current_waypoint_index: int = 0
    algorithm: VisionAlgorithm = "opencv"
    algorithm_ready: bool = True
    robot_pose: Optional[RobotPose] = None
    active_waypoints: list[Waypoint] = Field(default_factory=list)


class Point2D(BaseModel):
    x: FiniteFloat
    y: FiniteFloat


class TspOptimizeRequest(BaseModel):
    start: Point2D
    points: list[Point2D] = Field(default_factory=list)
    return_to_start: bool = False


class CoverageGenerateRequest(BaseModel):
    min_x: FiniteFloat
    min_y: FiniteFloat
    max_x: FiniteFloat
    max_y: FiniteFloat
    lane_spacing_m: FiniteFloat = Field(default=2.0, gt=0.0, le=50.0)
    start: Optional[Point2D] = None
    exclude_visited: bool = False
    visited_radius_m: Optional[FiniteFloat] = Field(default=None, gt=0.0, le=20.0)


class PathPlanResponse(BaseModel):
    waypoints: list[Waypoint]
    total_distance_m: float


class VisionAlgorithmRequest(BaseModel):
    algorithm: VisionAlgorithm


class VisionAlgorithmPendingResponse(BaseModel):
    algorithm: VisionAlgorithm
    status: Literal["PENDING"] = "PENDING"


class VisitedPointsResponse(BaseModel):
    points: list[Point2D]


class DatabaseResetResponse(BaseModel):
    deleted_missions: int
    deleted_embers: int
    deleted_snapshots: int
