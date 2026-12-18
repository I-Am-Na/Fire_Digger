/**
 * Fire_Digger 프론트엔드 공통 TypeScript 인터페이스 및 Enum 정의.
 * docs/INTERFACE_SPEC.md 7절(REST API·WebSocket·SQLite 공유 계약)과 1:1 일치한다.
 */

export type MissionStatus = "RUNNING" | "COMPLETED" | "STOPPED" | "FAILED";
export type MissionState = "IDLE" | "PATROL" | "APPROACH" | "EXCAVATE" | "VERIFY" | "SPRAY";
export type MissionEndReason = "COMPLETED" | "STOPPED" | "FAILED" | null;
export type VisionAlgorithm = "opencv" | "yolo";
export type EmberStage = "suspect" | "confirmed";
export type SuppressionStatus = "SUPPRESSED" | "MANUAL_REQUIRED";

export interface Waypoint {
  x: number;
  y: number;
  yaw: number | null;
}

export interface RobotPose {
  x: number;
  y: number;
  yaw: number;
}

export interface MapMeta {
  image_url: string;
  width_px: number;
  height_px: number;
  resolution: number;
  origin_x: number;
  origin_y: number;
}

export interface Mission {
  id: string;
  status: MissionStatus;
  waypoints: Waypoint[];
  ember_count?: number;
  created_at: string;
  ended_at: string | null;
}

export interface Ember {
  id: number;
  mission_id: string;
  stage?: EmberStage;
  x: number;
  y: number;
  z: number;
  max_temp_c: number;
  confidence: number;
  algorithm: VisionAlgorithm;
  rgb_url: string;
  thermal_url: string;
  before_rgb_url: string | null;
  before_thermal_url: string | null;
  detected_at: string;
  suppression_status?: SuppressionStatus | null;
  suppression_attempts?: number | null;
  suppressed_rgb_url?: string | null;
  suppressed_thermal_url?: string | null;
  suppressed_temp_c?: number | null;
  suppressed_at?: string | null;
}

export interface SystemStatus {
  ros_connected: boolean;
  active_mission_id: string | null;
  fsm_state: MissionState;
  current_waypoint_index: number;
  algorithm: VisionAlgorithm;
  algorithm_ready: boolean;
  robot_pose: RobotPose | null;
  active_waypoints: Waypoint[];
}

export interface MissionStopResponse {
  mission_id: string;
  requested: boolean;
}

export interface MissionListResponse {
  missions: Mission[];
}

export interface EmberListResponse {
  embers: Ember[];
}

export interface Point2D {
  x: number;
  y: number;
}

export interface TspOptimizeRequest {
  start: Point2D;
  points: Point2D[];
  return_to_start?: boolean;
}

export interface CoverageGenerateRequest {
  min_x: number;
  min_y: number;
  max_x: number;
  max_y: number;
  lane_spacing_m: number;
  start?: Point2D | null;
  exclude_visited?: boolean;
  visited_radius_m?: number | null;
}

export interface PathPlanResponse {
  waypoints: Waypoint[];
  total_distance_m: number;
}

export interface VisitedPointsResponse {
  points: Point2D[];
}

export interface DatabaseResetResponse {
  deleted_missions: number;
  deleted_embers: number;
  deleted_snapshots: number;
}

export interface VisionAlgorithmPendingResponse {
  algorithm: VisionAlgorithm;
  status: "PENDING";
}

export interface SuspectPoint {
  mission_id: string;
  x: number;
  y: number;
  z: number;
  max_temp_c: number;
  confidence: number;
}

export type ClientWsMessage =
  | { type: "ros_status"; timestamp: string; payload: { ros_connected: boolean } }
  | { type: "robot_pose"; timestamp: string; payload: RobotPose }
  | {
      type: "mission_state";
      timestamp: string;
      payload: {
        mission_id: string | null;
        state: MissionState;
        reason: MissionEndReason;
        current_waypoint_index: number;
        total_waypoints: number;
      };
    }
  | { type: "ember_confirmed"; timestamp: string; payload: Ember }
  | { type: "ember_recorded"; timestamp: string; payload: Ember }
  | { type: "ember_suppression"; timestamp: string; payload: Ember }
  | { type: "suspect_detected"; timestamp: string; payload: SuspectPoint }
  | {
      type: "algorithm_changed";
      timestamp: string;
      payload: { algorithm: VisionAlgorithm; ready: boolean; message: string };
    }
  | { type: "map_updated"; timestamp: string; payload: MapMeta }
  | { type: "visited_cleared"; timestamp: string; payload: { cleared: boolean } }
  | { type: "db_reset"; timestamp: string; payload: DatabaseResetResponse };
