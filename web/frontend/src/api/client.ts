/**
 * FastAPI Backend 1·2차 REST API 클라이언트 모듈.
 * 미션/열원 CRUD, TSP·ㄹ자 경로 계산, 기탐색 좌표 관리 및 알고리즘 전환 API와 통신한다.
 */

import { API_BASE_URL } from "../config";
import type {
  CoverageGenerateRequest,
  DatabaseResetResponse,
  Ember,
  EmberListResponse,
  MapMeta,
  Mission,
  MissionListResponse,
  MissionStopResponse,
  PathPlanResponse,
  Point2D,
  SystemStatus,
  TspOptimizeRequest,
  VisionAlgorithm,
  VisionAlgorithmPendingResponse,
  VisitedPointsResponse,
  Waypoint,
} from "../types/api";

export class ApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
  });

  if (!response.ok) {
    let detail = `HTTP ${response.status} 오류가 발생했습니다.`;
    try {
      const body = (await response.json()) as { detail?: unknown };
      if (typeof body.detail === "string") {
        detail = body.detail;
      } else if (body.detail !== undefined) {
        detail = JSON.stringify(body.detail);
      }
    } catch {
      // 응답 본문이 JSON이 아닌 경우 기본 메시지 유지
    }
    throw new ApiError(response.status, detail);
  }

  return (await response.json()) as T;
}

export function getSystemStatus(): Promise<SystemStatus> {
  return requestJson<SystemStatus>("/api/system/status");
}

export function getMapMeta(): Promise<MapMeta> {
  return requestJson<MapMeta>("/api/map");
}

export function createMission(waypoints: Waypoint[]): Promise<Mission> {
  return requestJson<Mission>("/api/missions", {
    method: "POST",
    body: JSON.stringify({ waypoints }),
  });
}

export function stopMission(missionId: string): Promise<MissionStopResponse> {
  return requestJson<MissionStopResponse>(`/api/missions/${encodeURIComponent(missionId)}/stop`, {
    method: "POST",
  });
}

export async function getMissions(limit = 30, offset = 0): Promise<Mission[]> {
  const res = await requestJson<MissionListResponse>(
    `/api/missions?limit=${limit}&offset=${offset}`
  );
  return res.missions;
}

export async function getMissionEmbers(missionId: string): Promise<Ember[]> {
  const res = await requestJson<EmberListResponse>(
    `/api/missions/${encodeURIComponent(missionId)}/embers`
  );
  return res.embers;
}

export function optimizeTspPath(body: TspOptimizeRequest): Promise<PathPlanResponse> {
  return requestJson<PathPlanResponse>("/api/path/optimize-tsp", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export function generateCoveragePath(body: CoverageGenerateRequest): Promise<PathPlanResponse> {
  return requestJson<PathPlanResponse>("/api/path/generate-coverage", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export async function getVisitedPoints(): Promise<Point2D[]> {
  const res = await requestJson<VisitedPointsResponse>("/api/path/visited");
  return res.points;
}

export async function clearVisitedPoints(): Promise<void> {
  await requestJson<VisitedPointsResponse>("/api/path/visited", {
    method: "DELETE",
  });
}

export function setVisionAlgorithm(
  algorithm: VisionAlgorithm
): Promise<VisionAlgorithmPendingResponse> {
  return requestJson<VisionAlgorithmPendingResponse>("/api/vision/algorithm", {
    method: "POST",
    body: JSON.stringify({ algorithm }),
  });
}

export function resetDatabase(): Promise<DatabaseResetResponse> {
  return requestJson<DatabaseResetResponse>("/api/missions", {
    method: "DELETE",
  });
}
