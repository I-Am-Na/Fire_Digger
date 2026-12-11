/**
 * FastAPI Backend 1차 MVP REST API 클라이언트 모듈.
 * GET /api/system/status, /api/map, /api/missions, /api/missions/{id}/embers 및
 * POST /api/missions, /api/missions/{id}/stop 엔드포인트와 통신한다.
 */

import { API_BASE_URL } from "../config";
import type {
  Ember,
  EmberListResponse,
  MapMeta,
  Mission,
  MissionListResponse,
  MissionStopResponse,
  SystemStatus,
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
