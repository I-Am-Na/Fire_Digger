/**
 * Fire_Digger 1·2차 관제 대시보드 최상위 애플리케이션 컴포넌트 (App).
 * 초기 상태 복구, /ws/client 실시간 동기화(포즈·미션·열원·알고리즘·맵 갱신),
 * 미션 제어, TSP/ㄹ자 커버리지(기탐색 제외) 및 굴착 전후 스냅샷 비교를 통합한다.
 */

import { AlertCircle, Terminal, X } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import {
  ApiError,
  clearVisitedPoints,
  createMission,
  generateCoveragePath,
  getMapMeta,
  getMissionEmbers,
  getMissions,
  getSystemStatus,
  getVisitedPoints,
  optimizeTspPath,
  resetDatabase,
  setVisionAlgorithm,
  stopMission,
} from "./api/client";
import { EmberLogPanel } from "./components/EmberLogPanel";
import { EmberModal } from "./components/EmberModal";
import { MissionHistoryPanel } from "./components/MissionHistoryPanel";
import { TopBar } from "./components/TopBar";
import { TopViewMap, type CoverageBounds } from "./components/TopViewMap";
import { VideoPanel } from "./components/VideoPanel";
import { useControlWebSocket } from "./hooks/useControlWebSocket";
import type {
  ClientWsMessage,
  Ember,
  MapMeta,
  Mission,
  MissionState,
  RobotPose,
  SuspectPoint,
  VisionAlgorithm,
  Waypoint,
} from "./types/api";
import type { Point2D } from "./utils/coord";

interface EventLogItem {
  id: number;
  time: string;
  level: "info" | "warn" | "error" | "success";
  message: string;
}

const MAX_TRAIL_POINTS = 250;
const MAX_VISITED_POINTS = 5000;
const MAX_EVENT_LOGS = 40;
const ALGO_SWITCH_TIMEOUT_MS = 15000;

function emberStageRank(ember: Ember): number {
  return (ember.stage ?? "confirmed") === "confirmed" ? 2 : 1;
}

/** 두 동일 ID 열원 중 더 최신/상위 상태(confirmed 우선)를 선택한다. */
function pickPreferredEmber(fetched: Ember, existing: Ember): Ember {
  const fetchedRank = emberStageRank(fetched);
  const existingRank = emberStageRank(existing);
  if (fetchedRank !== existingRank) {
    return fetchedRank > existingRank ? fetched : existing;
  }
  // 진압 결과는 뒤에만 붙으므로, 결과가 있거나 더 새로운 쪽을 유지한다.
  if ((existing.suppressed_at ?? "") > (fetched.suppressed_at ?? "")) {
    return existing;
  }
  // 동일 stage에서는 기본적으로 DB 조회(fetched)를 신뢰하되,
  // 조회 직후 WS로 도착한 더 최신 레코드(스냅샷 보강·더 높은 온도·최신 시각)만 유지한다.
  if (existing.detected_at > fetched.detected_at) {
    return existing;
  }
  if (
    (!fetched.rgb_url && Boolean(existing.rgb_url)) ||
    (!fetched.thermal_url && Boolean(existing.thermal_url))
  ) {
    return existing;
  }
  if (existing.max_temp_c > fetched.max_temp_c) {
    return existing;
  }
  return fetched;
}

/** 동일 미션의 DB 조회 결과와 WS 선행 수신 열원을 ID 기준으로 상태 역전 없이 병합한다. */
function mergeMissionEmbers(missionId: string, fetched: Ember[], existing: Ember[]): Ember[] {
  const byId = new Map<number, Ember>();
  for (const e of fetched) {
    if (e.mission_id === missionId) byId.set(e.id, e);
  }
  for (const e of existing) {
    if (e.mission_id !== missionId) continue;
    const dbItem = byId.get(e.id);
    byId.set(e.id, dbItem ? pickPreferredEmber(dbItem, e) : e);
  }
  return Array.from(byId.values()).sort((a, b) => b.id - a.id);
}

/** 열원 배열에 동일 ID가 있으면 갱신하고, 없으면 최신 항목으로 추가한다. */
function upsertEmber(prev: Ember[], ember: Ember): Ember[] {
  if (prev.some((e) => e.id === ember.id)) {
    return prev.map((e) => (e.id === ember.id ? ember : e));
  }
  return [ember, ...prev];
}

export default function App() {
  const [mapMeta, setMapMeta] = useState<MapMeta | null>(null);
  const [rosConnected, setRosConnected] = useState(false);
  const [fsmState, setFsmState] = useState<MissionState>("IDLE");
  const [activeMissionId, setActiveMissionId] = useState<string | null>(null);
  const [currentWaypointIndex, setCurrentWaypointIndex] = useState(0);
  const [totalWaypoints, setTotalWaypoints] = useState(0);
  const [robotPose, setRobotPose] = useState<RobotPose | null>(null);
  const [robotTrail, setRobotTrail] = useState<Point2D[]>([]);

  // 2차 고도화 상태 (탐지 알고리즘 · 기탐색 구역 · 커버리지 옵션 · 의심 마커)
  const [algorithm, setAlgorithm] = useState<VisionAlgorithm>("opencv");
  const [algorithmReady, setAlgorithmReady] = useState<boolean>(true);
  const [isSwitchingAlgorithm, setIsSwitchingAlgorithm] = useState<boolean>(false);
  const [visitedPoints, setVisitedPoints] = useState<Point2D[]>([]);
  const [excludeVisited, setExcludeVisited] = useState<boolean>(true);
  const [laneSpacing, setLaneSpacing] = useState<number>(2.0);
  const [suspectPoint, setSuspectPoint] = useState<SuspectPoint | null>(null);

  // 실시간 편집/진행 중 웨이포인트 및 열원 목록
  const [liveWaypoints, setLiveWaypoints] = useState<Waypoint[]>([]);
  const [liveEmbers, setLiveEmbers] = useState<Ember[]>([]);

  // 미션 이력 및 과거 미션 조회 상태
  const [missions, setMissions] = useState<Mission[]>([]);
  const [viewingMission, setViewingMission] = useState<Mission | null>(null);
  const [viewingEmbers, setViewingEmbers] = useState<Ember[]>([]);

  // UI 상호작용 상태
  const [selectedEmber, setSelectedEmber] = useState<Ember | null>(null);
  const [isBusy, setIsBusy] = useState(false);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<"embers" | "missions" | "events">("embers");
  const [eventLogs, setEventLogs] = useState<EventLogItem[]>([]);

  const logSeqRef = useRef(1);
  const activeMissionIdRef = useRef<string | null>(null);
  activeMissionIdRef.current = activeMissionId;
  const viewingMissionIdRef = useRef<string | null>(null);
  viewingMissionIdRef.current = viewingMission?.id ?? null;
  const fsmStateRef = useRef<MissionState>("IDLE");
  fsmStateRef.current = fsmState;
  const algoSwitchTimerRef = useRef<number | null>(null);

  const clearAlgoSwitchTimer = useCallback(() => {
    if (algoSwitchTimerRef.current !== null) {
      window.clearTimeout(algoSwitchTimerRef.current);
      algoSwitchTimerRef.current = null;
    }
  }, []);

  useEffect(() => {
    return () => {
      clearAlgoSwitchTimer();
    };
  }, [clearAlgoSwitchTimer]);

  // REST 응답 ↔ WS 실시간 이벤트 간 역전 방지용 세대 카운터
  const wsMissionSeqRef = useRef(0);
  const wsRosSeqRef = useRef(0);
  const wsPoseSeqRef = useRef(0);
  const wsMapSeqRef = useRef(0);
  const wsAlgoSeqRef = useRef(0);
  const wsVisitedSeqRef = useRef(0);
  const bootstrapSeqRef = useRef(0);
  const bootstrapFailedRef = useRef(false);
  const emberFetchSeqRef = useRef(0);
  const historyReqSeqRef = useRef(0);

  const appendLog = useCallback((level: EventLogItem["level"], message: string) => {
    const item: EventLogItem = {
      id: logSeqRef.current++,
      time: new Date().toLocaleTimeString("ko-KR"),
      level,
      message,
    };
    setEventLogs((prev) => [item, ...prev].slice(0, MAX_EVENT_LOGS));
  }, []);

  const refreshMissions = useCallback(async () => {
    try {
      const list = await getMissions(30, 0);
      setMissions(list);
    } catch (err) {
      const msg = err instanceof ApiError ? err.detail : "미션 이력 조회에 실패했습니다.";
      setErrorBanner(msg);
    }
  }, []);

  // 다른 탭/클라이언트에서 시작된 활성 미션의 경로·열원을 동기화한다.
  const syncActiveMissionData = useCallback(async (missionId: string) => {
    const fetchSeq = ++emberFetchSeqRef.current;
    try {
      const [status, fetchedEmbers] = await Promise.all([
        getSystemStatus(),
        getMissionEmbers(missionId),
      ]);
      if (fetchSeq !== emberFetchSeqRef.current || activeMissionIdRef.current !== missionId) {
        return;
      }
      if (status.active_mission_id === missionId) {
        setLiveWaypoints(status.active_waypoints);
        setTotalWaypoints(status.active_waypoints.length);
      }
      setLiveEmbers((prev) => {
        const merged = mergeMissionEmbers(missionId, fetchedEmbers, prev);
        setSelectedEmber((sel) => {
          if (!sel || sel.mission_id !== missionId) return sel;
          return merged.find((e) => e.id === sel.id) ?? sel;
        });
        return merged;
      });
    } catch (err) {
      console.warn(`[App] 활성 미션(${missionId}) 동기화 실패:`, err);
    }
  }, []);

  // 초기 부트스트랩 및 새로고침/재연결 상태 복구
  const bootstrapState = useCallback(async () => {
    const bootSeq = ++bootstrapSeqRef.current;
    const startMissionSeq = wsMissionSeqRef.current;
    const startRosSeq = wsRosSeqRef.current;
    const startPoseSeq = wsPoseSeqRef.current;
    const startMapSeq = wsMapSeqRef.current;
    const startAlgoSeq = wsAlgoSeqRef.current;
    const startVisitedSeq = wsVisitedSeqRef.current;

    try {
      const [status, meta, missionList, visited] = await Promise.all([
        getSystemStatus(),
        getMapMeta(),
        getMissions(30, 0),
        getVisitedPoints().catch(() => [] as Point2D[]),
      ]);

      if (bootSeq !== bootstrapSeqRef.current) return;

      bootstrapFailedRef.current = false;
      setMissions(missionList);
      if (wsMapSeqRef.current === startMapSeq) {
        setMapMeta(meta);
      }
      if (wsVisitedSeqRef.current === startVisitedSeq) {
        setVisitedPoints(visited.slice(-MAX_VISITED_POINTS));
      }
      if (wsAlgoSeqRef.current === startAlgoSeq) {
        setAlgorithm(status.algorithm);
        setAlgorithmReady(status.algorithm_ready);
        if (status.algorithm_ready) {
          clearAlgoSwitchTimer();
          setIsSwitchingAlgorithm(false);
        }
      }

      if (wsRosSeqRef.current === startRosSeq) {
        setRosConnected(status.ros_connected);
        if (!status.ros_connected) {
          clearAlgoSwitchTimer();
          setIsSwitchingAlgorithm(false);
        }
      }
      if (wsPoseSeqRef.current === startPoseSeq) {
        setRobotPose(status.robot_pose);
      }

      // 부트스트랩 도중 최신 WS mission_state가 도착했다면 이전 스냅샷으로 덮어쓰지 않음
      if (wsMissionSeqRef.current === startMissionSeq) {
        setFsmState(status.fsm_state);
        activeMissionIdRef.current = status.active_mission_id;
        setActiveMissionId(status.active_mission_id);
        setCurrentWaypointIndex(status.current_waypoint_index);

        if (status.active_mission_id) {
          const targetMissionId = status.active_mission_id;
          const fetchSeq = ++emberFetchSeqRef.current;
          setLiveWaypoints(status.active_waypoints);
          setTotalWaypoints(status.active_waypoints.length);

          const activeEmbers = await getMissionEmbers(targetMissionId);
          if (
            bootSeq === bootstrapSeqRef.current &&
            fetchSeq === emberFetchSeqRef.current &&
            activeMissionIdRef.current === targetMissionId
          ) {
            setLiveEmbers((prev) => {
              const merged = mergeMissionEmbers(targetMissionId, activeEmbers, prev);
              setSelectedEmber((sel) => {
                if (!sel || sel.mission_id !== targetMissionId) return sel;
                return merged.find((e) => e.id === sel.id) ?? sel;
              });
              return merged;
            });
            appendLog(
              "info",
              `진행 중 미션(${targetMissionId}) 상태를 복구했습니다 (열원 ${activeEmbers.length}건).`
            );
          }
        } else {
          setTotalWaypoints(0);
        }
      }

      setErrorBanner(null);
    } catch (err) {
      if (bootSeq !== bootstrapSeqRef.current) return;
      bootstrapFailedRef.current = true;
      const msg =
        err instanceof ApiError
          ? err.detail
          : "백엔드 서버(포트 8000)에 연결할 수 없습니다.";
      setErrorBanner(msg);
      appendLog("error", msg);
    }
  }, [appendLog, clearAlgoSwitchTimer]);

  useEffect(() => {
    void bootstrapState();
  }, [bootstrapState]);

  // WebSocket 실시간 메시지 처리
  const handleWsMessage = useCallback(
    (msg: ClientWsMessage) => {
      switch (msg.type) {
        case "ros_status": {
          wsRosSeqRef.current += 1;
          setRosConnected(msg.payload.ros_connected);
          if (!msg.payload.ros_connected) {
            clearAlgoSwitchTimer();
            setIsSwitchingAlgorithm(false);
          }
          appendLog(
            msg.payload.ros_connected ? "success" : "warn",
            msg.payload.ros_connected
              ? "ROS 2 브리지가 연결되었습니다."
              : "ROS 2 브리지 연결이 해제되었습니다."
          );
          break;
        }
        case "robot_pose": {
          wsPoseSeqRef.current += 1;
          const pose = msg.payload;
          setRobotPose(pose);
          setRobotTrail((prev) => {
            const last = prev[prev.length - 1];
            if (last && Math.hypot(last.x - pose.x, last.y - pose.y) < 0.08) {
              return prev;
            }
            return [...prev, { x: pose.x, y: pose.y }].slice(-MAX_TRAIL_POINTS);
          });
          if (fsmStateRef.current !== "IDLE") {
            wsVisitedSeqRef.current += 1;
            setVisitedPoints((prev) => {
              const last = prev[prev.length - 1];
              if (last && Math.hypot(last.x - pose.x, last.y - pose.y) < 0.5) {
                return prev;
              }
              return [...prev, { x: pose.x, y: pose.y }].slice(-MAX_VISITED_POINTS);
            });
          }
          break;
        }
        case "mission_state": {
          wsMissionSeqRef.current += 1;
          const { mission_id, state, reason, current_waypoint_index, total_waypoints } =
            msg.payload;
          fsmStateRef.current = state;
          setFsmState(state);
          setCurrentWaypointIndex(current_waypoint_index);
          setTotalWaypoints(total_waypoints);
          if (state === "PATROL" || state === "IDLE") {
            setSuspectPoint(null);
          }

          if (state === "IDLE") {
            activeMissionIdRef.current = null;
            setActiveMissionId(null);
            if (reason) {
              appendLog(
                reason === "COMPLETED" ? "success" : reason === "FAILED" ? "error" : "warn",
                `미션 ${mission_id ?? ""} 종료 (${reason}).`
              );
              void refreshMissions();
            }
          } else if (mission_id) {
            const isNewMission = activeMissionIdRef.current !== mission_id;
            activeMissionIdRef.current = mission_id;
            setActiveMissionId(mission_id);
            if (isNewMission) {
              setLiveEmbers((prev) => prev.filter((e) => e.mission_id === mission_id));
              void syncActiveMissionData(mission_id);
            }
          }
          break;
        }
        case "ember_confirmed": {
          const ember = msg.payload;
          if (ember.mission_id === activeMissionIdRef.current) {
            setSuspectPoint(null);
            setLiveEmbers((prev) => upsertEmber(prev, ember));
          }
          if (ember.mission_id === viewingMissionIdRef.current) {
            setViewingEmbers((prev) => upsertEmber(prev, ember));
          }
          setSelectedEmber((prev) => (prev && prev.id === ember.id ? ember : prev));
          appendLog(
            "warn",
            `확정 열원 #${ember.id} 탐지 (${ember.max_temp_c.toFixed(1)}°C @ ${ember.x.toFixed(1)}, ${ember.y.toFixed(1)}m)`
          );
          void refreshMissions();
          break;
        }
        case "ember_recorded": {
          const ember = msg.payload;
          if (ember.mission_id === activeMissionIdRef.current) {
            setLiveEmbers((prev) => upsertEmber(prev, ember));
          }
          if (ember.mission_id === viewingMissionIdRef.current) {
            setViewingEmbers((prev) => upsertEmber(prev, ember));
          }
          setSelectedEmber((prev) => (prev && prev.id === ember.id ? ember : prev));
          appendLog(
            "warn",
            `의심 열원 #${ember.id} DB 기록 (${ember.max_temp_c.toFixed(1)}°C @ ${ember.x.toFixed(1)}, ${ember.y.toFixed(1)}m) — 재확인 대상`
          );
          void refreshMissions();
          break;
        }
        case "ember_suppression": {
          const ember = msg.payload;
          if (ember.mission_id === activeMissionIdRef.current) {
            setLiveEmbers((prev) => upsertEmber(prev, ember));
          }
          if (ember.mission_id === viewingMissionIdRef.current) {
            setViewingEmbers((prev) => upsertEmber(prev, ember));
          }
          setSelectedEmber((prev) => (prev && prev.id === ember.id ? ember : prev));
          if (ember.suppression_status === "SUPPRESSED") {
            appendLog("success", `열원 #${ember.id} 진압 확인 (${ember.suppression_attempts}회 분사)`);
          } else {
            appendLog(
              "error",
              `열원 #${ember.id} 진압 실패 — 사람이 직접 확인해야 합니다 (${ember.x.toFixed(1)}, ${ember.y.toFixed(1)}m)`
            );
          }
          break;
        }
        case "suspect_detected": {
          setSuspectPoint(msg.payload);
          appendLog(
            "warn",
            `의심 열원 감지 (${msg.payload.max_temp_c.toFixed(1)}°C @ ${msg.payload.x.toFixed(1)}, ${msg.payload.y.toFixed(1)}m) — 접근/굴착 대기`
          );
          break;
        }
        case "algorithm_changed": {
          wsAlgoSeqRef.current += 1;
          clearAlgoSwitchTimer();
          const { algorithm: nextAlgo, ready, message } = msg.payload;
          setAlgorithm(nextAlgo);
          setAlgorithmReady(ready);
          setIsSwitchingAlgorithm(false);
          appendLog(
            ready ? "success" : "warn",
            `탐지 알고리즘 상태: ${nextAlgo.toUpperCase()} (${ready ? "준비 완료" : "전환 실패/대기"}${message ? ` - ${message}` : ""})`
          );
          if (!ready && message) {
            setErrorBanner(`알고리즘 전환 알림: ${message}`);
          }
          break;
        }
        case "map_updated": {
          wsMapSeqRef.current += 1;
          setMapMeta(msg.payload);
          appendLog(
            "info",
            `새 탑뷰 맵이 자동 로드되었습니다 (${msg.payload.width_px}x${msg.payload.height_px}, ${msg.payload.resolution}m/px).`
          );
          break;
        }
        case "visited_cleared": {
          wsVisitedSeqRef.current += 1;
          setVisitedPoints([]);
          appendLog("info", "기탐색 구역 기록이 초기화되었습니다.");
          break;
        }
        case "db_reset": {
          historyReqSeqRef.current += 1;
          setMissions([]);
          setLiveEmbers([]);
          setViewingMission(null);
          setViewingEmbers([]);
          setSelectedEmber(null);
          appendLog(
            "warn",
            `DB가 초기화되었습니다 (미션 ${msg.payload.deleted_missions}건, 열원 ${msg.payload.deleted_embers}건, 스냅샷 ${msg.payload.deleted_snapshots}장 삭제).`
          );
          break;
        }
        default:
          break;
      }
    },
    [appendLog, clearAlgoSwitchTimer, refreshMissions, syncActiveMissionData]
  );

  const wsState = useControlWebSocket({
    onMessage: handleWsMessage,
    onConnect: (isReconnect) => {
      if (isReconnect) {
        appendLog("info", "WebSocket 재연결 완료 — 시스템 상태를 재동기화합니다.");
        void bootstrapState();
      } else if (bootstrapFailedRef.current) {
        appendLog("info", "백엔드 연결 복구 — 초기 상태를 재동기화합니다.");
        void bootstrapState();
      }
    },
  });

  // 웨이포인트 편집 핸들러
  const handleAddWaypoint = (wp: Waypoint) => {
    setLiveWaypoints((prev) => [...prev, wp]);
  };

  const handleUndoWaypoint = () => {
    setLiveWaypoints((prev) => prev.slice(0, -1));
  };

  const handleClearWaypoints = () => {
    setLiveWaypoints([]);
  };

  // 2차: TSP 최단 경로 최적화 (POST /api/path/optimize-tsp)
  const handleOptimizeTsp = async () => {
    if (liveWaypoints.length < 2) return;
    setIsBusy(true);
    setErrorBanner(null);
    try {
      const start = robotPose
        ? { x: robotPose.x, y: robotPose.y }
        : { x: liveWaypoints[0].x, y: liveWaypoints[0].y };
      const res = await optimizeTspPath({
        start,
        points: liveWaypoints.map((wp) => ({ x: wp.x, y: wp.y })),
        return_to_start: false,
      });
      setLiveWaypoints(res.waypoints);
      appendLog(
        "success",
        `TSP 최단 경로 최적화 완료 (${res.waypoints.length}개 지점, 총 ${res.total_distance_m.toFixed(1)}m).`
      );
    } catch (err) {
      const msg = err instanceof ApiError ? err.detail : "TSP 경로 최적화에 실패했습니다.";
      setErrorBanner(msg);
      appendLog("error", msg);
    } finally {
      setIsBusy(false);
    }
  };

  // 2차: 드래그 구역 ㄹ자(Boustrophedon) 커버리지 경로 생성 (POST /api/path/generate-coverage)
  const handleGenerateCoverage = async (bounds: CoverageBounds) => {
    setIsBusy(true);
    setErrorBanner(null);
    try {
      const res = await generateCoveragePath({
        ...bounds,
        lane_spacing_m: laneSpacing,
        start: robotPose ? { x: robotPose.x, y: robotPose.y } : null,
        exclude_visited: excludeVisited,
      });
      if (res.waypoints.length === 0) {
        setErrorBanner("선택한 구역이 이미 모두 탐색되었습니다. (기탐색 제외 해제 또는 기록 초기화 필요)");
        appendLog("warn", "ㄹ자 커버리지 생성 결과: 미탐색 웨이포인트 없음.");
        return;
      }
      setLiveWaypoints(res.waypoints);
      appendLog(
        "success",
        `ㄹ자 커버리지 경로 생성 완료 (${res.waypoints.length}개 지점, 총 ${res.total_distance_m.toFixed(1)}m${excludeVisited ? ", 기탐색 제외 적용" : ""}).`
      );
    } catch (err) {
      const msg = err instanceof ApiError ? err.detail : "커버리지 경로 생성에 실패했습니다.";
      setErrorBanner(msg);
      appendLog("error", msg);
    } finally {
      setIsBusy(false);
    }
  };

  // 2차: 기탐색 기록 초기화 (DELETE /api/path/visited)
  const handleClearVisited = async () => {
    const seqBeforeClear = wsVisitedSeqRef.current;
    setIsBusy(true);
    setErrorBanner(null);
    try {
      await clearVisitedPoints();
      if (wsVisitedSeqRef.current === seqBeforeClear) {
        setVisitedPoints([]);
      }
    } catch (err) {
      const msg = err instanceof ApiError ? err.detail : "탐색 기록 초기화에 실패했습니다.";
      setErrorBanner(msg);
    } finally {
      setIsBusy(false);
    }
  };

  // 2차: 탐지 알고리즘 동적 전환 (POST /api/vision/algorithm)
  const handleChangeAlgorithm = async (nextAlgo: VisionAlgorithm) => {
    setErrorBanner(null);
    clearAlgoSwitchTimer();
    setIsSwitchingAlgorithm(true);
    try {
      await setVisionAlgorithm(nextAlgo);
      appendLog("info", `탐지 알고리즘 전환 요청 전송: ${nextAlgo.toUpperCase()}...`);
      algoSwitchTimerRef.current = window.setTimeout(() => {
        algoSwitchTimerRef.current = null;
        setIsSwitchingAlgorithm(false);
        setAlgorithmReady(false);
        const msg = `탐지 알고리즘(${nextAlgo.toUpperCase()}) 전환 응답이 시간 내에 도착하지 않았습니다. 다시 시도할 수 있습니다.`;
        setErrorBanner(msg);
        appendLog("warn", msg);
      }, ALGO_SWITCH_TIMEOUT_MS);
    } catch (err) {
      clearAlgoSwitchTimer();
      setIsSwitchingAlgorithm(false);
      const msg = err instanceof ApiError ? err.detail : "탐지 알고리즘 전환 요청에 실패했습니다.";
      setErrorBanner(msg);
      appendLog("error", msg);
    }
  };

  // 미션 시작 (POST /api/missions)
  const handleStartMission = async () => {
    if (liveWaypoints.length === 0) {
      setErrorBanner("순찰할 웨이포인트를 맵에서 1개 이상 클릭해 지정하세요.");
      return;
    }
    historyReqSeqRef.current += 1;
    const missionSeqBeforeCreate = wsMissionSeqRef.current;
    const waypointsSnapshot = [...liveWaypoints];

    setIsBusy(true);
    setErrorBanner(null);
    try {
      const created = await createMission(waypointsSnapshot);

      // 응답 대기 중 이미 수신한 새 미션의 열원은 보존하고 이전 미션 열원만 정리
      setLiveEmbers((prev) => prev.filter((e) => e.mission_id === created.id));
      setViewingMission(null);
      setViewingEmbers([]);
      setRobotTrail(robotPose ? [{ x: robotPose.x, y: robotPose.y }] : []);

      // 생성 응답보다 최신인 WS mission_state(예: 빠른 COMPLETED)가 없었다면 초기 상태 적용
      if (wsMissionSeqRef.current === missionSeqBeforeCreate) {
        activeMissionIdRef.current = created.id;
        setActiveMissionId(created.id);
        setFsmState("PATROL");
        setCurrentWaypointIndex(0);
        setTotalWaypoints(created.waypoints.length);
      }

      appendLog(
        "success",
        `미션 ${created.id} 순찰 시작 (웨이포인트 ${created.waypoints.length}개).`
      );
      void refreshMissions();
    } catch (err) {
      const msg = err instanceof ApiError ? err.detail : "미션 생성에 실패했습니다.";
      setErrorBanner(msg);
      appendLog("error", `미션 시작 실패: ${msg}`);
    } finally {
      setIsBusy(false);
    }
  };

  // 미션 긴급 정지 (POST /api/missions/{id}/stop)
  const handleStopMission = async () => {
    if (!activeMissionId) return;
    setIsBusy(true);
    setErrorBanner(null);
    try {
      await stopMission(activeMissionId);
      appendLog("warn", `미션 ${activeMissionId} 긴급 정지를 요청했습니다.`);
    } catch (err) {
      const msg = err instanceof ApiError ? err.detail : "미션 정지 요청에 실패했습니다.";
      setErrorBanner(msg);
      appendLog("error", `미션 정지 실패: ${msg}`);
    } finally {
      setIsBusy(false);
    }
  };

  // 과거 미션 선택 → 해당 미션의 웨이포인트 & 열원 로드 (마지막 선택만 반영)
  const handleSelectMission = async (mission: Mission) => {
    const reqSeq = ++historyReqSeqRef.current;
    if (mission.id === activeMissionIdRef.current) {
      setViewingMission(null);
      setViewingEmbers([]);
      setActiveTab("embers");
      return;
    }
    try {
      const embers = await getMissionEmbers(mission.id);
      if (reqSeq !== historyReqSeqRef.current) return;
      setViewingMission(mission);
      setViewingEmbers(embers);
      setActiveTab("embers");
      setErrorBanner(null);
    } catch (err) {
      if (reqSeq !== historyReqSeqRef.current) return;
      const msg =
        err instanceof ApiError ? err.detail : "선택한 미션의 열원 목록을 불러올 수 없습니다.";
      setErrorBanner(msg);
    }
  };

  const handleReturnLive = () => {
    historyReqSeqRef.current += 1;
    setViewingMission(null);
    setViewingEmbers([]);
  };

  // DB 전체 초기화 (DELETE /api/missions)
  const handleResetDatabase = async () => {
    if (activeMissionIdRef.current !== null) {
      setErrorBanner("미션 진행 중에는 DB를 초기화할 수 없습니다.");
      return;
    }
    const confirmed = window.confirm(
      "저장된 모든 미션 이력, 열원 기록, 스냅샷 이미지를 삭제하시겠습니까?\n이 작업은 되돌릴 수 없습니다."
    );
    if (!confirmed) return;

    setIsBusy(true);
    setErrorBanner(null);
    try {
      await resetDatabase();
      historyReqSeqRef.current += 1;
      setMissions([]);
      setLiveEmbers([]);
      setViewingMission(null);
      setViewingEmbers([]);
      setSelectedEmber(null);
    } catch (err) {
      const msg = err instanceof ApiError ? err.detail : "DB 초기화에 실패했습니다.";
      setErrorBanner(msg);
      appendLog("error", `DB 초기화 실패: ${msg}`);
    } finally {
      setIsBusy(false);
    }
  };

  const isHistoryMode = viewingMission !== null && viewingMission.id !== activeMissionId;
  const displayedWaypoints = isHistoryMode ? viewingMission.waypoints : liveWaypoints;
  const displayedEmbers = isHistoryMode ? viewingEmbers : liveEmbers;
  const displayedMissionId = isHistoryMode ? viewingMission.id : activeMissionId;

  return (
    <div className="flex min-h-screen flex-col bg-slate-950 text-slate-100">
      <TopBar
        wsState={wsState}
        rosConnected={rosConnected}
        fsmState={fsmState}
        activeMissionId={activeMissionId}
        currentWaypointIndex={currentWaypointIndex}
        totalWaypoints={totalWaypoints}
        robotPose={robotPose}
        algorithm={algorithm}
        algorithmReady={algorithmReady}
        isSwitchingAlgorithm={isSwitchingAlgorithm}
        onChangeAlgorithm={(next) => void handleChangeAlgorithm(next)}
      />

      {/* 에러 알림 배너 */}
      {errorBanner && (
        <div className="flex items-center justify-between gap-2 border-b border-rose-500/30 bg-rose-500/15 px-4 py-2 text-xs text-rose-200">
          <div className="flex items-center gap-2">
            <AlertCircle className="h-4 w-4 shrink-0 text-rose-400" />
            <span>{errorBanner}</span>
          </div>
          <button
            type="button"
            onClick={() => setErrorBanner(null)}
            className="rounded p-0.5 text-rose-300 hover:bg-rose-500/20"
            aria-label="오류 닫기"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      )}

      {/* 메인 관제 그리드 (좌: 2D 맵 / 우: 듀얼 MJPEG + 로그·이력 탭) */}
      <main className="mx-auto grid w-full max-w-[1680px] flex-1 grid-cols-1 gap-3 p-3 lg:grid-cols-12">
        {/* 좌측 7컬럼: 2D 탑뷰 관제 맵 */}
        <div className="flex flex-col lg:col-span-7">
          <TopViewMap
            mapMeta={mapMeta}
            rosConnected={rosConnected}
            fsmState={fsmState}
            isBusy={isBusy}
            waypoints={displayedWaypoints}
            currentWaypointIndex={currentWaypointIndex}
            robotPose={robotPose}
            robotTrail={robotTrail}
            visitedPoints={visitedPoints}
            excludeVisited={excludeVisited}
            laneSpacing={laneSpacing}
            suspectPoint={suspectPoint}
            embers={displayedEmbers}
            viewingMissionId={viewingMission?.id ?? null}
            activeMissionId={activeMissionId}
            onAddWaypoint={handleAddWaypoint}
            onUndoWaypoint={handleUndoWaypoint}
            onClearWaypoints={handleClearWaypoints}
            onOptimizeTsp={() => void handleOptimizeTsp()}
            onGenerateCoverage={(bounds) => void handleGenerateCoverage(bounds)}
            onToggleExcludeVisited={setExcludeVisited}
            onChangeLaneSpacing={setLaneSpacing}
            onClearVisited={() => void handleClearVisited()}
            onStartMission={() => void handleStartMission()}
            onStopMission={() => void handleStopMission()}
            onReturnLive={handleReturnLive}
            onSelectEmber={setSelectedEmber}
          />
        </div>

        {/* 우측 5컬럼: 듀얼 MJPEG + 열원/이력/시스템 이벤트 패널 */}
        <div className="flex flex-col gap-3 lg:col-span-5">
          <VideoPanel />

          {/* 하단 탭 패널 */}
          <section className="flex min-h-[300px] flex-1 flex-col overflow-hidden rounded-xl border border-slate-800 bg-slate-900/80">
            <div className="flex border-b border-slate-800 bg-slate-950/50 px-2 pt-2 text-xs font-semibold">
              <button
                type="button"
                onClick={() => setActiveTab("embers")}
                className={`rounded-t-lg px-3 py-2 transition ${
                  activeTab === "embers"
                    ? "border-x border-t border-slate-800 bg-slate-900 text-orange-300"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                열원 로그 ({displayedEmbers.length})
              </button>
              <button
                type="button"
                onClick={() => setActiveTab("missions")}
                className={`rounded-t-lg px-3 py-2 transition ${
                  activeTab === "missions"
                    ? "border-x border-t border-slate-800 bg-slate-900 text-sky-300"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                미션 이력 ({missions.length})
              </button>
              <button
                type="button"
                onClick={() => setActiveTab("events")}
                className={`rounded-t-lg px-3 py-2 transition ${
                  activeTab === "events"
                    ? "border-x border-t border-slate-800 bg-slate-900 text-emerald-300"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                시스템 로그 ({eventLogs.length})
              </button>
            </div>

            <div className="flex-1 overflow-hidden">
              {activeTab === "embers" && (
                <EmberLogPanel
                  embers={displayedEmbers}
                  missionId={displayedMissionId}
                  onSelectEmber={setSelectedEmber}
                />
              )}
              {activeTab === "missions" && (
                <MissionHistoryPanel
                  missions={missions}
                  selectedMissionId={displayedMissionId}
                  activeMissionId={activeMissionId}
                  isBusy={isBusy}
                  onSelectMission={(m) => void handleSelectMission(m)}
                  onRefresh={() => void refreshMissions()}
                  onResetDatabase={() => void handleResetDatabase()}
                />
              )}
              {activeTab === "events" && (
                <div className="flex h-full flex-col">
                  <div className="flex items-center gap-1.5 border-b border-slate-800 px-3.5 py-2 text-xs font-semibold text-slate-200">
                    <Terminal className="h-3.5 w-3.5 text-emerald-400" />
                    <span>실시간 이벤트 로그</span>
                  </div>
                  <div className="flex-1 overflow-y-auto p-2.5 font-mono text-[11px]">
                    {eventLogs.length === 0 ? (
                      <p className="py-8 text-center text-slate-500">기록된 이벤트가 없습니다.</p>
                    ) : (
                      <ul className="space-y-1">
                        {eventLogs.map((ev) => (
                          <li
                            key={ev.id}
                            className="flex items-start gap-2 rounded bg-slate-950/60 px-2 py-1"
                          >
                            <span className="shrink-0 text-slate-500">{ev.time}</span>
                            <span
                              className={
                                ev.level === "error"
                                  ? "text-rose-400"
                                  : ev.level === "warn"
                                    ? "text-amber-300"
                                    : ev.level === "success"
                                      ? "text-emerald-300"
                                      : "text-slate-300"
                              }
                            >
                              {ev.message}
                            </span>
                          </li>
                        ))}
                      </ul>
                    )}
                  </div>
                </div>
              )}
            </div>
          </section>
        </div>
      </main>

      {/* 확정 열원 상세 스냅샷 모달 */}
      <EmberModal ember={selectedEmber} onClose={() => setSelectedEmber(null)} />
    </div>
  );
}
