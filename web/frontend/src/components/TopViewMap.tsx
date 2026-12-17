/**
 * 2D 탑뷰 인터랙티브 관제 맵 컴포넌트 (TopViewMap).
 * World(m)↔Canvas 변환, 클릭 웨이포인트·TSP 최적화·드래그 ㄹ자 커버리지·기탐색 오버레이·
 * 로봇 실시간 위치/궤적·의심/확정 열원 마커 렌더링을 제공한다.
 */

import {
  Crosshair,
  Eraser,
  Grid2x2,
  History,
  MapPin,
  Play,
  RotateCcw,
  Route,
  Square,
  Trash2,
  Undo2,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { resolveAssetUrl } from "../config";
import type {
  Ember,
  MapMeta,
  MissionState,
  RobotPose,
  SuspectPoint,
  Waypoint,
} from "../types/api";
import {
  canvasClientToWorld,
  rosYawToCanvasRad,
  roundMeter,
  worldToImagePx,
  type Point2D,
} from "../utils/coord";

export interface CoverageBounds {
  min_x: number;
  min_y: number;
  max_x: number;
  max_y: number;
}

interface TopViewMapProps {
  mapMeta: MapMeta | null;
  rosConnected: boolean;
  fsmState: MissionState;
  isBusy: boolean;
  waypoints: Waypoint[];
  currentWaypointIndex: number;
  robotPose: RobotPose | null;
  robotTrail: Point2D[];
  visitedPoints: Point2D[];
  excludeVisited: boolean;
  laneSpacing: number;
  suspectPoint: SuspectPoint | null;
  embers: Ember[];
  viewingMissionId: string | null;
  activeMissionId: string | null;
  onAddWaypoint: (wp: Waypoint) => void;
  onUndoWaypoint: () => void;
  onClearWaypoints: () => void;
  onOptimizeTsp: () => void;
  onGenerateCoverage: (bounds: CoverageBounds) => void;
  onToggleExcludeVisited: (next: boolean) => void;
  onChangeLaneSpacing: (spacing: number) => void;
  onClearVisited: () => void;
  onStartMission: () => void;
  onStopMission: () => void;
  onReturnLive: () => void;
  onSelectEmber: (ember: Ember) => void;
}

const EMBER_HIT_RADIUS_PX = 24;

export function TopViewMap({
  mapMeta,
  rosConnected,
  fsmState,
  isBusy,
  waypoints,
  currentWaypointIndex,
  robotPose,
  robotTrail,
  visitedPoints,
  excludeVisited,
  laneSpacing,
  suspectPoint,
  embers,
  viewingMissionId,
  activeMissionId,
  onAddWaypoint,
  onUndoWaypoint,
  onClearWaypoints,
  onOptimizeTsp,
  onGenerateCoverage,
  onToggleExcludeVisited,
  onChangeLaneSpacing,
  onClearVisited,
  onStartMission,
  onStopMission,
  onReturnLive,
  onSelectEmber,
}: TopViewMapProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const suppressNextClickRef = useRef(false);
  const [hoverWorld, setHoverWorld] = useState<Point2D | null>(null);
  const [hoveredEmberId, setHoveredEmberId] = useState<number | null>(null);
  const [mapImageError, setMapImageError] = useState(false);
  const [mapImageRetryKey, setMapImageRetryKey] = useState(0);
  const [coverageMode, setCoverageMode] = useState(false);
  const [dragStart, setDragStart] = useState<Point2D | null>(null);
  const [dragCurrent, setDragCurrent] = useState<Point2D | null>(null);
  const [spacingInput, setSpacingInput] = useState<string>(String(laneSpacing));
  const [spacingError, setSpacingError] = useState<string | null>(null);

  useEffect(() => {
    setSpacingInput(String(laneSpacing));
    setSpacingError(null);
  }, [laneSpacing]);

  useEffect(() => {
    setMapImageError(false);
    setMapImageRetryKey(0);
  }, [mapMeta?.image_url]);

  const isHistoryMode = viewingMissionId !== null && viewingMissionId !== activeMissionId;
  const isRunning = fsmState !== "IDLE" && activeMissionId !== null;
  const canEditWaypoints = !isHistoryMode && !isRunning && !isBusy;

  useEffect(() => {
    if (!canEditWaypoints) {
      setCoverageMode(false);
      setDragStart(null);
      setDragCurrent(null);
    }
  }, [canEditWaypoints]);

  // 마우스 위치에 겹치는 열원 마커 탐색 (원본 이미지 픽셀 좌표 기준)
  const findEmberAtClientPos = useCallback(
    (clientX: number, clientY: number, rect: DOMRect): Ember | null => {
      if (!mapMeta || embers.length === 0) return null;
      const clickPx = ((clientX - rect.left) / rect.width) * mapMeta.width_px;
      const clickPy = ((clientY - rect.top) / rect.height) * mapMeta.height_px;

      let closest: Ember | null = null;
      let minDist = EMBER_HIT_RADIUS_PX;
      for (const ember of embers) {
        const { px, py } = worldToImagePx(ember.x, ember.y, mapMeta);
        const dist = Math.hypot(clickPx - px, clickPy - py);
        if (dist <= minDist) {
          minDist = dist;
          closest = ember;
        }
      }
      return closest;
    },
    [embers, mapMeta]
  );

  // Canvas 오버레이 렌더링 (웨이포인트, 이동 궤적, 로봇 포즈+yaw, 확정 열원 마커)
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !mapMeta) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const { width_px: w, height_px: h } = mapMeta;
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }

    ctx.clearRect(0, 0, w, h);

    // 0. 기탐색 완료 영역 오버레이 (실제 제외 반경 max(0.5, laneSpacing * 0.55) / resolution 그대로 표시)
    if (!isHistoryMode && visitedPoints.length > 0) {
      const radiusPx = Math.max(0.5, laneSpacing * 0.55) / mapMeta.resolution;
      ctx.save();
      ctx.fillStyle = "rgba(16, 185, 129, 0.14)";
      for (const pt of visitedPoints) {
        const { px, py } = worldToImagePx(pt.x, pt.y, mapMeta);
        ctx.beginPath();
        ctx.arc(px, py, radiusPx, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }

    // 0-2. ㄹ자 커버리지 드래그 선택 사각형 미리보기
    if (coverageMode && dragStart && dragCurrent) {
      const p0 = worldToImagePx(dragStart.x, dragStart.y, mapMeta);
      const p1 = worldToImagePx(dragCurrent.x, dragCurrent.y, mapMeta);
      const rx = Math.min(p0.px, p1.px);
      const ry = Math.min(p0.py, p1.py);
      const rw = Math.abs(p1.px - p0.px);
      const rh = Math.abs(p1.py - p0.py);
      ctx.save();
      ctx.fillStyle = "rgba(14, 165, 233, 0.16)";
      ctx.strokeStyle = "rgba(56, 189, 248, 0.95)";
      ctx.lineWidth = 2.5;
      ctx.setLineDash([8, 5]);
      ctx.fillRect(rx, ry, rw, rh);
      ctx.strokeRect(rx, ry, rw, rh);
      ctx.restore();
    }

    // 1. 로봇 이동 궤적 (실시간 모드에서만 표시)
    if (!isHistoryMode && robotTrail.length > 1) {
      ctx.save();
      ctx.beginPath();
      robotTrail.forEach((pt, idx) => {
        const { px, py } = worldToImagePx(pt.x, pt.y, mapMeta);
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.strokeStyle = "rgba(34, 211, 238, 0.45)";
      ctx.lineWidth = 3;
      ctx.setLineDash([6, 6]);
      ctx.stroke();
      ctx.restore();
    }

    // 2. 웨이포인트 경로 선분 (웨이포인트 1 → 2 → ... 순서대로만 연결)
    if (waypoints.length > 0) {
      if (waypoints.length > 1) {
        ctx.save();
        ctx.beginPath();
        waypoints.forEach((wp, idx) => {
          const { px, py } = worldToImagePx(wp.x, wp.y, mapMeta);
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.strokeStyle = isHistoryMode
          ? "rgba(251, 191, 36, 0.8)"
          : "rgba(56, 189, 248, 0.9)";
        ctx.lineWidth = 3.5;
        ctx.setLineDash([10, 6]);
        ctx.stroke();
        ctx.restore();
      }

      // 웨이포인트 번호 마커
      waypoints.forEach((wp, idx) => {
        const { px, py } = worldToImagePx(wp.x, wp.y, mapMeta);
        const isDone = isRunning && idx < currentWaypointIndex;
        const isCurrent = isRunning && idx === currentWaypointIndex;

        ctx.save();
        ctx.beginPath();
        ctx.arc(px, py, isCurrent ? 15 : 13, 0, Math.PI * 2);
        ctx.fillStyle = isHistoryMode
          ? "#d97706"
          : isDone
            ? "#059669"
            : isCurrent
              ? "#0284c7"
              : "#0f172a";
        ctx.fill();
        ctx.lineWidth = 3;
        ctx.strokeStyle = isHistoryMode
          ? "#fde68a"
          : isDone
            ? "#6ee7b7"
            : "#38bdf8";
        ctx.stroke();

        ctx.fillStyle = "#f8fafc";
        ctx.font = "bold 14px ui-monospace, SFMono-Regular, monospace";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(String(idx + 1), px, py + 0.5);
        ctx.restore();
      });
    }

    // 3. DB 기록 열원 마커 (확정 confirmed: 주황 실선 / 의심 suspect: 노랑 점선)
    embers.forEach((ember) => {
      const { px, py } = worldToImagePx(ember.x, ember.y, mapMeta);
      const isHovered = ember.id === hoveredEmberId;
      const isSuspect = (ember.stage ?? "confirmed") === "suspect";

      ctx.save();
      const suppression = ember.suppression_status;
      // 외곽 글로우 링
      ctx.beginPath();
      ctx.arc(px, py, isHovered ? 24 : 20, 0, Math.PI * 2);
      ctx.fillStyle = isSuspect
        ? isHovered
          ? "rgba(245, 158, 11, 0.35)"
          : "rgba(250, 204, 21, 0.22)"
        : isHovered
          ? "rgba(249, 115, 22, 0.35)"
          : "rgba(239, 68, 68, 0.24)";
      if (suppression) {
        ctx.fillStyle = suppression === "SUPPRESSED" ? "rgba(16, 185, 129, 0.28)" : "rgba(217, 70, 239, 0.38)";
      }
      ctx.fill();

      // 중심 열원 원
      ctx.beginPath();
      ctx.arc(px, py, isHovered ? 12 : 10, 0, Math.PI * 2);
      ctx.fillStyle = isSuspect ? "#eab308" : "#f97316";
      if (suppression) {
        ctx.fillStyle = suppression === "SUPPRESSED" ? "#10b981" : "#d946ef";
      }
      ctx.fill();
      ctx.lineWidth = 3;
      if (isSuspect) {
        ctx.setLineDash([4, 3]);
      }
      ctx.strokeStyle = isSuspect ? "#fef9c3" : "#fef08a";
      ctx.stroke();
      ctx.setLineDash([]);

      // 온도 라벨 배지
      let label = isSuspect
        ? `? #${ember.id} ${Math.round(ember.max_temp_c)}°C`
        : `#${ember.id} ${Math.round(ember.max_temp_c)}°C`;
      if (suppression) {
        label = `#${ember.id} ${suppression === "SUPPRESSED" ? "진압 완료" : "직접 확인 필요"}`;
      }
      ctx.font = "bold 13px ui-monospace, SFMono-Regular, monospace";
      const textWidth = ctx.measureText(label).width;
      const boxW = textWidth + 14;
      const boxH = 22;
      const boxX = px - boxW / 2;
      const boxY = py - 38;

      ctx.fillStyle = "rgba(15, 23, 42, 0.9)";
      ctx.strokeStyle = isSuspect ? "#facc15" : "#fb923c";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.roundRect(boxX, boxY, boxW, boxH, 6);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = isSuspect ? "#fef08a" : "#fed7aa";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(label, px, boxY + boxH / 2 + 0.5);
      ctx.restore();
    });

    // 3-2. 2차 의심 열원 임시 마커 (Suspect) — DB에 이미 근접 기록된 마커가 있으면 중복 덧그리기 생략
    const hasRecordedSuspectNearby =
      suspectPoint !== null &&
      embers.some((e) => Math.hypot(e.x - suspectPoint.x, e.y - suspectPoint.y) <= 0.8);
    if (!isHistoryMode && suspectPoint && !hasRecordedSuspectNearby) {
      const { px, py } = worldToImagePx(suspectPoint.x, suspectPoint.y, mapMeta);
      ctx.save();
      ctx.beginPath();
      ctx.arc(px, py, 22, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(250, 204, 21, 0.25)";
      ctx.fill();
      ctx.lineWidth = 2.5;
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = "#facc15";
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(px, py, 8, 0, Math.PI * 2);
      ctx.fillStyle = "#eab308";
      ctx.fill();
      ctx.restore();
    }

    // 4. 로봇 실시간 위치 & Yaw 방향 화살표 (실시간 모드에서만 표시)
    if (!isHistoryMode && robotPose) {
      const { px, py } = worldToImagePx(robotPose.x, robotPose.y, mapMeta);
      ctx.save();
      ctx.translate(px, py);
      ctx.rotate(rosYawToCanvasRad(robotPose.yaw));

      // 전방 시야 콘 (FOV 가이드)
      ctx.beginPath();
      ctx.moveTo(0, 0);
      ctx.arc(0, 0, 56, -0.42, 0.42);
      ctx.closePath();
      const grad = ctx.createRadialGradient(0, 0, 6, 0, 0, 56);
      grad.addColorStop(0, "rgba(34, 211, 238, 0.35)");
      grad.addColorStop(1, "rgba(34, 211, 238, 0.0)");
      ctx.fillStyle = grad;
      ctx.fill();

      // 로봇 본체 링
      ctx.beginPath();
      ctx.arc(0, 0, 15, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(8, 145, 178, 0.92)";
      ctx.fill();
      ctx.lineWidth = 3;
      ctx.strokeStyle = "#cffafe";
      ctx.stroke();

      // 전방(+X) 방향 화살촉
      ctx.beginPath();
      ctx.moveTo(22, 0);
      ctx.lineTo(6, -9);
      ctx.lineTo(9, 0);
      ctx.lineTo(6, 9);
      ctx.closePath();
      ctx.fillStyle = "#f8fafc";
      ctx.fill();

      ctx.restore();
    }
  }, [
    mapMeta,
    waypoints,
    currentWaypointIndex,
    robotPose,
    robotTrail,
    visitedPoints,
    laneSpacing,
    coverageMode,
    dragStart,
    dragCurrent,
    suspectPoint,
    embers,
    hoveredEmberId,
    isHistoryMode,
    isRunning,
  ]);

  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!coverageMode || !canEditWaypoints || !mapMeta || !canvasRef.current) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const world = canvasClientToWorld(e.clientX, e.clientY, rect, mapMeta);
    setDragStart(world);
    setDragCurrent(world);
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas || !mapMeta) return;
    const rect = canvas.getBoundingClientRect();
    const world = canvasClientToWorld(e.clientX, e.clientY, rect, mapMeta);
    setHoverWorld(world);

    if (coverageMode && dragStart) {
      setDragCurrent(world);
      return;
    }

    const hitEmber = findEmberAtClientPos(e.clientX, e.clientY, rect);
    setHoveredEmberId(hitEmber ? hitEmber.id : null);
  };

  const handleMouseUp = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!coverageMode || !dragStart || !mapMeta || !canvasRef.current) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const endWorld = canvasClientToWorld(e.clientX, e.clientY, rect, mapMeta);
    const min_x = roundMeter(Math.min(dragStart.x, endWorld.x));
    const max_x = roundMeter(Math.max(dragStart.x, endWorld.x));
    const min_y = roundMeter(Math.min(dragStart.y, endWorld.y));
    const max_y = roundMeter(Math.max(dragStart.y, endWorld.y));
    setDragStart(null);
    setDragCurrent(null);
    suppressNextClickRef.current = true;
    if (Math.hypot(max_x - min_x, max_y - min_y) >= 0.3 && !spacingError) {
      onGenerateCoverage({ min_x, min_y, max_x, max_y });
      setCoverageMode(false);
    }
  };

  const handleMouseLeave = () => {
    setHoverWorld(null);
    setHoveredEmberId(null);
    if (dragStart) {
      setDragStart(null);
      setDragCurrent(null);
    }
  };

  const handleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (suppressNextClickRef.current) {
      suppressNextClickRef.current = false;
      return;
    }
    if (coverageMode) return;
    const canvas = canvasRef.current;
    if (!canvas || !mapMeta) return;
    const rect = canvas.getBoundingClientRect();

    // 1순위: 확정 열원 마커 클릭 시 스냅샷 모달 오픈
    const hitEmber = findEmberAtClientPos(e.clientX, e.clientY, rect);
    if (hitEmber) {
      onSelectEmber(hitEmber);
      return;
    }

    // 2순위: 실시간 IDLE 상태일 때 클릭 좌표를 World(m) 웨이포인트로 추가
    if (!canEditWaypoints) return;
    const world = canvasClientToWorld(e.clientX, e.clientY, rect, mapMeta);
    onAddWaypoint({
      x: roundMeter(world.x),
      y: roundMeter(world.y),
      yaw: null,
    });
  };

  const startDisabled =
    isBusy || !rosConnected || isRunning || isHistoryMode || waypoints.length === 0;

  return (
    <section className="flex flex-col overflow-hidden rounded-xl border border-slate-800 bg-slate-900/80">
      {/* 상단 툴바 */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 px-3.5 py-2.5">
        <div className="flex items-center gap-2">
          <MapPin className="h-4 w-4 text-sky-400" />
          <h2 className="text-sm font-semibold text-white">2D 탑뷰 관제 맵</h2>
          <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-[11px] text-slate-300">
            WP {waypoints.length}개 · 열원 {embers.length}건
          </span>
        </div>

        {/* 제어 버튼 그룹 */}
        <div className="flex flex-wrap items-center gap-1.5">
          {isHistoryMode ? (
            <button
              type="button"
              onClick={onReturnLive}
              className="inline-flex items-center gap-1.5 rounded-lg bg-sky-600 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-sky-500"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              실시간 관제 복귀
            </button>
          ) : (
            <>
              <button
                type="button"
                onClick={onUndoWaypoint}
                disabled={!canEditWaypoints || waypoints.length === 0}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-slate-700 disabled:cursor-not-allowed disabled:opacity-40"
              >
                <Undo2 className="h-3.5 w-3.5" />
                마지막 삭제
              </button>
              <button
                type="button"
                onClick={onClearWaypoints}
                disabled={!canEditWaypoints || waypoints.length === 0}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-slate-700 disabled:cursor-not-allowed disabled:opacity-40"
              >
                <Trash2 className="h-3.5 w-3.5" />
                초기화
              </button>

              {isRunning ? (
                <button
                  type="button"
                  onClick={onStopMission}
                  disabled={isBusy || !rosConnected}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-rose-600 px-3.5 py-1.5 text-xs font-semibold text-white shadow-sm shadow-rose-950 transition hover:bg-rose-500 disabled:cursor-not-allowed disabled:opacity-40"
                >
                  <Square className="h-3.5 w-3.5 fill-current" />
                  긴급 정지
                </button>
              ) : (
                <button
                  type="button"
                  onClick={onStartMission}
                  disabled={startDisabled}
                  title={
                    !rosConnected
                      ? "ROS 2 브리지가 연결되어야 순찰을 시작할 수 있습니다."
                      : waypoints.length === 0
                        ? "맵을 클릭해 웨이포인트를 1개 이상 지정하세요."
                        : "지정한 경로로 순찰 시작"
                  }
                  className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3.5 py-1.5 text-xs font-semibold text-white shadow-sm shadow-emerald-950 transition hover:bg-emerald-500 disabled:cursor-not-allowed disabled:opacity-40"
                >
                  <Play className="h-3.5 w-3.5 fill-current" />
                  순찰 시작
                </button>
              )}
            </>
          )}
        </div>
      </div>

      {/* 2차 경로 추천 도구 바 (TSP 최적화 · ㄹ자 구역 드래그 · 기탐색 제외) */}
      {!isHistoryMode && (
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 bg-slate-950/60 px-3.5 py-2 text-xs">
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              onClick={onOptimizeTsp}
              disabled={!canEditWaypoints || waypoints.length < 2}
              title="지정한 웨이포인트들의 최단 순회 순서(TSP)를 계산합니다."
              className="inline-flex items-center gap-1 rounded-lg border border-sky-500/40 bg-sky-500/15 px-2.5 py-1 font-medium text-sky-200 transition hover:bg-sky-500/25 disabled:cursor-not-allowed disabled:opacity-40"
            >
              <Route className="h-3.5 w-3.5" />
              최단 경로 최적화 (TSP)
            </button>

            <button
              type="button"
              onClick={() => setCoverageMode((v) => !v)}
              disabled={!canEditWaypoints}
              title="활성화 후 맵에서 사각형 영역을 드래그하면 ㄹ자 커버리지 경로를 생성합니다."
              className={`inline-flex items-center gap-1 rounded-lg border px-2.5 py-1 font-medium transition disabled:cursor-not-allowed disabled:opacity-40 ${
                coverageMode
                  ? "border-cyan-400 bg-cyan-500/30 text-white"
                  : "border-slate-700 bg-slate-800 text-slate-200 hover:bg-slate-700"
              }`}
            >
              <Grid2x2 className="h-3.5 w-3.5" />
              {coverageMode ? "구역 드래그 중..." : "커버리지 구역 (ㄹ자)"}
            </button>

            <label
              className={`inline-flex items-center gap-1 rounded-lg border bg-slate-900 px-2 py-1 text-[11px] ${
                spacingError ? "border-rose-500 text-rose-300" : "border-slate-800 text-slate-300"
              }`}
              title={spacingError ?? "ㄹ자 레인 간격 (0.5 ~ 10.0 m)"}
            >
              <span>간격</span>
              <input
                type="number"
                min={0.5}
                max={10}
                step={0.5}
                value={spacingInput}
                disabled={!canEditWaypoints}
                aria-invalid={Boolean(spacingError)}
                onChange={(e) => {
                  const raw = e.target.value;
                  setSpacingInput(raw);
                  const val = parseFloat(raw);
                  if (!Number.isFinite(val) || val < 0.5 || val > 10.0) {
                    setSpacingError("간격은 0.5 ~ 10.0m 범위여야 합니다.");
                  } else {
                    setSpacingError(null);
                    onChangeLaneSpacing(val);
                  }
                }}
                className="w-12 rounded bg-slate-950 px-1 py-0.5 text-right font-mono text-slate-100 outline-none focus:ring-1 focus:ring-sky-500"
              />
              <span>m</span>
              {spacingError && <span className="text-[10px] text-rose-400">0.5~10</span>}
            </label>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <label className="inline-flex cursor-pointer items-center gap-1.5 text-[11px] text-slate-300">
              <input
                type="checkbox"
                checked={excludeVisited}
                onChange={(e) => onToggleExcludeVisited(e.target.checked)}
                className="h-3.5 w-3.5 rounded border-slate-600 bg-slate-900 text-emerald-500 focus:ring-emerald-500"
              />
              <span>이미 탐색한 구역 제외</span>
              <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 font-mono text-[10px] text-emerald-300">
                {visitedPoints.length}
              </span>
            </label>

            <button
              type="button"
              onClick={onClearVisited}
              disabled={visitedPoints.length === 0 || isBusy}
              title="누적된 기탐색 구역 기록을 초기화합니다."
              className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2 py-1 text-[11px] text-slate-300 transition hover:bg-slate-700 disabled:cursor-not-allowed disabled:opacity-40"
            >
              <Eraser className="h-3 w-3" />
              탐색 기록 초기화
            </button>
          </div>
        </div>
      )}

      {/* 과거 미션 조회 배너 */}
      {isHistoryMode && (
        <div className="flex items-center justify-between border-b border-amber-500/30 bg-amber-500/10 px-3.5 py-1.5 text-xs text-amber-200">
          <span className="flex items-center gap-1.5">
            <History className="h-3.5 w-3.5 text-amber-400" />
            과거 미션 <strong className="font-mono">{viewingMissionId}</strong>의 경로 및 탐지 열원을 조회 중입니다.
          </span>
          <span className="text-[11px] text-amber-300/80">열원 마커를 클릭해 스냅샷 확인</span>
        </div>
      )}

      {/* 맵 캔버스 영역 */}
      <div className="relative flex flex-1 items-center justify-center bg-slate-950 p-3">
        {mapMeta ? (
          <div
            className="relative w-full max-w-[680px] overflow-hidden rounded-lg border border-slate-800 bg-slate-900 shadow-inner"
            style={{ aspectRatio: `${mapMeta.width_px} / ${mapMeta.height_px}` }}
          >
            {!mapImageError ? (
              <img
                key={`${mapMeta.image_url}-${mapImageRetryKey}`}
                src={
                  mapImageRetryKey > 0
                    ? `${resolveAssetUrl(mapMeta.image_url)}${mapMeta.image_url.includes("?") ? "&" : "?"}_r=${mapImageRetryKey}`
                    : resolveAssetUrl(mapMeta.image_url)
                }
                alt="2D Top-view Map"
                onLoad={() => setMapImageError(false)}
                onError={() => setMapImageError(true)}
                className="pointer-events-none h-full w-full select-none object-fill"
              />
            ) : (
              <div className="relative z-10 flex h-full w-full flex-col items-center justify-center gap-2 bg-slate-900 px-4 text-center text-xs text-slate-400">
                <span>탑뷰 맵 이미지를 불러올 수 없습니다 ({mapMeta.image_url})</span>
                <button
                  type="button"
                  onClick={() => {
                    setMapImageError(false);
                    setMapImageRetryKey((k) => k + 1);
                  }}
                  className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-800 px-2.5 py-1 text-xs font-medium text-slate-200 transition hover:bg-slate-700"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  이미지 다시 불러오기
                </button>
              </div>
            )}

            <canvas
              ref={canvasRef}
              onMouseDown={handleMouseDown}
              onMouseMove={handleMouseMove}
              onMouseUp={handleMouseUp}
              onMouseLeave={handleMouseLeave}
              onClick={handleClick}
              className={`absolute inset-0 h-full w-full ${
                coverageMode
                  ? "cursor-crosshair"
                  : hoveredEmberId !== null
                    ? "cursor-pointer"
                    : canEditWaypoints
                      ? "cursor-crosshair"
                      : "cursor-default"
              }`}
            />

            {/* 좌하단 마우스 World 좌표 HUD */}
            <div className="pointer-events-none absolute bottom-2.5 left-2.5 flex items-center gap-1.5 rounded-md border border-slate-700/80 bg-slate-950/85 px-2.5 py-1 font-mono text-[11px] text-slate-200 backdrop-blur">
              <Crosshair className="h-3.5 w-3.5 text-sky-400" />
              {hoverWorld ? (
                <span>
                  World X {hoverWorld.x.toFixed(2)}m, Y {hoverWorld.y.toFixed(2)}m
                </span>
              ) : (
                <span className="text-slate-400">
                  {coverageMode
                    ? "맵에서 사각형 영역을 드래그해 ㄹ자 경로를 생성하세요"
                    : canEditWaypoints
                      ? "맵을 클릭해 웨이포인트를 지정하세요"
                      : "열원 마커를 클릭해 스냅샷 상세 보기"}
                </span>
              )}
            </div>

            {/* 우하단 범례 */}
            <div className="pointer-events-none absolute bottom-2.5 right-2.5 hidden items-center gap-3 rounded-md border border-slate-700/80 bg-slate-950/85 px-2.5 py-1 text-[10px] text-slate-300 backdrop-blur sm:flex">
              <span className="flex items-center gap-1">
                <span className="h-2.5 w-2.5 rounded-full bg-cyan-400" /> 로봇
              </span>
              <span className="flex items-center gap-1">
                <span className="h-2.5 w-2.5 rounded-full border border-sky-400 bg-slate-900" /> 웨이포인트
              </span>
              <span className="flex items-center gap-1">
                <span className="h-2.5 w-2.5 rounded-full bg-orange-500" /> 확정 열원
              </span>
            </div>
          </div>
        ) : (
          <div className="flex h-80 w-full items-center justify-center text-xs text-slate-400">
            맵 메타데이터(/api/map) 로딩 중...
          </div>
        )}
      </div>

      {/* 하단 웨이포인트 좌표 스트립 */}
      {waypoints.length > 0 && (
        <div className="flex items-center gap-1.5 overflow-x-auto border-t border-slate-800 bg-slate-950/60 px-3.5 py-2">
          <span className="shrink-0 text-[11px] font-medium text-slate-400">경로(m):</span>
          {waypoints.map((wp, idx) => (
            <span
              key={`${idx}-${wp.x}-${wp.y}`}
              className="shrink-0 rounded border border-slate-700 bg-slate-900 px-2 py-0.5 font-mono text-[11px] text-slate-200"
            >
              #{idx + 1} ({wp.x.toFixed(2)}, {wp.y.toFixed(2)})
            </span>
          ))}
        </div>
      )}
    </section>
  );
}
