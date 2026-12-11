/**
 * 상단 관제 상태 바 컴포넌트 (TopBar).
 * WebSocket 연결, ROS 2 브리지 상태(ros_connected), FSM 상태, 로봇 실시간 포즈(x, y, yaw)를 표시한다.
 */

import { Activity, Compass, Flame, Radio, Wifi, WifiOff } from "lucide-react";
import type { WsConnectionState } from "../hooks/useControlWebSocket";
import type { MissionState, RobotPose } from "../types/api";
import { formatYawDeg } from "../utils/coord";

interface TopBarProps {
  wsState: WsConnectionState;
  rosConnected: boolean;
  fsmState: MissionState;
  activeMissionId: string | null;
  currentWaypointIndex: number;
  totalWaypoints: number;
  robotPose: RobotPose | null;
}

const FSM_STYLE: Record<MissionState, string> = {
  IDLE: "bg-slate-800 text-slate-300 border-slate-700",
  PATROL: "bg-emerald-500/15 text-emerald-300 border-emerald-500/40",
  APPROACH: "bg-amber-500/15 text-amber-300 border-amber-500/40",
  EXCAVATE: "bg-orange-500/15 text-orange-300 border-orange-500/40",
  VERIFY: "bg-sky-500/15 text-sky-300 border-sky-500/40",
};

export function TopBar({
  wsState,
  rosConnected,
  fsmState,
  activeMissionId,
  currentWaypointIndex,
  totalWaypoints,
  robotPose,
}: TopBarProps) {
  return (
    <header className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 bg-slate-900/95 px-4 py-2.5 backdrop-blur">
      {/* 좌측 브랜드 타이틀 */}
      <div className="flex items-center gap-2.5">
        <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-gradient-to-br from-orange-500 to-red-600 shadow-lg shadow-orange-950/50">
          <Flame className="h-5 w-5 text-white" />
        </div>
        <div>
          <div className="flex items-center gap-2">
            <h1 className="text-base font-bold tracking-tight text-white">FIRE_DIGGER</h1>
            <span className="rounded bg-orange-500/15 px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-orange-300 border border-orange-500/30">
              Phase 1 MVP
            </span>
          </div>
          <p className="text-[11px] text-slate-400">산불 잔불 탐지 4족 보행 로봇 실시간 관제 시스템</p>
        </div>
      </div>

      {/* 중앙/우측 실시간 텔레메트리 배지 */}
      <div className="flex flex-wrap items-center gap-2 text-xs">
        {/* 로봇 포즈 */}
        <div className="flex items-center gap-2 rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-1.5 font-mono text-slate-200">
          <Compass className="h-3.5 w-3.5 text-cyan-400" />
          {robotPose ? (
            <span>
              X <strong className="text-cyan-300">{robotPose.x.toFixed(2)}</strong>m · Y{" "}
              <strong className="text-cyan-300">{robotPose.y.toFixed(2)}</strong>m · Yaw{" "}
              <strong className="text-cyan-300">{formatYawDeg(robotPose.yaw)}</strong>
            </span>
          ) : (
            <span className="text-slate-500">포즈 수신 대기 중</span>
          )}
        </div>

        {/* FSM 상태 & 진행률 */}
        <div
          className={`flex items-center gap-1.5 rounded-lg border px-3 py-1.5 font-semibold ${FSM_STYLE[fsmState]}`}
        >
          <Activity className="h-3.5 w-3.5" />
          <span>FSM: {fsmState}</span>
          {activeMissionId && totalWaypoints > 0 && (
            <span className="ml-1 rounded bg-black/30 px-1.5 py-0.5 font-mono text-[11px]">
              WP {Math.min(currentWaypointIndex, totalWaypoints)}/{totalWaypoints}
            </span>
          )}
        </div>

        {/* ROS 2 브리지 연결 상태 */}
        <div
          className={`flex items-center gap-1.5 rounded-lg border px-3 py-1.5 font-medium ${
            rosConnected
              ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
              : "border-rose-500/40 bg-rose-500/15 text-rose-300"
          }`}
        >
          <Radio className={`h-3.5 w-3.5 ${rosConnected ? "animate-pulse" : ""}`} />
          <span>{rosConnected ? "ROS 연결됨" : "ROS 미연결"}</span>
        </div>

        {/* WebSocket 상태 */}
        <div
          className={`flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 font-medium ${
            wsState === "connected"
              ? "border-sky-500/30 bg-sky-500/10 text-sky-300"
              : "border-amber-500/40 bg-amber-500/15 text-amber-300"
          }`}
        >
          {wsState === "connected" ? (
            <Wifi className="h-3.5 w-3.5" />
          ) : (
            <WifiOff className="h-3.5 w-3.5" />
          )}
          <span>
            {wsState === "connected"
              ? "WS 정상"
              : wsState === "connecting"
                ? "WS 연결 중"
                : "WS 끊김"}
          </span>
        </div>
      </div>
    </header>
  );
}
