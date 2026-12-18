/**
 * 상단 관제 상태 바 컴포넌트 (TopBar).
 * WebSocket·ROS 2 연결 상태, FSM 상태, 로봇 포즈 및 OpenCV/YOLO 탐지 알고리즘 전환 토글을 제공한다.
 */

import { Activity, Compass, Cpu, Flame, Loader2, Radio, Wifi, WifiOff } from "lucide-react";
import type { WsConnectionState } from "../hooks/useControlWebSocket";
import type { MissionState, RobotPose, VisionAlgorithm } from "../types/api";
import { formatYawDeg } from "../utils/coord";

interface TopBarProps {
  wsState: WsConnectionState;
  rosConnected: boolean;
  fsmState: MissionState;
  activeMissionId: string | null;
  currentWaypointIndex: number;
  totalWaypoints: number;
  robotPose: RobotPose | null;
  algorithm: VisionAlgorithm;
  algorithmReady: boolean;
  isSwitchingAlgorithm: boolean;
  onChangeAlgorithm: (algo: VisionAlgorithm) => void;
}

const FSM_STYLE: Record<MissionState, string> = {
  IDLE: "bg-slate-800 text-slate-300 border-slate-700",
  PATROL: "bg-emerald-500/15 text-emerald-300 border-emerald-500/40",
  APPROACH: "bg-amber-500/15 text-amber-300 border-amber-500/40",
  EXCAVATE: "bg-orange-500/15 text-orange-300 border-orange-500/40",
  VERIFY: "bg-sky-500/15 text-sky-300 border-sky-500/40",
  SPRAY: "bg-blue-500/20 text-blue-200 border-blue-400/60 animate-pulse",
};

export function TopBar({
  wsState,
  rosConnected,
  fsmState,
  activeMissionId,
  currentWaypointIndex,
  totalWaypoints,
  robotPose,
  algorithm,
  algorithmReady,
  isSwitchingAlgorithm,
  onChangeAlgorithm,
}: TopBarProps) {
  const algoSwitchDisabled = !rosConnected || isSwitchingAlgorithm;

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
              Phase 2
            </span>
          </div>
          <p className="text-[11px] text-slate-400">산불 잔불 탐지·굴착 4족 보행 로봇 실시간 관제 시스템</p>
        </div>
      </div>

      {/* 중앙/우측 실시간 텔레메트리 배지 */}
      <div className="flex flex-wrap items-center gap-2 text-xs">
        {/* 탐지 알고리즘 동적 전환 토글 (OpenCV / YOLO) */}
        <div
          className="flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-950/80 px-2 py-1"
          title={
            !rosConnected
              ? "ROS 2 브리지가 연결되어야 알고리즘을 전환할 수 있습니다."
              : isSwitchingAlgorithm
                ? "탐지 모델 전환 요청 진행 중..."
                : !algorithmReady
                  ? "직전 알고리즘 전환 실패 — 다시 시도할 수 있습니다."
                  : "탐지 알고리즘 런타임 전환"
          }
        >
          {isSwitchingAlgorithm ? (
            <Loader2 className="h-3.5 w-3.5 animate-spin text-amber-400" />
          ) : (
            <Cpu className={`h-3.5 w-3.5 ${algorithmReady ? "text-sky-400" : "text-rose-400"}`} />
          )}
          <div className="flex overflow-hidden rounded-md border border-slate-700 bg-slate-900">
            {(["opencv", "yolo"] as const).map((item) => {
              const active = algorithm === item;
              return (
                <button
                  key={item}
                  type="button"
                  disabled={algoSwitchDisabled || (active && algorithmReady)}
                  onClick={() => onChangeAlgorithm(item)}
                  className={`px-2 py-0.5 text-[11px] font-semibold uppercase transition ${
                    active
                      ? algorithmReady
                        ? "bg-sky-600 text-white"
                        : "bg-rose-600/80 text-white hover:bg-rose-500"
                      : "text-slate-400 hover:bg-slate-800 hover:text-slate-200 disabled:cursor-not-allowed disabled:opacity-50"
                  }`}
                >
                  {item}
                </button>
              );
            })}
          </div>
        </div>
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
          <span>FSM: {fsmState === "SPRAY" ? "SPRAY (분사 중)" : fsmState}</span>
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
