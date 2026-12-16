/**
 * 과거 및 진행 중 미션 이력 패널 컴포넌트 (MissionHistoryPanel).
 * GET /api/missions 목록을 표시하고, 항목 클릭 시 해당 미션의 경로와 확정 열원을 맵에 로드한다.
 */

import { Clock, Flame, History, RefreshCw, Trash2 } from "lucide-react";
import type { Mission, MissionStatus } from "../types/api";

interface MissionHistoryPanelProps {
  missions: Mission[];
  selectedMissionId: string | null;
  activeMissionId: string | null;
  isBusy?: boolean;
  onSelectMission: (mission: Mission) => void;
  onRefresh: () => void;
  onResetDatabase: () => void;
}

const STATUS_STYLE: Record<MissionStatus, string> = {
  RUNNING: "bg-emerald-500/15 text-emerald-300 border-emerald-500/40",
  COMPLETED: "bg-sky-500/15 text-sky-300 border-sky-500/40",
  STOPPED: "bg-amber-500/15 text-amber-300 border-amber-500/40",
  FAILED: "bg-rose-500/15 text-rose-300 border-rose-500/40",
};

export function MissionHistoryPanel({
  missions,
  selectedMissionId,
  activeMissionId,
  isBusy = false,
  onSelectMission,
  onRefresh,
  onResetDatabase,
}: MissionHistoryPanelProps) {
  const resetDisabled = isBusy || activeMissionId !== null || missions.length === 0;

  return (
    <div className="flex h-full flex-col">
      <div className="flex items-center justify-between border-b border-slate-800 px-3.5 py-2">
        <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-200">
          <History className="h-3.5 w-3.5 text-sky-400" />
          <span>미션 이력</span>
          <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-slate-400">
            {missions.length}
          </span>
        </div>
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={onResetDatabase}
            disabled={resetDisabled}
            title={
              activeMissionId !== null
                ? "미션 진행 중에는 DB를 초기화할 수 없습니다."
                : missions.length === 0
                  ? "초기화할 미션 이력이 없습니다."
                  : "저장된 미션·열원 DB 및 스냅샷을 전체 초기화합니다."
            }
            className="inline-flex items-center gap-1 rounded border border-rose-500/30 bg-rose-500/10 px-2 py-0.5 text-[11px] font-medium text-rose-300 transition hover:bg-rose-500/20 disabled:cursor-not-allowed disabled:opacity-40"
          >
            <Trash2 className="h-3 w-3" />
            DB 초기화
          </button>
          <button
            type="button"
            onClick={onRefresh}
            title="미션 목록 새로고침"
            className="rounded p-1 text-slate-400 transition hover:bg-slate-800 hover:text-slate-100"
          >
            <RefreshCw className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      <div className="flex-1 overflow-y-auto p-2.5">
        {missions.length === 0 ? (
          <div className="flex h-32 flex-col items-center justify-center gap-1 text-center text-xs text-slate-500">
            <Clock className="h-5 w-5 text-slate-700" />
            <p>저장된 미션 이력이 없습니다.</p>
          </div>
        ) : (
          <ul className="space-y-1.5">
            {missions.map((mission) => {
              const isSelected = mission.id === selectedMissionId;
              const isActive = mission.id === activeMissionId;
              return (
                <li key={mission.id}>
                  <button
                    type="button"
                    onClick={() => onSelectMission(mission)}
                    className={`flex w-full flex-col gap-1 rounded-lg border p-2.5 text-left transition ${
                      isSelected
                        ? "border-sky-500/60 bg-sky-500/10"
                        : "border-slate-800 bg-slate-950/60 hover:border-slate-700 hover:bg-slate-900"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="truncate font-mono text-[11px] font-semibold text-slate-100">
                        {mission.id}
                        {isActive && (
                          <span className="ml-1.5 rounded bg-emerald-500/20 px-1 py-0.5 text-[9px] text-emerald-300">
                            LIVE
                          </span>
                        )}
                      </span>
                      <span
                        className={`shrink-0 rounded border px-1.5 py-0.5 text-[10px] font-semibold ${STATUS_STYLE[mission.status]}`}
                      >
                        {mission.status}
                      </span>
                    </div>

                    <div className="flex items-center justify-between text-[10px] text-slate-400">
                      <span className="flex items-center gap-2">
                        <span>WP {mission.waypoints.length}개</span>
                        <span className="inline-flex items-center gap-0.5 text-orange-300">
                          <Flame className="h-3 w-3" />
                          {mission.ember_count ?? 0}건
                        </span>
                      </span>
                      <span>{new Date(mission.created_at).toLocaleString("ko-KR")}</span>
                    </div>
                  </button>
                </li>
              );
            })}
          </ul>
        )}
      </div>
    </div>
  );
}
