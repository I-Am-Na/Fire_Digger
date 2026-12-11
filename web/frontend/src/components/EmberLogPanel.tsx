/**
 * 확정 열원 탐지 로그 패널 컴포넌트 (EmberLogPanel).
 * 현재 조회 중인 미션의 확정 열원 목록(3D World 좌표, 온도, 신뢰도, 썸네일)을 표시하고 모달을 연다.
 */

import { Flame, MapPin } from "lucide-react";
import { resolveAssetUrl } from "../config";
import type { Ember } from "../types/api";

interface EmberLogPanelProps {
  embers: Ember[];
  missionId: string | null;
  onSelectEmber: (ember: Ember) => void;
}

export function EmberLogPanel({ embers, missionId, onSelectEmber }: EmberLogPanelProps) {
  return (
    <div className="flex h-full flex-col">
      <div className="flex items-center justify-between border-b border-slate-800 px-3.5 py-2">
        <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-200">
          <Flame className="h-3.5 w-3.5 text-orange-400" />
          <span>확정 열원 로그</span>
          <span className="rounded bg-orange-500/15 px-1.5 py-0.5 font-mono text-[10px] text-orange-300">
            {embers.length}
          </span>
        </div>
        {missionId && (
          <span className="font-mono text-[10px] text-slate-400">{missionId}</span>
        )}
      </div>

      <div className="flex-1 overflow-y-auto p-2.5">
        {embers.length === 0 ? (
          <div className="flex h-32 flex-col items-center justify-center gap-1 text-center text-xs text-slate-500">
            <Flame className="h-5 w-5 text-slate-700" />
            <p>탐지된 확정 열원이 없습니다.</p>
          </div>
        ) : (
          <ul className="space-y-2">
            {embers.map((ember) => (
              <li key={ember.id}>
                <button
                  type="button"
                  onClick={() => onSelectEmber(ember)}
                  className="flex w-full items-center gap-3 rounded-lg border border-slate-800 bg-slate-950/70 p-2 text-left transition hover:border-orange-500/50 hover:bg-slate-900"
                >
                  {/* 열화상 썸네일 */}
                  <img
                    src={resolveAssetUrl(ember.thermal_url)}
                    alt={`열원 #${ember.id} 열화상`}
                    className="h-12 w-16 shrink-0 rounded border border-slate-800 bg-slate-900 object-cover"
                  />

                  <div className="min-w-0 flex-1">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-bold text-orange-300">
                        열원 #{ember.id} · {ember.max_temp_c.toFixed(1)} °C
                      </span>
                      <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] uppercase text-sky-300">
                        {ember.algorithm}
                      </span>
                    </div>

                    <div className="mt-0.5 flex items-center gap-1 font-mono text-[11px] text-slate-300">
                      <MapPin className="h-3 w-3 shrink-0 text-slate-500" />
                      <span className="truncate">
                        ({ember.x.toFixed(2)}, {ember.y.toFixed(2)}, {ember.z.toFixed(2)}) m
                      </span>
                    </div>

                    <div className="mt-0.5 flex items-center justify-between text-[10px] text-slate-500">
                      <span>신뢰도 {(ember.confidence * 100).toFixed(0)}%</span>
                      <span>{new Date(ember.detected_at).toLocaleTimeString("ko-KR")}</span>
                    </div>
                  </div>
                </button>
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}
