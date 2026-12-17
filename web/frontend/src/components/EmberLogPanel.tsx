/**
 * 열원 탐지 로그 패널 컴포넌트 (EmberLogPanel).
 * 현재 조회 중인 미션의 확정(confirmed)·의심(suspect, 재확인 필요) 열원 목록과 썸네일을 표시하고 모달을 연다.
 */

import { AlertTriangle, Flame, ImageOff, MapPin } from "lucide-react";
import { resolveAssetUrl } from "../config";
import type { Ember } from "../types/api";

interface EmberLogPanelProps {
  embers: Ember[];
  missionId: string | null;
  onSelectEmber: (ember: Ember) => void;
}

export function EmberLogPanel({ embers, missionId, onSelectEmber }: EmberLogPanelProps) {
  const confirmedCount = embers.filter((e) => (e.stage ?? "confirmed") === "confirmed").length;
  const suspectCount = embers.length - confirmedCount;

  return (
    <div className="flex h-full flex-col">
      <div className="flex items-center justify-between border-b border-slate-800 px-3.5 py-2">
        <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-200">
          <Flame className="h-3.5 w-3.5 text-orange-400" />
          <span>열원 탐지 로그</span>
          <span className="rounded bg-orange-500/15 px-1.5 py-0.5 font-mono text-[10px] text-orange-300">
            확정 {confirmedCount}
          </span>
          {suspectCount > 0 && (
            <span className="rounded bg-amber-500/15 px-1.5 py-0.5 font-mono text-[10px] text-amber-300">
              의심 {suspectCount}
            </span>
          )}
        </div>
        {missionId && (
          <span className="font-mono text-[10px] text-slate-400">{missionId}</span>
        )}
      </div>

      <div className="flex-1 overflow-y-auto p-2.5">
        {embers.length === 0 ? (
          <div className="flex h-32 flex-col items-center justify-center gap-1 text-center text-xs text-slate-500">
            <Flame className="h-5 w-5 text-slate-700" />
            <p>탐지된 열원이 없습니다.</p>
          </div>
        ) : (
          <ul className="space-y-2">
            {embers.map((ember) => {
              const isSuspect = (ember.stage ?? "confirmed") === "suspect";
              return (
                <li key={ember.id}>
                  <button
                    type="button"
                    onClick={() => onSelectEmber(ember)}
                    className={`flex w-full items-center gap-3 rounded-lg border bg-slate-950/70 p-2 text-left transition hover:bg-slate-900 ${
                      isSuspect
                        ? "border-amber-500/40 hover:border-amber-400/70"
                        : "border-slate-800 hover:border-orange-500/50"
                    }`}
                  >
                    {/* 열화상 썸네일 */}
                    {ember.thermal_url ? (
                      <img
                        src={resolveAssetUrl(ember.thermal_url)}
                        alt={`열원 #${ember.id} 열화상`}
                        className="h-12 w-16 shrink-0 rounded border border-slate-800 bg-slate-900 object-cover"
                      />
                    ) : (
                      <div className="flex h-12 w-16 shrink-0 items-center justify-center rounded border border-slate-800 bg-slate-900 text-slate-600">
                        <ImageOff className="h-4 w-4" />
                      </div>
                    )}

                    <div className="min-w-0 flex-1">
                      <div className="flex items-center justify-between gap-2">
                        <span
                          className={`flex items-center gap-1 text-xs font-bold ${
                            isSuspect ? "text-amber-300" : "text-orange-300"
                          }`}
                        >
                          {isSuspect && <AlertTriangle className="h-3 w-3 shrink-0" />}
                          {isSuspect ? "의심" : "확정"} #{ember.id} · {ember.max_temp_c.toFixed(1)} °C
                        </span>
                        <div className="flex items-center gap-1">
                          {ember.suppression_status && (
                            <span
                              className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                                ember.suppression_status === "SUPPRESSED"
                                  ? "bg-emerald-500/20 text-emerald-200"
                                  : "bg-fuchsia-500/25 text-fuchsia-200"
                              }`}
                            >
                              {ember.suppression_status === "SUPPRESSED" ? "진압 완료" : "직접 확인 필요"}
                            </span>
                          )}
                          {isSuspect && (
                            <span className="rounded bg-amber-500/20 px-1.5 py-0.5 text-[10px] font-semibold text-amber-200">
                              재확인
                            </span>
                          )}
                          <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] uppercase text-sky-300">
                            {ember.algorithm}
                          </span>
                        </div>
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
              );
            })}
          </ul>
        )}
      </div>
    </div>
  );
}
