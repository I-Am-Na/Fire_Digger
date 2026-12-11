/**
 * 확정 열원 상세 스냅샷 모달 컴포넌트 (EmberModal).
 * RGB 및 가상 열화상 스냅샷(/static/snapshots/...)과 3D World 좌표·온도·신뢰도 메타를 표시한다.
 */

import { Flame, ImageOff, MapPin, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { resolveAssetUrl } from "../config";
import type { Ember } from "../types/api";

interface EmberModalProps {
  ember: Ember | null;
  onClose: () => void;
}

function SnapshotFrame({ label, url }: { label: string; url: string }) {
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    setFailed(false);
  }, [url]);

  return (
    <div className="overflow-hidden rounded-lg border border-slate-800 bg-slate-950">
      <div className="border-b border-slate-800 px-3 py-1.5 text-xs font-semibold text-slate-300">
        {label}
      </div>
      <div className="relative aspect-[4/3] w-full bg-slate-950">
        {failed ? (
          <div className="flex h-full w-full flex-col items-center justify-center gap-1.5 text-slate-500">
            <ImageOff className="h-6 w-6" />
            <span className="text-xs">스냅샷 이미지를 불러올 수 없습니다</span>
          </div>
        ) : (
          <img
            src={resolveAssetUrl(url)}
            alt={label}
            onError={() => setFailed(true)}
            className="h-full w-full object-contain"
          />
        )}
      </div>
    </div>
  );
}

export function EmberModal({ ember, onClose }: EmberModalProps) {
  const dialogRef = useRef<HTMLDivElement | null>(null);
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    if (!ember) return;
    const prevFocused = document.activeElement as HTMLElement | null;
    closeBtnRef.current?.focus();

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        onClose();
        return;
      }
      if (e.key === "Tab" && dialogRef.current) {
        const focusables = dialogRef.current.querySelectorAll<HTMLElement>(
          'button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])'
        );
        if (focusables.length === 0) return;
        const first = focusables[0];
        const last = focusables[focusables.length - 1];
        if (e.shiftKey) {
          if (document.activeElement === first || !dialogRef.current.contains(document.activeElement)) {
            e.preventDefault();
            last.focus();
          }
        } else if (
          document.activeElement === last ||
          !dialogRef.current.contains(document.activeElement)
        ) {
          e.preventDefault();
          first.focus();
        }
      }
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => {
      window.removeEventListener("keydown", handleKeyDown);
      prevFocused?.focus();
    };
  }, [ember, onClose]);

  if (!ember) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center overflow-y-auto bg-black/75 p-4 backdrop-blur-sm"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label={`열원 #${ember.id} 스냅샷 상세`}
    >
      <div
        ref={dialogRef}
        className="my-auto max-h-[90vh] w-full max-w-4xl overflow-y-auto rounded-2xl border border-slate-700 bg-slate-900 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        {/* 헤더 */}
        <div className="flex items-center justify-between border-b border-slate-800 px-5 py-3.5">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-orange-500/20 text-orange-400">
              <Flame className="h-4 w-4" />
            </div>
            <div>
              <h2 className="text-sm font-bold text-white">
                확정 열원 #{ember.id} · {ember.max_temp_c.toFixed(1)} °C
              </h2>
              <p className="font-mono text-[11px] text-slate-400">
                미션 {ember.mission_id} · {new Date(ember.detected_at).toLocaleString("ko-KR")}
              </p>
            </div>
          </div>
          <button
            ref={closeBtnRef}
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-slate-400 transition hover:bg-slate-800 hover:text-white"
            aria-label="모달 닫기"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {/* 스냅샷 2장 나란히 */}
        <div className="grid grid-cols-1 gap-4 p-5 md:grid-cols-2">
          <SnapshotFrame label="RGB 스냅샷" url={ember.rgb_url} />
          <SnapshotFrame label="가상 열화상 스냅샷" url={ember.thermal_url} />
        </div>

        {/* 메타데이터 요약 */}
        <div className="grid grid-cols-2 gap-3 border-t border-slate-800 bg-slate-950/60 px-5 py-4 text-xs sm:grid-cols-4">
          <div className="rounded-lg border border-slate-800 bg-slate-900/80 p-2.5">
            <div className="flex items-center gap-1 text-[10px] text-slate-400">
              <MapPin className="h-3 w-3 text-orange-400" />
              World 3D 좌표 (m)
            </div>
            <div className="mt-1 font-mono font-semibold text-slate-100">
              ({ember.x.toFixed(2)}, {ember.y.toFixed(2)}, {ember.z.toFixed(2)})
            </div>
          </div>

          <div className="rounded-lg border border-slate-800 bg-slate-900/80 p-2.5">
            <div className="text-[10px] text-slate-400">추정 최고 온도</div>
            <div className="mt-1 font-mono text-sm font-bold text-orange-400">
              {ember.max_temp_c.toFixed(1)} °C
            </div>
          </div>

          <div className="rounded-lg border border-slate-800 bg-slate-900/80 p-2.5">
            <div className="text-[10px] text-slate-400">탐지 신뢰도</div>
            <div className="mt-1 font-mono font-semibold text-slate-100">
              {(ember.confidence * 100).toFixed(1)}%
            </div>
          </div>

          <div className="rounded-lg border border-slate-800 bg-slate-900/80 p-2.5">
            <div className="text-[10px] text-slate-400">탐지 알고리즘</div>
            <div className="mt-1 font-mono font-semibold uppercase text-sky-300">
              {ember.algorithm}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
