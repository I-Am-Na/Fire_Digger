/**
 * 듀얼 HTTP MJPEG 실시간 영상 패널 컴포넌트 (RGB + 가상 열화상).
 * docs/INTERFACE_SPEC.md 3절 규약에 따라 <img> 직통 바인딩 및 onError 시 3초 자동 재연결을 수행한다.
 */

import { Camera, Flame, RefreshCw, VideoOff } from "lucide-react";
import { useEffect, useState } from "react";
import {
  buildMjpegStreamUrl,
  RGB_STREAM_QOS,
  RGB_STREAM_TOPIC,
  THERMAL_STREAM_TOPIC,
} from "../config";

interface StreamCardProps {
  title: string;
  topic: string;
  quality: number;
  qosProfile?: string;
  accent: "sky" | "orange";
}

function MjpegStreamCard({ title, topic, quality, qosProfile, accent }: StreamCardProps) {
  const [cacheBust, setCacheBust] = useState<number>(() => Date.now());
  const [hasError, setHasError] = useState<boolean>(false);
  const [isLoaded, setIsLoaded] = useState<boolean>(false);

  // 스트림 끊김 시 3초 간격 자동 재연결 (cache-busting 쿼리 갱신)
  useEffect(() => {
    if (!hasError) return;
    const timer = window.setTimeout(() => {
      setHasError(false);
      setIsLoaded(false);
      setCacheBust(Date.now());
    }, 3000);
    return () => window.clearTimeout(timer);
  }, [hasError, cacheBust]);

  const streamUrl = buildMjpegStreamUrl(topic, quality, cacheBust, qosProfile);

  const handleManualRefresh = () => {
    setHasError(false);
    setIsLoaded(false);
    setCacheBust(Date.now());
  };

  return (
    <div className="flex flex-col overflow-hidden rounded-xl border border-slate-800 bg-slate-900/80">
      <div className="flex items-center justify-between border-b border-slate-800 px-3 py-2">
        <div className="flex items-center gap-2">
          {accent === "orange" ? (
            <Flame className="h-4 w-4 text-orange-400" />
          ) : (
            <Camera className="h-4 w-4 text-sky-400" />
          )}
          <span className="text-xs font-semibold text-slate-100">{title}</span>
          <span className="hidden rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-slate-400 sm:inline">
            {topic}
          </span>
        </div>

        <div className="flex items-center gap-2">
          <span
            className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-semibold ${
              isLoaded && !hasError
                ? "bg-emerald-500/15 text-emerald-300"
                : "bg-slate-800 text-slate-400"
            }`}
          >
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                isLoaded && !hasError ? "bg-emerald-400 animate-pulse" : "bg-slate-500"
              }`}
            />
            {isLoaded && !hasError ? "LIVE" : "신호 대기 중"}
          </span>
          <button
            type="button"
            onClick={handleManualRefresh}
            title="스트림 새로고침"
            className="rounded p-1 text-slate-400 transition hover:bg-slate-800 hover:text-slate-100"
          >
            <RefreshCw className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      <div className="relative aspect-[4/3] w-full bg-slate-950">
        {!hasError && (
          <img
            key={cacheBust}
            src={streamUrl}
            alt={title}
            onLoad={() => {
              setIsLoaded(true);
              setHasError(false);
            }}
            onError={() => {
              setIsLoaded(false);
              setHasError(true);
            }}
            className={`h-full w-full object-contain transition-opacity duration-200 ${
              isLoaded ? "opacity-100" : "opacity-0"
            }`}
          />
        )}

        {(hasError || !isLoaded) && (
          <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 bg-slate-950/90 px-4 text-center">
            <VideoOff className="h-7 w-7 text-slate-600" />
            <p className="text-xs font-medium text-slate-300">영상 신호 대기 중</p>
            <p className="font-mono text-[10px] text-slate-500">
              {hasError ? "3초 후 자동 재연결 시도..." : "MJPEG 스트림 연결 중..."}
            </p>
          </div>
        )}
      </div>
    </div>
  );
}

export function VideoPanel() {
  return (
    <section className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-1 xl:grid-cols-2">
      <MjpegStreamCard
        title="전방 RGB 카메라"
        topic={RGB_STREAM_TOPIC}
        quality={70}
        qosProfile={RGB_STREAM_QOS || undefined}
        accent="sky"
      />
      <MjpegStreamCard
        title="가상 열화상 (INFERNO)"
        topic={THERMAL_STREAM_TOPIC}
        quality={80}
        accent="orange"
      />
    </section>
  );
}
