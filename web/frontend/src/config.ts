/**
 * Fire_Digger 프론트엔드 환경변수 및 엔드포인트 URL 빌더.
 * FastAPI REST/WS 주소, 정적 에셋 경로, PC B web_video_server MJPEG URL을 관리한다.
 */

function stripTrailingSlash(url: string): string {
  return url.replace(/\/+$/, "");
}

function defaultApiBaseUrl(): string {
  if (typeof window !== "undefined" && window.location.hostname) {
    return `${window.location.protocol}//${window.location.hostname}:8000`;
  }
  return "http://localhost:8000";
}

function defaultMjpegBaseUrl(): string {
  if (typeof window !== "undefined" && window.location.hostname) {
    return `http://${window.location.hostname}:8080`;
  }
  return "http://localhost:8080";
}

export const API_BASE_URL = stripTrailingSlash(
  (import.meta.env.VITE_API_BASE_URL as string | undefined)?.trim() || defaultApiBaseUrl()
);

export const WS_CLIENT_URL =
  (import.meta.env.VITE_WS_URL as string | undefined)?.trim() ||
  `${API_BASE_URL.replace(/^http/i, "ws")}/ws/client`;

export const MJPEG_BASE_URL = stripTrailingSlash(
  (import.meta.env.VITE_MJPEG_BASE_URL as string | undefined)?.trim() || defaultMjpegBaseUrl()
);

export const RGB_STREAM_TOPIC =
  (import.meta.env.VITE_RGB_STREAM_TOPIC as string | undefined)?.trim() || "/camera/rgb";

export const THERMAL_STREAM_TOPIC =
  (import.meta.env.VITE_THERMAL_STREAM_TOPIC as string | undefined)?.trim() ||
  "/camera/thermal_fake";

export const RGB_STREAM_QOS =
  (import.meta.env.VITE_RGB_STREAM_QOS as string | undefined)?.trim() || "";

/** 백엔드 상대 경로(/static/...)를 절대 URL로 변환한다. */
export function resolveAssetUrl(path: string): string {
  if (/^https?:\/\//i.test(path)) {
    return path;
  }
  const normalized = path.startsWith("/") ? path : `/${path}`;
  return `${API_BASE_URL}${normalized}`;
}

/** PC B web_video_server HTTP MJPEG 스트림 URL을 생성한다. */
export function buildMjpegStreamUrl(
  topic: string,
  quality: number,
  cacheBust?: number,
  qosProfile?: string
): string {
  // web_video_server(C++)는 topic 값의 %2F 인코딩을 디코딩하지 못할 수 있으므로 슬래시(/)를 유지한다.
  const parts = [
    `topic=${topic}`,
    "type=mjpeg",
    `quality=${encodeURIComponent(String(quality))}`,
  ];
  if (qosProfile) {
    parts.push(`qos_profile=${encodeURIComponent(qosProfile)}`);
  }
  if (cacheBust !== undefined) {
    parts.push(`_t=${encodeURIComponent(String(cacheBust))}`);
  }
  return `${MJPEG_BASE_URL}/stream?${parts.join("&")}`;
}
