/**
 * World(m) ↔ 2D 탑뷰 맵 이미지 픽셀 좌표 변환 및 ROS Yaw 회전 유틸리티.
 * docs/INTERFACE_SPEC.md 0.2절 공식을 프론트엔드 렌더링 레이어 전용으로 구현한다.
 */

import type { MapMeta } from "../types/api";

export interface Point2D {
  x: number;
  y: number;
}

export interface Pixel2D {
  px: number;
  py: number;
}

/** Sim World 좌표(m)를 원본 맵 이미지 픽셀 좌표(px, py)로 변환한다. */
export function worldToImagePx(x: number, y: number, meta: MapMeta): Pixel2D {
  const px = (x - meta.origin_x) / meta.resolution;
  const py = meta.height_px - (y - meta.origin_y) / meta.resolution;
  return { px, py };
}

/** 원본 맵 이미지 픽셀 좌표(px, py)를 Sim World 좌표(m)로 역변환한다. */
export function imagePxToWorld(px: number, py: number, meta: MapMeta): Point2D {
  const x = meta.origin_x + px * meta.resolution;
  const y = meta.origin_y + (meta.height_px - py) * meta.resolution;
  return { x, y };
}

/** 화면 표시 크기(rect) 상의 마우스 클릭 위치를 원본 픽셀 스케일 보정 후 World(m)로 변환한다. */
export function canvasClientToWorld(
  clientX: number,
  clientY: number,
  rect: DOMRect,
  meta: MapMeta
): Point2D {
  const localX = clientX - rect.left;
  const localY = clientY - rect.top;
  const px = (localX / rect.width) * meta.width_px;
  const py = (localY / rect.height) * meta.height_px;
  return imagePxToWorld(px, py, meta);
}

/**
 * ROS yaw(반시계 양수, rad)를 HTML5 Canvas 회전각(시계 양수, rad)으로 변환한다.
 * 로봇 아이콘 기본 전방이 +X(우측) 기준일 때 ctx.rotate(rosYawToCanvasRad(yaw)) 적용.
 */
export function rosYawToCanvasRad(yaw: number): number {
  return -yaw;
}

/** 라디안을 [-180, 180] 도(deg) 문자열로 포맷한다. */
export function formatYawDeg(yaw: number): string {
  const deg = (yaw * 180) / Math.PI;
  return `${deg.toFixed(1)}°`;
}

/** World 좌표(m)를 소수점 2자리로 반올림한다. */
export function roundMeter(val: number): number {
  return Math.round(val * 100) / 100;
}
