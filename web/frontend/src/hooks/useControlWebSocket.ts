/**
 * FastAPI /ws/client 실시간 이벤트 구독 및 자동 재연결 커스텀 훅.
 * ros_status, robot_pose, mission_state, ember_confirmed 이벤트를 수신해 상위 상태로 전달한다.
 */

import { useEffect, useRef, useState } from "react";
import { WS_CLIENT_URL } from "../config";
import type { ClientWsMessage } from "../types/api";

export type WsConnectionState = "connecting" | "connected" | "disconnected";

interface UseControlWebSocketOptions {
  onMessage: (message: ClientWsMessage) => void;
  onConnect?: (isReconnect: boolean) => void;
}

export function useControlWebSocket({
  onMessage,
  onConnect,
}: UseControlWebSocketOptions): WsConnectionState {
  const [wsState, setWsState] = useState<WsConnectionState>("connecting");
  const onMessageRef = useRef(onMessage);
  const onConnectRef = useRef(onConnect);
  const hasConnectedOnceRef = useRef(false);

  onMessageRef.current = onMessage;
  onConnectRef.current = onConnect;

  useEffect(() => {
    let active = true;
    let ws: WebSocket | null = null;
    let reconnectTimer: number | null = null;

    const connect = () => {
      if (!active) return;
      setWsState("connecting");

      try {
        ws = new WebSocket(WS_CLIENT_URL);
      } catch {
        setWsState("disconnected");
        reconnectTimer = window.setTimeout(connect, 2000);
        return;
      }

      ws.onopen = () => {
        if (!active) return;
        setWsState("connected");
        const isReconnect = hasConnectedOnceRef.current;
        hasConnectedOnceRef.current = true;
        onConnectRef.current?.(isReconnect);
      };

      ws.onmessage = (event) => {
        if (!active) return;
        try {
          const parsed = JSON.parse(event.data as string) as ClientWsMessage;
          if (parsed && typeof parsed.type === "string") {
            onMessageRef.current(parsed);
          }
        } catch {
          // 잘못된 JSON 프레임은 무시
        }
      };

      ws.onerror = () => {
        ws?.close();
      };

      ws.onclose = () => {
        if (!active) return;
        setWsState("disconnected");
        reconnectTimer = window.setTimeout(connect, 2000);
      };
    };

    connect();

    return () => {
      active = false;
      if (reconnectTimer !== null) {
        window.clearTimeout(reconnectTimer);
      }
      if (ws) {
        ws.onopen = null;
        ws.onmessage = null;
        ws.onerror = null;
        ws.onclose = null;
        ws.close();
      }
    };
  }, []);

  return wsState;
}
