/**
 * Vite 개발 서버 및 빌드 설정 파일.
 * React 플러그인 활성화 및 개인 PC(포트 5173) 바인딩 설정을 정의한다.
 */
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    host: "0.0.0.0",
    port: 5173,
    strictPort: true,
  },
});
