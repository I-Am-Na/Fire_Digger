/**
 * Fire_Digger React 애플리케이션 엔트리포인트.
 * 루트 DOM(#root)에 App 컴포넌트와 전역 Tailwind CSS를 마운트한다.
 */

import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import "./index.css";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>
);
