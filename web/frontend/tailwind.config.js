/**
 * Tailwind CSS 테마 및 스캔 경로 설정 파일.
 * Fire_Digger 관제 대시보드용 다크 팔레트 및 폰트 유틸리티를 정의한다.
 */
/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        ember: {
          50: "#fff7ed",
          400: "#fb923c",
          500: "#f97316",
          600: "#ea580c",
          700: "#c2410c",
        },
      },
    },
  },
  plugins: [],
};
