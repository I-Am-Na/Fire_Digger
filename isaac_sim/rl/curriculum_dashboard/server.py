"""커리큘럼 강화학습 진행 현황 웹 대시보드 (표준 라이브러리만 사용, http://127.0.0.1:8770).
~/fire_digger_rl_logs/curriculum/<session>/{pipeline_state.json, live.json} 을 읽어 /api/state 로 제공하고,
단계별 보고서(.md/.png)와 MP4 영상(Range 요청 지원)을 /files/ 로 서빙한다.
연동: scripts/curriculum_pipeline.py (상태 기록), scripts/curriculum_train.py (live.json), index.html (화면)
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

HERE = Path(__file__).resolve().parent
RL_DIR = HERE.parent
LOG_ROOT = Path.home() / "fire_digger_rl_logs" / "curriculum"
ALLOWED = [RL_DIR / "videos", RL_DIR / "reports", LOG_ROOT]


def sessions() -> list[str]:
    if not LOG_ROOT.is_dir():
        return []
    return sorted((p.name for p in LOG_ROOT.iterdir() if (p / "pipeline_state.json").is_file()), reverse=True)


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlsplit(self.path)
        if url.path in ("/", "/index.html"):
            return self.send_file(HERE / "index.html")
        if url.path == "/api/state":
            q = parse_qs(url.query)
            all_s = sessions()
            cur = (LOG_ROOT / "CURRENT").read_text().strip() if (LOG_ROOT / "CURRENT").is_file() else (all_s[0] if all_s else None)
            name = (q.get("session") or [cur])[0]
            if name and not re.fullmatch(r"[\w\-]+", name):
                return self.send_error(400)
            sdir = LOG_ROOT / name if name else None
            body = {
                "sessions": all_s, "session": name,
                "pipeline": read_json(sdir / "pipeline_state.json") if sdir else None,
                "live": read_json(sdir / "live.json") if sdir else None,
            }
            return self.send_bytes(json.dumps(body, ensure_ascii=False).encode(), "application/json")
        if url.path.startswith("/files/"):
            path = Path(unquote(url.path[len("/files"):])).resolve()
            if not any(path.is_relative_to(root.resolve()) for root in ALLOWED) or not path.is_file():
                return self.send_error(404)
            return self.send_file(path)
        self.send_error(404)

    def send_file(self, path: Path):
        size = path.stat().st_size
        mime = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        if path.suffix == ".md":
            mime = "text/plain; charset=utf-8"
        rng = self.headers.get("Range")
        start, end = 0, size - 1
        if rng and (m := re.match(r"bytes=(\d*)-(\d*)", rng)):
            if m.group(1):
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else size - 1
            elif m.group(2):
                start = max(0, size - int(m.group(2)))
            end = min(end, size - 1)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        with path.open("rb") as f:
            f.seek(start)
            remaining = end - start + 1
            try:
                while remaining > 0:
                    chunk = f.read(min(1 << 20, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def send_bytes(self, body: bytes, mime: str):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"커리큘럼 대시보드 http://{args.host}:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
