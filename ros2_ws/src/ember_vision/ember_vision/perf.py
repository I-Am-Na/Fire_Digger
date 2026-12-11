"""FPS·처리 시간·지연·프레임 드랍 통계 (최종 지표 'FPS' 측정용)."""
import time
from collections import deque

import numpy as np


class PerfStats:
    def __init__(self, window_s=5.0):
        self.window_s = float(window_s)
        self._t = deque()        # 처리 완료 시각 (monotonic)
        self._proc = deque()     # 처리 시간 s
        self._lat = deque()      # 입력 stamp -> 처리 완료 지연 s (None 가능)
        self.received = 0
        self.processed = 0
        self.skipped = 0         # max_rate_hz 로 일부러 건너뛴 프레임

    def add(self, proc_s, latency_s=None, now=None):
        now = time.monotonic() if now is None else now
        self.processed += 1
        self._t.append(now)
        self._proc.append(proc_s)
        self._lat.append(latency_s)
        while self._t and now - self._t[0] > self.window_s:
            self._t.popleft()
            self._proc.popleft()
            self._lat.popleft()

    def summary(self, now=None):
        now = time.monotonic() if now is None else now
        n = len(self._t)
        span = (self._t[-1] - self._t[0]) if n > 1 else 0.0
        fps = (n - 1) / span if span > 0 else 0.0
        proc = np.array(self._proc, dtype=float) * 1000.0
        lat = np.array([x for x in self._lat if x is not None], dtype=float) * 1000.0
        r = lambda x: round(float(x), 2)  # noqa: E731
        return {
            'fps': r(fps),
            'proc_ms_mean': r(proc.mean()) if proc.size else None,
            'proc_ms_p95': r(np.percentile(proc, 95)) if proc.size else None,
            'latency_ms_mean': r(lat.mean()) if lat.size else None,
            'received': self.received,
            'processed': self.processed,
            'skipped': self.skipped,
            'window_s': self.window_s,
        }
