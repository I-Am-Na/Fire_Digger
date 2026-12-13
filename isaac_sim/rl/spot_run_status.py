"""Spot 학습 프로세스의 실행 단계와 설정을 JSON으로 기록한다.
학습 진입점과 로컬 모니터가 상태 파일 및 Linux·macOS 프로세스 식별을 공유한다.
반복별 수치와 그래프의 원본은 기존 TensorBoard 이벤트다.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

STATUS_FILE = "run_status.json"
ACTIVE_PHASES = ("initializing", "warmup", "training", "evaluating")


def process_token(pid):
    """같은 PID가 재사용된 경우와 좀비 프로세스를 구분한다."""
    if type(pid) is not int or pid < 1:
        return None
    if sys.platform == "darwin":
        # macOS에는 /proc이 없다. PID가 재사용되면 시작 시각도 달라진다.
        try:
            stamp = subprocess.check_output(
                ["/bin/ps", "-p", str(pid), "-o", "lstart="], text=True, timeout=2,
                stderr=subprocess.DEVNULL, env={**os.environ, "LC_ALL": "C"},
            ).strip()
        except (OSError, subprocess.SubprocessError):
            return None
        return f"darwin:{pid}:{stamp}" if stamp else None
    try:
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        fields = Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()
        if fields[0] != "Z":
            return f"{boot}:{fields[19]}"
    except (OSError, IndexError):
        pass
    return None


class RunStatus:
    def __init__(self):
        self.directory = None
        self.data = {}

    def begin(self, directory, **settings):
        self.directory = directory
        pid = os.getpid()
        self.data = dict(settings, pid=pid, token=process_token(pid), started_at=time.time())
        self.update("initializing")

    def update(self, phase, **values):
        if self.directory is None:
            return
        self.data.update(values, phase=phase, updated_at=time.time())
        path = self.directory / STATUS_FILE
        temporary = path.with_suffix(".tmp")
        try:
            temporary.write_text(json.dumps(self.data, ensure_ascii=False), encoding="utf-8")
            temporary.replace(path)
        except OSError as error:
            print(f"[모니터] 상태 저장 실패: {error}", flush=True)
