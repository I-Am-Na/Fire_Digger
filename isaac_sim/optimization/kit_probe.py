"""Isaac Sim Script Editor에서 선택 실행하는 PC A 성능 측정 스크립트다.
Kit 업데이트 수와 SimulationManager 물리 시간을 로컬 공유 메모리 파일에 기록한다.
재실행하면 이전 측정만 해제하며 월드·ROS 그래프·재생 상태를 변경하지 않는다.
"""
import builtins
import json
import os
import time
from pathlib import Path

import omni.kit.app
import omni.timeline
from isaacsim.core.simulation_manager import SimulationManager


class KitProbe:
    def __init__(self):
        folder = Path("/dev/shm") / f"fire_digger_perf_{os.getuid()}"
        folder.mkdir(mode=0o700, exist_ok=True)
        if folder.is_symlink() or folder.stat().st_uid != os.getuid() or folder.stat().st_mode & 0o077:
            raise PermissionError(f"측정용 전용 폴더 권한을 확인하세요. {folder}")
        self.path = folder / f"{os.getpid()}.json"
        self.app = omni.kit.app.get_app()
        self.timeline = omni.timeline.get_timeline_interface()
        self.epoch = time.monotonic_ns()
        self.last = 0.0
        self.playing = None
        self.subscription = self.app.get_update_event_stream().create_subscription_to_pop(
            self.update, name="Fire Digger PC A monitor")

    def update(self, _event):
        try:
            now = time.monotonic()
            playing = self.timeline.is_playing()
            if self.playing != playing:
                self.playing = playing
                self.epoch += 1
            if now - self.last < 0.25:
                return
            self.last = now
            sample = dict(pid=os.getpid(), mono=now, frame=self.app.get_update_number(),
                          sim=SimulationManager.get_simulation_time() if playing else 0.0,
                          playing=playing, epoch=self.epoch)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(sample, allow_nan=False), encoding="utf-8")
            tmp.replace(self.path)
        except Exception as exc:
            print(f"[PC A] 측정 중단 · {exc}")
            self.stop()

    def stop(self):
        if self.subscription is not None:
            self.subscription.unsubscribe()
            self.subscription = None
            self.path.unlink(missing_ok=True)


previous = getattr(builtins, "_fire_digger_perf_probe", None)
if previous is not None:
    previous.stop()
builtins._fire_digger_perf_probe = KitProbe()
print(f"[PC A] Kit 측정 시작 · PID {os.getpid()} · 종료는 builtins._fire_digger_perf_probe.stop()")
