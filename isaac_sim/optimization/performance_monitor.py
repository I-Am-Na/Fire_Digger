"""PC A의 CPU·메모리·NVIDIA GPU·유선망 통계를 1초 간격으로 수집한다.
psutil과 nvidia-smi를 사용하고, 선택적으로 kit_probe.py의 로컬 표본을 읽는다.
선택 실행하는 performance_dashboard와 함께 ROS 2 연결 없이 구간 CSV와 HTML 보고서를 저장한다.
"""
import argparse
import csv
import json
import math
import os
import signal
import subprocess
import time
from datetime import datetime
from pathlib import Path

import psutil

from performance_report import Report

DEFAULT_ROOT = Path.home() / "Documents/Fire_Digger_공유/성능분석"
PROBE_DIR = Path("/dev/shm") / f"fire_digger_perf_{os.getuid()}"
GPU_FIELDS = ("gpu_pct", "gpu_c", "gpu_mhz", "vram_mib", "vram_total_mib")
NET_FIELDS = ("tx_mbps", "rx_mbps", "tx_drop", "rx_drop", "tx_err", "rx_err")
FIELDS = ("time", "elapsed_s", "interval_s", "kit_pid", "kit_cpu_pct", "kit_rss_gib",
          "kit_fps", "rtf", "probe_state", "cpu_pct", "peak_core_pct", "ram_gib",
          "ram_total_gib", "gpu_name", *GPU_FIELDS, "interface", *NET_FIELDS)


def gpu_stats(index):
    if index == "off":
        return {}
    query = "name,utilization.gpu,temperature.gpu,clocks.current.graphics,memory.used,memory.total"
    try:
        line = subprocess.check_output(
            ["nvidia-smi", "-i", index, "--query-gpu=" + query, "--format=csv,noheader,nounits"],
            timeout=0.8, stderr=subprocess.DEVNULL, text=True)
        name, *values = next(csv.reader([line.strip()], skipinitialspace=True))
        if len(values) != len(GPU_FIELDS):
            return {}
    except (OSError, subprocess.SubprocessError, StopIteration, ValueError, csv.Error):
        return {}
    return {"gpu_name": name, **{k: int(v) for k, v in zip(GPU_FIELDS, values) if v.isdecimal()}}


def wired_interface():
    # 가상 인터페이스나 무선망을 유선망으로 오인하지 않도록 자동 선택을 제한한다.
    ports = [name for name, stat in psutil.net_if_stats().items()
             if stat.isup and name.startswith(("eth", "en"))
             and (Path("/sys/class/net") / name / "device").exists()]
    return ports[0] if len(ports) == 1 else None


def net_delta(before, after, seconds):
    if before is None or after is None or seconds <= 0:
        return {}
    fields = ("bytes_sent", "bytes_recv", "dropout", "dropin", "errout", "errin")
    delta = [getattr(after, f) - getattr(before, f) for f in fields]
    if min(delta) < 0:
        return {}
    delta[:2] = [round(d * 8 / seconds / 1e6, 4) for d in delta[:2]]
    return dict(zip(NET_FIELDS, delta))


def probe_read(pid, now):
    if not pid:
        return None
    try:
        data = json.loads((PROBE_DIR / f"{pid}.json").read_text())
        keys = ("mono", "frame", "sim", "epoch")
        if (data["pid"] == pid and isinstance(data["playing"], bool)
                and all(math.isfinite(data[k]) for k in keys)
                and -0.1 <= now - data["mono"] <= 1.5):
            return data
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        pass
    return None


def probe_delta(old, new):
    if not new:
        return {"probe_state": "offline"}
    if not old or old["pid"] != new["pid"] or old["epoch"] != new["epoch"]:
        return {"probe_state": "waiting"}
    dt = new["mono"] - old["mono"]
    frames = new["frame"] - old["frame"]
    if dt <= 0 or frames < 0:
        return {"probe_state": "waiting"}
    row = {"kit_fps": round(frames / dt, 2), "probe_state": "paused"}
    if new["playing"] and old["playing"]:
        elapsed = new["sim"] - old["sim"]
        if elapsed < 0:
            return {"probe_state": "waiting"}
        row.update(rtf=round(elapsed / dt, 4), probe_state="playing")
    return row


def find_kit(pid):
    if pid:
        return psutil.Process(pid)
    # 실행 파일 이름이 kit가 아닌 경우에도 현재 동작 중인 측정 스크립트를 우선한다.
    now = time.monotonic()
    live = [int(p.stem) for p in PROBE_DIR.glob("*.json") if p.stem.isdecimal()
            and probe_read(int(p.stem), now) and psutil.pid_exists(int(p.stem))]
    if len(live) == 1:
        return psutil.Process(live[0])
    matches = [p for p in psutil.process_iter(["name"]) if p.info["name"] == "kit"]
    return matches[0] if len(matches) == 1 else None


class Sampler:
    def __init__(self, interface, gpu, pid):
        self.interface, self.gpu, self.pid = interface, gpu, pid
        self.process = None
        self.net = self.probe = None
        self.start = self.last = time.monotonic()
        self.sample(prime=True)

    def kit_stats(self, now):
        try:
            if not self.process or not self.process.is_running():
                self.process = find_kit(self.pid)
                self.probe = None
                if not self.process:
                    return {"probe_state": "offline"}
                self.process.cpu_percent()
                cpu = None
            else:
                cpu = self.process.cpu_percent()
            pid = self.process.pid
            rss = self.process.memory_info().rss
            current = probe_read(pid, now)
            data = probe_delta(self.probe, current)
            self.probe = current
            return dict(data, kit_pid=pid, kit_cpu_pct=cpu, kit_rss_gib=round(rss / 2**30, 3))
        except psutil.Error:
            self.process = self.probe = None
            return {"probe_state": "offline"}

    def sample(self, prime=False):
        now = time.monotonic()
        interval = now - self.last
        self.last = now
        cores = psutil.cpu_percent(percpu=True)
        memory = psutil.virtual_memory()
        counters = psutil.net_io_counters(pernic=True, nowrap=False).get(self.interface)
        row = dict(time=datetime.now().astimezone().isoformat(timespec="milliseconds"),
                   elapsed_s=round(now - self.start, 3), interval_s=round(interval, 3),
                   interface=self.interface, cpu_pct=psutil.cpu_percent(),
                   peak_core_pct=max(cores, default=None),
                   ram_gib=round((memory.total - memory.available) / 2**30, 3),
                   ram_total_gib=round(memory.total / 2**30, 3))
        row.update({f"cpu{i}_pct": pct for i, pct in enumerate(cores)})
        row.update(net_delta(self.net, counters, interval))
        self.net = counters
        row.update(self.kit_stats(now))
        if not prime:
            row.update(gpu_stats(self.gpu))
        return row


class Recording:
    """터미널과 대시보드가 표본과 구간을 같은 순서로 기록한다."""

    def __init__(self, root):
        self.folder = root / datetime.now().strftime("%Y-%m-%d_%H%M%S_%f")
        self.folder.mkdir(mode=0o700, parents=True, exist_ok=False)
        self.report = Report(self.folder / "report.html")
        self.stream = (self.folder / "samples.csv").open("x", encoding="utf-8", newline="")
        columns = [*FIELDS, *(f"cpu{i}_pct" for i in range(psutil.cpu_count() or 1)),
                   "segment_id", "segment_type", "segment_name"]
        self.writer = csv.DictWriter(self.stream, fieldnames=columns, extrasaction="ignore")
        self.writer.writeheader()
        self.stream.flush()

    def append(self, row):
        self.report.add(row)
        self.writer.writerow(row)
        self.stream.flush()

    def close(self):
        self.stream.close()
        self.report.sections.mark()
        if self.report.count:
            self.report.save(live=False)


def record(args):
    recording = Recording(args.output)
    folder, report = recording.folder, recording.report
    print(f"실시간 보고서  {report.path.resolve().as_uri()}", flush=True)
    print(f"CSV  {folder / 'samples.csv'}")
    print(f"인터페이스  {args.interface or '미선택 (--interface로 지정)'}    GPU  {args.gpu}")
    print("종료  Ctrl+C    누락  -    FPS·RTF는 선택한 Kit 측정 스크립트가 필요합니다.")
    sampler = Sampler(args.interface, args.gpu, args.pid)
    stop = False

    def request_stop(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    try:
        deadline = sampler.start + 1
        while not stop:
            time.sleep(max(0, deadline - time.monotonic()))
            if stop:
                break
            row = sampler.sample()
            recording.append(row)
            if report.count == 1 or report.count % 5 == 0:
                report.save(live=True)
            metrics = (("FPS", "kit_fps"), ("RTF", "rtf"), ("CPU%", "cpu_pct"),
                       ("GPU%", "gpu_pct"), ("°C", "gpu_c"), ("VRAM MiB", "vram_mib"),
                       ("RAM GiB", "ram_gib"), ("TX Mb/s", "tx_mbps"), ("RX Mb/s", "rx_mbps"))
            print(f"{row['elapsed_s']:7.1f}s  " + "  ".join(
                f"{title} {row.get(key, '-')}" for title, key in metrics), flush=True)
            if args.duration and row["elapsed_s"] >= args.duration:
                break
            deadline = max(deadline + 1, sampler.last + 0.95)
    finally:
        recording.close()
    print(f"측정 종료 · {report.count}개 표본 · {folder}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dashboard", action="store_true", help="구간을 기록하는 PC A 로컬 창 열기")
    parser.add_argument("--interface", help="측정할 장치 이름 (기본은 활성 유선망 1개)")
    parser.add_argument("--gpu", default="0", help="NVIDIA GPU 번호 또는 off")
    parser.add_argument("--pid", type=int, help="Kit PID (기본은 단일 kit 프로세스 자동 탐색)")
    parser.add_argument("--duration", type=int, default=0, help="측정 초 (기본 0은 Ctrl+C까지)")
    parser.add_argument("--output", type=Path, default=DEFAULT_ROOT, help="결과 상위 폴더")
    args = parser.parse_args()
    if args.duration < 0 or (args.pid is not None and args.pid <= 0):
        parser.error("측정 시간은 0 이상, PID는 1 이상이어야 합니다.")
    if args.gpu != "off" and not args.gpu.isdecimal():
        parser.error("--gpu에는 GPU 번호 또는 off를 입력하세요.")
    if args.interface and args.interface not in psutil.net_if_stats():
        parser.error("해당 네트워크 장치가 없습니다.")
    args.interface = args.interface or wired_interface()
    if args.dashboard:
        from performance_dashboard import run
        run(args, Sampler, Recording)
    else:
        record(args)


if __name__ == "__main__":
    main()
