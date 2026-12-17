"""PC A 성능 모니터의 계산과 저장을 시뮬레이터 없이 검사한다.
가짜 Kit 이벤트로 FPS·RTF와 일시 정지·측정 종료를 확인한다.
네트워크 카운터 초기화, GPU 미지원, HTML 갱신과 누락값도 검사한다.
"""
import builtins
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import performance_monitor as monitor


def counters(sent, recv):
    return SimpleNamespace(bytes_sent=sent, bytes_recv=recv, dropout=1, dropin=2, errout=0, errin=0)


def probe(t, frame, sim):
    return dict(pid=42, mono=t, frame=frame, sim=sim, playing=True, epoch=1)


class MonitorTest(unittest.TestCase):
    def test_mbps(self):
        row = monitor.net_delta(counters(0, 0), counters(2_000_000, 500_000), 2)
        self.assertEqual(row["tx_mbps"], 8)
        self.assertEqual(row["rx_mbps"], 2)
        self.assertEqual(row["tx_drop"], 0)

    def test_counter_reset_or_missing(self):
        self.assertFalse(monitor.net_delta(counters(100, 50), counters(1, 200), 1))
        self.assertFalse(monitor.net_delta(None, counters(1, 200), 1))

    def test_gpu_missing(self):
        with patch("subprocess.check_output", side_effect=FileNotFoundError):
            self.assertEqual(monitor.gpu_stats("0"), {})

    def test_partial_gpu(self):
        with patch("subprocess.check_output", return_value="GPU, 65, 52, [N/A], 1100, 16303"):
            row = monitor.gpu_stats("0")
        self.assertNotIn("gpu_mhz", row)
        self.assertEqual(row["gpu_pct"], 65)

    def test_invalid_intervals(self):
        first = probe(3, 100, 1)
        for current in (first, None, probe(4, 102, 0), dict(probe(4, 120, 2), epoch=2)):
            self.assertNotIn("rtf", monitor.probe_delta(first, current))

    def test_stale_or_incomplete(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(monitor, "PROBE_DIR", Path(folder)):
            path = Path(folder) / "42.json"
            path.write_text(json.dumps(probe(5, 100, 1)))
            self.assertIsNone(monitor.probe_read(42, 7))
            path.write_text("{")
            self.assertIsNone(monitor.probe_read(42, 5))

    def test_kit_lifecycle(self):
        omni, simulation = Mock(), Mock()
        app = omni.kit.app.get_app.return_value
        timeline = omni.timeline.get_timeline_interface.return_value
        modules = {"omni": omni, "omni.kit": omni.kit, "omni.kit.app": omni.kit.app,
                   "omni.timeline": omni.timeline, "isaacsim.core.simulation_manager": simulation}
        script = Path(__file__).with_name("kit_probe.py")
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, modules), \
                patch.object(builtins, "_fire_digger_perf_probe", None, create=True), \
                patch("pathlib.Path", return_value=Path(tmp)), patch("builtins.print"):
            runpy.run_path(str(script))
            kit = builtins._fire_digger_perf_probe
            with patch.object(monitor, "PROBE_DIR", kit.path.parent):
                def sample(t, frame, sim, playing):
                    timeline.is_playing.return_value = playing
                    app.get_update_number.return_value = frame
                    simulation.SimulationManager.get_simulation_time.return_value = sim
                    with patch("time.monotonic", return_value=t):
                        kit.update(None)
                    return monitor.probe_read(os.getpid(), t)

                a = sample(1, 10, 0.5, True)
                b = sample(3, 40, 2, True)
                row = monitor.probe_delta(a, b)
                self.assertEqual((row["kit_fps"], row["rtf"]), (15, 0.75))
                c = sample(4, 90, 2, False)
                d = sample(5, 150, 2, False)
                self.assertNotIn("rtf", monitor.probe_delta(b, c))
                self.assertEqual(monitor.probe_delta(c, d), {"kit_fps": 60, "probe_state": "paused"})
                subscription = kit.subscription
                kit.stop()
                self.assertFalse(kit.path.exists())
                subscription.unsubscribe.assert_called_once()

    def test_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = monitor.Report(Path(tmp) / "report.html")
            for i in range(310):
                report.add(dict(time="2026-12-17", elapsed_s=i, interval_s=1,
                                probe_state="offline", cpu_pct=10, ram_total_gib=64))
            report.save(live=True)
            self.assertIn('http-equiv="refresh"', report.path.read_text())
            report.save(live=False)
            html = report.path.read_text()
            self.assertNotIn('http-equiv="refresh"', html)
            self.assertIn("표본 310개", html)
            self.assertIn("표본 없음", html)
            self.assertEqual(len(report.rows), 300)


if __name__ == "__main__":
    unittest.main()
