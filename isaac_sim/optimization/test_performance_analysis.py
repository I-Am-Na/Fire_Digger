"""구간 비교, 토픽 통계와 저장 파일 원본 보존을 모의 데이터로 시험한다.
로컬 임시 파일에서 CSV·SQLite 분석과 HTML 내보내기를 확인한다.
Tk 창, Isaac Sim, 네트워크 및 실제 ROS 2 노드 없이 실행한다.
"""
import csv
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from performance_analysis import UNKNOWN, Sections, read_topics
from performance_dashboard import Dashboard
from performance_monitor import Recording


def sample(t, fps=None):
    return dict(elapsed_s=t, time="2026-12-17", interval_s=1, kit_fps=fps, cpu_pct=25,
                ram_gib=12, ram_total_gib=64, probe_state="playing" if fps is not None else "offline")


class AnalysisTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def test_sections_and_export(self):
        session = Recording(self.folder)
        report = session.report
        sections = report.sections
        sections.mark("feature", "맵")
        session.append(sample(1, 99))
        session.append(sample(2, 20))
        session.append(sample(3))
        session.append(sample(4, 24))
        sections.mark("motion", "정지")
        session.append(sample(5, 80))
        session.append(sample(6, 15))
        sections.mark("feature", "연기 추가")
        session.append(sample(7, 18))
        session.append(sample(8, 17))
        sections.mark()
        session.append(sample(9, 99))
        report.source = "<test>"
        session.close()
        features = sections.table("feature")
        self.assertEqual(features[0][1:5], ("3.0", "2/3", "22.00", "20.00"))
        self.assertEqual(features[1][5:7], ("-5.00", "-5.00"))
        self.assertEqual(sections.table("motion")[0][5], "—")
        with (session.folder / "samples.csv").open() as source:
            self.assertEqual([r["segment_id"] for r in csv.DictReader(source)],
                             ["", "1", "1", "1", "", "2", "", "3", ""])
        html = report.path.read_text()
        self.assertEqual(html.count('type="radio"'), 4)
        self.assertIn("&lt;test&gt;", html)
        self.assertIn("-5.00", html)
        self.assertNotIn("<script", html)

    def test_empty_missing_and_repeated_sections(self):
        sections = Sections()
        for n in (0, 2, 3):
            sections.mark("motion", "회전")
            for i in range(n):
                sections.record(sample(i))
        table = sections.table("motion")
        self.assertEqual(len(table), 2)
        self.assertEqual(table[1][3:7], ("—",) * 4)

    def test_csv_timing_and_sequence(self):
        path = self.folder / "topics.csv"
        path.write_text("topic,received_ns,sent_ns,sequence\n"
                        "/a,100000000,99000000,100\n/b,8000000,,\n"
                        "/a,200000000,197000000,101\n/a,500000000,498000000,104\n")
        self.assertEqual(read_topics(path)[0][4:6], (UNKNOWN, UNKNOWN))
        a, b = read_topics(path, same_clock=True)
        self.assertEqual(a, ("/a", "3", "5.000", "300.000", "2.000", "3.000", "2"))
        self.assertEqual(b[2:], (UNKNOWN,) * 5)

    def test_unreliable_timestamps_or_sequence(self):
        path = self.folder / "bad.csv"
        path.write_text("topic,received_ns,sent_ns,sequence\n/a,100,101,4\n/a,50,50,2\n")
        self.assertEqual(read_topics(path, True)[0][2:], (UNKNOWN,) * 5)
        path.write_text("topic,received_ns\n/a,1.3\n")
        with self.assertRaises(ValueError):
            read_topics(path)
        path.write_text("time,elapsed_s\nt,3\n")
        with self.assertRaises(ValueError):
            read_topics(path)

    def test_db3_read_only(self):
        path = self.folder / "기록 #1.db3"
        db = sqlite3.connect(path)
        db.executescript("""
            CREATE TABLE topics (id INTEGER PRIMARY KEY, name TEXT);
            CREATE TABLE messages (id INTEGER PRIMARY KEY, topic_id INTEGER, timestamp INTEGER);
            INSERT INTO topics VALUES (42, '/odom');
            INSERT INTO messages VALUES (1,42,100), (2,42,50000100);
        """)
        db.close()
        original = path.read_bytes()
        with patch("socket.socket", side_effect=AssertionError("unexpected socket")), \
                patch("subprocess.Popen", side_effect=AssertionError("unexpected process")):
            self.assertEqual(read_topics(path)[0], ("/odom", "2", "20.000", "50.000",
                                                    UNKNOWN, UNKNOWN, UNKNOWN))
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(list(self.folder.iterdir()), [path])
        Path(str(path) + "-wal").touch()
        with self.assertRaises(ValueError):
            read_topics(path)

    def test_load_blocked_during_capture(self):
        dashboard = Mock(job="running")
        with patch("performance_dashboard.filedialog.askopenfilename") as picker:
            Dashboard.load(dashboard)
            picker.assert_not_called()

    def test_dashboard_without_window(self):
        with patch("performance_dashboard.tk") as tk, patch("performance_dashboard.ttk") as ttk:
            root = tk.Tk.return_value
            root.after.return_value = "timer"
            tk.Canvas.return_value.winfo_width.return_value = 400
            tk.Canvas.return_value.winfo_height.return_value = 140
            args = Mock(output=self.folder, duration=3)
            factory = Mock()
            factory.return_value.sample.side_effect = [sample(1), sample(2, 20), sample(3, 25)]
            factory.return_value.last = 1
            ui = Dashboard(root, args, factory, Recording)
            self.assertEqual(ttk.Notebook.return_value.add.call_count, 4)
            factory.assert_not_called()
            ui.start()
            ui.mark("motion", "후진 굴착")
            for _ in range(3):
                ui.tick()
            self.assertIsNone(ui.job)
            self.assertTrue(ui.recording.stream.closed)
            self.assertIn("22.50", ui.recording.report.path.read_text())


if __name__ == "__main__":
    unittest.main()
