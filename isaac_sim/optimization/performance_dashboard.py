"""PC A 성능·기능·동작·통신을 로컬 Tk 창에서 확인한다.
performance_monitor의 수집기를 사용하고 구간 선택은 CSV의 표본 분류에만 반영한다.
통신 탭의 입력은 측정을 멈춘 뒤 사용자가 고른 저장 파일로 제한한다.
"""
import csv
import sqlite3
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from performance_analysis import (LABELS, SEGMENT_COLUMNS, SEGMENT_NOTE, STAGES, TOPIC_COLUMNS,
                                  TOPIC_NOTE, read_topics)
from performance_report import COUNTERS

BG, PANEL, TEXT, MUTED = "#101820", "#1b2936", "#f2f7fb", "#adbfcd"
MINT, BLUE, GOLD = "#79e2bd", "#82caff", "#ffcb80"
PLOTS = (("kit_fps", "Kit 업데이트", "FPS", MINT), ("rtf", "실시간 계수", "RTF", MINT),
         ("cpu_pct", "전체 CPU", "%", BLUE), ("peak_core_pct", "가장 바쁜 코어", "%", BLUE),
         ("gpu_pct", "GPU 사용률", "%", GOLD), ("vram_mib", "VRAM", "MiB", GOLD),
         ("tx_mbps", "장치 송신", "Mbps", MINT), ("rx_mbps", "장치 수신", "Mbps", BLUE))


def label(parent, text="", size=11, color=MUTED):
    return tk.Label(parent, text=text, font=("sans", size), bg=BG, fg=color, anchor="w")


def button(parent, text, command):
    control = ttk.Button(parent, text=text, command=command)
    control.pack(side="left", padx=(0, 8))
    return control


def make_table(parent, columns):
    box = tk.Frame(parent, bg=BG)
    box.pack(fill="both", expand=True, pady=12)
    box.columnconfigure(0, weight=1)
    box.rowconfigure(0, weight=1)
    view = ttk.Treeview(box, show="headings", columns=columns)
    for i, key in enumerate(columns):
        view.heading(key, text=key)
        width = (230 if columns == TOPIC_COLUMNS else 152) if i == 0 else max(76, len(key) * 13)
        view.column(key, width=width, minwidth=width, anchor="w" if i == 0 else "e")
    vert = ttk.Scrollbar(box, orient="vertical", command=view.yview)
    horiz = ttk.Scrollbar(box, orient="horizontal", command=view.xview)
    view.configure(yscrollcommand=vert.set, xscrollcommand=horiz.set)
    view.grid(row=0, column=0, sticky="nsew")
    vert.grid(row=0, column=1, sticky="ns")
    horiz.grid(row=1, column=0, sticky="ew")
    return view


def fill(view, rows):
    for item in view.get_children():
        view.delete(item)
    for row in rows:
        view.insert("", "end", values=row)


def draw(canvas, spec, rows):
    key, title, unit, color = spec
    canvas.delete("all")
    width, height = canvas.winfo_width(), canvas.winfo_height()
    value = rows[-1].get(key) if rows else None
    canvas.create_text(14, 19, text=title, anchor="w", fill=TEXT, font=("sans", 11))
    number = "—" if value is None else f"{value:,.3f}".rstrip("0").rstrip(".")
    canvas.create_text(width - 14, 19, text=f"{number} {unit}", anchor="e",
                       fill=color, font=("sans", 12, "bold"))
    values = [r[key] for r in rows if r.get(key) is not None]
    if not values:
        canvas.create_text(width / 2, height * 0.62, text="표본 없음", fill=MUTED)
        return
    bottom = height - 28
    top = 100 if unit == "%" else max(values) or 1
    for y in (40, (bottom + 40) / 2, bottom):
        canvas.create_line(14, y, width - 14, y, fill="#304558")
    duration = max(1, rows[-1]["elapsed_s"] - rows[0]["elapsed_s"])
    last = None
    for row in rows:
        v = row.get(key)
        if v is None:
            last = None
            continue
        x = 14 + (width - 28) * (row["elapsed_s"] - rows[0]["elapsed_s"]) / duration
        y = bottom - (bottom - 40) * v / top
        if last and row["interval_s"] < 2:
            canvas.create_line(*last, x, y, fill=color, width=2)
        else:
            canvas.create_oval(x-1, y-1, x+1, y+1, fill=color, outline="")
        last = (x, y)
    canvas.create_text(14, height - 13, anchor="w", fill=MUTED,
                       text=f"최소 {min(values):.2f}   평균 {sum(values)/len(values):.2f}   최대 {max(values):.2f}")


class Dashboard:
    def __init__(self, root, args, sampler, recording):
        self.root, self.args = root, args
        self.make_sampler, self.make_recording = sampler, recording
        self.recording = self.job = None
        self.tables, self.plots = {}, {}
        root.title("Fire Digger · PC A 성능 분석")
        root.geometry("1240x805")
        root.minsize(930, 675)
        root.configure(bg=BG, padx=20, pady=16)
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(".", background=BG, foreground=TEXT, font=("sans", 10))
        for target in ("TButton", "TNotebook.Tab", "Treeview.Heading"):
            style.configure(target, background=PANEL, padding=(12, 8), borderwidth=0)
            style.map(target, foreground=[("disabled", "#748799"), ("selected", MINT)],
                      background=[("selected", "#274653"), ("active", "#365264")])
        style.configure("Treeview", background=PANEL, fieldbackground=PANEL, rowheight=34)
        style.configure("TNotebook", borderwidth=0)
        style.map("TCheckbutton", background=[("active", BG)])
        style.map("TCombobox", fieldbackground=[("readonly", PANEL)], foreground=[("readonly", TEXT)])
        bar = tk.Frame(root, bg=BG)
        bar.pack(fill="x")
        label(bar, "PC A  /  성능 분석", 17, TEXT).pack(side="left", padx=(0, 28))
        self.start_button = button(bar, "측정 시작", self.start)
        self.stop_button = button(bar, "측정 종료", self.stop)
        self.end_button = button(bar, "구간 종료", self.end_section)
        self.save_button = button(bar, "보고서 저장", self.save)
        self.status = label(root, "대기 중 · 새 측정은 별도 폴더에 저장됩니다.", 11, MINT)
        self.status.pack(fill="x", pady=10)
        self.path = tk.StringVar(value=str(args.output))
        tk.Entry(root, textvariable=self.path, state="readonly", readonlybackground=PANEL,
                 fg=MUTED, relief="flat").pack(side="bottom", fill="x", pady=(10, 0))
        tabs = ttk.Notebook(root)
        tabs.pack(fill="both", expand=True)
        self.sections = []
        for i, (key, title) in enumerate({"live": "실시간", **LABELS, "net": "통신"}.items(), 1):
            panel = tk.Frame(tabs, bg=BG, pady=8)
            tabs.add(panel, text=f"0{i}   {title}")
            if key in STAGES:
                self.section_panel(key, panel)
            elif key == "live":
                self.hardware = label(panel, "최근 60개 표본 · FPS와 RTF는 선택 측정입니다.")
                self.hardware.pack(fill="x", pady=5)
                self.plot_panel(panel, PLOTS[:6])
            else:
                self.network_panel(panel)
        self.controls()
        root.protocol("WM_DELETE_WINDOW", self.close)

    def controls(self):
        running = self.job is not None
        for control in (self.stop_button, self.end_button, *self.sections):
            control.configure(state="normal" if running else "disabled")
        for control in (self.start_button, self.load_button, self.clock_button):
            control.configure(state="disabled" if running else "normal")
        can_save = not running and self.recording and self.recording.report.count
        self.save_button.configure(state="normal" if can_save else "disabled")

    def plot_panel(self, panel, plots):
        box = tk.Frame(panel, bg=BG)
        box.pack(fill="both", expand=True)
        box.columnconfigure((0, 1), weight=1, uniform="plot")
        for i, spec in enumerate(plots):
            box.rowconfigure(i // 2, weight=1, uniform="chart")
            canvas = tk.Canvas(box, width=1, height=110, bg=PANEL, highlightthickness=0)
            canvas.grid(row=i // 2, column=i % 2, sticky="nsew", padx=4, pady=4)
            self.plots[spec] = canvas
            for event in ("<Configure>", "<Map>"):
                canvas.bind(event, lambda _, c=canvas, s=spec: draw(c, s, self.recent()))

    def section_panel(self, key, panel):
        bar = tk.Frame(panel, bg=BG)
        bar.pack(fill="x", pady=10)
        choice = ttk.Combobox(bar, values=STAGES[key], state="readonly", width=25)
        choice.current(0)
        choice.pack(side="left", padx=(0, 10))
        self.sections.append(button(bar, "구간 기록", lambda: self.mark(key, choice.get())))
        label(bar, "선택한 이름으로 새 구간을 시작합니다. 이전 구간은 자동 종료됩니다.").pack(side="left")
        label(panel, SEGMENT_NOTE, 10).pack(fill="x")
        self.tables[key] = make_table(panel, SEGMENT_COLUMNS)

    def network_panel(self, panel):
        self.network = label(panel, "장치 전체 · ROS 2 연결 없음")
        self.network.pack(fill="x")
        self.plot_panel(panel, PLOTS[6:])
        bar = tk.Frame(panel, bg=BG)
        bar.pack(fill="x", pady=6)
        self.load_button = button(bar, "저장 기록 열기", self.load)
        self.same_clock = tk.BooleanVar(value=False)
        self.clock_button = ttk.Checkbutton(bar, text="CSV 송수신 시각이 같은 시계 기준임을 확인함",
                                           variable=self.same_clock)
        self.clock_button.pack(side="left")
        self.source = label(panel, "토픽 확인 안 함 · 측정 종료 후 로컬 CSV 또는 db3 사본을 열 수 있습니다.", 10, MINT)
        self.source.pack(fill="x")
        self.topics = make_table(panel, TOPIC_COLUMNS)
        label(panel, TOPIC_NOTE, 10).pack(fill="x")

    def recent(self):
        return list(self.recording.report.rows)[-60:] if self.recording else []

    def start(self):
        try:
            self.sampler = self.make_sampler(self.args.interface, self.args.gpu, self.args.pid)
            self.recording = self.make_recording(self.args.output)
        except OSError as exc:
            messagebox.showerror("측정 시작 실패", str(exc))
            return
        self.path.set(str(self.recording.folder))
        self.hardware.configure(text="첫 표본 대기 중")
        self.network.configure(text="장치 전체 · 첫 표본 대기 중")
        for spec, canvas in self.plots.items():
            draw(canvas, spec, [])
        self.source.configure(text="토픽 확인 안 함 · 측정 종료 후 저장 파일을 열 수 있습니다.")
        for view in (*self.tables.values(), self.topics):
            fill(view, [])
        self.job = self.root.after(1000, self.tick)
        self.controls()
        self.update_status()

    def update_status(self):
        report = self.recording.report
        sec = report.sections.current
        info = "구간 미지정"
        if sec:
            info = f"{LABELS[sec.kind]} · {sec.label} · {sec.count}개"
        state = "측정 중" if self.job else "측정 종료"
        self.status.configure(text=f"{state}   /   전체 {report.count}개   /   {info}")

    def mark(self, key, name):
        self.recording.report.sections.mark(key, name)
        self.update_status()

    def end_section(self):
        self.recording.report.sections.mark()
        self.update_status()

    def tick(self):
        try:
            row = self.sampler.sample()
            self.recording.append(row)
        except OSError as exc:
            self.stop()
            messagebox.showerror("측정 중단", str(exc))
            return
        report = self.recording.report
        recent = self.recent()
        for spec, canvas in self.plots.items():
            if canvas.winfo_ismapped():
                draw(canvas, spec, recent)
        self.hardware.configure(text=f"최근 60개   /   RAM {row['ram_gib']:.1f} GiB   /   "
                                f"GPU {row.get('gpu_c','—')} °C · {row.get('gpu_mhz','—')} MHz   /   "
                                f"Kit PID {row.get('kit_pid','—')} · CPU {row.get('kit_cpu_pct','—')}% · "
                                f"RSS {row.get('kit_rss_gib','—')} GiB")
        net = "   ".join(f"{title} {report.stats[k][1] if k in report.stats else '—'}" for k, title in COUNTERS)
        self.network.configure(text=f"{row.get('interface') or '미선택'} 장치 전체   /   {net}")
        if "segment_type" in row:
            kind = row["segment_type"]
            fill(self.tables[kind], report.sections.table(kind))
        self.update_status()
        if self.args.duration and row["elapsed_s"] >= self.args.duration:
            self.stop()
        else:
            delay = max(50, round(1000 * (self.sampler.last + 1 - time.monotonic())))
            self.job = self.root.after(delay, self.tick)

    def stop(self):
        if self.job is None:
            return
        self.root.after_cancel(self.job)
        self.job = None
        try:
            self.recording.close()
            if self.recording.report.count:
                self.path.set(str(self.recording.report.path))
        except OSError as exc:
            messagebox.showerror("저장 실패", str(exc))
        self.controls()
        self.update_status()

    def load(self):
        if self.job is not None:
            return
        filename = filedialog.askopenfilename(title="종료된 로컬 기록 선택", filetypes=[
            ("토픽 기록", "*.csv *.db3")])
        if not filename:
            return
        path = Path(filename)
        same = self.same_clock.get() and path.suffix.lower() == ".csv"
        self.same_clock.set(False)
        try:
            rows = read_topics(path, same)
        except (OSError, ValueError, sqlite3.Error, csv.Error) as exc:
            messagebox.showerror("기록을 열 수 없습니다", str(exc))
            return
        source = f"{path.name} · {len(rows)}개 토픽 · " + ("동일 시계 확인" if same else "지연 확인 안 함")
        self.source.configure(text=source)
        fill(self.topics, rows)
        if self.recording and self.recording.report.count:
            self.recording.report.topic_rows = rows
            self.recording.report.source = source
            self.status.configure(text="분석 완료 · 현재 보고서에 포함하려면 ‘보고서 저장’을 누르세요.")

    def save(self):
        try:
            self.recording.report.save(live=False)
            self.path.set(str(self.recording.report.path))
            self.status.configure(text="보고서 저장 완료 · 하단 경로를 복사해 브라우저에서 열 수 있습니다.")
        except OSError as exc:
            messagebox.showerror("보고서 저장 실패", str(exc))

    def close(self):
        self.stop()
        self.root.destroy()


def run(args, sampler, recording):
    root = tk.Tk()
    dashboard = Dashboard(root, args, sampler, recording)
    try:
        root.mainloop()
    finally:
        dashboard.stop()
