/* Spot 모니터의 선택된 실행과 학습 지표를 주기적으로 갱신한다.
   spot_monitor의 판정, 지표별 근거와 Canvas 차트를 표시한다.
   체크포인트 이름과 평가 보고서는 해당 실행 폴더에서 읽은 항목을 표시한다. */
"use strict";

const byId = id => document.getElementById(id);
const number = (value, digits = 0) => Number.isFinite(value)
  ? value.toLocaleString("ko-KR", { maximumFractionDigits: digits }) : "—";
const clock = new Intl.DateTimeFormat("ko-KR", {
  month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false,
});
const date = value => Number.isFinite(value) ? clock.format(new Date(value * 1000)) : "—";
const info = {
  initializing: ["초기화", "ok"],
  warmup: ["Critic 예열", "ok"],
  training: ["PPO 학습 중", "ok"],
  evaluating: ["자동 평가 중", "ok"],
  completed: ["완료", "ok"],
  interrupted: ["사용자 중단", "warn"],
  failed: ["오류로 종료", "error"],
  lost: ["프로세스 종료 확인", "warn"],
  recent: ["로그 갱신 중", "ok"],
  stale: ["완료 기록 없음", "warn"],
};
const chartDefinitions = [
  ["reward", "평균 보상", "", "#60dbba"],
  ["outside", "맵 이탈 종료 지표", "", "#f5ad77"],
  ["velocity", "수평 속도 추종 오차 지표", "", "#78c5e6"],
  ["yaw", "회전 속도 추종 오차 지표", "", "#e4a7dc"],
  ["length", "평균 에피소드 길이", "스텝", "#cfbf76"],
  ["slope", "스폰 경사 상한", "°", "#a7c4ff"],
];
const assessmentMetrics = [
  ["outside", "맵 이탈", "줄면 경계 이탈이 줄고 있습니다."],
  ["velocity", "수평 속도 오차", "줄면 이동 명령에 더 가깝게 따라갑니다."],
  ["yaw", "회전 속도 오차", "줄면 회전 명령에 더 가깝게 따라갑니다."],
  ["length", "에피소드 길이", "길어지면 평균 종료가 늦어집니다. 버틴 동안의 주행은 추종 오차로 확인합니다."],
  ["reward", "평균 보상", "학습 목표의 점수입니다. 에피소드가 길어져도 오를 수 있습니다."],
];
const assessmentStates = {
  improving: ["개선", "ok"],
  mixed: ["혼재", "warn"],
  worsening: ["악화", "error"],
  steady: ["뚜렷한 변화 없음", ""],
  pending: ["판단 보류", ""],
  invalid: ["로그 이상", "error"],
};
const assessmentDirections = {
  improving: ["개선", "ok"],
  worsening: ["악화", "error"],
  steady: ["유사", ""],
  missing: ["기록 부족", ""],
  invalid: ["비유한 값", "error"],
};

let selected = null;
let current = null;
let range = "all";
let runListKey = "";
let request = null;

function duration(seconds) {
  if (!Number.isFinite(seconds)) return "—";
  const minutes = Math.floor(seconds / 60);
  if (minutes < 1) return `${Math.ceil(seconds)}초`;
  const hours = Math.floor(minutes / 60);
  if (hours > 0) return `${hours}시간 ${minutes % 60}분`;
  return `${minutes}분 ${Math.floor(seconds % 60)}초`;
}

function select(name) {
  selected = name;
  byId("follow").setAttribute("aria-pressed", String(name === null));
  refresh(true);
}

function renderRuns(runs, currentName) {
  const key = JSON.stringify(runs);
  const list = byId("runs");
  if (key !== runListKey) {
    runListKey = key;
    list.replaceChildren(...runs.map(run => {
      const button = document.createElement("button");
      const name = document.createElement("span");
      button.type = "button";
      button.className = "run";
      button.dataset.name = run.name;
      button.dataset.active = run.active;
      name.textContent = run.name;
      button.append(document.createElement("i"), name);
      button.addEventListener("click", () => select(run.name));
      return button;
    }));
  }
  for (const button of list.children) {
    button.setAttribute("aria-pressed", String(button.dataset.name === currentName));
  }
}

function checkpointRow(item) {
  const row = document.createElement("div");
  row.className = "checkpoint";
  const filename = document.createElement("code");
  filename.textContent = item.name;
  const iteration = document.createElement("span");
  iteration.textContent = `누적 ${number(item.iteration)}회`;
  row.append(filename, iteration);
  return row;
}

function renderAssessment(trend, reportUrl) {
  const report = byId("assessment-report");
  report.hidden = !reportUrl;
  if (reportUrl) report.href = reportUrl;
  if (!trend) {
    byId("assessment-window").textContent = "";
    byId("assessment-state").textContent = "판단 보류";
    byId("assessment-state").dataset.tone = "";
    byId("assessment-data").hidden = true;
    byId("assessment-summary").textContent = "모니터를 다시 시작하면 학습 추세를 볼 수 있습니다.";
    return;
  }
  const [label, tone] = assessmentStates[trend.state];
  const badge = byId("assessment-state");
  if (badge.textContent !== label) badge.textContent = label;
  badge.dataset.tone = tone;
  const windowLabel = ([from, to]) => `${number(from)}–${number(to)}회`;
  byId("assessment-window").textContent = trend.windows
    ? `같은 커리큘럼 · ${windowLabel(trend.windows[0])} → ${windowLabel(trend.windows[1])}`
    : `같은 커리큘럼에서 직전 ${trend.window}회와 최근 ${trend.window}회 비교`;
  byId("assessment-data").hidden = !trend.windows;

  const pending = {
    waiting: "반복 로그가 들어오면 추세를 표시합니다.",
    warmup: "Critic 예열 중입니다. PPO 학습 지표가 쌓이면 판단합니다.",
    curriculum: "현재 반복의 커리큘럼 기록을 기다리고 있습니다.",
    short: `같은 커리큘럼의 연속 PPO 기록이 ${number(trend.available)} / ${2 * trend.window}회입니다. 표본을 더 모은 뒤 판단합니다.`,
    missing: "맵 이탈이나 추종 오차 기록이 두 구간에 모두 있어야 종합 판단을 할 수 있습니다.",
    invalid: "비유한 값(NaN 또는 Inf)이 기록됐습니다. 해당 지표와 학습 로그를 확인하세요.",
  };
  const main = assessmentMetrics.slice(0, 3);
  const names = state => main.filter(([key]) => trend.rows[key]?.state === state).map(([, name]) => name).join("·");
  const improvements = names("improving");
  const regressions = names("worsening");
  const observations = [];
  if (improvements) observations.push(`${improvements}가 개선됐습니다.`);
  if (regressions) observations.push(`${regressions}가 악화됐습니다.`);
  if (trend.rows.length?.state === "worsening") observations.push("에피소드가 짧아졌습니다.");
  if (trend.rows.reward?.state === "improving" && (regressions || trend.state === "steady")) {
    observations.push("평균 보상은 올랐습니다.");
  }
  const next = trend.rows.outside?.state === "worsening" ? "평가 보고서에서 이탈이 늘어난 명령을 확인하세요."
    : regressions ? "고정 명령 평가에서 해당 오차가 커진 명령을 확인하세요."
    : trend.rows.length?.state === "worsening" ? "에피소드가 일찍 끝난 원인을 확인하세요."
    : improvements ? "고정 명령 평가의 주행 성공률과 함께 판단하세요."
    : "맵 이탈과 추종 오차의 변화가 작습니다. 다음 구간을 더 관찰하세요.";
  byId("assessment-summary").textContent = pending[trend.reason] ?? [...observations, next].join(" ");
  byId("assessment-rows").replaceChildren(...(trend.windows ? assessmentMetrics.map(([key, name, hint]) => {
    const row = trend.rows[key];
    const tr = document.createElement("tr");
    const metric = document.createElement("th");
    metric.scope = "row";
    metric.textContent = name;
    const values = [row.before, row.after].map(value => {
      const cell = document.createElement("td");
      const asPercent = key === "outside" && Number.isFinite(value);
      cell.textContent = asPercent ? `${number(100 * value, 1)}%`
        : key === "length" && Number.isFinite(value) ? `${number(value, 1)} 스텝` : number(value, 3);
      return cell;
    });
    const reading = document.createElement("td");
    const direction = document.createElement("span");
    direction.className = "assessment-direction";
    const [change, changeTone] = assessmentDirections[row.state];
    direction.dataset.tone = changeTone;
    const auxiliary = key === "reward" || key === "length";
    direction.textContent = auxiliary && change === "개선" ? (key === "reward" ? "상승" : "길어짐")
      : auxiliary && change === "악화" ? (key === "reward" ? "하락" : "짧아짐") : change;
    reading.append(direction, document.createTextNode(hint));
    tr.append(metric, ...values, reading);
    return tr;
  }) : []));
}

function renderRun(run) {
  byId("empty").hidden = true;
  byId("dashboard").hidden = false;
  byId("run-name").textContent = run.name;
  byId("run-name").title = run.path;
  const [label, tone] = info[run.phase] || ["상태 확인 중", ""];
  byId("phase").textContent = label;
  byId("phase").dataset.tone = tone;

  const progress = run.iterations > 0 && Number.isFinite(run.done)
    ? Math.min(100, 100 * run.done / run.iterations) : null;
  const digits = progress > 0 && progress < 100 ? 1 : 0;
  const displayed = progress === null || progress === 100 ? progress : Math.min(99.9, Math.round(progress * 10) / 10);
  byId("progress-value").textContent = progress === null ? "—" : `${number(displayed, digits)}%`;
  byId("progress").value = progress ?? 0;
  byId("progress").setAttribute("aria-valuetext", progress === null ? "진행률 확인 안 함" : `${displayed.toFixed(digits)}%`);
  byId("iterations").textContent = run.iterations > 0 && run.done !== null
    ? `${number(run.done)} / ${number(run.iterations)}회` : `누적 ${number(run.completed)}회`;
  const details = [];
  if (run.start > 0) details.push(`${run.resume ?? number(run.start) + "회"}에서 재개 · 누적 ${number(run.completed)}회`);
  if (run.warmup > 0) details.push(`Critic 예열 ${number(Math.min(run.warmup, run.done ?? 0))} / ${number(run.warmup)}회`);
  byId("iteration-info").textContent = details.join(" · ");
  byId("saved-at").textContent = run.last_event === null ? "반복 로그 대기" : `마지막 반복 ${date(run.last_event)}`;
  byId("eta").textContent = run.eta === null && ["training", "warmup"].includes(run.phase) && !run.delayed
    ? "계산 중" : duration(run.eta);
  byId("environments").textContent = number(run.num_envs);
  byId("seed").textContent = number(run.seed);
  byId("started").textContent = date(run.started_at);
  const message = run.error || (run.delayed ? "60초 동안 새 반복 로그를 받지 못했습니다." : "");
  byId("run-message").hidden = !message;
  byId("run-message").textContent = message;
  for (const [key, precision] of [["reward", 3], ["length", 1], ["fps", 0], ["slope", 1]]) {
    byId(`metric-${key}`).textContent = number(run.metrics[key], precision);
  }
  renderAssessment(run.trend, run.report);
  const report = byId("report");
  report.hidden = !run.report;
  if (run.report) report.href = run.report;
  byId("checkpoint-count").textContent = `저장된 모델 ${number(run.checkpoints.length)}개`;
  byId("checkpoints").replaceChildren(...run.checkpoints.slice(0, 4).map(checkpointRow));
  byId("older-checkpoints").hidden = run.checkpoints.length <= 4;
  byId("older-list").replaceChildren(...run.checkpoints.slice(4).map(checkpointRow));
}

class Chart {
  constructor([key, title, unit, color]) {
    this.key = key;
    this.unit = unit;
    this.color = color;
    this.cursor = null;
    const article = document.createElement("article");
    article.className = "chart panel";
    article.style.setProperty("--chart-color", color);
    const header = document.createElement("header");
    const heading = document.createElement("h3");
    heading.append(document.createElement("i"), document.createTextNode(title));
    this.readout = document.createElement("span");
    header.append(heading, this.readout);
    this.canvas = document.createElement("canvas");
    this.canvas.tabIndex = 0;
    this.canvas.setAttribute("aria-label", title);
    article.append(header, this.canvas);
    byId("charts").append(article);
    this.canvas.addEventListener("pointermove", event => this.move(event.offsetX));
    this.canvas.addEventListener("pointerdown", event => this.move(event.offsetX));
    this.canvas.addEventListener("pointerleave", () => this.clear());
    this.canvas.addEventListener("blur", () => this.clear());
    this.canvas.addEventListener("keydown", event => {
      if (!["ArrowLeft", "ArrowRight", "Escape"].includes(event.key)) return;
      if (!this.points?.length) return;
      event.preventDefault();
      if (event.key === "Escape") return this.clear();
      const direction = event.key === "ArrowLeft" ? -1 : 1;
      const index = this.points.findIndex(point => point[0] === this.cursor);
      const next = Math.max(0, Math.min(this.points.length - 1, index < 0 ? this.points.length - 1 : index + direction));
      if (this.points[next]) this.cursor = this.points[next][0];
      this.draw();
    });
    new ResizeObserver(() => this.draw()).observe(this.canvas);
  }

  update(run) {
    if (this.runName !== run.name) this.cursor = null;
    this.runName = run.name;
    this.last = Math.max(run.completed, 1);
    this.first = (run.start ?? 0) + 1;
    if (range !== "all") this.first = Math.max(this.first, this.last - Number(range) + 1);
    this.points = (run.series[this.key] ?? []).filter(([step]) => step >= this.first && step <= this.last);
    this.draw();
  }

  clear() {
    this.cursor = null;
    this.draw();
  }

  move(offset) {
    const points = this.points?.filter(point => point[1] !== null);
    if (!points?.length || !this.plot) return;
    const { left, width } = this.plot;
    const step = this.first + (offset - left) / width * (this.last - this.first);
    const nearest = points.reduce((best, point) => Math.abs(point[0] - step) < Math.abs(best[0] - step) ? point : best);
    this.cursor = nearest[0];
    this.draw();
  }

  draw() {
    const element = this.canvas;
    const width = element.clientWidth;
    const height = element.clientHeight;
    if (!width || !height || !this.points) return;
    const ratio = window.devicePixelRatio || 1;
    element.width = Math.round(width * ratio);
    element.height = Math.round(height * ratio);
    const ctx = element.getContext("2d");
    ctx.scale(ratio, ratio);
    ctx.font = "10px ui-monospace, monospace";
    const values = this.points.filter(point => point[1] !== null).map(point => point[1]);
    this.readout.textContent = "—";
    if (!values.length) {
      ctx.fillStyle = "#a1b0b6";
      ctx.textAlign = "center";
      ctx.fillText("표시할 기록 없음", width / 2, height / 2);
      return;
    }
    const min = Math.min(...values);
    const max = Math.max(...values);
    const padding = min === max ? Math.max(0.01, Math.abs(min) * .07) : (max - min) * .08;
    const low = min >= 0 ? Math.max(0, min - padding) : min - padding;
    const high = max + padding;
    const left = 48;
    const right = width - 13;
    const top = 11;
    const bottom = height - 23;
    this.plot = { left, width: right - left };
    const x = step => left + (step - this.first) / Math.max(1, this.last - this.first) * (right - left);
    const y = value => bottom - (value - low) / (high - low) * (bottom - top);
    ctx.textAlign = "right";
    for (let i = 0; i <= 3; i++) {
      const value = low + i * (high - low) / 3;
      const row = y(value);
      ctx.strokeStyle = "#2c393e";
      ctx.beginPath();
      ctx.moveTo(left, row);
      ctx.lineTo(right, row);
      ctx.stroke();
      ctx.fillStyle = "#a1b0b6";
      ctx.fillText(number(value, 3), left - 6, row + 3);
    }
    ctx.textAlign = "center";
    const divisions = Math.min(4, this.last - this.first);
    for (let i = 0; i <= divisions; i++) {
      const step = this.first + Math.round((this.last - this.first) * i / Math.max(1, divisions));
      ctx.fillText(number(step), Math.min(width - 20, x(step)), height - 6);
    }
    ctx.strokeStyle = this.color;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    let connected = false;
    for (const [step, value] of this.points) {
      if (value === null) {
        connected = false;
        continue;
      }
      if (connected) ctx.lineTo(x(step), y(value));
      else ctx.moveTo(x(step), y(value));
      connected = true;
    }
    ctx.stroke();
    const marker = this.points.find(point => point[0] === this.cursor) ?? this.points.at(-1);
    if (marker[1] !== null) {
      ctx.fillStyle = this.color;
      ctx.beginPath();
      ctx.arc(x(marker[0]), y(marker[1]), 3, 0, 2 * Math.PI);
      ctx.fill();
    }
    const shown = this.cursor === marker[0] ? `${number(marker[0])}회 · ` : "";
    this.readout.textContent = shown + number(marker[1], 3) + (this.unit && marker[1] !== null ? ` ${this.unit}` : "");
  }
}

const charts = chartDefinitions.map(config => new Chart(config));

function connection(state, label) {
  byId("connection").dataset.state = state;
  const text = byId("connection").lastElementChild;
  if (text.textContent !== label) text.textContent = label;
}

async function refresh(manual = false) {
  if (request && !manual) return;
  if (request) request.abort();
  const controller = new AbortController();
  request = controller;
  const timeout = setTimeout(() => controller.abort(), 12000);
  const query = selected === null ? "" : `?${new URLSearchParams({ run: selected })}`;
  try {
    const response = await fetch(`/api/snapshot${query}`, { signal: controller.signal, cache: "no-store" });
    if (!response.ok) throw new Error(String(response.status));
    const data = await response.json();
    if (controller !== request) return;
    connection("ready", "3초마다 갱신");
    byId("root").textContent = data.root;
    renderRuns(data.runs, data.run?.name);
    current = data.run;
    if (current) {
      renderRun(current);
      for (const chart of charts) chart.update(current);
    } else {
      byId("dashboard").hidden = true;
      byId("empty").hidden = false;
      byId("empty-title").textContent = "아직 학습 실행이 없습니다";
      byId("empty-message").textContent = `${data.root}에 첫 학습 로그가 생기면 자동으로 표시됩니다.`;
    }
  } catch {
    if (controller !== request) return;
    connection("error", "연결 끊김 · 재시도 중");
    if (!current) {
      byId("empty-title").textContent = "로그에 연결하는 중";
      byId("empty-message").textContent = "모니터 서버에 다시 연결을 시도합니다.";
    }
  } finally {
    clearTimeout(timeout);
    if (controller === request) request = null;
  }
}

byId("follow").addEventListener("click", () => select(null));
for (const button of byId("ranges").children) {
  button.addEventListener("click", () => {
    range = button.dataset.range;
    for (const other of byId("ranges").children) other.setAttribute("aria-pressed", String(other === button));
    if (current) for (const chart of charts) chart.update(current);
  });
}
refresh();
setInterval(refresh, 3000);
