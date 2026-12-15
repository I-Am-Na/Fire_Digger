/* Isaac Lab·MuJoCo의 학습 및 평가 실행을 선택하고 두 실행의 결과를 비교한다.
   metrics.js의 정책 검정과 PPO 진단, 보상 분해, Canvas 차트, 기본 차트별 해석 안내와 커리큘럼 경계를 표시한다.
   TensorBoard 태그(Episode_Reward · Episode_Termination · Loss · Policy)는 한국어 이름으로 바꿔 그린다. */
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
const chartGuides = {
  reward: ["높을수록 좋음", "같은 보상 설정과 단계에서 비교하세요. 오래 버티기만 해도 보상이 오를 수 있습니다.", "에피소드 길이 · 고정 명령 평가 성공률"],
  outside: ["낮을수록 좋음", "이탈이 줄어도 먼저 넘어져 종료됐다면 개선으로 보기 어렵습니다.", "에피소드 길이 · 평가 접촉 종료율"],
  velocity: ["낮을수록 좋음", "이동 명령을 잘 따르는지 봅니다. 조기 종료가 늘었다면 고정 평가에서도 오차가 줄었는지 확인하세요.", "에피소드 길이 · 수평 오차"],
  yaw: ["낮을수록 좋음", "회전 명령에 가까워지는지 봅니다. 평균이 내려가도 한쪽 회전만 나빠질 수 있습니다.", "평가 보고서의 좌우 회전 오차"],
  length: ["높을수록 좋음", "에피소드가 길어지면 조기 종료가 줄었을 수 있습니다. 제자리에서 버티는지도 확인하세요.", "수평·회전 오차 · 평가 완주율"],
  slope: ["설정값", "상한이 올라가면 더 가파른 곳에서 시작할 수 있습니다. 단계 전환 뒤 같은 난이도에서 오차가 다시 안정되는지 보세요.", "경사별 성공률 · 맵 이탈"],
};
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

// Isaac Lab Spot 보상 항목. 실제 로그에 없는 항목은 그리지 않고, 목록에 없는 항목은 태그 이름 그대로 보여 준다.
const rewardLabels = {
  base_linear_velocity: ["이동 명령 따라가기", "몸통 이동 속도가 명령에 가까울수록 받습니다."],
  base_angular_velocity: ["회전 명령 따라가기", "몸통 회전 속도가 명령에 가까울수록 받습니다."],
  air_time: ["발 들고 걷기", "발을 알맞은 시간 동안 들었다 놓을수록 받습니다."],
  foot_clearance: ["발 높이 들기", "옮기는 발을 목표 높이까지 들수록 받습니다."],
  gait: ["대각 보행 리듬", "대각선 발끼리 함께 움직일수록 받습니다."],
  foot_slip: ["발 미끄러짐", "땅에 닿은 발이 미끄러지면 깎입니다."],
  base_orientation: ["몸통 기울기", "몸통이 기울면 깎입니다."],
  base_motion: ["몸통 흔들림", "몸통이 위아래·옆으로 흔들리면 깎입니다."],
  action_smoothness: ["동작 급변", "행동이 갑자기 바뀌면 깎입니다."],
  air_time_variance: ["발마다 리듬 차이", "네 발의 공중·접지 시간이 서로 다르면 깎입니다."],
  joint_torques: ["관절 힘 사용", "관절 토크를 많이 쓰면 깎입니다."],
  joint_acc: ["관절 가속도", "관절이 급하게 가속하면 깎입니다."],
  joint_vel: ["관절 속도", "관절을 빠르게 움직이면 깎입니다."],
  joint_pos: ["기본 자세 이탈", "관절이 기본 자세에서 멀어지면 깎입니다."],
};
const detailLabels = {
  "Loss/approx_kl": ["Approx KL", "업데이트 전후 행동 확률 분포의 변화입니다."],
  "Loss/grad_norm": ["기울기 노름", "클리핑 전 크기의 급증을 확인합니다."],
  "Loss/clip_fraction": ["Clip 비율", "확률비가 클리핑 구간을 벗어난 표본의 비율입니다."],
  "Loss/explained_variance": ["설명 분산", "가치 예측의 잔차 분산을 반환값 분산과 비교합니다."],
  "Episode_Termination/time_out": ["끝까지 버팀 (시간 만료)", "늘수록 좋습니다."],
  "Episode_Termination/body_contact": ["몸통·다리 접촉 종료", "접촉 종료에는 자세를 회복할 수 있는 경우도 포함됩니다."],
  "Episode_Termination/terrain_out_of_bounds": ["맵 이탈", "줄수록 좋습니다."],
  "Episode_Termination/fell_through": ["지형 아래로 빠짐", "0이어야 정상입니다. 아니면 물리·충돌체 문제입니다."],
  "Policy/mean_noise_std": ["탐색 표준편차 (행동 노이즈)", "천천히 줄어야 정상입니다. 0에 가까우면 탐색을 멈춘 것입니다."],
  "Loss/value_function": ["Critic 손실 (가치 예측 오차)", "작게 안정되면 정상입니다. 갑자기 치솟으면 주의합니다."],
  "Loss/surrogate": ["정책 손실 (surrogate)", "0 근처에서 작게 흔들리면 정상입니다."],
  "Loss/entropy": ["엔트로피 (행동 다양성)", "천천히 줄어야 정상입니다. 급락하면 주의합니다."],
  "Loss/learning_rate": ["학습률", "적응형 스케줄이면 KL에 맞춰 움직입니다."],
};
const chartGroups = [
  ["termination-charts", tag => tag.startsWith("Episode_Termination/")],
  ["reward-charts", tag => tag.startsWith("Episode_Reward/")],
  ["health-charts", tag => /^(Policy|Loss|train)\//.test(tag)],
];
const palette = ["#60dbba", "#f5ad77", "#78c5e6", "#e4a7dc", "#cfbf76", "#a7c4ff", "#ff9aa2", "#9ee09e"];
const healthLabels = {
  nonfinite: ["비유한 값 (NaN·Inf)", "모든 기록에 없어야 정상"],
  fell_through: ["지형 아래로 빠짐", "0이어야 정상. 아니면 물리·충돌체 확인"],
  noise_std: ["탐색 표준편차", "0.05 미만이면 탐색이 거의 없음 (주의)"],
  value_loss: ["Critic 손실 폭주", "최근 10회 중앙값이 앞선 중앙값의 10배 이상이면 주의"],
  warmup_frozen: ["예열 중 Actor 고정", "Critic 예열 동안 탐색 표준편차가 변하지 않아야 정상"],
  actor_delta: ["Actor 가중치 갱신", "학습이 끝났을 때 변화량이 0보다 커야 정상"],
};
const healthStates = { ok: ["정상", "ok"], warn: ["주의", "warn"], error: ["문제", "error"], pending: ["미판정", ""] };

function tagInfo(tag) {
  const term = tag.startsWith("Episode_Reward/") ? rewardLabels[tag.slice(15)] : null;
  return term ?? detailLabels[tag] ?? [tag.split("/").slice(1).join("/") || tag, ""];
}

let selected = null;
let healthOpenedFor = null;
let current = null;
let range = "all";
let runListKey = "";
let request = null;
let source = "auto";
let view = "auto";
let comparison = null;
let compareKey = "";
const sourceNames = { isaac: "Isaac Lab", mujoco: "MuJoCo" };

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
  if (view === "evaluation") byId("policy").replaceChildren();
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

function signed(value) {
  return Number.isFinite(value) ? (value > 0 ? "+" : value < 0 ? "−" : "") + number(Math.abs(value), 3) : "—";
}

// 보상은 높을수록 좋으므로 패널티(음수)도 값이 오르면 덜 깎인 것이다.
function termChange(term) {
  if (!Number.isFinite(term.baseline)) return ["", "", ""];
  const base = Math.abs(term.baseline);
  const ratio = base > 1e-9 ? (Math.abs(term.recent) - base) / base : null;
  const tone = term.recent > term.baseline ? "ok" : "error";
  const text = `처음 ${signed(term.baseline)}`;
  if (ratio === null || Math.abs(ratio) < .05) return [text + " · 비슷함", "", "비슷합니다"];
  const pct = `${number(Math.abs(100 * ratio), 0)}%`;
  const word = term.recent < 0 ? (ratio < 0 ? "덜 깎임" : "더 깎임") : (ratio > 0 ? "늘어남" : "줄어듦");
  return [`처음 ${signed(term.baseline)} · ${pct} ${word}`, tone, `${pct} ${word}`];
}

function barRow(term, scale) {
  const [name, hint] = tagInfo(term.tag);
  const row = document.createElement("div");
  row.className = "bar-row";
  const label = document.createElement("span");
  label.className = "bar-name";
  label.textContent = name;
  label.title = `${hint}\n${term.tag}`.trim();
  const track = document.createElement("div");
  track.className = "bar-track";
  const fill = document.createElement("i");
  fill.style.width = `${Math.max(1, 100 * Math.abs(term.recent) / scale)}%`;
  fill.dataset.sign = term.recent < 0 ? "loss" : "gain";
  track.append(fill);
  const value = document.createElement("span");
  value.className = "bar-value";
  value.textContent = signed(term.recent);
  const change = document.createElement("span");
  change.className = "bar-change";
  const [text, tone] = termChange(term);
  change.textContent = text;
  change.dataset.tone = tone;
  row.append(label, track, value, change);
  return row;
}

function renderBreakdown(breakdown) {
  const terms = breakdown?.terms ?? [];
  const gains = terms.filter(term => term.recent >= 0);
  const losses = terms.filter(term => term.recent < 0);
  const scale = Math.max(1e-9, ...terms.map(term => Math.abs(term.recent)));
  byId("breakdown-gains").replaceChildren(...gains.map(term => barRow(term, scale)));
  byId("breakdown-losses").replaceChildren(...losses.map(term => barRow(term, scale)));
  if (!terms.length) {
    byId("breakdown-window").textContent = "";
    byId("breakdown-summary").textContent = "보상 항목(Episode_Reward) 기록을 기다리고 있습니다.";
    return;
  }
  const range = ([from, to]) => `${number(from)}–${number(to)}회`;
  byId("breakdown-window").textContent = `최근 ${range(breakdown.window)} 평균 · ` + (breakdown.baseline_window
    ? `비교: 이번 커리큘럼 단계 처음 ${range(breakdown.baseline_window)}`
    : `이번 단계(${number(breakdown.stage_start)}회부터)의 비교 구간을 쌓는 중`);
  const sum = list => list.reduce((total, term) => total + term.recent, 0);
  const sentences = [`얻는 점수 합 ${signed(sum(gains))}, 잃는 점수 합 ${signed(sum(losses))}.`];
  if (losses.length) {
    const worst = losses[0];
    const change = termChange(worst)[2];
    sentences.push(`가장 많이 깎는 항목은 ${tagInfo(worst.tag)[0]} (${signed(worst.recent)})` +
      (change === "비슷합니다" ? "이고, 단계 처음과 비슷합니다."
        : change ? `이고, 단계 처음보다 ${change.replace("깎임", "깎입니다")}.` : "입니다."));
  }
  if (gains.length) sentences.push(`가장 큰 점수원은 ${tagInfo(gains[0].tag)[0]} (${signed(gains[0].recent)})입니다.`);
  byId("breakdown-summary").textContent = sentences.join(" ");
}

function renderHealth(health, runName) {
  const state = byId("health-state");
  const [label, tone] = healthStates[health?.state] ?? ["미판정", ""];
  state.textContent = label;
  state.dataset.tone = tone;
  byId("health-rows").replaceChildren(...(health?.checks ?? []).map(item => {
    const [name, rule] = healthLabels[item.key] ?? [item.key, ""];
    const [stateLabel, stateTone] = healthStates[item.state] ?? ["미판정", ""];
    const tr = document.createElement("tr");
    const th = document.createElement("th");
    th.scope = "row";
    th.textContent = name;
    const badge = document.createElement("td");
    const span = document.createElement("span");
    span.className = "phase";
    span.dataset.tone = stateTone;
    span.textContent = stateLabel;
    badge.append(span);
    const detail = document.createElement("td");
    detail.textContent = item.key === "nonfinite" && item.detail
      ? item.detail.split(", ").map(tag => tagInfo(tag)[0]).join(", ") : item.detail || "—";
    const ruleCell = document.createElement("td");
    ruleCell.textContent = rule;
    tr.append(th, badge, detail, ruleCell);
    return tr;
  }));
  // 문제가 있으면 실행마다 한 번만 자동으로 펼친다.
  if (health?.state === "error" && healthOpenedFor !== runName) {
    byId("health").open = true;
    healthOpenedFor = runName;
  }
}

function renderRun(run) {
  renderPpo(run.ppo, comparison?.ppo);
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
  const message = run.error || (run.delayed ? "60초 동안 새 반복 로그를 받지 못했습니다." : "")
    || (run.ppo.some(item => item.state === "error") ? "PPO 지표에 오류가 있습니다. 아래 학습 진단에서 항목을 확인하세요." : "")
    || (run.health?.state === "error" ? "학습 건강 판정에 문제가 있습니다. 아래 '학습이 건강한가요?'를 확인하세요." : "");
  byId("run-message").hidden = !message;
  byId("run-message").textContent = message;
  for (const [key, precision] of [["reward", 3], ["length", 1], ["fps", 0], ["slope", 1]]) {
    byId(`metric-${key}`).textContent = number(run.metrics[key], precision);
  }
  renderAssessment(run.trend, run.report);
  renderBreakdown(run.breakdown);
  renderHealth(run.health, run.name);
  const report = byId("report");
  report.hidden = !run.report;
  if (run.report) report.href = run.report;
  byId("checkpoint-count").textContent = `저장된 모델 ${number(run.checkpoints.length)}개`;
  byId("checkpoints").replaceChildren(...run.checkpoints.slice(0, 4).map(checkpointRow));
  byId("older-checkpoints").hidden = run.checkpoints.length <= 4;
  byId("older-list").replaceChildren(...run.checkpoints.slice(4).map(checkpointRow));
}

class Chart {
  constructor([key, title, unit, color], container = "charts", hint = "") {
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
    if (hint || key.includes("/")) heading.title = `${hint}\n${key.includes("/") ? key : ""}`.trim();
    this.readout = document.createElement("span");
    header.append(heading, this.readout);
    this.canvas = document.createElement("canvas");
    this.canvas.tabIndex = 0;
    this.canvas.setAttribute("aria-label", title);
    article.append(header, this.canvas);
    if (hint) {
      const note = document.createElement("p");
      note.className = "chart-hint";
      note.textContent = hint;
      article.append(note);
    }
    const guideText = chartGuides[key];
    if (guideText) {
      const [goal, text, peer] = guideText;
      const guide = document.createElement("p");
      guide.id = "guide-" + key;
      guide.className = "chart-guide";
      const badge = document.createElement("b");
      badge.textContent = goal;
      const related = document.createElement("span");
      related.textContent = "함께 보기 · " + peer;
      guide.append(badge, document.createTextNode(text), related);
      this.canvas.setAttribute("aria-describedby", guide.id);
      article.append(guide);
    }
    byId(container).append(article);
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

  update(run, other) {
    if (this.runName !== run.name) this.cursor = null;
    this.runName = run.name;
    this.last = Math.max(run.completed, other?.completed ?? 0, 1);
    this.first = Math.min(run.start ?? 0, other?.start ?? run.start ?? 0) + 1;
    if (range !== "all") this.first = Math.max(this.first, this.last - Number(range) + 1);
    this.points = (run.series[this.key] ?? []).filter(([step]) => step >= this.first && step <= this.last);
    this.other = (other?.series[this.key] ?? []).filter(([step]) => step >= this.first && step <= this.last);
    this.changes = (run.stage_changes ?? []).filter(step => step > this.first && step <= this.last);
    this.draw();
  }

  clear() {
    this.cursor = null;
    this.draw();
  }

  move(offset) {
    const points = this.points?.concat(this.other).filter(point => point[1] !== null);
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
    const values = this.points.concat(this.other).filter(point => point[1] !== null).map(point => point[1]);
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
    // 커리큘럼 단계가 바뀐 곳: 보상이 떨어져도 정상일 수 있는 경계.
    ctx.save();
    ctx.strokeStyle = "#6f8790";
    ctx.setLineDash([4, 4]);
    for (const step of this.changes ?? []) {
      ctx.beginPath();
      ctx.moveTo(x(step), top);
      ctx.lineTo(x(step), bottom);
      ctx.stroke();
    }
    ctx.restore();
    const readings = [];
    for (const [points, secondary] of [[this.points, false], [this.other, true]]) {
      if (secondary && !comparison) continue;
      ctx.strokeStyle = secondary ? "#ffb57d" : comparison ? "#60dbba" : this.color;
      ctx.setLineDash(secondary ? [6, 4] : []);
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      let connected = false;
      for (const [step, value] of points) {
        if (value === null) {
          connected = false;
          continue;
        }
        if (connected) ctx.lineTo(x(step), y(value));
        else ctx.moveTo(x(step), y(value));
        connected = true;
      }
      ctx.stroke();
      const marker = this.cursor === null ? points.at(-1) : points.find(point => point[0] === this.cursor);
      if (Number.isFinite(marker?.[1])) {
        ctx.fillStyle = ctx.strokeStyle;
        ctx.beginPath();
        ctx.arc(x(marker[0]), y(marker[1]), 3, 0, 2 * Math.PI);
        ctx.fill();
      }
      readings.push(number(marker?.[1], 3));
    }
    const shown = this.cursor === null ? "" : `${number(this.cursor)}회 · `;
    this.readout.textContent = shown + readings.join(" / ") + (this.unit ? ` ${this.unit}` : "");
  }
}

const charts = chartDefinitions.map(config => new Chart(config));
const groupCharts = new Map();
const groupKeys = new Map();

// 로그에 실제로 있는 태그로만 그룹 그래프를 만든다. 알려진 항목을 먼저, 나머지는 이름순.
function syncGroups(run) {
  const known = [...Object.keys(rewardLabels).map(name => `Episode_Reward/${name}`), ...Object.keys(detailLabels)];
  const order = tag => (known.indexOf(tag) + 1 || known.length + 1);
  for (const [container, match] of chartGroups) {
    const tags = Object.keys({ ...run.series, ...comparison?.series }).filter(match)
      .sort((a, b) => order(a) - order(b) || a.localeCompare(b));
    const key = tags.join("|");
    if (groupKeys.get(container) !== key) {
      groupKeys.set(container, key);
      byId(container).replaceChildren();
      groupCharts.set(container, tags.map((tag, index) => {
        const [title, hint] = tagInfo(tag);
        return new Chart([tag, title, "", palette[index % palette.length]], container, hint);
      }));
    }
  }
}

function allCharts() {
  return [...charts, ...[...groupCharts.values()].flat()];
}

function connection(state, label) {
  byId("connection").dataset.state = state;
  const text = byId("connection").lastElementChild;
  if (text.textContent !== label) text.textContent = label;
}

// 같은 선택을 유지해 3초 갱신 중에도 키보드와 드롭다운 조작을 계속할 수 있게 한다.
function optionsFor(id, choices) {
  const control = byId(id);
  const previous = control.value;
  const key = JSON.stringify(choices);
  if (control.dataset.key !== key || !control.options.length) {
    control.dataset.key = key;
    control.replaceChildren(...choices.map(([value, title]) => new Option(title, value)));
    if (choices.some(([value]) => value === previous)) control.value = previous;
  }
  return control.value;
}

function renderSelection(data) {
  source = data.source;
  view = data.view;
  const evaluation = view === "evaluation";
  byId("context").textContent = "POSTFIRE / " + sourceNames[source].toUpperCase();
  byId("list-title").textContent = evaluation ? "평가 실행" : "학습 실행";
  byId("follow").lastElementChild.textContent = evaluation ? "최근 결과 자동 선택" : "현재 실행 자동 선택";
  for (const button of byId("sources").children) {
    button.setAttribute("aria-pressed", String(button.dataset.source === source));
  }
  for (const button of byId("views").children) {
    const key = button.dataset.view;
    button.setAttribute("aria-pressed", String(key === view));
    button.textContent = (key === "evaluation" ? "평가 결과 " : "학습 현황 ") + data.counts[source][key];
  }
  const choices = [["", "비교 안 함"]];
  for (const [engine, runs] of Object.entries(data.choices)) {
    for (const run of runs) {
      if (source === engine && run.name === current?.name && !evaluation) continue;
      choices.push([JSON.stringify([engine, run.name]), sourceNames[engine] + " · " + run.name]);
    }
  }
  compareKey = optionsFor("compare", choices);
  byId("compare").disabled = !current || choices.length === 1;
  comparison = compareKey && current ? data.comparison : null;
  byId("comparison").hidden = !comparison;
  if (comparison) {
    byId("primary-label").textContent = sourceNames[source] + " · " + current.name;
    byId("secondary-label").textContent = sourceNames[JSON.parse(compareKey)[0]] + " · " + comparison.name;
    byId("compare-note").textContent = evaluation
      ? "표는 경사와 명령별 요약입니다. 짝 검정 가능 여부는 아래 정책 비교에서 확인하세요."
      : "그래프의 실선은 선택한 실행, 주황색 파선은 비교 실행입니다. 값은 각 실행의 최근 기록이며 카드와 단계 경계는 선택한 실행 기준입니다.";
  }
}

const commandNames = {
  forward: "전진", backward: "후진", turn_left: "좌회전", turn_right: "우회전", diagonal: "대각선",
};
const bandLabel = band => band === "all" ? "전체" : Number(band) - 1 + "–" + band + "°";
const columns = [
  ["trials", "시행", 0], ["success_pct", "성공", 1], ["survival_pct", "완주", 1],
  ["contact_pct", "접촉", 1], ["outside_pct", "이탈", 1], ["fall_through_pct", "추락", 1],
  ["error_xy", "선속도 오차", 3], ["error_yaw", "회전 오차", 3],
  ["bias_vx", "vx 편향", 3], ["bias_vy", "vy 편향", 3], ["bias_wz", "wz 편향", 3],
];

function evalRows(run, control) {
  const choices = Object.keys(run.steps).map(step => [step, step === "0" ? "원본 · 0회"
    : step === "policy" ? run.policy || "평가 정책" : number(Number(step)) + "회"]);
  const selectedStep = optionsFor(control, choices);
  byId(control).disabled = choices.length <= 1;
  return run.steps[selectedStep] ?? [];
}

function element(tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  return node;
}

function metricValue(row, field, digits) {
  const value = row?.[field];
  if (!Number.isFinite(value)) return "—";
  const pct = field.endsWith("_pct");
  return (field.startsWith("bias_") && value > 0 ? "+" : "") +
    number(value, pct ? 2 : digits) + (pct ? "%" : "");
}

function showEvaluationTable(id, rows, other) {
  const table = byId(id);
  const head = document.createElement("thead");
  const bandTable = id === "bands";
  const header = head.insertRow();
  const fields = bandTable ? columns.slice(0, 8) : columns;
  for (const title of [bandTable ? "출발 경사" : "명령", ...fields.map(field => field[1])]) {
    header.append(element("th", title));
  }
  const body = document.createElement("tbody");
  const rowKey = r => JSON.stringify([r.band, r.command]);
  const left = new Map(rows.map(r => [rowKey(r), r]));
  const right = new Map(other.map(r => [rowKey(r), r]));
  const keys = [...new Set([...left.keys(), ...right.keys()])];
  if (bandTable) {
    const rank = key => Number((left.get(key) ?? right.get(key)).band) || Infinity;
    keys.sort((a, b) => rank(a) - rank(b));
  }
  for (const key of keys) {
    const a = left.get(key), b = right.get(key);
    const entry = a ?? b;
    const tr = body.insertRow();
    const label = bandTable ? bandLabel(entry.band) : commandNames[entry.command] ?? entry.command;
    tr.append(element("th", label));
    for (const [field, , digits] of fields) {
      const td = tr.insertCell();
      td.append(element("span", metricValue(a, field, digits)));
      if (comparison) td.append(element("span", metricValue(b, field, digits)));
    }
  }
  if (!body.rows.length) {
    const cell = body.insertRow().insertCell();
    cell.colSpan = fields.length + 1;
    cell.textContent = "이 평가에는 해당 요약 기록이 없습니다.";
  }
  table.replaceChildren(head, body);
}

function renderEvaluation() {
  const rows = evalRows(current, "policy");
  const other = comparison ? evalRows(comparison, "other-policy") : [];
  byId("other-policy-label").hidden = !comparison;
  byId("eval-name").textContent = current.name;
  const summary = rows.find(r => r.band === "all" && !r.command);
  const second = other.find(r => r.band === "all" && !r.command);
  const describe = (run, engine) => [
    "시드 " + number(run.seed), "명령 ×" + number(run.scale, 2),
    run.trim ? "정강이 " + run.trim + " mm 절삭" : "",
    engine === "mujoco" ? run.contact?.match(/solref\s*\([^)]+\)/)?.[0] || "지면 설정 미기록" : "",
    run.policy || "", run.overrides || "",
  ].filter(Boolean).join(" · ");
  const secondSource = comparison && JSON.parse(compareKey)[0];
  byId("eval-meta").textContent = describe(current, source) + (comparison ? "\n" + describe(comparison, secondSource) : "");
  byId("eval-meta").title = [current.contact, comparison?.contact].filter(Boolean).join("\n");
  const warnings = [];
  if (!summary) warnings.push("전체 요약을 기다리고 있습니다.");
  if (comparison) {
    if (current.seed !== comparison.seed) warnings.push("평가 시드가 다릅니다.");
    if (current.scale !== comparison.scale) warnings.push("명령 배율이 다릅니다.");
    if (current.trim !== comparison.trim) warnings.push("정강이 형상이 다릅니다.");
    if (source === "mujoco" && secondSource === "mujoco" && current.contact !== comparison.contact) {
      warnings.push("지면 접촉 설정을 확인하세요.");
    }
    if (current.overrides !== comparison.overrides) warnings.push("시행별 물성 설정을 확인하세요.");
    const conditions = list => list.map(r => JSON.stringify([r.band, r.command, r.trials])).sort().join();
    if (conditions(rows) !== conditions(other)) warnings.push("경사·명령 또는 표본 수가 다릅니다.");
  }
  byId("eval-warning").hidden = !warnings.length;
  byId("eval-warning").textContent = warnings.join(" ");
  const metrics = columns.slice(1, 5).map(([field], i) => {
    const card = document.createElement("article");
    card.className = "panel metric";
    const title = ["주행 성공률", "20초 완주율", "접촉 종료율", "맵 이탈률"][i];
    card.append(element("h2", title), element("strong", metricValue(summary, field, 1)));
    if (comparison) card.append(element("span", metricValue(second, field, 1)));
    return card;
  });
  byId("eval-metrics").replaceChildren(...metrics);
  requestStatistics(source, current, secondSource, comparison, rows, other);
  showEvaluationTable("bands", rows.filter(r => !r.command), other.filter(r => !r.command));
  const bands = [...new Set([...rows, ...other].filter(r => r.command).map(r => r.band))].sort((a, b) => a - b);
  const band = optionsFor("band", bands.map(b => [b, bandLabel(b)]));
  byId("band").disabled = !bands.length;
  const matches = r => r.command && r.band === band;
  showEvaluationTable("commands", rows.filter(matches), other.filter(matches));
}

function switchView(engine, mode) {
  source = engine;
  view = mode;
  compareKey = "";
  byId("compare").value = "";
  byId("other-policy").replaceChildren();
  select(null);
}

for (const button of byId("sources").children) {
  button.addEventListener("click", () => switchView(button.dataset.source, "auto"));
}
for (const button of byId("views").children) {
  button.addEventListener("click", () => switchView(source, button.dataset.view));
}
byId("compare").addEventListener("change", event => {
  compareKey = event.target.value;
  byId("other-policy").replaceChildren();
  refresh(true);
});
for (const id of ["policy", "other-policy", "band"]) {
  byId(id).addEventListener("change", renderEvaluation);
}

async function refresh(manual = false) {
  if (request && !manual) return;
  if (request) request.abort();
  const controller = new AbortController();
  request = controller;
  const timeout = setTimeout(() => controller.abort(), 12000);
  const query = new URLSearchParams({source, view});
  if (selected !== null) query.set("run", selected);
  if (compareKey) {
    const [engine, run] = JSON.parse(compareKey);
    query.set("compare_source", engine);
    query.set("compare_run", run);
  }
  try {
    const response = await fetch(`/api/snapshot?${query}`, { signal: controller.signal, cache: "no-store" });
    if (!response.ok) throw new Error(String(response.status));
    const data = await response.json();
    if (controller !== request) return;
    connection("ready", "3초마다 갱신");
    byId("root").textContent = data.root;
    renderRuns(data.runs, data.run?.name);
    current = data.run;
    renderSelection(data);
    byId("evaluations").hidden = !current || view !== "evaluation";
    byId("dashboard").hidden = !current || view !== "training";
    byId("empty").hidden = Boolean(current);
    if (current && view === "evaluation") {
      renderEvaluation();
    } else if (current) {
      renderRun(current);
      syncGroups(current);
      for (const chart of allCharts()) chart.update(current, comparison);
    } else {
      byId("dashboard").hidden = true;
      byId("empty").hidden = false;
      const type = view === "training" ? "학습 로그" : "평가 결과";
      byId("empty-title").textContent = `${sourceNames[source]} ${type} 대기 중`;
      byId("empty-message").textContent = `기록을 찾을 위치는 ${data.root}입니다. 새 기록이 생기면 자동으로 표시됩니다.`;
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
    if (current && view === "training") for (const chart of allCharts()) chart.update(current, comparison);
  });
}
refresh();
setInterval(refresh, 3000);
