/* Spot 모니터에서 PPO 진단과 고정 평가 통계를 표시한다.
   monitor.js가 선택한 실행·정책을 /api/analysis에서 조회한다.
   같은 출발점을 반복한 시험은 군집 검정과 시행별 검정을 구분한다. */
"use strict";

const statNumber = x => Number.isFinite(x) && x !== 0 && Math.abs(x) < .001 ? x.toExponential(2) : number(x, 4);
const pctText = x => Number.isFinite(x) ? number(x, 2) + "%" : "—";
const intervalText = ci => ci ? ci.map(statNumber).join(" ~ ") : "—";
const probability = p => !Number.isFinite(p) ? "—" : p < .0001 ? "<0.0001" : p.toFixed(4);
const deltaText = d => (d > 0 ? "+" : "") + statNumber(d);
const winText = r => r.wins == null ? "—" : pctText(100 * r.wins / r.n) + " · " + r.ties;
const tone = (text, state) => {
  const label = element("strong", text);
  label.dataset.state = state;
  return label;
};

function statTable(title, headings, rows) {
  const scroll = element("div", "");
  scroll.className = "table-scroll";
  const table = element("table", "");
  table.setAttribute("aria-label", title);
  const header = table.createTHead().insertRow();
  for (const name of headings) header.append(element("th", name));
  const body = table.createTBody();
  for (const [label, ...values] of rows) {
    const tr = body.insertRow();
    const th = element("th", "");
    th.scope = "row";
    th.append(label);
    tr.append(th);
    for (const value of values) tr.insertCell().append(value ?? "—");
  }
  scroll.append(table);
  return scroll;
}

function renderPpo(items, other) {
  const states = {ok: "PASS", warn: "주의", error: "FAIL", pending: "판단 보류", missing: "미기록"};
  const count = state => items.filter(x => x.state === state).length;
  byId("ppo-summary").textContent = Object.entries(states).map(([key, label]) => label + " " + count(key)).join(" · ");
  const rows = items.map(r => {
    const title = element("abbr", r.title);
    title.title = r.tag;
    const format = x => r.key === "clip_fraction" ? pctText(x * 100) : statNumber(x);
    const values = [title, tone(states[r.state], r.state), format(r.last)];
    if (other) values.push(format(other.find(s => s.key === r.key)?.last));
    return [...values, format(r.before), format(r.recent), r.rule];
  });
  const headings = ["지표", "판정", "최신", ...(other ? ["비교 최신"] : []), "직전", "최근", "주의 조건 · 판정 근거"];
  byId("ppo-rows").replaceChildren(statTable("PPO 학습 진단", headings, rows));
}

function rateRange(r) {
  if (!r.ci) return "—";
  const bar = element("div", "");
  bar.className = "rate-range";
  const line = element("i", ""), marker = element("b", "");
  line.style.marginLeft = r.ci[0] + "%";
  line.style.width = (r.ci[1] - r.ci[0]) + "%";
  marker.style.left = r.pct + "%";
  bar.append(line, marker);
  bar.title = pctText(r.pct) + " · 95% " + intervalText(r.ci);
  return bar;
}

function fold(label, description, ...children) {
  const block = element("details", "");
  block.append(element("summary", label), element("p", description), ...children);
  return block;
}

function pairedSection(result, parent) {
  const rows = result.metrics;
  const success = rows.find(r => r.key === "success");
  const changed = result.changes;
  const conditional = (n, total) => n + "/" + total + " (" + pctText(total ? n / total * 100 : null) + ")";
  const summary = element("p", "성공률 차이 " + deltaText(success.delta) + "%p · 실패에서 성공 " +
    conditional(success.up, success.n - success.baseline) + " · 성공에서 실패 " + conditional(success.down, success.baseline));
  summary.className = "finding";
  parent.append(summary);
  const clusterTable = (name, list) => statTable(name, ["지표", "짝 / 지점", "차이", "차이의 95% CI", "군집 p", "Holm p", "승률 · 동률 수"],
    list.map(r => [r.label, r.n + " / " + r.sites, deltaText(r.delta), intervalText(r.ci),
      probability(r.cluster_p), probability(r.cluster_p_holm), winText(r)]));
  const main = r => r.up != null || ["error_xy", "error_yaw"].includes(r.key);
  parent.append(clusterTable("출발점 군집 검정", rows.filter(main)),
    element("p", "차이 = 선택 − 비교. 오차·접촉률·이탈률은 감소가 개선입니다. 승률은 전체 짝 중 개선된 비율이며 편향은 절댓값으로 판정합니다. Holm p는 차이의 방향이나 크기를 뜻하지 않습니다."));
  const others = rows.filter(r => !main(r));
  if (others.length) parent.append(fold("추가 지표와 두 정책 모두 완주한 시행",
    "모두 완주한 짝은 별도 행으로 표시합니다. 짝이 없으면 해당 행을 생략합니다.",
    clusterTable("추가 지표 군집 검정", others)));
  parent.append(fold("시행별 검정과 계산 기준",
    "이항은 양측 McNemar 정확 검정, 연속값은 평균차 짝 순열 검정과 Wilcoxon 부호순위 검정입니다. 반복 지점이 있어 시행별 p와 Wilson 구간은 참고용입니다.",
    statTable("시행별 검정", ["지표", "McNemar p", "순열 p", "Holm p", "Wilcoxon p", "Wilcoxon Holm p"],
      rows.map(r => [r.label, r.up != null ? probability(r.p) : "—", r.up == null ? probability(r.p) : "—",
        probability(r.p_holm), probability(r.wilcoxon), probability(r.wilcoxon_holm)])),
    element("p", "군집 p는 지점 단위로 두 정책을 교환합니다. 차이가 있는 단위 15개까지 전수 조사하고 이후 9,999회 추출합니다. 95% CI는 경사별 출발점 부트스트랩 3,000회입니다. 경사마다 지점이 2개 이상이어야 표시합니다. Holm 보정은 이 비교의 열별 전체 지표에 적용합니다. 여러 정책을 반복 탐색한 효과는 포함하지 않습니다."),
    element("p", "각 시행은 첫 종료까지만 집계합니다. 모두 완주는 두 정책이 모두 20초를 채운 짝만 따로 계산합니다. 짝 검정은 같은 조건에서 정책 교환이 가능하다는 가정에 따릅니다.")));
  if (changed.length) parent.append(fold("성공 여부가 바뀐 시행 " + changed.length + "건",
    "완주해도 속도 오차 기준을 넘으면 실패입니다.",
    statTable("성공 전환", ["결과", "경사 상한", "시행", "출발점", "명령", "비교 종료", "선택 종료"],
      changed.map(([band, id, spawn, cmd, b, a, improved]) => [
        tone(improved ? "개선" : "퇴행", improved ? "ok" : "error"), band, id, spawn, commandNames[cmd] || cmd, b, a]))));
}

function extraStats(stats, label) {
  const panel = element("section", "");
  panel.className = "panel evaluation-table analytics";
  panel.append(element("h2", label), element("p", "출발점 " + stats.sites + "곳 · " + stats.n + "회 · — 표시는 유효한 기록 없음"));
  const dist = stats.distributions;
  panel.append(fold("오차 분포 · 안정성 · 에너지",
    "시행별 값의 분포입니다. CVaR 10%는 최악 10%의 평균입니다. 편향은 절댓값, 생존 시간·보상·안정 여유는 하위 꼬리를 씁니다.",
    statTable("분포", ["지표", "유효 수", "평균", "중앙값", "IQR", "P95", "CVaR 10%"],
      dist.map(r => [r.label, r.n, ...[r.mean, r.median, r.iqr, r.p95, r.worst].map(statNumber)])),
    element("p", "CoT·안정 여유·보행 주기 CV에는 trials.csv의 cot, stability_margin_m, gait_cv가 필요합니다.")));
  const factors = {band: "경사 상한 °", command: "명령", mu_ground: "지면 마찰", mass_delta_kg: "질량 변화 kg",
    hip_delay: "힙 지연", knee_delay: "무릎 지연", split: "평가 세트"};
  panel.append(fold("경사·명령·물성별 성능",
    "값이 8종을 넘는 물성은 사분위 구간별로 묶습니다. 여러 조건이 함께 달라져 인과 해석에는 별도 통제 실험이 필요합니다.",
    statTable("조건별 성능", ["조건", "구간", "시행", "성공", "생존", "접촉", "선속도 오차", "회전 오차"],
      stats.robust.map(([k, group, n, s, t, c, x, y]) => [factors[k], commandNames[group] ?? group, n,
        pctText(s), pctText(t), pctText(c), statNumber(x), statNumber(y)]))));
  panel.append(fold("접촉 회복 · 정지와 외란 · 장애물 · 제자리 회전",
    "유예 회복률은 추가 관찰이 시작된 시행 중 회복한 비율입니다. 공통 주행 성공과 따로 집계합니다.",
    statTable("별도 진단", ["진단", "표본 수", "평균 · 비율"], stats.diagnostics.map(([k, n, v, unit]) => [k, n, number(v, 3) + " " + unit])),
    element("p", "기록 파일에 있는 항목만 표시합니다. 접촉은 reward_diagnostics.csv 또는 contact_diagnostics.csv, 응답·횡단·회전은 각각 response_trials.csv, obstacle_trials.csv, turn_trials.csv를 읽습니다.")));
  const curve = stats.learning;
  const rank = statTable("체크포인트", ["반복", "성공", "생존", "접촉", "선속도 오차", "회전 오차"],
    stats.ranking.map(([step, s, t, c, x, y]) => [step, pctText(s), pctText(t), pctText(c), statNumber(x), statNumber(y)]));
  const training = fold("체크포인트 순위 · 일반화 · 망각 · 학습 효율",
    "같은 평가 폴더와 시나리오에서 성공률, 생존율, 낮은 접촉률 순으로 정렬합니다.", rank);
  if (curve.curves?.length) {
    training.append(element("p", "일반화 격차는 seen − unseen, 평지 망각은 최초 flat − 현재 flat입니다. 같은 학습 시드끼리 계산합니다."),
      statTable("학습 시드별 성능", ["반복", "세트", "시드 수", "평균 성공률", "시드 표준편차 (%p)", "격차 (%p)", "짝 수"],
        curve.curves.map(([step, split, n, v, sd, gap, pairs]) => [step, split, n, pctText(v), statNumber(sd), deltaText(gap), pairs])),
      element("p", "test 성공률 80%에 처음 도달한 환경 스텝 · " +
        (curve.efficiency.map(([seed, steps]) => "시드 " + seed + " " + number(steps) + "스텝").join(" / ") || "미도달 또는 미기록")));
  } else {
    training.append(element("p", curve.error || "일반화·평지 망각·학습 시드 분산·학습 효율 미기록. learning_curve.csv가 필요합니다."));
  }
  panel.append(training);
  return panel;
}

function directionTable(rows, other) {
  const trends = [];
  const describe = (a, b, up, down) => {
    if (![a, b].every(Number.isFinite)) return "—";
    const name = x => x > 0 ? up : x < 0 ? down : "0";
    return name(a) + " / " + name(b);
  };
  for (const row of rows.filter(x => x.command)) {
    const match = other.find(x => x.band === row.band && x.command === row.command);
    if (!match) continue;
    const item = [bandLabel(row.band), commandNames[row.command] ?? row.command];
    for (const k of ["bias_vx", "bias_vy", "bias_wz"]) {
      item.push(describe(row[k], match[k], "+", "−"));
    }
    trends.push(item);
  }
  return fold("시뮬레이터 간 편향 방향", "각 칸은 선택 / 비교 순서입니다. 기준은 실측에서 지령을 뺀 값의 부호입니다. 서로 같은 경사·명령 이름만 표시하며 배율과 시험 조건도 확인하세요.",
    statTable("편향 부호", ["경사", "명령", "vx", "vy", "wz"], trends));
}

function showStatistics(data, directions) {
  const a = data.current, b = data.other, paired = data.paired;
  const note = byId("stats-note");
  note.dataset.state = paired ? "ok" : b || !a.complete ? "warn" : "";
  note.textContent = (a.complete ? "" : "trials.csv 누락 또는 불완전 · ") + (data.message ??
    a.n + "쌍 일치 · 출발점 " + a.sites + "곳 · 선택 정책 기준");
  const content = byId("stats-content");
  const headers = ["지표", "선택", "비율", "0 ~ 100%", "Wilson 95% (%)"];
  if (b) headers.push("비교", "비율", "Wilson 95% (%)");
  const rows = a.rates.map((r, i) => {
    const v = [r.label, r.count + "/" + r.n, pctText(r.pct), rateRange(r), intervalText(r.ci)];
    if (b) {
      const s = b.rates[i];
      v.push(s.count + "/" + s.n, pctText(s.pct), intervalText(s.ci));
    }
    return v;
  });
  if (a.n || b?.n) content.append(statTable("시행별 비율", headers, rows),
    element("p", "Wilson 구간은 시행이 독립이라는 가정의 참고값입니다. 같은 출발점을 반복했다면 군집 검정을 우선하세요."));
  if (paired) pairedSection(paired, content);
  if (directions) content.append(directions);
  byId("advanced").append(extraStats(a, "선택 정책 · 상세 분석"));
  if (b) byId("advanced").append(extraStats(b, "비교 정책 · 상세 분석"));
}

let statsKey = "";
async function requestStatistics(engine, first, secondEngine, second, rows, other) {
  const params = new URLSearchParams({source: engine, run: first.name, step: byId("policy").value});
  if (second) {
    params.set("compare_source", secondEngine);
    params.set("compare_run", second.name);
    params.set("compare_step", byId("other-policy").value);
  }
  const key = JSON.stringify([params.toString(), first.revision, second?.revision]);
  if (key === statsKey) return;
  statsKey = key;
  byId("stats-content").replaceChildren();
  byId("advanced").replaceChildren();
  byId("stats-note").textContent = "시행을 확인하고 있습니다.";
  try {
    const response = await fetch("/api/analysis?" + params);
    if (!response.ok) throw Error(response.status);
    const result = await response.json();
    if (statsKey === key) showStatistics(result, second && engine !== secondEngine ? directionTable(rows, other) : null);
  } catch {
    if (statsKey !== key) return;
    statsKey = "";
    byId("stats-note").textContent = "시행 통계를 읽지 못했습니다. 다음 갱신 때 다시 확인합니다.";
  }
}
