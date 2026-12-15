/* Vision 학습 로그를 실험 순서대로 연결하고 전체 기간을 기본 표시한다.
   /api/vision의 검증, 보상, 실패 이력을 3초마다 갱신한다.
   85% 목표에는 2117 독립 평가만 반영한다. */
"use strict";
const el = id => document.getElementById(id);
const fmt = n => n.toLocaleString("ko-KR");
const set = (id, value) => { el(id).textContent = value; };
const charts = new Map();
let data, previous;
const definitions = {
  success: [["완주율", "passed", "#62dfbc"]],
  failures: [["몸체 접촉", "contact", "#ffa578"], ["구역 이탈", "exit", "#88baff"]],
  tracking: [["이동 m/s", "xy", "#62dfbc"], ["회전 rad/s", "yaw", "#b5a3fa"]],
  reward: [["평균 보상", "reward", "#62dfbc"]],
  length: [["평균 길이", "length", "#88baff"]]
};

function plot(id, fields, runs, first, last) {
  if (!charts.has(id)) {
    const chart = echarts.init(el(id));
    new ResizeObserver(() => chart.resize()).observe(el(id));
    charts.set(id, chart);
  }
  const series = [];
  for (const run of runs) {
    for (const [name, key, color] of fields) {
      const points = run[key] ?? run.rows.map(row => [row.n, row[key]]);
      const values = points.map(([n, y]) => [run.offset + n, y, run.name, n])
        .filter(([x]) => x >= first && x <= last);
      series.push({
        name, type:"line", data:values, color, showSymbol: !run[key] || values.length === 1,
        symbol:"circle", symbolSize:6, lineStyle:{width:2}, sampling:"lttb",
        tooltip:{valueFormatter: value => String(value)}
      });
    }
  }
  const marks = runs.filter(r => r.offset >= first).map(r => ({
    xAxis:r.offset, label:{formatter:r.name, position:"insideEndBottom",color:"#aec4d0"}
  }));
  if (id === "success") marks.push({yAxis:85, lineStyle:{color:"#eab475"},
    label:{formatter:"85%",position:"insideEndTop",color:"#eab475"}});
  if (series.length) series[0].markLine = {silent:true, symbol:"none", data:marks,
    lineStyle:{color:"#536976", type:"dashed"}};
  const hasData = series.some(s => s.data.length);
  charts.get(id).setOption({
    animation:false, grid:{left:48,right:27,top:42,bottom:30},
    title:hasData ? undefined : {text:"기록 대기 중",left:"center",top:"middle",textStyle:{color:"#aac0ca",fontSize:13}},
    legend:{show:fields.length>1, textStyle:{color:"#c1d2da"},top:5},
    tooltip:{trigger:"axis",confine:true,renderMode:"richText",
      formatter:items => items.map(({data:[,y,version,n],seriesName}) =>
        version+" · "+fmt(n)+"회  "+seriesName+"  "+y+(id==="success"?"%":"")).join("\n")},
    xAxis:{type:"value",min:first,max:Math.max(first+1,last),splitNumber:el(id).clientWidth<500?3:7,
      axisLabel:{color:"#aac0ca",hideOverlap:true,showMaxLabel:true},splitLine:{show:false}},
    yAxis:{type:"value",max:id==="success"?100:undefined,min:id==="success"?0:undefined,
      axisLabel:{color:"#aac0ca"},splitLine:{lineStyle:{color:"#2a3941"}}},
    series
  },true);
}

function render() {
  if (!data) return;
  const all = data.runs;
  const selected = el("run").value;
  const runs = all.filter(r => !selected || r.name===selected);
  const best = all.filter(r=>r.holdout).sort((a,b)=>b.holdout.passed-a.holdout.passed)[0];
  const passed = best?.holdout.passed;
  set("score",best ? (passed/8).toFixed(2)+"% · "+passed+"/800" : "평가 대기");
  el("goal").value = passed ?? 0;
  set("gap",best ? best.name+" · 평지 "+best.holdout.flat+"/120 · "+
    (passed<680 ? "85%까지 "+(680-passed)+"건" : "85% 도달") : "목표 85% · 680/800");
  set("total",fmt(all.reduce((sum,r)=>sum+r.done,0))+"회");
  set("counts",all.map(r=>r.name+" "+fmt(r.done)+"회 · "+r.status).join(" · "));
  const peak = all.flatMap(r=>r.rows.map(row=>({...row,name:r.name}))).sort((a,b)=>b.passed-a.passed)[0];
  set("best",peak ? peak.passed+"%" : "—");
  set("bestAt",peak ? peak.name+" · "+(peak.n ? fmt(peak.n)+"회" : "초기 모델") : "검증 대기");
  let last = 0;
  for (const r of runs) { r.offset=last; last+=r.done; }
  const span = Number(el("period").value);
  const first = span ? Math.max(0,last-span) : 0;
  set("span","누적 시도 "+fmt(first)+" – "+fmt(last)+"회");
  set("notice",[...data.errors,...runs.flatMap(r=>r.warnings.map(w=>r.name+" "+w+" 로그 확인 필요")),
    ...(all.length?[]:["Vision 실험 폴더 대기 중"])].join(" · "));
  for (const [id,fields] of Object.entries(definitions)) plot(id,fields,runs,first,last);
  el("list").replaceChildren(...all.slice().reverse().map(r=>{
    const tr=document.createElement("tr");
    const latest=r.rows.at(-1);
    for (const value of [r.name,[r.status,r.world].filter(Boolean).join(" · "),
      fmt(r.done)+" / "+(r.limit?fmt(r.limit):"미정"),
      latest?latest.passed+"% · "+fmt(latest.n)+"회":"—",
      latest?Math.max(...r.rows.map(row=>row.passed))+"%":"—",
      r.rows.filter(row=>row.rollback).length+"회", r.holdout?r.holdout.passed+"/800":"미평가"]) {
      const td=document.createElement("td"); td.textContent=value; tr.append(td);
    }
    return tr;
  }));
}

async function poll() {
  try {
    const response=await fetch("/api/vision",{cache:"no-store",signal:AbortSignal.timeout(15000)});
    if (!response.ok) throw Error(response.status);
    const text=await response.text();
    if (text!==previous) {
      data=JSON.parse(text);
      const selected=el("run").value;
      el("run").replaceChildren(new Option("전체 실험",""),...data.runs.map(r=>new Option(r.name,r.name)));
      if (data.runs.some(r=>r.name===selected)) el("run").value=selected;
      render();
      previous=text;
    }
    set("sync","3초마다 갱신 · "+new Date().toLocaleTimeString("ko-KR"));
  } catch (error) {
    console.error(error);
    set("sync",window.echarts?"갱신 실패 · 재시도 중":"그래프 라이브러리 확인 필요");
  } finally {setTimeout(poll,3000);}
}
for (const id of ["run","period"]) el(id).onchange=render;
poll();
