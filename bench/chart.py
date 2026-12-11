"""
Write bench/results/leaderboard.html: a self-contained chart page for the benchmark results
(no internet needed). run.py calls write_chart() every time it prints the leaderboard; while
a run is still going the page reloads itself every minute.

  1. overall score per model, ranked, with the KEEP threshold
  2. category scores per model (heatmap)
  3. score vs seconds per task (which models are good AND fast)
  4. fastest correct solver per task, and how many tasks each model won that way
  5. every task for every model (which tasks separate the models)
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path


def write_chart(path: Path, models: list[dict], tasks: list[dict], meta: dict) -> None:
    data = dict(models=models, tasks=tasks, **meta, updated=datetime.now().strftime("%Y-%m-%d %H:%M"))
    path.write_text(PAGE.replace("/*DATA*/null", json.dumps(data).replace("</", "<\\/")))


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Model Leaderboard</title>
<style>
:root {
  color-scheme: light;
  --page: #f9f9f7; --surface: #fcfcfb; --ink: #0b0b0b; --ink2: #52514e; --muted: #898781;
  --grid: #e1e0d9; --axis: #c3c2b7; --border: rgba(11,11,11,.10);
  --keep: #2a78d6; --partial: #86b6ef; --drop: #c3c2b7; --critical: #d03b3b;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    color-scheme: dark;
    --page: #0d0d0d; --surface: #1a1a19; --ink: #f0efec; --ink2: #c3c2b7; --muted: #898781;
    --grid: #2c2c2a; --axis: #383835; --border: rgba(255,255,255,.10);
    --keep: #3987e5; --partial: #1c5cab; --drop: #52514e; --critical: #e66767;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --page: #0d0d0d; --surface: #1a1a19; --ink: #f0efec; --ink2: #c3c2b7; --muted: #898781;
  --grid: #2c2c2a; --axis: #383835; --border: rgba(255,255,255,.10);
  --keep: #3987e5; --partial: #1c5cab; --drop: #52514e; --critical: #e66767;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink);
       font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1100px; margin: 0 auto; padding: 28px 16px 48px; }
h1 { font-size: 22px; margin: 0 0 4px; font-weight: 650; }
h2 { font-size: 15px; margin: 0 0 2px; font-weight: 600; }
.sub { color: var(--ink2); margin: 0 0 20px; }
.note { color: var(--muted); font-size: 12.5px; margin: 0 0 12px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 16px; }
.tile, .card { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; }
.tile { padding: 14px 16px; }
.tile .label { color: var(--ink2); font-size: 12.5px; }
.tile .value { font-size: 26px; font-weight: 600; margin-top: 2px; overflow-wrap: anywhere; }
.tile .value.small { font-size: 17px; line-height: 1.3; margin-top: 6px; }
.card { padding: 18px 18px 14px; margin-bottom: 16px; }
.legend { display: flex; flex-wrap: wrap; gap: 6px 16px; color: var(--ink2); font-size: 12.5px; margin: 6px 0 10px; }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.key { width: 12px; height: 12px; border-radius: 3px; display: inline-block; }
.ramp { width: 90px; height: 10px; border-radius: 3px; display: inline-block; }
.scroll { overflow-x: auto; }
svg { display: block; }
svg text { font-family: inherit; }
.hit { fill: transparent; cursor: default; }
[data-tip]:hover .mark, [data-tip]:focus .mark { filter: brightness(1.12); }
[data-tip]:focus { outline: none; }
#tip { position: fixed; pointer-events: none; z-index: 10; background: var(--surface); color: var(--ink);
       border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; font-size: 12.5px;
       box-shadow: 0 4px 16px rgba(0,0,0,.12); max-width: 300px; display: none; }
#tip .t { color: var(--ink2); margin-bottom: 4px; overflow-wrap: anywhere; }
#tip .r { display: flex; justify-content: space-between; gap: 16px; }
#tip .r b { font-weight: 600; }
#tip .r span { color: var(--ink2); }
details summary { cursor: pointer; color: var(--ink2); }
table { border-collapse: collapse; width: 100%; font-size: 13px; margin-top: 10px; font-variant-numeric: tabular-nums; }
th, td { text-align: right; padding: 6px 8px; border-bottom: 1px solid var(--grid); white-space: nowrap; }
th:first-child, td:first-child { text-align: left; }
th { color: var(--ink2); font-weight: 600; }
.empty { color: var(--ink2); padding: 40px 0; text-align: center; }
</style>
</head>
<body>
<main>
  <h1>Model leaderboard</h1>
  <p class="sub" id="sub"></p>
  <div class="tiles" id="tiles"></div>

  <section class="card">
    <h2>Overall score</h2>
    <p class="note" id="weights"></p>
    <div class="legend">
      <span><i class="key" style="background:var(--keep)"></i>KEEP</span>
      <span><i class="key" style="background:var(--partial)"></i>Still running</span>
      <span><i class="key" style="background:var(--drop)"></i>Drop</span>
    </div>
    <div id="bars"></div>
  </section>

  <section class="card">
    <h2>Score by category</h2>
    <p class="note">Percent of tasks solved in each category. Darker is better.</p>
    <div class="scroll"><div id="heat"></div></div>
  </section>

  <section class="card">
    <h2>Score vs speed</h2>
    <p class="note">Average seconds per task (log scale). Up and to the left is good and fast, which matters for an agent that makes many calls.</p>
    <div id="scatter"></div>
  </section>

  <section class="card">
    <h2>Fastest correct solver per task</h2>
    <p class="note">Each dot is a model that solved the task fully (every variant correct), placed by its time (log scale). The fastest one is highlighted and named on the right.</p>
    <div class="legend">
      <span><i class="key" style="background:var(--keep);border-radius:50%"></i>Fastest correct</span>
      <span><i class="key" style="background:var(--drop);border-radius:50%"></i>Also correct, slower</span>
    </div>
    <div id="fastest"></div>
    <h2 style="margin-top:18px">Fastest-correct wins per model</h2>
    <p class="note">How many tasks each model solved correctly faster than every other model.</p>
    <div id="wins"></div>
  </section>

  <section class="card">
    <h2>Every task</h2>
    <p class="note">One cell per task type (averaged over its variants). Columns where everyone is dark or everyone is light don't separate the models; the mixed columns do. × marks an error, ⋯ a reply that hit the token limit.</p>
    <div class="legend"><span>0%</span><i class="ramp" id="rampkey"></i><span>100%</span></div>
    <div class="scroll"><div id="grid"></div></div>
  </section>

  <section class="card">
    <details>
      <summary>Table view</summary>
      <div class="scroll"><table id="table"></table></div>
    </details>
  </section>
</main>
<div id="tip" role="tooltip"></div>

<script>
const D = /*DATA*/null;
const CATS = ["agent", "reasoning", "coding", "instructions"];
const LIGHT_RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"];
const DARK_RAMP = ["#0d366b", "#104281", "#184f95", "#1c5cab", "#256abf", "#2a78d6", "#3987e5", "#5598e7", "#6da7ec", "#86b6ef", "#9ec5f4", "#b7d3f6", "#cde2fb"];
const NS = "http://www.w3.org/2000/svg";
const tips = [];

const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const dark = () => document.documentElement.dataset.theme === "dark" ||
  (document.documentElement.dataset.theme !== "light" && matchMedia("(prefers-color-scheme: dark)").matches);
const ramp = v => { const r = dark() ? DARK_RAMP : LIGHT_RAMP; return r[Math.round(Math.max(0, Math.min(1, v)) * (r.length - 1))]; };
const inkOn = hex => { const n = parseInt(hex.slice(1), 16), l = (0.299 * (n >> 16) + 0.587 * (n >> 8 & 255) + 0.114 * (n & 255)) / 255; return l > 0.6 ? "#0b0b0b" : "#ffffff"; };
const pct = v => v == null ? "–" : String(Math.round(v * 100));
const short = m => m.replace(/^mlx:mlx-community\//, "mlx · ").replace(/:latest$/, "");
const clip = (s, n) => s.length > n ? s.slice(0, n - 1) + "…" : s;
const secs = s => s >= 100 ? Math.round(s) + " s" : s.toFixed(1) + " s";

function el(tag, attrs = {}, parent, text) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text != null) e.textContent = text;
  if (parent) parent.appendChild(e);
  return e;
}
function svg(host, w, h) {
  host.textContent = "";
  return el("svg", { width: w, height: h, viewBox: `0 0 ${w} ${h}` }, host);
}
function hit(parent, attrs, tip, tag = "rect") {  // the group carries the tooltip; the transparent shape enlarges the target
  tips.push(tip);
  parent.setAttribute("data-tip", tips.length - 1);
  parent.setAttribute("tabindex", 0);
  return el(tag, { ...attrs, class: "hit" }, parent);
}
function bar(parent, x, y, w, h, fill) {  // 4px rounded data end, square baseline
  const r = Math.min(4, w, h / 2);
  const d = w <= 0 ? "" : `M${x},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h - r}Q${x + w},${y + h} ${x + w - r},${y + h}H${x}Z`;
  return el("path", { d, fill, class: "mark" }, parent);
}
const labelW = W => Math.min(230, Math.max(120, W * 0.3));
const verdictColor = v => css(v === "KEEP" ? "--keep" : v === "partial" ? "--partial" : "--drop");
const verdictText = v => v === "KEEP" ? "KEEP" : v === "partial" ? "running" : "drop";

function modelTip(m) {
  return { title: m.model, rows: [["Overall", pct(m.overall) + "%"], ...CATS.map(c => [c[0].toUpperCase() + c.slice(1), pct(m.cats[c]) + "%"]),
    ["Per task", secs(m.secs)], ["Speed", Math.round(m.tps) + " tok/s"], ["Tasks", m.done], ["Errors", String(m.errors)], ["Verdict", verdictText(m.verdict)]] };
}

function drawBars() {
  const host = document.getElementById("bars"), W = host.clientWidth, LW = labelW(W), row = 30;
  const PW = Math.max(60, W - LW - 92), H = D.models.length * row + 34;
  const s = svg(host, W, H), x = v => LW + v * PW;
  for (const t of [0, .25, .5, .75, 1]) {
    el("line", { x1: x(t), x2: x(t), y1: 0, y2: H - 22, stroke: css(t ? "--grid" : "--axis") }, s);
    el("text", { x: x(t), y: H - 6, "text-anchor": "middle", fill: css("--muted"), "font-size": 11 }, s, Math.round(t * 100));
  }
  D.models.forEach((m, i) => {
    const y = i * row + 4, g = el("g", {}, s);
    el("text", { x: LW - 10, y: y + 15, "text-anchor": "end", fill: css("--ink"), "font-size": 12.5 }, g, clip(short(m.model), Math.floor(LW / 7)));
    hit(g, { x: 0, y: y - 3, width: W, height: row }, modelTip(m));
    bar(g, x(0), y + 3, m.overall * PW, 16, verdictColor(m.verdict));
    const t = el("text", { x: x(m.overall) + 8, y: y + 15, fill: css("--ink"), "font-size": 12.5, "font-weight": 600 }, g, pct(m.overall));
    el("tspan", { fill: css("--ink2"), "font-weight": 400, dx: 6 }, t, verdictText(m.verdict));
  });
  const k = x(D.keep);
  el("line", { x1: k, x2: k, y1: 0, y2: H - 22, stroke: css("--ink2"), "stroke-width": 1.5 }, s);
}

function drawHeat() {
  const host = document.getElementById("heat"), W = Math.max(host.parentElement.clientWidth, 420), LW = labelW(W);
  const cw = Math.min(130, (W - LW) / CATS.length), ch = 28, H = D.models.length * ch + 26;
  const s = svg(host, LW + cw * CATS.length, H);
  CATS.forEach((c, j) => el("text", { x: LW + j * cw + cw / 2, y: 14, "text-anchor": "middle", fill: css("--ink2"), "font-size": 12 }, s,
    `${c[0].toUpperCase() + c.slice(1)} ${Math.round(D.weights[c] * 100)}%`));
  D.models.forEach((m, i) => {
    const y = 22 + i * ch;
    el("text", { x: LW - 10, y: y + 18, "text-anchor": "end", fill: css("--ink"), "font-size": 12.5 }, s, clip(short(m.model), Math.floor(LW / 7)));
    CATS.forEach((c, j) => {
      const v = m.cats[c], x = LW + j * cw, g = el("g", {}, s);
      hit(g, { x, y, width: cw, height: ch }, { title: m.model, rows: [[c[0].toUpperCase() + c.slice(1), v == null ? "not run" : pct(v) + "%"]] });
      const fill = v == null ? css("--grid") : ramp(v);
      el("rect", { x: x + 1, y: y + 1, width: cw - 2, height: ch - 2, rx: 3, fill, class: "mark" }, g);
      el("text", { x: x + cw / 2, y: y + 18, "text-anchor": "middle", fill: v == null ? css("--muted") : inkOn(fill), "font-size": 12.5, "pointer-events": "none" }, g, pct(v));
    });
  });
}

function drawScatter() {
  const host = document.getElementById("scatter"), W = host.clientWidth, H = 320, L = 40, R = 16, T = 12, B = 40;
  const s = svg(host, W, H), ms = D.models.filter(m => m.secs > 0);
  if (!ms.length) return;
  const lo = Math.log10(Math.min(...ms.map(m => m.secs)) / 1.5), hi = Math.log10(Math.max(...ms.map(m => m.secs)) * 1.5);
  const x = v => L + (Math.log10(v) - lo) / Math.max(hi - lo, 1e-6) * (W - L - R), y = v => T + (1 - v) * (H - T - B);
  for (const t of [0, .25, .5, .75, 1]) {
    el("line", { x1: L, x2: W - R, y1: y(t), y2: y(t), stroke: css(t ? "--grid" : "--axis") }, s);
    el("text", { x: L - 8, y: y(t) + 4, "text-anchor": "end", fill: css("--muted"), "font-size": 11 }, s, Math.round(t * 100));
  }
  for (const t of [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]) {
    if (Math.log10(t) < lo || Math.log10(t) > hi) continue;
    el("text", { x: x(t), y: H - B + 18, "text-anchor": "middle", fill: css("--muted"), "font-size": 11 }, s, t >= 1000 ? t / 1000 + "K" : t);
  }
  el("text", { x: W - R, y: H - 4, "text-anchor": "end", fill: css("--ink2"), "font-size": 11.5 }, s, "seconds per task →");
  el("line", { x1: L, x2: W - R, y1: y(D.keep), y2: y(D.keep), stroke: css("--ink2"), "stroke-width": 1.5 }, s);
  el("text", { x: L + 6, y: y(D.keep) - 6, fill: css("--ink2"), "font-size": 11.5 }, s, `KEEP line ${Math.round(D.keep * 100)}%`);
  const placed = [];
  [...ms].sort((a, b) => b.overall - a.overall).forEach((m, i) => {
    const cx = x(m.secs), cy = y(m.overall), g = el("g", {}, s);
    hit(g, { cx, cy, r: 12 }, modelTip(m), "circle");
    el("circle", { cx, cy, r: 5, fill: verdictColor(m.verdict), stroke: css("--surface"), "stroke-width": 2, class: "mark" }, g);
    if (i < 6) {  // label the leaders only, skipping any label that would collide
      const name = clip(short(m.model), 22), w = name.length * 6.6, right = cx + 10 + w < W - R;
      const box = { x1: right ? cx + 9 : cx - 9 - w, x2: right ? cx + 9 + w : cx - 9, y1: cy - 9, y2: cy + 5 };
      if (!placed.some(p => p.x1 < box.x2 && box.x1 < p.x2 && p.y1 < box.y2 && box.y1 < p.y2)) {
        placed.push(box);
        el("text", { x: right ? cx + 9 : cx - 9, y: cy + 4, "text-anchor": right ? "start" : "end", fill: css("--ink2"), "font-size": 11.5, "pointer-events": "none" }, s, name);
      }
    }
  });
}

function fastestPerTask() {
  return D.tasks.map(t => {
    const ok = D.models.filter(m => m.tasks[t.name] && m.tasks[t.name].score >= 0.999)
      .map(m => ({ model: m.model, secs: m.tasks[t.name].secs })).sort((a, b) => a.secs - b.secs);
    return { task: t, ok };
  });
}

function drawFastest() {
  const host = document.getElementById("fastest"), W = host.clientWidth, rows = fastestPerTask();
  const LW = Math.min(130, W * 0.28), RW = Math.min(210, W * 0.36), row = 24, gap = 22;
  const all = rows.flatMap(r => r.ok.map(o => o.secs)).filter(s => s > 0);
  const nCats = CATS.filter(c => D.tasks.some(t => t.category === c)).length;
  const H = rows.length * row + nCats * gap + 30, s = svg(host, W, H);
  if (!all.length) return;
  const lo = Math.log10(Math.min(...all) / 1.3), hi = Math.log10(Math.max(...all) * 1.3);
  const x0 = LW, x1 = W - RW - 12, x = v => x0 + (Math.log10(Math.max(v, 0.01)) - lo) / Math.max(hi - lo, 1e-6) * (x1 - x0);
  const plotBottom = H - 22;
  for (const t of [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]) {
    if (Math.log10(t) < lo || Math.log10(t) > hi) continue;
    el("line", { x1: x(t), x2: x(t), y1: 0, y2: plotBottom, stroke: css("--grid") }, s);
    el("text", { x: x(t), y: H - 6, "text-anchor": "middle", fill: css("--muted"), "font-size": 11 }, s, t >= 1000 ? t / 1000 + "K s" : t + " s");
  }
  let y = 0, cat = null;
  rows.forEach(({ task, ok }) => {
    if (task.category !== cat) {
      cat = task.category;
      el("text", { x: 0, y: y + 15, fill: css("--ink2"), "font-size": 11.5, "font-weight": 600 }, s, cat[0].toUpperCase() + cat.slice(1));
      y += gap;
    }
    const cy = y + row / 2;
    el("text", { x: LW - 10, y: cy + 4, "text-anchor": "end", fill: css("--ink"), "font-size": 12.5 }, s, task.name);
    el("line", { x1: x0, x2: x1, y1: cy, y2: cy, stroke: css("--grid") }, s);
    if (!ok.length) {
      el("text", { x: x1 + 12, y: cy + 4, fill: css("--muted"), "font-size": 12 }, s, "nobody solved it");
    } else {
      [...ok].reverse().forEach(o => {  // slower dots first so the winner is drawn on top
        const win = o === ok[0], g = el("g", {}, s);
        const rank = ok.indexOf(o) + 1;
        hit(g, { cx: x(o.secs), cy, r: 12 }, { title: `${task.name} · ${o.model}`,
          rows: [["Time", secs(o.secs)], ["Rank among correct", `${rank} of ${ok.length}`]] }, "circle");
        el("circle", { cx: x(o.secs), cy, r: win ? 6 : 4, fill: css(win ? "--keep" : "--drop"),
          stroke: css("--surface"), "stroke-width": 2, class: "mark" }, g);
      });
      const w = ok[0], t = el("text", { x: x1 + 12, y: cy + 4, fill: css("--ink"), "font-size": 12.5 }, s,
        clip(short(w.model), Math.max(8, Math.floor((RW - 50) / 7))));
      el("tspan", { fill: css("--ink2"), dx: 6 }, t, secs(w.secs));
    }
    y += row;
  });
}

function drawWins() {
  const host = document.getElementById("wins"), W = host.clientWidth, LW = labelW(W), row = 26;
  const wins = {};
  fastestPerTask().forEach(r => { if (r.ok.length) wins[r.ok[0].model] = (wins[r.ok[0].model] || 0) + 1; });
  const list = D.models.map(m => ({ model: m.model, n: wins[m.model] || 0 })).sort((a, b) => b.n - a.n || a.model.localeCompare(b.model));
  const max = Math.max(1, ...list.map(l => l.n)), PW = Math.max(60, W - LW - 40), H = list.length * row + 4;
  const s = svg(host, W, H);
  el("line", { x1: LW, x2: LW, y1: 0, y2: H, stroke: css("--axis") }, s);
  list.forEach((l, i) => {
    const y = i * row + 2, g = el("g", {}, s);
    el("text", { x: LW - 10, y: y + 15, "text-anchor": "end", fill: css("--ink"), "font-size": 12.5 }, g, clip(short(l.model), Math.floor(LW / 7)));
    hit(g, { x: 0, y, width: W, height: row }, { title: l.model, rows: [["Fastest-correct wins", `${l.n} of ${D.tasks.length} tasks`]] });
    bar(g, LW, y + 4, l.n / max * PW, 14, css(l.n ? "--keep" : "--drop"));
    el("text", { x: LW + l.n / max * PW + 8, y: y + 15, fill: css("--ink"), "font-size": 12.5, "font-weight": 600 }, g, l.n);
  });
}

function drawGrid() {
  const host = document.getElementById("grid"), avail = host.parentElement.clientWidth, LW = labelW(Math.max(avail, 420));
  const n = D.tasks.length, cell = Math.max(18, Math.min(30, (avail - LW) / n)), top = 118, H = top + D.models.length * cell + 4;
  const s = svg(host, LW + n * cell, H);
  let start = 0;
  CATS.forEach(c => {
    const k = D.tasks.filter(t => t.category === c).length;
    if (!k) return;
    const x0 = LW + start * cell;
    el("line", { x1: x0 + 2, x2: x0 + k * cell - 2, y1: 14, y2: 14, stroke: css("--axis") }, s);
    el("text", { x: x0 + 2, y: 10, fill: css("--ink2"), "font-size": 11.5 }, s, c[0].toUpperCase() + c.slice(1));
    start += k;
  });
  D.tasks.forEach((t, j) => {
    const cx = LW + j * cell + cell / 2 + 4;
    el("text", { x: 0, y: 0, transform: `translate(${cx},${top - 6}) rotate(-60)`, fill: css("--ink2"), "font-size": 11 }, s, t.name);
  });
  D.models.forEach((m, i) => {
    const y = top + i * cell;
    el("text", { x: LW - 10, y: y + cell / 2 + 4, "text-anchor": "end", fill: css("--ink"), "font-size": 12.5 }, s, clip(short(m.model), Math.floor(LW / 7)));
    D.tasks.forEach((t, j) => {
      const r = m.tasks[t.name], x = LW + j * cell, g = el("g", {}, s);
      const rows = r ? [["Score", pct(r.score) + "%"], ["Time", secs(r.secs)], ["Variants", String(r.n)]] : [["Status", "not run yet"]];
      if (r && r.errors) rows.push(["Errors", String(r.errors)]);
      if (r && r.truncated) rows.push(["Hit token limit", String(r.truncated)]);
      hit(g, { x, y, width: cell, height: cell }, { title: `${m.model} · ${t.name}`, rows });
      const fill = r ? ramp(r.score) : "none";
      el("rect", { x: x + 1, y: y + 1, width: cell - 2, height: cell - 2, rx: 3, fill, stroke: r ? "none" : css("--grid"), class: "mark" }, g);
      const mark = r && r.errors ? "×" : r && r.truncated ? "⋯" : "";
      if (mark) el("text", { x: x + cell / 2, y: y + cell / 2 + 4, "text-anchor": "middle", fill: inkOn(fill), "font-size": 12, "pointer-events": "none" }, g, mark);
    });
  });
  const rk = document.getElementById("rampkey"), rr = dark() ? DARK_RAMP : LIGHT_RAMP;
  rk.style.background = `linear-gradient(90deg, ${rr.join(",")})`;
}

function drawTable() {
  const t = document.getElementById("table");
  t.textContent = "";
  const head = ["Model", "Overall", ...CATS.map(c => c[0].toUpperCase() + c.slice(1)), "s/task", "tok/s", "Errors", "Tasks", "Verdict"];
  const tr = t.insertRow();
  head.forEach(h => { const th = document.createElement("th"); th.textContent = h; tr.appendChild(th); });
  D.models.forEach(m => {
    const r = t.insertRow();
    [m.model, pct(m.overall), ...CATS.map(c => pct(m.cats[c])), m.secs.toFixed(0), Math.round(m.tps), m.errors, m.done, verdictText(m.verdict)]
      .forEach(v => { r.insertCell().textContent = v; });
  });
}

function header() {
  const keep = D.models.filter(m => m.verdict === "KEEP"), best = D.models[0];
  const run = D.models.reduce((a, m) => a + m.ran, 0), all = D.models.length * D.tasks_per_model;
  document.getElementById("sub").textContent =
    `Seed ${D.seed} · ${D.tasks_per_model} tasks per model · updated ${D.updated}` + (D.running ? " · run in progress, this page reloads every minute" : "");
  document.getElementById("weights").textContent =
    `Overall = ${CATS.map(c => Math.round(D.weights[c] * 100) + "% " + c).join(" + ")}. KEEP needs every task done, overall ≥ ${Math.round(D.keep * 100)}% (the vertical line) and agent ≥ ${Math.round(D.keep_agent * 100)}%.`;
  const tiles = [["Models tested", String(D.models.length)], ["Marked KEEP", String(keep.length)],
                 ["Top model", best ? `${short(best.model)} · ${pct(best.overall)}%` : "–", true], ["Tasks run", `${run} of ${all}`]];
  const host = document.getElementById("tiles");
  host.textContent = "";
  for (const [label, value, small] of tiles) {
    const d = document.createElement("div"); d.className = "tile";
    const a = document.createElement("div"); a.className = "label"; a.textContent = label;
    const b = document.createElement("div"); b.className = "value" + (small ? " small" : ""); b.textContent = value;
    d.append(a, b); host.appendChild(d);
  }
}

function render() {
  tips.length = 0;
  if (!D || !D.models.length) { document.querySelector("main").innerHTML = '<p class="empty">No results yet. Run the benchmark first.</p>'; return; }
  header(); drawBars(); drawHeat(); drawScatter(); drawFastest(); drawWins(); drawGrid(); drawTable();
}

const tip = document.getElementById("tip");
function showTip(target, px, py) {
  const t = tips[target.dataset.tip];
  if (!t) return;
  tip.textContent = "";
  const h = document.createElement("div"); h.className = "t"; h.textContent = t.title; tip.appendChild(h);
  for (const [k, v] of t.rows) {
    const r = document.createElement("div"); r.className = "r";
    const b = document.createElement("b"); b.textContent = v;
    const s = document.createElement("span"); s.textContent = k;
    r.append(s, b); tip.appendChild(r);
  }
  tip.style.display = "block";
  const w = tip.offsetWidth, hh = tip.offsetHeight;
  tip.style.left = Math.min(px + 14, innerWidth - w - 8) + "px";
  tip.style.top = (py + 14 + hh > innerHeight ? py - hh - 10 : py + 14) + "px";
}
document.addEventListener("pointermove", e => {
  const t = e.target.closest && e.target.closest("[data-tip]");
  t ? showTip(t, e.clientX, e.clientY) : (tip.style.display = "none");
});
document.addEventListener("focusin", e => {
  const t = e.target.closest && e.target.closest("[data-tip]");
  if (t) { const b = t.getBoundingClientRect(); showTip(t, b.right, b.top); }
});
document.addEventListener("focusout", () => { tip.style.display = "none"; });

let resizeTimer;
addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(render, 120); });
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", render);
render();
if (D && D.running) setTimeout(() => location.reload(), 60000);
</script>
</body>
</html>
"""
