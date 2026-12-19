/* Wave switch MLOps console — full viewer + Chart.js metrics. */

const canvas = document.getElementById("grid");
const ctx = canvas.getContext("2d", { alpha: false });
const lattice = document.createElement("canvas");
const latticeCtx = lattice.getContext("2d", { alpha: false });

let frame = null;
let panel = null;
let playing = false;
let playGen = 0;
let selectedJobPath = null;
let expandedRunKey = null; // path of run with open checkpoint submenu
let lastCatalog = null;
let pinnedPastItem = null; // a run picked elsewhere (the run graph) that the past list must show
const gensCache = {}; // runId -> gens[]
const charts = {};
const localTrace = [];
let fpsEma = 0;

// ---- scrub history: one rendered frame per tick of the current episode ----
const history = new Map(); // tick -> { meta, img: ImageData }
let historyMin = 0;
let liveTick = 0;      // newest tick the server has simulated
let viewTick = null;   // tick being viewed while scrubbing (null = live)
const HISTORY_BYTES = 160e6;
const latticeStage = document.getElementById("latticeStage");
const stageWrap = document.getElementById("stageWrap");

const LAYERS = [
  { key: "waves", label: "Q", title: "Waves overlay (Q)" },
  { key: "port_glow", label: "W", title: "Port glow overlay (W)" },
  { key: "threshold", label: "T", title: "Threshold overlay (T)" },
  { key: "modulation", label: "H", title: "Modulation overlay (H)" },
  { key: "conducts", label: "C", title: "Conductance heat map + flow field (C)" },
];

// Port colors come from style.css (--c-a/--c-b/--c-p/--c-s), which match the
// field colors in render.py: A wave cyan, B wave orange, P glow magenta, S glow violet.
const cssVar = (name, fallback) =>
  getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
const C = {
  muted: "#7d8590",
  grid: "rgba(255,255,255,0.06)",
  a: cssVar("--c-a", "#34d399"),
  b: cssVar("--c-b", "#b4bcc6"),
  p: cssVar("--c-p", "#fb7185"),
  s: cssVar("--c-s", "#c084fc"),
  err: "#f07178",
  good: "#3dd68c",
  cov: "#e3b341",
  cases: "#3dd68c",
  train: "#7d8590",
};

function resizeCharts() {
  requestAnimationFrame(() => {
    Object.values(charts).forEach((c) => c.resize());
  });
}

function redrawCanvas() {
  if (!lattice.width) return;
  ctx.imageSmoothingEnabled = false;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(lattice, 0, 0, canvas.width, canvas.height);
  if (frame) drawArrows(frame.arrows, frame.grid || lattice.width);
  if (frame) drawMarkers(frame);
}

let docsMode = false;
// The notes are one block with one width, whatever sits to their left (run list + training panel in notes
// mode, the run graph in graph mode), so switching between those never moves or redraws them.
// chosen with the divider (px); null = default. The key's "2": widths saved before the 50/50 default are ignored.
let notesW = Number(localStorage.getItem("notesW2")) || null;

function notesWidth() {
  const shellW = document.querySelector(".app-shell")?.clientWidth || window.innerWidth;
  const sideW = parseFloat(getComputedStyle(document.documentElement).getPropertyValue("--side-w")) || shellW / 4.5;
  // notes and the run panel (the sim) split the space beside the run list 50/50. The same in graph mode (where
  // the list is hidden), so switching views never changes the notes width.
  const def = (shellW - sideW) / 2;
  return Math.round(Math.max(320, Math.min(shellW - sideW - 240, notesW ?? def)));
}

function applyNotesWidth() {
  const view = document.getElementById("docView");
  if (!view) return;
  const w = notesWidth();
  view.style.flex = `0 0 ${w}px`;
  view.style.width = `${w}px`;
  const right = document.getElementById("rightSidebar");
  if (docsMode && right) { right.style.flex = "1 1 0"; right.style.width = "auto"; } // fills up to the notes
  if (graphMode && cy) cy.resize();
}

function fitTopHead() {
  const th = document.getElementById("topHead");
  const right = document.getElementById(graphMode ? "graphView" : "rightSidebar"); // one header for History and Map
  if (!th || !right) return;
  th.style.width = `${Math.round(right.getBoundingClientRect().right - th.parentElement.getBoundingClientRect().left)}px`;
}
if (window.ResizeObserver) {
  const ro = new ResizeObserver(fitTopHead);
  ro.observe(document.getElementById("rightSidebar"));
  ro.observe(document.getElementById("graphView"));
}

function fitLattice() {
  const shell = document.querySelector(".app-shell");
  const left = document.getElementById("leftSidebar");
  const right = document.getElementById("rightSidebar");
  if (!shell || !latticeStage) return;

  // The run list keeps the width it had beside the old square sim column; the run panel takes the rest
  // (or shares it with the notes).
  const shellH = shell.clientHeight;
  const shellW = shell.clientWidth;
  const side = Math.max(200, Math.min(shellH - 66, shellW - 440));
  const leftW = Math.floor(Math.max(440, shellW - side) / 2);
  if (left) {
    left.style.flex = `0 0 ${leftW}px`;
    left.style.width = `${leftW}px`;
  }
  if (right) {
    right.style.flex = "1 1 0";
    right.style.width = "auto";
  }
  document.documentElement.style.setProperty("--side-w", `${leftW}px`);
  applyNotesWidth();
  fitTopHead();

  fitSimMax();
  fitSimCanvas();
  resizeCharts();
}

// The sim is a square as wide as the panel (CSS), at most as tall as leaves the episode under it ~170px.
function fitSimMax() {
  const right = document.getElementById("rightSidebar");
  const H = right?.getBoundingClientRect().height || window.innerHeight;
  document.documentElement.style.setProperty("--sim-max", `${Math.max(160, Math.floor(H - 44 - 170))}px`);
}

// Keep the canvas's pixel buffer matched to the square's on-screen size, whenever it changes size
// (window resize, the notes divider, opening or closing panes).
function fitSimCanvas() {
  if (!stageWrap) return;
  const px = Math.round(stageWrap.getBoundingClientRect().width);
  if (!px) return; // hidden (graph mode)
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const buf = Math.max(64, Math.round(px * dpr));
  if (canvas.width !== buf || canvas.height !== buf) {
    canvas.width = buf;
    canvas.height = buf;
    redrawCanvas();
  }
}
if (window.ResizeObserver && stageWrap) new ResizeObserver(fitSimCanvas).observe(stageWrap);

// ---- loading states ----
let stageLoads = 0;
async function withStageLoading(text, fn) {
  const el = document.getElementById("latticeStage");
  const label = document.getElementById("stageLoadingText");
  stageLoads += 1;
  if (label) label.textContent = text;
  el?.classList.add("is-loading");
  try {
    return await fn();
  } finally {
    stageLoads -= 1;
    if (stageLoads <= 0) el?.classList.remove("is-loading");
  }
}
const loadingRuns = new Set();
// The checkpoint the user just clicked: highlighted at once, before Python finishes loading it.
let pendingCkptPath = null;
function activeCkptPath() {
  return pendingCkptPath || frame?.ckpt_path || null;
}
function markCkptActive(path) {
  document.querySelectorAll(".ckpt-submenu .ckpt-row > a").forEach((a) => {
    a.classList.toggle("active", a.dataset.path === path);
  });
}
function skeletonRows(n) {
  const ws = [46, 38, 52, 42, 48];
  let html = "";
  for (let i = 0; i < n; i++) {
    html += `<li class="skel-row" aria-hidden="true"><span class="skel skel-line" style="width:${ws[i % ws.length]}%"></span><span class="skel skel-line skel-meta"></span></li>`;
  }
  return html;
}

// ---- transport: in-process Python bridge (desktop app) or HTTP (browser + server.py) ----
const DESKTOP =
  location.protocol === "file:" ||
  new URLSearchParams(location.search).has("desktop") ||
  "pywebview" in window;
const bridgeReady = !DESKTOP
  ? Promise.resolve()
  : new Promise((resolve) => {
      if (window.pywebview?.api?.call) resolve();
      else window.addEventListener("pywebviewready", () => resolve(), { once: true });
    });

async function bridgeCall(method, path, body) {
  await bridgeReady;
  const r = await window.pywebview.api.call(method, path, body ?? null);
  if (!r || !r.ok) throw new Error(r?.error || `bridge call failed: ${method} ${path}`);
  return r;
}

function base64ToBuffer(b64) {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out.buffer;
}

async function api(path, opts = {}) {
  if (DESKTOP) return (await bridgeCall(opts.method || "GET", path, opts.body)).json;
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  if (!res.ok) throw new Error((await res.text()) || res.statusText);
  return res.json();
}

// Binary endpoints: returns { buf: ArrayBuffer, header(name) }.
async function apiBinary(path, opts = {}) {
  if (DESKTOP) {
    const r = await bridgeCall(opts.method || "GET", path, opts.body);
    return { buf: base64ToBuffer(r.binary), header: (k) => r.headers?.[k.toLowerCase()] ?? null };
  }
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    cache: "no-store",
    ...opts,
  });
  if (!res.ok) throw new Error(await res.text());
  return { buf: await res.arrayBuffer(), header: (k) => res.headers.get(k) };
}

function chartOpts(yMin, yMax, legend = true) {
  return {
    responsive: true,
    maintainAspectRatio: false,
    animation: false,
    interaction: { mode: "index", intersect: false },
    plugins: {
      legend: {
        display: legend,
        position: "bottom",
        labels: {
          boxWidth: 8,
          boxHeight: 8,
          usePointStyle: true,
          pointStyle: "circle",
          color: C.muted,
          font: { family: "var(--bs-font-monospace)", size: 10 },
          padding: 10,
        },
      },
      tooltip: {
        backgroundColor: "#161b22",
        borderColor: "#30363d",
        borderWidth: 1,
        titleColor: "#e6edf3",
        bodyColor: "#c9d1d9",
        titleFont: { family: "var(--bs-font-monospace)", size: 10 },
        bodyFont: { family: "var(--bs-font-monospace)", size: 10 },
        padding: 8,
      },
    },
    scales: {
      x: { display: false, grid: { display: false } },
      y: {
        min: yMin,
        max: yMax,
        ticks: {
          color: C.muted,
          font: { family: "var(--bs-font-monospace)", size: 9 },
          maxTicksLimit: 4,
        },
        grid: { color: C.grid },
        border: { display: false },
      },
    },
    elements: {
      line: { tension: 0.25, borderWidth: 1.6 },
      point: { radius: 0, hitRadius: 6, hoverRadius: 2.5 },
    },
  };
}

function ensureChart(id, datasets, yMin, yMax, legend = true) {
  const el = document.getElementById(id);
  if (!el || charts[id]) return charts[id];
  charts[id] = new Chart(el, {
    type: "line",
    data: { labels: [], datasets },
    options: chartOpts(yMin, yMax, legend),
  });
  return charts[id];
}

function fillSeries(vals) {
  let last = null;
  return (vals || []).map((v) => {
    if (v == null || Number.isNaN(Number(v))) return last;
    last = Number(v);
    return last;
  });
}

// ---- What an experiment (lab/experiments) declares: its controls and charts. The viewer only draws them. ----
async function runControl(id) {
  stopPlay();
  await applyFrame((await api("/api/control", { method: "POST", body: JSON.stringify({ id }) })).frame);
}
// A sim that declares drag "turn" (a 3-D view) turns its camera while you drag it, and goes back to its starting
// view on double-click. Only the picture is refetched: the episode, its charts and play carry on.
(function initStageTurn() {
  const cv = document.getElementById("grid");
  if (!cv) return;
  const turnable = () => frame?.hosted?.drag === "turn";
  let drag = null, pending = { dx: 0, dy: 0 }, busy = false;
  const send = async (id, value) => {
    const f = (await api("/api/control", { method: "POST", body: JSON.stringify({ id, value }) })).frame;
    if (f) { frame = f; await fetchLatticePaint(f); }
  };
  const flush = async () => { // one request in flight; moves made meanwhile are summed into the next
    if (busy || (!pending.dx && !pending.dy)) return;
    const v = pending; pending = { dx: 0, dy: 0 }; busy = true;
    try { await send("view:turn", v); } catch (e) { console.error(e); } finally { busy = false; flush(); }
  };
  cv.addEventListener("pointerdown", (ev) => {
    if (!turnable() || ev.button !== 0) return;
    drag = { x: ev.clientX, y: ev.clientY };
    cv.setPointerCapture(ev.pointerId);
    cv.classList.add("is-turning");
    ev.preventDefault();
  });
  cv.addEventListener("pointermove", (ev) => {
    if (!drag) return;
    const r = cv.getBoundingClientRect(), k = (frame?.image_w || r.width) / Math.max(1, r.width); // in the frame's own pixels
    pending.dx += (ev.clientX - drag.x) * k; pending.dy += (ev.clientY - drag.y) * k;
    drag = { x: ev.clientX, y: ev.clientY };
    flush();
  });
  const end = (ev) => { if (!drag) return; drag = null; cv.classList.remove("is-turning"); try { cv.releasePointerCapture(ev.pointerId); } catch (_) {} };
  cv.addEventListener("pointerup", end);
  cv.addEventListener("pointercancel", end);
  cv.addEventListener("dblclick", () => { if (turnable()) send("view:reset").catch(console.error); });
})();

let ctlSig = "";
function buildControls(f) {
  const root = document.getElementById("ctlRows");
  if (!root) return;
  const ctls = (f?.hosted?.controls || []).filter((c) => c.button !== false);
  const sig = JSON.stringify(ctls);
  if (sig === ctlSig) return;
  ctlSig = sig;
  root.replaceChildren();
  root.hidden = !ctls.length;
  // the generic layout / random-weights buttons are for runs no experiment owns; an experiment declares its own
  document.getElementById("layoutRows")?.toggleAttribute("hidden", !!f?.hosted?.controls);
  for (const c of ctls) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "btn btn-outline-secondary";
    if (c.icon) { const i = document.createElement("i"); i.className = `bi ${c.icon}`; b.append(i); b.setAttribute("aria-label", c.title || c.label); }
    else b.textContent = c.label;
    b.title = `${c.title || c.label}${c.key ? ` (${c.key.toUpperCase()})` : ""}`;
    b.addEventListener("click", () => runControl(c.id));
    root.append(b);
  }
}
// Charts an experiment declares: [{label, min, max, series: [{key | data, label, color, fill}], x?}].
const labCharts = {}; // container id -> { sig, charts: [Chart] }
function labChartsInto(containerId, specs, rows) {
  const root = document.getElementById(containerId);
  if (!root) return;
  const sig = JSON.stringify((specs || []).map((c) => [c.label, c.min, c.max, c.series.map((x) => [x.key, x.label, x.color])]));
  let slot = labCharts[containerId];
  if (!slot || slot.sig !== sig) {
    for (const ch of slot?.charts || []) ch.destroy();
    root.replaceChildren();
    slot = labCharts[containerId] = { sig, charts: [] };
    for (const c of specs || []) {
      const lab = document.createElement("div");
      lab.className = "chart-label";
      lab.textContent = c.label;
      const box = document.createElement("div");
      box.className = "chart-box mb-3";
      const cv = document.createElement("canvas");
      box.append(cv);
      root.append(lab, box);
      const ds = c.series.map((x) => ({ label: x.label, data: [], borderColor: x.color, fill: !!x.fill,
        backgroundColor: x.fill ? x.color + "1f" : undefined }));
      slot.charts.push(new Chart(cv, { type: "line", data: { labels: [], datasets: ds },
        options: chartOpts(c.min ?? undefined, c.max ?? undefined, c.series.length > 1) }));
    }
  }
  (specs || []).forEach((c, i) => {
    const ch = slot.charts[i];
    if (!ch) return;
    ch.data.labels = c.x ? c.x.map(String) : (rows || []).map((r) => r.tick);
    c.series.forEach((x, j) => {
      ch.data.datasets[j].data = x.data ? fillSeries(x.data) : (rows || []).map((r) => r[x.key] ?? null);
    });
    ch.options.scales.y.min = c.min ?? undefined;
    ch.options.scales.y.max = c.max ?? undefined;
    ch.update("none");
  });
}

// ---- Live episode scores: each case (A B bits -> wanted port) is scored from the episode
// being played: 1 - err, where err is the sim's own max |port peak - target| so far.
// A case keeps its last score until the layout or checkpoint changes.
let caseDefs = [{ name: "10", want: "P" }, { name: "11", want: "S" }];
const liveCase = {}; // name -> { score, tick }
let liveCaseKey = "";
let epRowsSig = "";
function caseNameOf(f) {
  if (f?.hosted) return f.hosted.case || "";
  return f?.bits ? `${f.bits.a ? 1 : 0}${f.bits.b ? 1 : 0}` : "";
}
function syncCaseDefs(f) {
  if (!f?.hosted) return; // current code: the run panel sets the cases
  const next = (f.hosted.cases || []).map((c) => ({ name: c.id, want: c.want || "—", label: c.label }));
  if (next.map((c) => c.name + c.want).join("|") !== caseDefs.map((c) => c.name + c.want).join("|")) caseDefs = next;
}
function updateLiveCase(f) {
  syncCaseDefs(f);
  if (!f || f.err == null || (!f.bits && !f.hosted)) return;
  const key = `${f.ckpt_path || f.ckpt_id || ""}|${JSON.stringify(f.ports || {})}`;
  if (key !== liveCaseKey) {
    liveCaseKey = key;
    for (const k of Object.keys(liveCase)) delete liveCase[k];
  }
  const name = caseNameOf(f);
  if (!f.tick) { delete liveCase[name]; return; } // tick 0: nothing measured yet
  const own = f.hosted?.series ? f.hosted.score : undefined; // an experiment gives its own score (null: none)
  if (own === null) return;
  liveCase[name] = { score: own !== undefined ? Number(own) : Math.max(0, Math.min(1, 1 - Number(f.err))), tick: f.tick };
}
function renderEpisodeCases() {
  const epList = document.getElementById("epList");
  if (!epList) return;
  const sig = caseDefs.map((c) => c.name + c.want).join("|");
  if (sig !== epRowsSig) {
    epRowsSig = sig;
    epList.innerHTML = "";
    for (const c of caseDefs) {
      const li = document.createElement("li");
      li.className = "ep-case";
      li.dataset.case = c.name;
      li.title = `${c.label || `A=${c.name[0]} B=${c.name[1]} should reach ${c.want}`}. Click to play this case. Live score: 1 − error.`;
      li.style.cursor = "pointer";
      li.onclick = () => runBusy(li, async () => {
        stopPlay();
        await applyFrame((await api("/api/case", { method: "POST", body: JSON.stringify({ id: c.name }) })).frame);
      });
      li.innerHTML = `<span class="ep-name"></span><span class="ep-want">→ <span class="port-${c.want.toLowerCase().replace(/[^a-z]/g, "")}"></span></span>` +
        `<span class="ep-bar"><span class="ep-fill"></span></span>` +
        `<span class="ep-score font-monospace">—</span>`;
      li.querySelector(".ep-name").textContent = c.name;
      li.querySelector(".ep-want span").textContent = c.want;
      epList.appendChild(li);
    }
  }
  const nowName = caseNameOf(frame);
  for (const li of epList.querySelectorAll(".ep-case")) {
    const r = liveCase[li.dataset.case];
    const tone = r ? scoreClass(r.score) : "";
    const fill = li.querySelector(".ep-fill");
    const sc = li.querySelector(".ep-score");
    fill.className = `ep-fill ${tone}`;
    fill.style.width = `${r ? (r.score * 100).toFixed(0) : 0}%`;
    sc.className = `ep-score font-monospace ${tone}`;
    sc.textContent = r ? r.score.toFixed(2) : "—";
    li.classList.toggle("is-current", li.dataset.case === nowName);
  }
}

let epDrawAt = 0;
let epDrawQueued = false;
function drawEpisodeCharts() {
  epDrawAt = performance.now();
  const own = frame?.hosted?.episode_charts;
  document.getElementById("epFixedCharts")?.toggleAttribute("hidden", !!own);
  if (own) { labChartsInto("epLabCharts", own, localTrace); return; } // the experiment's own charts
  labChartsInto("epLabCharts", [], []);
  const labels = localTrace.map((t) => t.tick);
  updateChart("errChart", labels, [localTrace.map((t) => t.err)], 0, 1.05);
  updateChart("chanChart", labels, [
    localTrace.map((t) => t.A),
    localTrace.map((t) => t.B),
    localTrace.map((t) => t.P),
    localTrace.map((t) => t.S),
  ], -0.05, 1.05);
}
function episodePaneOpen() {
  const c = document.getElementById("secEpisode");
  return !!(c && c.offsetParent && c.getBoundingClientRect().height > 0);
}
function scheduleEpisodeCharts() {
  if (epDrawQueued || !episodePaneOpen()) return;
  const wait = Math.max(0, 66 - (performance.now() - epDrawAt));
  epDrawQueued = true;
  setTimeout(() => requestAnimationFrame(() => {
    epDrawQueued = false;
    drawEpisodeCharts();
  }), wait);
}

function updateChart(id, labels, series, yMin, yMax) {
  const chart = charts[id];
  if (!chart) return;
  chart.data.labels = labels;
  series.forEach((s, i) => {
    if (chart.data.datasets[i]) chart.data.datasets[i].data = s;
  });
  chart.options.scales.y.min = yMin;
  chart.options.scales.y.max = yMax;
  chart.update("none");
}

function initCharts() {
  ensureChart("errChart", [
    { label: "err", data: [], borderColor: C.err, backgroundColor: "rgba(240,113,120,0.12)", fill: true },
  ], 0, 1.05, false);

  ensureChart("chanChart", [
    { label: "A", data: [], borderColor: C.a },
    { label: "B", data: [], borderColor: C.b },
    { label: "P", data: [], borderColor: C.p },
    { label: "S", data: [], borderColor: C.s },
  ], -0.05, 1.05);

  ensureChart("fitChart", [
    { label: "score", data: [], borderColor: C.cases, backgroundColor: "rgba(61,214,140,0.10)", fill: true },
  ], 0, 1.05);
}

function scoreClass(v) { // the Explorer's GRAPH_SOLVE uses these same bands and colours
  if (v == null || Number.isNaN(v)) return "";
  if (v >= 0.99) return "text-success";
  if (v >= 0.7) return "text-warning";
  return "text-danger";
}

function buildLayers(views) {
  const root = document.getElementById("layerRows");
  root.innerHTML = "";
  const own = frame?.hosted?.layer_defs; // an experiment's own layers: [{key, label, hotkey, title}]
  const only = !own && frame?.hosted ? new Set(frame.hosted.layers || []) : null;
  const defs = own ? own.map((d) => ({ key: d.key, label: d.label || (d.hotkey || d.key).toUpperCase(),
    title: `${d.title || d.key}${d.hotkey ? ` (${d.hotkey.toUpperCase()})` : ""}` })) : LAYERS;
  for (const L of defs) {
    if (only && !only.has(L.key)) continue;
    const on = !!(views && views[L.key]);
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn btn-sm " + (on ? "btn-info" : "btn-outline-secondary");
    btn.textContent = L.label;
    btn.title = L.title;
    btn.setAttribute("aria-label", L.title);
    btn.setAttribute("aria-pressed", on ? "true" : "false");
    btn.onclick = () => runBusy(btn, async () => {
      const next = btn.getAttribute("aria-pressed") !== "true"; // optimistic flip
      btn.className = "btn btn-sm " + (next ? "btn-info" : "btn-outline-secondary") + " is-busy";
      btn.setAttribute("aria-pressed", next ? "true" : "false");
      await applyFrame((await api("/api/view", { method: "POST", body: JSON.stringify({ name: L.key }) })).frame);
    });
    root.appendChild(btn);
  }
}

function drawArrows(arrows, n) {
  if (!arrows?.length) return;
  const sx = canvas.width / n;
  const sy = canvas.height / n;
  // C overlay: a vector field sampled every `stride` cells; an arrow's length is its bias
  // relative to the strongest in the frame (a full-length arrow spans ~0.9 of the spacing).
  const stride = Number(frame?.arrow_stride) || Number(frame?.notes?.C_stride) || 1;
  const span = Math.min(sx, sy) * stride * 0.9;
  const head = Math.max(3, Math.min(sx, sy) * stride * 0.22);
  ctx.save();
  ctx.strokeStyle = "rgba(255,255,255,0.9)";
  ctx.fillStyle = "rgba(255,255,255,0.9)";
  ctx.lineWidth = Math.max(1, Math.min(sx, sy) * 0.18);
  ctx.lineCap = "round";
  for (const a of arrows) {
    const m = Math.hypot(a.vx, a.vy);
    if (!m) continue;
    const len = span * Math.min(1, m);
    const ux = a.vx / m, uy = a.vy / m;
    // Centre each arrow on its sample cell so the field reads evenly.
    const cx = (a.x + 0.5) * sx, cy = (a.y + 0.5) * sy;
    const bx = cx - ux * len / 2, by = cy - uy * len / 2;
    const ex = cx + ux * len / 2, ey = cy + uy * len / 2;
    const h = Math.min(head, len * 0.6);
    ctx.beginPath();
    ctx.moveTo(bx, by);
    ctx.lineTo(ex - ux * h * 0.6, ey - uy * h * 0.6);
    ctx.stroke();
    const ang = Math.atan2(uy, ux);
    ctx.beginPath();
    ctx.moveTo(ex, ey);
    ctx.lineTo(ex - h * Math.cos(ang - 0.45), ey - h * Math.sin(ang - 0.45));
    ctx.lineTo(ex - h * Math.cos(ang + 0.45), ey - h * Math.sin(ang + 0.45));
    ctx.closePath();
    ctx.fill();
  }
  ctx.restore();
}

function drawMarkers(f) {
  const sx = canvas.width / f.grid;
  const sy = canvas.height / f.grid;
  const mark = (pos, label, color, on, alpha = 1) => {
    const [py, px] = pos;
    const cx = (px + 0.5) * sx;
    const cy = (py + 0.5) * sy;
    const s = Math.max(4, Math.min(sx, sy) * 1.3);
    ctx.globalAlpha = alpha;
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = 2;
    // Translucent dark backing so the letter reads even on a bright, active cell.
    ctx.fillStyle = "rgba(11, 15, 21, 0.6)";
    ctx.fillRect(cx - s, cy - s, s * 2, s * 2);
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.rect(cx - s, cy - s, s * 2, s * 2);
    if (!on) ctx.setLineDash([3, 3]);
    ctx.stroke();
    ctx.setLineDash([]);
    // Letter centered inside the box in DIN Alternate (installed on macOS in bold only).
    const fs = Math.max(8, Math.round(s * 2 * 0.64));
    ctx.font = `700 ${fs}px "DIN Alternate", "DIN Condensed", "Helvetica Neue", Arial, sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "alphabetic";
    const m = ctx.measureText(label);
    const asc = m.actualBoundingBoxAscent || fs * 0.72;
    const desc = m.actualBoundingBoxDescent || 0;
    const ty = cy + (asc - desc) / 2; // optical vertical center of the glyph
    // Soft shadow instead of a hard outline keeps it legible over the wave overlay.
    ctx.shadowColor = "rgba(0, 0, 0, 0.75)";
    ctx.shadowBlur = Math.max(2, fs * 0.25);
    ctx.fillText(label, cx, ty);
    ctx.shadowColor = "transparent";
    ctx.shadowBlur = 0;
    ctx.textAlign = "start";
    ctx.globalAlpha = 1;
  };
  // Inputs: dashed when off. Outputs: full color when firing, dimmed when quiet.
  if (f.hosted) { // any generation: the backend says what to mark
    for (const m of f.hosted.markers || []) mark(m.pos, m.label, m.color, m.role === "input" ? m.on : true, m.role === "output" ? (m.on ? 1 : 0.6) : 1);
    return;
  }
  mark(f.ports.A, "A", C.a, !!f.bits.a);
  mark(f.ports.B, "B", C.b, !!f.bits.b);
  mark(f.ports.P, "P", C.p, true, f.active.P ? 1 : 0.6);
  mark(f.ports.S, "S", C.s, true, f.active.S ? 1 : 0.6);
}

function renderPanel(p) {
  panel = p;
  document.body.classList.remove("is-booting-panel");
  if (!p) return;

  {
    const run = p.run && p.run !== "—" && p.run !== "…" ? String(p.run) : null;
    if (run !== evRun) loadEvals(run);
    if (docsMode && run !== docRun) loadDoc(run);
  }

  const fixedTrain = document.getElementById("trainFixed");
  if (p.lab && !p.lab.error) { // the experiment reads its own training progress
    fixedTrain.hidden = true;
    renderLabTrain(p.lab);
    if (p.run && Array.isArray(p.gens) && p.gens.length) gensCache[String(p.run)] = p.gens;
    return;
  }
  fixedTrain.hidden = false;
  document.getElementById("trainLab").replaceChildren();
  labChartsInto("trainLabCharts", [], []);
  document.getElementById("pGen").textContent = `${p.gen ?? "—"}/${p.total ?? "—"}`;
  const bestEl = document.getElementById("pBest");
  bestEl.textContent = p.best != null ? Number(p.best).toFixed(3) : "—";
  bestEl.className = "stat-value font-monospace " + scoreClass(p.best);

  const verd = document.getElementById("pVerdict");
  verd.textContent = p.verdict || "—";
  const tone = p.verdict_tone || "";
  verd.className = "verdict small font-monospace mb-3 " + (
    tone === "good" ? "text-success" : tone === "warn" ? "text-warning" : tone === "bad" ? "text-danger" : "text-body-secondary"
  );

  if (frame?.hosted) syncCaseDefs(frame); // an older generation's sim lists its own cases
  else if (Array.isArray(p.cases) && p.cases.length) {
    caseDefs = p.cases.map((c) => ({ name: String(c.name), want: String(c.want ?? "").replace("->", "").trim() }));
  }
  renderEpisodeCases();

  const s = p.series || {};
  const labels = (s.steps || []).map(String);
  const score = fillSeries(s.score);
  const top = Math.max(1.05, ...score.filter((v) => v != null).map((v) => v * 1.05));
  updateChart("fitChart", labels, [score], 0, top);

  if (p.run && Array.isArray(p.gens) && p.gens.length) {
    gensCache[String(p.run)] = p.gens;
  }
}

function renderLabTrain(L) {
  const root = document.getElementById("trainLab");
  root.replaceChildren();
  const grid = document.createElement("div");
  grid.className = "stat-grid mb-2";
  for (const st of L.stats || []) {
    const d = document.createElement("div");
    d.className = "stat";
    d.innerHTML = `<div class="stat-label"></div><div class="stat-value font-monospace"></div>`;
    d.firstChild.textContent = st.label;
    d.lastChild.textContent = st.value;
    if (st.score != null) d.lastChild.className += " " + scoreClass(Number(st.score));
    grid.append(d);
  }
  const v = document.createElement("div");
  const tone = L.verdict?.tone;
  v.className = "verdict small font-monospace mb-3 " + (tone === "good" ? "text-success" : tone === "warn" ? "text-warning" : tone === "bad" ? "text-danger" : "text-body-secondary");
  v.textContent = L.verdict?.text || "";
  root.append(grid, v);
  labChartsInto("trainLabCharts", L.charts || [], []);
}

// Held-out accuracy as a percentage; CNN-ES cargo fitness (~49) as is.
function pastScore(best) {
  const v = Number(best || 0);
  return v > 1.5 ? v.toFixed(1) : `${Math.round(v * 1000) / 10}%`;
}

function ckptLabel(row) {
  const gen = row.gen ?? "?";
  if (row.fit != null) return `gen ${gen} · ${Number(row.fit).toFixed(2)}`;
  return `gen ${gen}`;
}

async function startTrain(seedPath) {
  if (!confirm("Continue training from this checkpoint?")) return;
  const body = { warm_start: true }; // the server keeps the source run's own layout
  if (seedPath) body.seed_path = seedPath;
  await applyFrame((await api("/api/train", {
    method: "POST",
    body: JSON.stringify(body),
  })).frame);
  refreshCatalog();
}

function renderCkptSubmenu(runId, loading = false) {
  const gens = gensCache[String(runId)] || [];
  const ul = document.createElement("ul");
  ul.className = "ckpt-submenu";
  if (!gens.length && loading) {
    ul.innerHTML = skeletonRows(1);
    return ul;
  }
  if (!gens.length) {
    const empty = document.createElement("li");
    empty.innerHTML = `<span class="px-2 text-body-secondary">no checkpoints</span>`;
    ul.appendChild(empty);
    return ul;
  }
  const rows = gens.slice().sort((a, b) => (b.gen ?? 0) - (a.gen ?? 0)).slice(0, 40);
  for (const row of rows) {
    const li = document.createElement("li");
    const wrap = document.createElement("div");
    wrap.className = "ckpt-row";
    const a = document.createElement("a");
    a.href = "#";
    a.textContent = ckptLabel(row);
    a.dataset.path = row.path;
    if (row.path === activeCkptPath()) a.classList.add("active");
    a.onclick = async (ev) => {
      ev.preventDefault();
      ev.stopPropagation();
      stopPlay();
      pendingCkptPath = row.path;
      markCkptActive(row.path); // instant: don't wait for the model to load
      try {
        await withStageLoading(`Loading ${ckptLabel(row)}…`, async () =>
          applyFrame((await api("/api/load", { method: "POST", body: JSON.stringify({ path: row.path }) })).frame));
        autoplay();
      } finally {
        if (pendingCkptPath === row.path) pendingCkptPath = null; // a later click owns it otherwise
        if (lastCatalog) renderRail(lastCatalog);
      }
    };
    const actions = document.createElement("span");
    actions.className = "row-actions";
    actions.append(
      rowAction("bi-play-fill", "Train", () => startTrain(row.path), "", `train|${row.path}`),
    );
    wrap.append(a, actions);
    li.appendChild(wrap);
    ul.appendChild(li);
  }
  return ul;
}

// Live is open while a run is training and closed when none is. Only a change from none to some (or back) moves
// it, so a click on its header still holds until then.
let liveHad = null;
function syncLiveOpen(has) {
  if (has === liveHad) return;
  liveHad = has;
  const sec = document.getElementById("secLive");
  const btn = document.querySelector('[data-bs-target="#secLive"]');
  if (!sec) return;
  sec.classList.toggle("show", has);
  btn?.classList.toggle("collapsed", !has);
  btn?.setAttribute("aria-expanded", has ? "true" : "false");
}

async function openRunCheckpoints(item) {
  selectedJobPath = item.path;
  expandedRunKey = item.path;
  loadingRuns.add(item.path);
  // If we already know this run's checkpoints, highlight its newest one right away.
  const known = gensCache[String(item.run ?? "")] || [];
  const newestKnown = known.reduce((b, g) => (b == null || (g.gen ?? -1) > (b.gen ?? -1) ? g : b), null);
  const pending = newestKnown?.path || null;
  if (pending) pendingCkptPath = pending;
  if (lastCatalog) renderRail(lastCatalog);
  try {
    await withStageLoading(`Loading run ${item.run}…`, () => openRunCheckpointsInner(item));
  } finally {
    loadingRuns.delete(item.path);
    if (pending && pendingCkptPath === pending) pendingCkptPath = null;
  }
  renderRail(lastCatalog || (await api("/api/catalog")));
}

async function openRunCheckpointsInner(item) {
  const data = await api("/api/show/job", { method: "POST", body: JSON.stringify({ path: item.path }) });
  if (data.panel) {
    if (data.panel.run && Array.isArray(data.panel.gens)) {
      gensCache[String(data.panel.run)] = data.panel.gens;
    }
    renderPanel(data.panel);
  }
  if ((!data.panel?.gens || !data.panel.gens.length) && item.run) {
    try {
      const g = await api(`/api/gens/${encodeURIComponent(item.run)}`);
      gensCache[String(item.run)] = (g.gens || []).map((x) => ({
        path: x.path,
        gen: x.gen,
        id: x.name,
        fit: x.score ?? null,
        rmsd: 0,
      }));
    } catch (e) {
      console.warn(e);
    }
  }
  // Load the run's newest checkpoint right away so it shows as active (blue) without
  // waiting for the background poll. Live runs are watched (which loads their newest);
  // past runs stop any other watch first so the poll doesn't swap the model back.
  let f = data.frame;
  const runId = String(item.run ?? data.panel?.run ?? "");
  const gens = gensCache[runId] || [];
  const newest = gens.reduce((best, g) => (best == null || (g.gen ?? -1) > (best.gen ?? -1) ? g : best), null);
  const isLive = (lastCatalog?.live || []).some((j) => j.path === item.path);
  if (isLive && item.run) {
    stopPlay();
    f = (await api("/api/watch", { method: "POST", body: JSON.stringify({ run: item.run }) })).frame;
  } else if (newest?.path && f?.ckpt_path !== newest.path) {
    stopPlay();
    if (f?.watching) await api("/api/unwatch", { method: "POST", body: "{}" });
    f = (await api("/api/load", { method: "POST", body: JSON.stringify({ path: newest.path }) })).frame;
  }
  await applyFrame(f);
  autoplay();
}

// A run or checkpoint just loaded: play it from t 0 (it loops until paused). Not while the graph hides the sim.
async function autoplay() {
  if (graphMode) return;
  stopPlay();
  viewTick = null;
  try { await applyFrame((await api("/api/reset", { method: "POST", body: "{}" })).frame); } catch (e) { console.warn(e); }
  startPlay();
}

// ---- button feedback: pressed flash + busy spinner while an action waits on Python ----
const busyKeys = new Set(); // survives list re-renders (rows are rebuilt every poll)

function setBusy(el, on) {
  if (!el) return;
  el.classList.toggle("is-busy", on);
  el.toggleAttribute("aria-busy", on);
  if ("disabled" in el) el.disabled = on;
  if (!on) el.classList.remove("is-busy-visible");
}

async function runBusy(el, fn, key = null) {
  if (!el || el.classList.contains("is-busy") || (key && busyKeys.has(key))) return;
  if (key) busyKeys.add(key);
  setBusy(el, true);
  // Only show the spinner if the action takes a moment, so fast clicks don't flicker.
  const reveal = setTimeout(() => {
    el.classList.add("is-busy-visible");
    if (key) document.querySelectorAll(`[data-busy-key="${CSS.escape(key)}"]`).forEach((x) => x.classList.add("is-busy-visible"));
  }, 120);
  try {
    return await fn();
  } catch (e) {
    console.error(e);
    el.classList.add("is-error");
    setTimeout(() => el.classList.remove("is-error"), 900);
  } finally {
    clearTimeout(reveal);
    setBusy(el, false);
    if (key) {
      busyKeys.delete(key);
      document.querySelectorAll(`[data-busy-key="${CSS.escape(key)}"]`).forEach((x) => setBusy(x, false));
    }
  }
}

function bindBusy(id, fn) {
  const el = document.getElementById(id);
  if (el) el.onclick = (ev) => runBusy(el, () => fn(ev));
}

function rowAction(icon, title, onClick, extraClass = "", key = null) {
  const b = document.createElement("button");
  b.type = "button";
  b.className = `btn btn-sm btn-link p-0 row-action ${extraClass || "link-secondary"}`;
  b.title = title;
  b.setAttribute("aria-label", title);
  b.innerHTML = `<i class="bi ${icon}"></i>`;
  if (key) {
    b.dataset.busyKey = key;
    if (busyKeys.has(key)) {
      setBusy(b, true);
      b.classList.add("is-busy-visible");
    }
  }
  b.onclick = (ev) => {
    ev.preventDefault();
    ev.stopPropagation();
    runBusy(b, () => onClick(ev), key);
  };
  return b;
}

function libraryEntriesForRun(cat, run) {
  const id = String(run ?? "");
  if (!id) return [];
  return (cat?.library || []).filter((e) => {
    const sess = e.session || String(e.checkpoint_id || "").split("-")[0];
    return String(sess) === id;
  });
}

async function bookmarkCurrent(defaultName) {
  const name = prompt("Bookmark name", defaultName || frame?.model_label || "model");
  if (name === null) return;
  await api("/api/library/save", { method: "POST", body: JSON.stringify({ name }) });
  refreshCatalog();
}

function renderRail(cat) {
  lastCatalog = cat;
  const watchingRun = panel?.watching ? String(panel.run || frame?.watched_run || "") : "";

  const fillJobs = (id, rows, kind) => {
    const root = document.getElementById(id);
    root.innerHTML = "";
    if (!rows?.length && !(kind === "past" && pinnedPastItem)) {
      root.innerHTML = `<li class="px-3 py-1 text-body-secondary">none</li>`;
      return;
    }
    rows = rows || [];
    let shown = kind === "past" ? rows : rows.slice(0, 20); // every past run; it's the way to open old sims
    // A run picked in the graph keeps a row even when it's past the cap or not in the catalog.
    if (kind === "past" && pinnedPastItem && !shown.some((r) => r.path === pinnedPastItem.path)) {
      shown = [...shown, rows.find((r) => r.path === pinnedPastItem.path) || pinnedPastItem];
    }
    for (const item of shown) {
      const li = document.createElement("li");
      const row = document.createElement("div");
      row.className = "run-link";
      const active = selectedJobPath && item.path === selectedJobPath;
      if (active) row.classList.add("active");
      const open = expandedRunKey === item.path;
      const meta = kind === "past" ? pastScore(item.best) : (item.stage || item.status || "");

      const title = document.createElement("a");
      title.href = "#";
      title.className = "run-title text-truncate text-decoration-none text-body flex-grow-1";
      title.innerHTML = `<i class="bi bi-chevron-${open ? "down" : "right"}" style="font-size:0.65rem;opacity:.6"></i>` +
        `<span class="run-label text-truncate"><span class="run-name text-truncate"></span><span class="run-sub text-truncate"></span></span><span class="job-meta">${meta}</span>`;
      // What the run is, then its model family (from its notes); "run <id>" only when it has no name.
      title.querySelector(".run-name").textContent = item.name || `run ${item.run}`;
      title.querySelector(".run-sub").textContent = item.name ? (item.family ? graphLaneName(item.family).head : "") : "";
      title.title = item.name ? `${item.name}${item.family ? `\n${item.family}` : ""}` : `run ${item.run}`;
      title.onclick = (ev) => ev.preventDefault(); // the whole row handles the click
      // Clicking anywhere on the row (padding, gaps, meta) expands/collapses it;
      // the row's own buttons stop propagation, so they don't toggle it.
      row.onclick = async (ev) => {
        if (ev.target.closest(".row-action")) return;
        ev.preventDefault();
        if (expandedRunKey === item.path && selectedJobPath === item.path) {
          expandedRunKey = null;
          renderRail(lastCatalog);
          return;
        }
        await openRunCheckpoints(item);
      };

      const actions = document.createElement("span");
      actions.className = "row-actions";

      if (kind === "live") {
        const isWatching = watchingRun && String(item.run) === watchingRun;
        actions.appendChild(rowAction(
          isWatching ? "bi-eye-fill" : "bi-eye",
          isWatching ? "Unwatch" : "Watch",
          async () => {
            if (isWatching) {
              await applyFrame((await api("/api/unwatch", { method: "POST", body: "{}" })).frame);
            } else {
              await applyFrame((await api("/api/watch", {
                method: "POST",
                body: JSON.stringify({ run: item.run }),
              })).frame);
            }
            refreshCatalog();
          },
          isWatching ? "link-primary is-on" : "link-secondary",
          `watch|${item.path}`,
        ));
        actions.appendChild(rowAction("bi-stop-fill", "Stop", async () => {
          if (!confirm(`Stop ${item.run} (pid ${item.pid})?`)) return;
          await applyFrame((await api("/api/train/stop", {
            method: "POST",
            body: JSON.stringify({ id: item.id, pid: item.pid }),
          })).frame);
          refreshCatalog();
        }, "link-danger", `stop|${item.path}`));
      }

      actions.appendChild(rowAction("bi-play-fill", "Train", async () => {
        if (selectedJobPath !== item.path) await openRunCheckpoints(item);
        const gens = gensCache[String(item.run)] || [];
        const best = gens.slice().sort((a, b) => (b.gen ?? 0) - (a.gen ?? 0))[0];
        await startTrain(best?.path || frame?.ckpt_path || null);
      }, "", `train|${item.path}`));
      // Bookmark toggles: filled when this run has a library entry; clicking a filled one removes it.
      const saved = libraryEntriesForRun(cat, item.run);
      actions.appendChild(rowAction(
        saved.length ? "bi-bookmark-fill" : "bi-bookmark",
        saved.length ? "Remove bookmark" : "Bookmark",
        async () => {
          if (saved.length) {
            for (const e of saved) {
              await api("/api/library/delete", { method: "POST", body: JSON.stringify({ id: e.id }) });
            }
          } else {
            if (selectedJobPath !== item.path) await openRunCheckpoints(item);
            await bookmarkCurrent(`run ${item.run}`);
          }
          await refreshCatalog();
        },
        "link-secondary", // same grey as the empty bookmark; only the icon fills
        `bookmark|${item.path}`,
      ));

      row.append(title, actions);
      li.appendChild(row);
      if (open) li.appendChild(renderCkptSubmenu(item.run, loadingRuns.has(item.path)));
      root.appendChild(li);
    }
  };

  fillJobs("liveList", cat.live || [], "live");
  syncLiveOpen((cat.live || []).length > 0);
  fillJobs("pastList", (cat.past || []).filter((it) => runPasses(it.run, cat)), "past");

  const lib = document.getElementById("libList");
  lib.innerHTML = "";
  const entries = cat.library || [];
  if (!entries.length) {
    lib.innerHTML = `<li class="px-3 py-1 text-body-secondary">none</li>`;
    return;
  }
  for (const item of entries) {
    const li = document.createElement("li");
    const el = document.createElement("div");
    el.className = "run-link";
    const title = document.createElement("a");
    title.href = "#";
    title.className = "run-title text-truncate flex-grow-1 text-decoration-none text-body";
    title.textContent = item.name;
    title.onclick = async (ev) => {
      ev.preventDefault();
      stopPlay();
      await withStageLoading(`Loading ${item.name}…`, async () =>
        applyFrame((await api("/api/library/load", { method: "POST", body: JSON.stringify({ id: item.id }) })).frame));
    };
    const actions = document.createElement("span");
    actions.className = "row-actions";
    actions.append(
      rowAction("bi-box-arrow-in-right", "Load", () => title.click()),
      rowAction("bi-pencil", "Rename", async () => {
        const name = prompt("Rename", item.name);
        if (!name) return;
        await api("/api/library/rename", { method: "POST", body: JSON.stringify({ id: item.id, name }) });
        refreshCatalog();
      }),
      rowAction("bi-trash", "Delete", async () => {
        if (!confirm(`Delete ${item.name}?`)) return;
        await api("/api/library/delete", { method: "POST", body: JSON.stringify({ id: item.id }) });
        refreshCatalog();
      }, "link-danger"),
    );
    el.append(title, actions);
    li.appendChild(el);
    lib.appendChild(li);
  }
}

let catalogSig = "";
async function refreshCatalog({ force = true } = {}) { // the timer passes force: false
  const cat = await api("/api/catalog");
  const sig = JSON.stringify(cat);
  if (!force && sig === catalogSig) return; // unchanged: leave the list (its scroll and hover) alone
  catalogSig = sig;
  renderRail(cat);
}

function paintPixels(src, w, h, f) {
  const need = w * h * 4;
  if (!src || src.length < need) return;
  if (lattice.width !== w || lattice.height !== h) {
    lattice.width = w;
    lattice.height = h;
  }
  // createImageData owns its buffer — avoids ImageData/shared-TypedArray corruption.
  const img = latticeCtx.createImageData(w, h);
  img.data.set(src.subarray(0, need));
  latticeCtx.putImageData(img, 0, 0);
  redrawCanvas();
}

async function fetchLatticePaint(f) {
  const res = await apiBinary("/api/lattice");
  const w = Number(res.header("X-Image-W")) || f.grid;
  const h = Number(res.header("X-Image-H")) || f.grid;
  paintPixels(new Uint8ClampedArray(res.buf), w, h, f);
}

function parseTickPacket(buf) {
  const view = new DataView(buf);
  const w = view.getUint32(0);
  const h = view.getUint32(4);
  const metaLen = view.getUint32(8);
  const metaBytes = new Uint8Array(buf, 12, metaLen);
  const meta = JSON.parse(new TextDecoder().decode(metaBytes));
  const pixels = new Uint8ClampedArray(buf, 12 + metaLen);
  return { meta, pixels, w, h };
}

async function tickBin(n = 1, light = true) {
  const res = await apiBinary("/api/tick", { method: "POST", body: JSON.stringify({ n, light, past_end: !loopAtEnd }) });
  return parseTickPacket(res.buf);
}

function recordHistory(f) {
  const t = Number(f.tick) || 0;
  if (t === 0 || t < liveTick) {
    // New episode (or the server restarted it): drop the old timeline.
    if (t === 0 || !history.has(t)) {
      history.clear();
      historyMin = t;
    }
  }
  viewTick = null;
  liveTick = t;
  if (lattice.width) {
    history.set(t, { meta: f, img: latticeCtx.getImageData(0, 0, lattice.width, lattice.height) });
    for (const k of history.keys()) if (k > t) history.delete(k);
    const maxFrames = Math.max(200, Math.floor(HISTORY_BYTES / (lattice.width * lattice.height * 4)));
    while (history.size > maxFrames) {
      history.delete(historyMin);
      historyMin += 1;
    }
  }
  renderScrub();
}

function scrubDomain() {
  const horizon = Number(frame?.route_steps) || 96;
  return Math.max(1, liveTick, horizon);
}

function renderScrub() {
  const bar = document.getElementById("scrub");
  if (!bar) return;
  const D = scrubDomain();
  const shown = viewTick ?? liveTick;
  document.getElementById("scrubBuffered").style.width = `${(liveTick / D) * 100}%`;
  document.getElementById("scrubFill").style.width = `${(shown / D) * 100}%`;
  const horizon = Number(frame?.route_steps) || 96;
  const hz = document.getElementById("scrubHorizon");
  hz.style.left = `${(horizon / D) * 100}%`;
  hz.hidden = horizon >= D && liveTick < horizon;
  document.getElementById("scrubLabel").textContent =
    viewTick == null ? `t ${liveTick}` : `t ${viewTick} / ${liveTick}`;
  bar.classList.toggle("is-scrubbed", viewTick != null);
  bar.setAttribute("aria-valuemax", String(liveTick));
  bar.setAttribute("aria-valuenow", String(shown));
}

function showHistoryTick(t) {
  const lo = Math.max(historyMin, 0);
  t = Math.max(lo, Math.min(liveTick, Math.round(t)));
  const entry = history.get(t);
  if (!entry) return;
  viewTick = t === liveTick ? null : t;
  frame = entry.meta;
  if (lattice.width !== entry.img.width || lattice.height !== entry.img.height) {
    lattice.width = entry.img.width;
    lattice.height = entry.img.height;
  }
  latticeCtx.putImageData(entry.img, 0, 0);
  redrawCanvas();
  document.getElementById("tick").textContent = `t ${t}`;
  renderScrub();
}

// Bring the server back to the tick being viewed (the sim is deterministic,
// so replaying from tick 0 reproduces it exactly), then drop the newer frames.
async function syncServerToView() {
  if (viewTick == null) return;
  const target = viewTick;
  await withStageLoading(`Rewinding to t ${target}…`, async () => {
    await api("/api/reset", { method: "POST", body: "{}" });
    let at = 0;
    while (at < target) {
      const n = Math.min(96, target - at);
      await api("/api/step", { method: "POST", body: JSON.stringify({ n, light: true }) });
      at += n;
    }
  });
  for (const k of history.keys()) if (k > target) history.delete(k);
  liveTick = target;
  viewTick = null;
}

async function stepOnce() {
  stopPlay();
  await syncServerToView();
  await applyFrame((await api("/api/step", { method: "POST", body: JSON.stringify({ n: 1, light: false }) })).frame);
}

function initScrub() {
  const bar = document.getElementById("scrub");
  if (!bar) return;
  let dragging = false;
  const tickAt = (ev) => {
    const r = bar.getBoundingClientRect();
    const x = Math.max(0, Math.min(r.width, ev.clientX - r.left));
    return (x / r.width) * scrubDomain();
  };
  bar.addEventListener("pointerdown", (ev) => {
    if (!history.size) return;
    stopPlay();
    dragging = true;
    bar.classList.add("dragging");
    bar.setPointerCapture?.(ev.pointerId);
    showHistoryTick(tickAt(ev));
    ev.preventDefault();
  });
  bar.addEventListener("pointermove", (ev) => {
    if (dragging) showHistoryTick(tickAt(ev));
  });
  const end = () => {
    dragging = false;
    bar.classList.remove("dragging");
  };
  bar.addEventListener("pointerup", end);
  bar.addEventListener("pointercancel", end);
  bar.addEventListener("keydown", (ev) => {
    if (ev.key !== "ArrowLeft" && ev.key !== "ArrowRight") return;
    ev.preventDefault();
    ev.stopPropagation();
    stopPlay();
    const step = ev.shiftKey ? 10 : 1;
    showHistoryTick((viewTick ?? liveTick) + (ev.key === "ArrowLeft" ? -step : step));
  });
  renderScrub();
}

async function applyFrame(f, opts = {}) {
  if (!f) return;
  const light = !!(opts.light || f.light);
  frame = f;
  document.body.classList.remove("is-booting-frame");

  if (!light) {
    if (f.panel) {
      renderPanel(f.panel);
      if (f.panel.path) selectedJobPath = f.panel.path;
    }
    if (f.views) buildLayers(f.views);
  }
  buildControls(f);
  document.getElementById("grid")?.classList.toggle("is-turnable", f.hosted?.drag === "turn");

  if (f.tick === 0) localTrace.length = 0;
  if (!light && Array.isArray(f.trace) && f.trace.length) {
    localTrace.length = 0;
    localTrace.push(...f.trace);
  } else if (f.hosted?.series) {
    localTrace.push({ tick: f.tick, ...f.hosted.series }); // what the experiment records each tick
    if (localTrace.length > 200) localTrace.shift();
  } else {
    localTrace.push({
      tick: f.tick,
      err: f.err,
      A: f.peaks.A_max,
      B: f.peaks.B_max,
      P: f.peaks.P_now,
      S: f.peaks.S_now,
    });
    if (localTrace.length > 200) localTrace.shift();
  }

  // Episode telemetry: every full frame, and live during play (coalesced to one redraw per
  // animation frame, at most ~15/s, and only while the Episode pane is open).
  updateLiveCase(f);
  renderEpisodeCases();
  if (!light) drawEpisodeCharts();
  else scheduleEpisodeCharts();

  if (opts.pixels) {
    paintPixels(opts.pixels, opts.w, opts.h, f);
  } else {
    await fetchLatticePaint(f);
  }
  recordHistory(f);

  document.getElementById("tick").textContent = `t ${f.tick}`;
  setPlayUi(playing);

  if (!light) {
    document.getElementById("deviceGrid").textContent = `${f.device} · ${f.grid}²`;
    const setText = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
    setText("ckptId", f.ckpt_id || "—");
    {
      // "174a-1550" -> "1550"; fall back to the generation in the file name.
      // Only show a number when a run is selected and the loaded file is one of its gens.
      const runId = String((f.panel || panel)?.run || "");
      const hasRun = runId && runId !== "—";
      const m = String(f.ckpt_path || "").match(/_gen(\d+)/);
      setText("stageCkpt", hasRun && m ? m[1] : "—");
      const g = m ? Number(m[1]) : null;
      if (g !== evCkptGen) { evCkptGen = g; markEvalCurrent(); }
    }
    if (f.arch) setText("statusArch", f.arch);
    const st = document.getElementById("trainState");
    if (st) st.textContent = f.training ? "training" : "idle";
    const dot = document.getElementById("liveDot");
    if (dot) dot.className = "status-dot" + (f.training ? " on" : "");
    const hn = f.hosted ? (f.hosted.error || (f.hosted.fidelity === "approximate" ? `Approximate: ${f.hosted.fidelity_note}` : "")) : "";
    document.getElementById("overlayNotes").textContent = hn || [f.notes?.T, f.notes?.H, f.notes?.C].filter(Boolean).join(" · ");
    document.body.classList.toggle("is-hosted", !!f.hosted);
  }
}

function setHudFps(dtMs) {
  if (!(dtMs > 0)) return;
  const inst = 1000 / dtMs;
  fpsEma = fpsEma ? fpsEma * 0.85 + inst * 0.15 : inst;
  const el = document.getElementById("hudFps");
  if (el) el.textContent = `${fpsEma.toFixed(0)} fps`;
}

function setPlayUi(isPlaying) {
  const btn = document.getElementById("btnPlay");
  const ico = document.getElementById("icoPlay");
  if (ico) ico.className = isPlaying ? "bi bi-pause-fill" : "bi bi-play-fill";
  btn.title = isPlaying ? "Pause (Space)" : "Play (Space)";
  btn.setAttribute("aria-label", isPlaying ? "Pause" : "Play");
}

function stopPlay() {
  const was = playing;
  playing = false;
  playGen += 1;
  setPlayUi(false);
  if (was) drawEpisodeCharts(); // land on the exact last tick

}

async function playLoop(gen) {
  while (playing && gen === playGen) {
    const t0 = performance.now();
    try {
      const { meta, pixels, w, h } = await tickBin(1, true);
      if (!playing || gen !== playGen) break;
      await applyFrame(meta, { light: true, pixels, w, h });
      setHudFps(performance.now() - t0);
      const end = Number(meta.route_steps) || 0; // the episode's length (0: unknown, never loop)
      if (loopAtEnd && end > 0 && Number(meta.tick) >= end && playing && gen === playGen) {
        const f = (await api("/api/reset", { method: "POST", body: "{}" })).frame; // loop
        if (!playing || gen !== playGen) break;
        viewTick = null;
        await applyFrame(f);
      }
    } catch (e) {
      console.error(e);
      stopPlay();
      break;
    }
    const wait = Math.max(0, 16 - (performance.now() - t0));
    if (wait > 0) await new Promise((r) => setTimeout(r, wait));
  }
}

// Play resumes from the current tick (or the scrubbed tick) and runs until paused (no tick cap).
async function startPlay() {
  if (playing) return;
  playing = true;
  const gen = ++playGen;
  setPlayUi(true);
  try {
    await syncServerToView(); // continue from a scrubbed tick, if any
    if (!playing || gen !== playGen) return;
  } catch (e) {
    console.error(e);
    stopPlay();
    return;
  }
  playLoop(gen);
}

async function toggleBit(idx) {
  stopPlay();
  await applyFrame((await api("/api/inputs", { method: "POST", body: JSON.stringify({ toggle: idx }) })).frame);
}
// Loop at the end of the episode (on), or keep ticking past it (off). Remembered between visits.
let loopAtEnd = localStorage.getItem("ws.loopAtEnd") !== "0";
function setLoopUi() {
  const b = document.getElementById("btnLoop");
  if (!b) return;
  b.setAttribute("aria-pressed", loopAtEnd ? "true" : "false");
  b.classList.toggle("active", loopAtEnd);
  b.title = loopAtEnd ? "Loop at the end (L): on" : "Loop at the end (L): off, keeps ticking";
}
function toggleLoop() {
  loopAtEnd = !loopAtEnd;
  localStorage.setItem("ws.loopAtEnd", loopAtEnd ? "1" : "0");
  setLoopUi();
}
setLoopUi();
document.getElementById("btnLoop")?.addEventListener("click", toggleLoop);
async function resetEpisode() {
  stopPlay();
  viewTick = null;
  await applyFrame((await api("/api/reset", { method: "POST", body: "{}" })).frame);
}
bindBusy("btnReset", () => resetEpisode());
bindBusy("btnPlay", () => (playing ? stopPlay() : startPlay()));
bindBusy("btnRandom", async () => {
  stopPlay();
  await applyFrame((await api("/api/layout", { method: "POST", body: JSON.stringify({ mode: "random" }) })).frame);
});
bindBusy("btnFixed", async () => {
  stopPlay();
  await applyFrame((await api("/api/layout", { method: "POST", body: JSON.stringify({ mode: "fixed" }) })).frame);
});
bindBusy("btnRefreshJobs", () => refreshCatalog());

window.addEventListener("keydown", async (ev) => {
  if (["INPUT", "TEXTAREA", "SELECT"].includes(ev.target?.tagName)) return;
  const k = ev.key.toLowerCase();
  const bare = !ev.metaKey && !ev.ctrlKey && !ev.altKey;
  if (!document.getElementById("runSearch")?.hidden) return; // the search box has the keyboard
  if ((k === "/" && bare) || (k === "k" && (ev.metaKey || ev.ctrlKey))) { ev.preventDefault(); openRunSearch(); return; }
  // Shift + ←/→ moves the History / Map slider; ⌘ + ←/→ moves the Notes / Evaluations / Training slider.
  if ((k === "arrowleft" || k === "arrowright") && !ev.ctrlKey && !ev.altKey && (ev.shiftKey !== ev.metaKey)) {
    ev.preventDefault();
    const dir = k === "arrowleft" ? -1 : 1;
    if (ev.shiftKey) setGraphMode(dir > 0);
    else {
      const tabs = [...document.querySelectorAll("#docTabs .vs-opt")].map((o) => o.dataset.tab);
      const i = Math.max(0, Math.min(tabs.length - 1, tabs.indexOf(docTab) + dir));
      if (tabs[i] !== docTab) setDocTab(tabs[i]);
    }
    return;
  }
  if (k === "g" && bare) { setGraphMode(!graphMode); return; }
  if (graphMode) { // graph mode has its own few keys
    if (k === "escape") { if (graphRun) graphSelect(null); else setGraphMode(false); }
    else if (k === "0") graphFit();
    else if (k === "c" && bare) graphRecenter();
    return;
  }
  try {
    const ctl = bare && (frame?.hosted?.controls || []).find((c) => c.key === k);
    if (ctl) { await runControl(ctl.id); return; } // the loaded experiment's own control
    if (frame?.hosted?.controls && bare) { // an experiment's run: its own layer keys only
      const L = (frame.hosted.layer_defs || []).find((d) => d.hotkey === k);
      if (L) { await applyFrame((await api("/api/view", { method: "POST", body: JSON.stringify({ name: L.key }) })).frame); return; }
      if ("qwthcnfab".includes(k)) return;
    }
    if (k === "q") await applyFrame((await api("/api/view", { method: "POST", body: JSON.stringify({ name: "waves" }) })).frame);
    else if (k === "w") await applyFrame((await api("/api/view", { method: "POST", body: JSON.stringify({ name: "port_glow" }) })).frame);
    else if (k === "t") await applyFrame((await api("/api/view", { method: "POST", body: JSON.stringify({ name: "threshold" }) })).frame);
    else if (k === "h") await applyFrame((await api("/api/view", { method: "POST", body: JSON.stringify({ name: "modulation" }) })).frame);
    else if (k === "c") await applyFrame((await api("/api/view", { method: "POST", body: JSON.stringify({ name: "conducts" }) })).frame);
    else if (k === "n") {
      stopPlay();
      await applyFrame((await api("/api/layout", { method: "POST", body: JSON.stringify({ mode: "random" }) })).frame);
    } else if (k === "f") {
      stopPlay();
      await applyFrame((await api("/api/layout", { method: "POST", body: JSON.stringify({ mode: "fixed" }) })).frame);
    } else if (k === " " || k === "enter") {
      ev.preventDefault();
      playing ? stopPlay() : startPlay();
    } else if ((k === "a" || k === "b") && frame?.hosted?.controls) {
      // an experiment's run: only its own controls (above) take keys
    } else if (k === "a") {
      await toggleBit(0); // A has no control on screen; the key still flips it
    } else if (k === "b") {
      await toggleBit(1); // B has no control on screen; the key still flips it
    } else if (k === "l") {
      toggleLoop();
    } else if (k === ".") {
      await stepOnce();
    } else if (k === "r") {
      await runBusy(document.getElementById("btnReset"), () => resetEpisode());
    } else if (k === "arrowleft" || k === "arrowright") {
      if (!history.size) return;
      ev.preventDefault();
      stopPlay();
      showHistoryTick((viewTick ?? liveTick) + (k === "arrowleft" ? -1 : 1));
    }
  } catch (e) {
    console.error(e);
  }
});


// ---- Evaluations pane: results of scripts/eval_*.py for the selected run ----
let evRun = null;        // run the table shows
let evRows = [];
let evCkptGen = null;    // gen of the loaded checkpoint (highlighted rows)
let evJob = null;        // {state, gen, ...} from the server
let evPoll = null;
let evNewFiles = new Set(); // files the last suite wrote (flashed once)
let evSeenFiles = new Set();
let evReq = 0;

function fmtPct(cell) {
  if (!cell) return { text: "—", tip: "" };
  const [p, lo, hi] = cell;
  return {
    text: (p * 100).toFixed(1),
    tip: `${(p * 100).toFixed(1)}%  (95% CI ${(lo * 100).toFixed(1)}–${(hi * 100).toFixed(1)})`,
  };
}

function markEvalCurrent() {
  document.querySelectorAll("#evBody tr[data-gen]").forEach((tr) => {
    tr.classList.toggle("is-current", evCkptGen != null && Number(tr.dataset.gen) === evCkptGen);
  });
  updateEvalButton();
}

// Suite classes in display order (web_viewer/evals.py SECTIONS, without "Other").
const EV_SECTIONS = ["Held-out", "Ablations", "B spread radius", "Grid size", "Noise & damage", "Port threshold", "Long run"];

let evColumns = null, evSections = null; // an experiment's own table (null: the switch suite's)
const EV_DEFAULT_COLUMNS = [{ key: "cases", label: "Cases", title: "Episodes fully right" },
  { key: "case10", label: "10", title: "Case 10 (pass to P)" }, { key: "case11", label: "11", title: "Case 11 (divert to S)" }];
function renderEvals() {
  const cols = evColumns || EV_DEFAULT_COLUMNS;
  const sections = evSections || EV_SECTIONS;
  const head = document.getElementById("evHead");
  if (head) {
    const sig = JSON.stringify(cols);
    if (head.dataset.sig !== sig) {
      head.dataset.sig = sig;
      head.innerHTML = `<th>Eval</th><th title="Checkpoint gen">Gen</th>`;
      for (const c of cols) { const th = document.createElement("th"); th.textContent = c.label; th.title = c.title || c.label; head.append(th); }
    }
  }
  const span = 2 + cols.length;
  const tbody = document.getElementById("evBody");
  const count = document.getElementById("evCount");
  if (!tbody) return;
  if (count) count.textContent = evRows.length ? String(evRows.length) : "";
  tbody.replaceChildren();
  if (!evRun) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = span;
    td.className = "ev-empty";
    td.textContent = "No run selected.";
    tr.append(td);
    tbody.append(tr);
    updateEvalButton();
    return;
  }
  const running = evJob?.state === "running";
  const sectionHead = (name, missing = false) => {
    const head = document.createElement("tr");
    head.className = "ev-section" + (missing ? " is-missing" : "");
    const th = document.createElement("td");
    th.colSpan = span;
    th.textContent = name;
    if (missing) {
      // A class with no results yet: a small marker on the right instead of a placeholder row.
      const icon = document.createElement("i");
      icon.className = `bi ${running ? "bi-hourglass-split" : "bi-dash-circle"} ev-missing-icon`;
      icon.title = running ? "Queued in the running suite" : "Not run yet · ▶ runs the full suite";
      th.append(icon);
    }
    head.append(th);
    tbody.append(head);
  };
  // Every class of the suite gets a section header, so one that hasn't been run is marked rather than absent.
  const present = new Set(evRows.map((r) => r.group));
  let group = null;
  const flushMissing = (upTo) => {
    for (let g = (group ?? -1) + 1; g < upTo && g < sections.length; g++) {
      if (!present.has(g)) sectionHead(sections[g], true);
    }
  };
  for (const r of evRows) {
    if (r.group !== group) {
      flushMissing(r.group);
      sectionHead(r.section || "");
    }
    const tr = document.createElement("tr");
    group = r.group;
    if (r.gen != null) tr.dataset.gen = String(r.gen);
    if (evNewFiles.has(r.file)) tr.classList.add("is-new");
    const name = document.createElement("td");
    name.textContent = r.name;
    name.title = `${r.name} · ${r.n ?? "?"} episodes · ${r.file}`;
    const gen = document.createElement("td");
    gen.textContent = r.gen ?? "—";
    tr.append(name, gen);
    for (const c of cols) {
      const td = document.createElement("td");
      const v = r.cells ? r.cells[c.key] : r[c.key];
      if (v && !Array.isArray(v) && v.text != null) { td.textContent = v.text; td.title = v.tip || ""; }
      else {
        const f = fmtPct(v);
        td.textContent = f.text;
        td.title = f.tip;
        if (v) td.className = scoreClass(v[0]);
      }
      tr.append(td);
    }
    tbody.append(tr);
  }
  flushMissing(sections.length);
  evNewFiles.clear();
  markEvalCurrent();
}

function updateEvalButton() {
  const btn = document.getElementById("btnEvRun");
  if (!btn) return;
  const running = evJob?.state === "running";
  const ready = !!evRun && evCkptGen != null;
  // Write only what changed: the 4 s eval check calls this, and each write redrew the hover tooltip beside the slider.
  if (btn.classList.contains("is-on") !== running) btn.classList.toggle("is-on", running);
  const dis = running ? !!evJob.cancelling : !ready;
  if (btn.disabled !== dis) btn.disabled = dis;
  const ico = btn.querySelector(".bi");
  const icoCls = `bi ${running ? "bi-stop-fill" : "bi-play-fill"}`;
  if (ico && ico.className !== icoCls) ico.className = icoCls;
  const tip = running
    ? `Stop the evaluation suite (gen ${evJob.gen ?? "?"})`
    : ready
      ? `Run all evaluations on checkpoint ${evCkptGen}: held-out, ablations, B radius, grid sizes, noise & damage, threshold, long run`
      : "Select a run checkpoint to evaluate";
  if (btn.dataset.tip !== undefined) { if (btn.dataset.tip !== tip) btn.dataset.tip = tip; }
  else if (btn.title !== tip) btn.title = tip;
  if (btn.getAttribute("aria-label") !== tip) btn.setAttribute("aria-label", tip);
}

function showEvalStatus(text, isError = false) {
  const el = document.getElementById("evStatus");
  if (!el) return;
  el.hidden = !text;
  el.textContent = text || "";
  el.classList.toggle("is-error", isError);
}

function applyEvalJob(job) {
  const was = evJob?.state;
  evJob = job || null;
  for (const f of evJob?.written || []) {
    if (!evSeenFiles.has(f)) { evSeenFiles.add(f); evNewFiles.add(f); }
  }
  const secs = (t) => (t >= 60 ? `${Math.floor(t / 60)}m ${String(Math.round(t % 60)).padStart(2, "0")}s` : `${Math.round(t)}s`);
  if (evJob?.state === "running") {
    showEvalStatus(evJob.cancelling
      ? "Stopping…"
      : `Gen ${evJob.gen ?? "?"} · ${evJob.index + 1}/${evJob.total} ${evJob.current || ""} · ${secs(evJob.elapsed || 0)}`
        + (evJob.external ? " · started outside the viewer" : ""));
    if (!evPoll) evPoll = setInterval(() => loadEvals(evRun, { quiet: true }), 1500);
  } else {
    if (evPoll) { clearInterval(evPoll); evPoll = null; }
    const st = evJob?.state;
    if (st === "failed") showEvalStatus(`Failed: ${evJob.failed.join(", ")}\n${evJob.error || ""}`, true);
    else if (st === "cancelled") showEvalStatus(evJob.external ? "Stopped" : `Stopped after ${evJob.written.length}/${evJob.total}`);
    else if (st === "done") showEvalStatus(`All ${evJob.total} evaluations done · ${secs(evJob.elapsed || 0)}`);
    else if (was === "running") showEvalStatus("");
  }
  updateEvalButton();
}

async function loadEvals(run, { quiet = false } = {}) {
  const changed = run !== evRun;
  evRun = run;
  const req = ++evReq;
  if (changed) {
    evRows = [];
    if (evPoll) { clearInterval(evPoll); evPoll = null; }
    evJob = null;
    showEvalStatus("");
    renderEvals();
  }
  if (!run) return;
  try {
    const d = await api(`/api/evals?run=${encodeURIComponent(run)}`);
    if (req !== evReq) return;
    applyEvalJob(d.job);
    evColumns = d.columns || null;
    evSections = d.sections || null;
    // Re-render the table only when it changed, so polling doesn't reset hover/scroll.
    const sig = JSON.stringify(d.rows || []);
    if (!quiet || sig !== JSON.stringify(evRows) || evNewFiles.size) {
      evRows = d.rows || [];
      renderEvals();
    }
  } catch (e) {
    console.error(e);
  }
}

async function runEval() {
  if (!evRun) return;
  const stopping = evJob?.state === "running";
  if (!stopping) { showEvalStatus(""); evSeenFiles = new Set(); } // flash every file this run writes
  try {
    const d = await api(stopping ? "/api/evals/stop" : "/api/evals/run",
      { method: "POST", body: JSON.stringify({ run: evRun }) });
    applyEvalJob(d.job);
  } catch (e) {
    let msg = String(e.message || e);
    try { msg = JSON.parse(msg).detail || msg; } catch (_) { /* plain text */ }
    showEvalStatus(msg, true);
    throw e;
  }
}

// ---- Docs mode: the training panel slides over beside the run list and the run's notes take the right ----
let docRun = null;
let docReq = 0;
let docStamp; // mtime of the notes file on screen (null = generated summary)
let docWatch = null;

// While notes mode is open, re-render when the run's notes file is created or edited on disk.
function watchDoc(on) {
  if (docWatch) { clearInterval(docWatch); docWatch = null; }
  if (!on) return;
  docWatch = setInterval(async () => {
    if ((!docsMode && !graphMode) || !docRun || document.hidden) return;
    try {
      const d = await api(`/api/notes/stamp?run=${encodeURIComponent(docRun)}`);
      if (d.run === docRun && d.mtime !== docStamp) loadDoc(docRun, { keepScroll: true });
    } catch (_) { /* server busy or restarting: try again next tick */ }
  }, 2000);
}

function currentRunId() {
  const r = panel?.run;
  return r && r !== "—" && r !== "…" ? String(r) : null;
}

function renderMarkdown(md) {
  if (window.marked && window.DOMPurify) {
    return DOMPurify.sanitize(marked.parse(md, { gfm: true, breaks: false }));
  }
  const pre = document.createElement("pre"); // CDN unavailable: show the source
  pre.textContent = md;
  return pre.outerHTML;
}

async function loadDoc(run, { keepScroll = false } = {}) {
  docRun = run;
  const req = ++docReq;
  const body = document.getElementById("docBody");
  const path = document.getElementById("docPath") || {}; // (no longer shown)
  if (!body) return;
  if (!run) {
    body.innerHTML = `<p class="md-empty">Select a run to see its notes.</p>`;
    path.textContent = "";
    return;
  }
  if (!keepScroll) body.classList.add("is-loading-doc");
  const scroller = document.querySelector("#docView .doc-scroll");
  const top = scroller?.scrollTop || 0;
  try {
    const d = await api(`/api/notes?run=${encodeURIComponent(run)}`);
    if (req !== docReq) return;
    docStamp = d.exists ? (d.mtime ?? null) : null;
    if (d.exists) {
      body.innerHTML = renderMarkdown(d.markdown || "");
      body.querySelectorAll("a[href]").forEach((a) => { a.target = "_blank"; a.rel = "noopener"; });
    } else {
      body.innerHTML = `<p class="md-empty">This run has no notes yet.</p>`;
    }
    path.textContent = d.exists ? d.path : "";
    path.title = d.path || "";
    scroller?.scrollTo(0, keepScroll ? top : 0);
  } catch (e) {
    console.error(e);
    if (req === docReq) body.innerHTML = `<p class="md-empty">Couldn't load notes for run ${run}.</p>`;
  } finally {
    if (req === docReq) body.classList.remove("is-loading-doc");
  }
}

// Notes mode as state only: the notes block stays exactly as it is (no slide, no reload).
function setDocsState(on) {
  docsMode = on;
  document.body.classList.toggle("docs-mode", on);
  const btn = document.getElementById("btnDocs");
  if (btn) {
    btn.classList.toggle("is-on", on);
    btn.setAttribute("aria-pressed", on ? "true" : "false");
    const tip = on ? "Back to the sim (M)" : "Open run notes (M)";
    if (btn.dataset.tip !== undefined) btn.dataset.tip = tip; else btn.title = tip;
    btn.setAttribute("aria-label", tip);
  }
}

function setDocsMode(on) {
  on = !!on;
  if (on === docsMode) return;
  const right = document.getElementById("rightSidebar");
  const view = document.getElementById("docView");
  const btn = document.getElementById("btnDocs");
  if (!right || !view) return;

  // FLIP: measure the training panel, switch layouts, then slide it from where it was.
  const before = right.getBoundingClientRect().left;
  docsMode = on;
  document.body.classList.toggle("docs-mode", on);
  view.hidden = !on;
  const split = document.getElementById("docSplit");
  if (split) split.hidden = !on;
  fitLattice();
  const after = right.getBoundingClientRect().left;
  const still = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
  if (!still && Math.abs(before - after) > 1) {
    const slide = [[{ transform: `translateX(${before - after}px)` }, { transform: "none" }],
      { duration: 380, easing: "cubic-bezier(.2,.8,.2,1)" }];
    right.animate(...slide);
    if (on && split) split.animate(...slide); // the divider rides along with the panel
    if (on) view.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 320, delay: 80, easing: "ease-out", fill: "backwards" });
  }

  if (btn) {
    btn.classList.toggle("is-on", on);
    btn.setAttribute("aria-pressed", on ? "true" : "false");
    const tip = on ? "Back to the sim (M)" : "Open run notes (M)";
    if (btn.dataset.tip !== undefined) btn.dataset.tip = tip; else btn.title = tip;
    btn.setAttribute("aria-label", tip);
  }
  watchDoc(on || graphMode);
  if (on) {
    // Always refetch on open so edits made while notes mode was closed show up.
    loadDoc(currentRunId());
  } else {
    requestAnimationFrame(() => { fitLattice(); resizeCharts(); });
  }
}

function initDocSplit() {
  const split = document.getElementById("docSplit");
  const right = document.getElementById("rightSidebar");
  if (!split || !right) return;
  let startX = 0, startW = 0, dragging = false, raf = 0;
  split.addEventListener("pointerdown", (ev) => {
    if (!docsMode && !graphMode) return;
    dragging = true;
    startX = ev.clientX;
    startW = document.getElementById("docView").getBoundingClientRect().width;
    split.classList.add("dragging");
    document.body.classList.add("doc-resizing");
    split.setPointerCapture?.(ev.pointerId);
    ev.preventDefault();
  });
  split.addEventListener("pointermove", (ev) => {
    if (!dragging) return;
    notesW = startW - (ev.clientX - startX); // notes on the right: dragging left widens them
    if (!raf) raf = requestAnimationFrame(() => { raf = 0; applyNotesWidth(); notesW = notesWidth(); if (docsMode) resizeCharts(); });
  });
  const end = () => {
    if (!dragging) return;
    dragging = false;
    split.classList.remove("dragging");
    document.body.classList.remove("doc-resizing");
    localStorage.setItem("notesW2", String(notesW));
    resizeCharts();
  };
  split.addEventListener("pointerup", end);
  split.addEventListener("pointercancel", end);
  split.addEventListener("dblclick", () => { // reset width
    notesW = null; localStorage.removeItem("notesW2");
    applyNotesWidth(); resizeCharts();
  });
}

// ---- graph mode: a tech tree of every past run (Cytoscape.js + dagre, left to right) ----
// Edges: a solid arrow is a continuation (the run warm-started from that run); a dashed arrow is a fresh run
// branching off the earlier run whose settings it shares most. Edge labels list what changed.
let graphMode = false;
let graphData = null;
let graphRun = null; // run whose notes are open beside the graph
let cy = null;
let graphTipPinnedPos = false;
// Nodes are coloured by how well the run solved its task (fresh held-out where it exists, else best training score).
// Same bands and colours as the Evaluations table (scoreClass: text-success / -warning / -danger).
const GRAPH_SOLVE = [
  { min: 0.99, color: "#3dd68c", bg: "#10261c", label: "solved ≥ 99%" },
  { min: 0.7, color: "#f0a35a", bg: "#2a1f14", label: "70–99%" },
  { min: -Infinity, color: "#f07178", bg: "#2a1618", label: "< 70%" },
];
const GRAPH_NOSCORE = { color: "#6e7681", bg: "#141a22", label: "no comparable score" };
function graphSolve(v) { return v == null ? GRAPH_NOSCORE : GRAPH_SOLVE.find((b) => v >= b.min); }

function graphScore(n) {
  if (n.fresh) return { text: `${(n.fresh[0] * 100).toFixed(n.fresh[0] >= 0.9995 ? 0 : 1)}%`, v: n.fresh[0], tip: "fresh held-out (seed 777)" };
  const b = n.best == null ? NaN : Number(n.best);
  if (!Number.isFinite(b)) return { text: "—", v: null, tip: "" };
  return b > 1.5 ? { text: "", v: null, tip: "best fitness" } : { text: `${(b * 100).toFixed(b >= 0.9995 ? 0 : 1)}%`, v: b, tip: "best training score" };
}

// Structure: one lane per family (rows, oldest family on top); columns are generations of descent
// (a run sits one column right of the run it came from). Lanes are tinted bands with labels pinned at the left.
// Node sizes. With "Sims" on, nodes grow to hold a square sim thumbnail above the name.
let GX = 250, GY = 74, NODE_W = 208, NODE_H = 52, HS = 1, AREA_MIN_W = 560, AREA_PAD = 20;
// Each family is an area holding its runs; the areas form the family tree, top-down.
const AREA_GAP_X = 56, AREA_GAP_Y = 70;
// Area header text, in graph units so it scales with the runs: the question, the answer under it, and the
// padding around them. Each header is as tall as its own text.
const HEAD_Q = 22, HEAD_A = 16, HEAD_GAP = 6, HEAD_TOP = 18, HEAD_BOT = 14, HEAD_QLH = 1.25, HEAD_ALH = 1.35;

// The tags under an area's answer: what its best run worked on.
function graphAreaTags(a) {
  const design = graphLaneName(a.fam).tags; // a family named by its design: the design, not its best run's setup
  if (design) return design;
  const t = a.top || {}, out = [];
  if (t.layout) out.push({ fixed: "fixed layout", random: "random layouts", jittered: "jittered ports" }[t.layout] || t.layout);
  if (t.medium) out.push({ excitable: "excitable medium", resistive: "resistive medium", "resistive, scalar": "resistive medium · one number per cell", field: "continuous field" }[t.medium] || t.medium);
  if (t.channels) out.push(`${t.channels} channel${t.channels === 1 ? "" : "s"}`);
  return out;
}

// What an area is doing: planned (no runs yet), training or evaluating (a run in it is busy), or done.
function graphAreaState(fam) {
  return graphData?.states?.[fam] || graphData?.areas?.find((x) => x.family === fam)?.state || "done";
}
const AREA_STATE_LABEL = { planned: "Planned", training: "Training", evaluating: "Evaluating" };

// An area's header label, at graph scale (1 graph unit = 1px): the question, the best accuracy and the
// answer, and the tags. The same element is measured to size the header and then drawn, scaled with the graph.
function graphLaneLabel(a) {
  const { head, q, a: answer } = graphLaneName(a.fam);
  const el = document.createElement("button");
  el.type = "button";
  el.className = "graph-lane";
  el.innerHTML = `<span class="gl-name"></span><span class="gl-sub"><span class="gl-best"></span><span class="gl-ans"></span></span><span class="gl-tags"></span>`;
  el.querySelector(".gl-name").textContent = q;
  el.querySelector(".gl-ans").textContent = answer;
  const best = el.querySelector(".gl-best");
  const sc = a.top ? graphScore(a.top) : { v: null };
  const st = graphAreaState(a.fam);
  el.dataset.state = st;
  if (AREA_STATE_LABEL[st]) { // in progress or planned: say so instead of an accuracy
    best.textContent = AREA_STATE_LABEL[st];
    best.classList.add("is-state");
    if (st === "planned") el.querySelector(".gl-ans").textContent = "";
  } else if (sc.v == null) best.remove();
  else {
    best.textContent = sc.text;
    best.style.setProperty("--c", graphSolve(sc.v).color);
    best.title = `${graphRunName(a.top)}: ${sc.tip}`;
  }
  const tags = el.querySelector(".gl-tags"), list = graphAreaTags(a);
  if (!list.length) tags.remove();
  for (const t of list) { const s = document.createElement("span"); s.className = "gl-tag"; s.textContent = t; tags.append(s); }
  el.title = `${head} — ${a.n} run${a.n === 1 ? "" : "s"}${a.best == null ? "" : `, best ${(a.best * 100).toFixed(1)}%`}. Click to zoom to it.`;
  const inset = 1, r = 13;
  Object.assign(el.style, {
    width: `${a.w - 2 * inset}px`, padding: `${HEAD_TOP * HS}px ${AREA_PAD - inset}px ${HEAD_BOT * HS}px`,
    borderRadius: `${r}px ${r}px 0 0`, gap: `${HEAD_GAP * HS}px`,
  });
  el.style.setProperty("--qf", `${HEAD_Q * HS}px`);
  el.style.setProperty("--af", `${HEAD_A * HS}px`);
  return el;
}

// The header is as tall as its label really is: lay it out off screen at graph scale and measure it.
function graphAreaHead(a) {
  const host = document.getElementById("graphLanes") || document.body;
  const el = graphLaneLabel(a);
  el.style.visibility = "hidden";
  host.append(el);
  const h = el.offsetHeight;
  el.remove();
  return Math.ceil(h) + 1;
}
const SIM_PAD = 10;          // around the thumbnail inside a node: the same on top and both sides
const SIM_LABEL_H = 56;      // room under the thumbnail for up to three lines: the name (two) and the score
// on unless turned off; the key's "2": choices saved before sims became the default are ignored
const graphSims = true; // every run box plays its sim
function graphSizes() {
  // With sims, each run is a square sim with its name under it, and runs sit an even gap apart both ways;
  // the whole graph is then seen from further out, so headers scale up a little to stay readable.
  if (graphSims) {
    NODE_W = 208; NODE_H = SIM_PAD + (NODE_W - 2 * SIM_PAD) + SIM_LABEL_H;
    GX = NODE_W + 32; GY = NODE_H + 32; HS = 1.5; AREA_MIN_W = 760; AREA_PAD = 26;
  } else {
    NODE_W = 208; NODE_H = 62; GX = 250; GY = 84; HS = 1; AREA_MIN_W = 560; AREA_PAD = 20; // room for a wrapped name + score
  }
}
graphSizes();
let graphAreas = []; // [{fam, x0, y0, w, h, best, n}]

// Lane order follows lineage: each family sits right under the family it branched from (siblings by date).
// What a run is (its notes' name), not its id; the id only when it has no name.
function graphRunName(n) {
  return n?.name || `run ${n?.run}`;
}

// Each model family: a short plain name (run list), and for the graph the question it asked and what it found,
// so reading the tree top to bottom follows the line of thought. No version labels or jargon.
// [family pattern, short name, question, answer, the run the answer describes (its score and tags show on the area)]
// Every area's head, question, answer and tags now come from its experiment (lab/experiments/<id>/experiment.json);
// an entry here is only for a family no experiment owns: [regex, head, question, answer, run, tags].
const FAMILY_NAMES = [
];
function graphLaneName(fam) {
  // an area an experiment describes (lab/experiments/<id>/experiment.json) or the /whatif skill planned
  const pa = graphData?.areas?.find((x) => x.family === fam);
  if (pa) return { head: pa.short, q: pa.question, a: pa.answer || "", run: pa.answer_run, tags: pa.tags || undefined };
  const hit = FAMILY_NAMES.find(([re]) => re.test(String(fam)));
  if (hit) return { head: hit[1], q: hit[2], a: hit[3], run: hit[4], tags: hit[5] };
  const [head, ...rest] = String(fam).split(" — ");
  return { head, q: head, a: rest.join(" — ") };
}

// The family tree: which family each one branched off, and from which run.
// Areas to hang under another area than their first run's lineage gives: [child, parent] patterns.
const AREA_PARENTS = [];
function graphFamilyTree() {
  const byRun = new Map(graphData.nodes.map((n) => [n.run, n]));
  const first = new Map(), parentFam = new Map();
  for (const n of [...graphData.nodes].sort((a, b) => (a.mtime || 0) - (b.mtime || 0))) {
    if (first.has(n.family)) continue;
    first.set(n.family, n.mtime || 0);
    const p = n.parent && byRun.get(n.parent);
    if (p && p.family !== n.family) parentFam.set(n.family, p.family);
  }
  for (const pa of graphData.areas || []) {
    if (first.has(pa.family)) continue; // it has runs already: placed by them
    first.set(pa.family, pa.created || 0);
    const p = pa.branch_from && byRun.get(pa.branch_from);
    if (p) parentFam.set(pa.family, p.family);
  }
  // Families whose design builds on another area than their first run's lineage says: [child, parent].
  for (const [c, pr] of AREA_PARENTS) {
    const cf = [...first.keys()].find((f) => c.test(f)), pf = [...first.keys()].find((f) => pr.test(f));
    if (cf && pf) parentFam.set(cf, pf);
  }
  // Families named by their design hang under the earlier such family whose tags they share most (by
  // overlap over union; ties go to the later one), so the tree shows which design each one changed.
  const order = [...first.keys()].sort((a, b) => first.get(a) - first.get(b));
  const tagged = order.filter((f) => graphLaneName(f).tags);
  tagged.forEach((f, i) => {
    if (!i) return;
    const mine = new Set(graphLaneName(f).tags);
    let best = null, bestJ = -1;
    for (const g of tagged.slice(0, i)) {
      const theirs = graphLaneName(g).tags, both = theirs.filter((t) => mine.has(t)).length;
      const j = both / (mine.size + theirs.length - both);
      if (j >= bestJ) { best = g; bestJ = j; }
    }
    parentFam.set(f, best);
  });
  const kids = new Map();
  for (const f of order) {
    const pf = parentFam.get(f) ?? null;
    if (!kids.has(pf)) kids.set(pf, []);
    kids.get(pf).push(f);
  }
  return { roots: kids.get(null) || [], kids: (f) => kids.get(f) || [] };
}

function graphLayoutAreas() {
  const byRun = new Map(graphData.nodes.map((n) => [n.run, n]));
  const kids = new Map();
  for (const e of graphData.edges) {
    if (!kids.has(e.from)) kids.set(e.from, []);
    kids.get(e.from).push(e.to);
  }
  // A run that branches into another area goes below its siblings, so the line down from it doesn't pass
  // behind the runs stacked under it (and seem to start from the lowest one).
  const leaves = (r) => graphData.edges.some((e) => e.from === r && byRun.get(e.to)?.family !== byRun.get(r)?.family) ? 1 : 0;
  for (const list of kids.values()) list.sort((a, b) => leaves(a) - leaves(b) || (byRun.get(a).mtime || 0) - (byRun.get(b).mtime || 0));
  // Inside an area: column = generations from where the family starts; row = first free slot at that
  // column, at or below the parent's row.
  const col = new Map(), row = new Map(), used = new Map();
  const take = (fam, d, want) => {
    const k = `${fam}|${d}`;
    if (!used.has(k)) used.set(k, new Set());
    const s = used.get(k);
    let r = Math.max(0, want);
    while (s.has(r)) r++;
    s.add(r);
    return r;
  };
  const used0 = new Map(); // columns an area has used so far
  const visit = (run, d, parent) => {
    const n = byRun.get(run);
    col.set(run, d);
    row.set(run, take(n.family, d, parent ? row.get(parent) : 0));
    used0.set(n.family, Math.max(used0.get(n.family) || 0, d + 1));
    for (const k of kids.get(run) || []) if (byRun.get(k).family === n.family) visit(k, d + 1, run);
  };
  const entries = graphData.nodes
    .filter((n) => !(n.parent && byRun.get(n.parent)?.family === n.family))
    .sort((a, b) => (a.mtime || 0) - (b.mtime || 0));
  // a later run that enters an area from elsewhere starts its own column on the top row, right of the
  // runs before it, so the branch into it drops straight onto it instead of through another run
  for (const n of entries) visit(n.run, used0.get(n.family) || 0, null);
  // Each area's size from its runs.
  const area = new Map();
  for (const n of graphData.nodes) {
    if (!area.has(n.family)) area.set(n.family, { fam: n.family, cols: 0, rows: 0, n: 0, scores: [] });
    const a = area.get(n.family);
    a.cols = Math.max(a.cols, col.get(n.run) + 1);
    a.rows = Math.max(a.rows, row.get(n.run) + 1);
    a.n++;
    const v = graphScore(n).v;
    if (v != null) a.scores.push(v);
    // the run behind the answer: the best score, the latest of equals (runs come oldest first)
    if (!a.top || (v ?? -1) >= (graphScore(a.top).v ?? -1)) a.top = n;
  }
  for (const pa of graphData.areas || []) {
    if (!area.has(pa.family)) area.set(pa.family, { fam: pa.family, cols: 0, rows: 0, n: 0, scores: [], planned: true });
  }
  for (const a of area.values()) {
    const named = graphData.nodes.find((n) => n.run === graphLaneName(a.fam).run && n.family === a.fam);
    if (named) a.top = named;
    a.inner = a.cols ? a.cols * GX - (GX - NODE_W) : 0;
    a.w = Math.max(AREA_MIN_W, a.inner + AREA_PAD * 2);
    a.best = a.scores.length ? Math.max(...a.scores) : null;
    a.head = graphAreaHead(a);
    a.h = a.rows ? a.head + a.rows * GY - (GY - NODE_H) + AREA_PAD : a.head + AREA_PAD;
  }
  // The tree of areas, top-down: a family's offshoots sit side by side under it, the family centred over them.
  const tree = graphFamilyTree();
  const span = new Map();
  const width = (f) => {
    const ks = tree.kids(f);
    const under = ks.reduce((t, k) => t + width(k), 0) + AREA_GAP_X * Math.max(0, ks.length - 1);
    span.set(f, Math.max(area.get(f).w, under));
    return span.get(f);
  };
  const place = (f, x0, y0, depth) => {
    const a = area.get(f), sw = span.get(f);
    a.x0 = x0 + (sw - a.w) / 2; a.y0 = y0; a.depth = depth;
    const ks = tree.kids(f);
    const under = ks.reduce((t, k) => t + span.get(k), 0) + AREA_GAP_X * Math.max(0, ks.length - 1);
    let x = x0 + (sw - under) / 2;
    for (const k of ks) { place(k, x, y0 + a.h + AREA_GAP_Y, depth + 1); x += span.get(k) + AREA_GAP_X; }
  };
  let x = 0;
  for (const r of tree.roots) { width(r); place(r, x, 0, 0); x += span.get(r) + AREA_GAP_X; }
  graphAreas = [...area.values()];
  const pos = new Map();
  for (const n of graphData.nodes) {
    const a = area.get(n.family);
    const left = a.x0 + (a.w - a.inner) / 2;
    pos.set(n.run, { x: left + NODE_W / 2 + col.get(n.run) * GX, y: a.y0 + a.head + NODE_H / 2 + row.get(n.run) * GY });
  }
  return { pos };
}

function renderGraph() {
  const host = document.getElementById("graphCanvas");
  if (!host || !graphData || !window.cytoscape) {
    if (host && !window.cytoscape) host.textContent = "The graph library (Cytoscape.js) didn't load — check the network connection.";
    return;
  }
  const { pos } = graphLayoutAreas();
  const els = [];
  graphAreas.forEach((a, i) => {
    els.push({ group: "nodes", classes: `lane st-${graphAreaState(a.fam)}`, data: { id: `area:${i}`, w: a.w, h: a.h, odd: a.depth % 2 },
      position: { x: a.x0 + a.w / 2, y: a.y0 + a.h / 2 } });
  });
  for (const n of graphData.nodes) {
    const sc = graphScore(n), sv = graphSolve(sc.v);
    const busy = n.activity ? AREA_STATE_LABEL[n.activity] : null;
    els.push({ group: "nodes", classes: "run", position: pos.get(n.run), data: {
      id: n.run, label: `${graphRunName(n)}\n${busy || sc.text}`, short: graphRunName(n),
      color: busy ? "#4c9aff" : sv.color, bg: busy ? "#0f1d33" : sv.bg, notes: n.has_notes ? 1 : 0,
    } });
  }
  const areaOf = new Map(graphAreas.map((a) => [a.fam, a]));
  // how far a run's top sits below the top edge of its area
  const graphBelowTop = (run) => {
    const a = areaOf.get(graphData.nodes.find((n) => n.run === run)?.family), p = pos.get(run);
    return a && p ? p.y - NODE_H / 2 - a.y0 : 100;
  };
  // Branches that cross the same gap each get their own height in it, one per source run, so the lines from
  // different runs don't merge into one bus. Sources further left turn lower, which keeps the lines apart.
  const famOf = (run) => graphData.nodes.find((n) => n.run === run)?.family;
  const laneLevel = new Map(), gaps = new Map();
  for (const e of graphData.edges) {
    if (famOf(e.from) === famOf(e.to)) continue;
    const g = areaOf.get(famOf(e.to))?.y0;
    if (!gaps.has(g)) gaps.set(g, new Set());
    gaps.get(g).add(e.from);
  }
  for (const srcs of gaps.values()) {
    const list = [...srcs].sort((a, b) => (pos.get(b)?.x ?? 0) - (pos.get(a)?.x ?? 0));
    list.forEach((s, i) => {
      for (const e of graphData.edges) if (e.from === s && famOf(e.from) !== famOf(e.to)) laneLevel.set(e.from + ">" + famOf(e.to), (i + 1) / (list.length + 1));
    });
  }
  for (const e of graphData.edges) {
    const cross = graphData.nodes.find((n) => n.run === e.from)?.family !== graphData.nodes.find((n) => n.run === e.to)?.family;
    const ch = (e.changes || []).filter((c) => c !== "same settings" && c !== "settings not logged");
    els.push({ group: "edges", data: {
      id: `${e.from}->${e.to}`, source: e.from, target: e.to, kind: e.kind, cross: cross ? 1 : 0, label: ch.join("\n"),
      // a branch into another family drops down from its run and turns in the gap above that family's area
      // (measured from the target run, so a run lower in its area climbs past the rows above it first)
      turn: -(graphBelowTop(e.to) + (laneLevel.get(e.from + ">" + famOf(e.to)) ?? 0.5) * AREA_GAP_Y),  // from the target's top edge
    } });
  }
  if (cy) cy.destroy();
  cy = cytoscape({
    container: host, elements: els, layout: { name: "preset" },
    wheelSensitivity: 0.25, minZoom: 0.08, maxZoom: 2, boxSelectionEnabled: false, autoungrabify: true,
    style: [
      { selector: "node.lane", style: {
        shape: "round-rectangle", "corner-radius": 14, width: "data(w)", height: "data(h)",
        "background-color": "#ffffff", "background-opacity": 0.025, "border-width": 1, "border-color": "#263040",
        events: "no", "z-index": 0, label: "",
      } },
      { selector: "node.lane[odd = 1]", style: { "background-opacity": 0.04 } },
      { selector: "node.lane.st-planned", style: { "border-style": "dashed", "border-color": "#3a4659", "background-opacity": 0.01 } },
      { selector: "node.lane.st-training, node.lane.st-evaluating", style: { "border-color": "#2f5f9e" } },
      { selector: "node.run", style: {
        shape: "round-rectangle", width: NODE_W, height: NODE_H, "background-color": "data(bg)",
        "border-width": 1.6, "border-color": "data(color)", "z-index": 2,
        label: "data(label)", color: "#d0d7de", "font-size": 12.5, "font-family": "Inter, -apple-system, system-ui, sans-serif",
        "text-wrap": "wrap", "text-max-width": NODE_W - 32, "text-valign": "center", "text-halign": "center", "line-height": 1.35,
        // with sims: the name and score centred in the strip under the sim
        ...(graphSims ? { "text-valign": "center", "text-margin-y": NODE_H / 2 - SIM_LABEL_H / 2, "font-size": 12, "line-height": 1.3,
          "text-max-width": NODE_W - 2 * SIM_PAD - 8 } : {}),
        "transition-property": "opacity", "transition-duration": "150ms",
      } },
      // zoomed out: just the name, large enough to read
      { selector: "node.run.compact", style: { label: "data(short)", "font-size": graphSims ? 15 : 17, "font-weight": 600, "line-height": 1.2 } },
      { selector: "edge", style: {
        width: 1.4, "curve-style": "taxi", "taxi-direction": "rightward", "taxi-turn": (GX - NODE_W) / 2, "taxi-turn-min-distance": 2, // turn mid-gap
        "line-color": "#334052", "target-arrow-color": "#334052", "target-arrow-shape": "triangle", "arrow-scale": 0.8,
        "z-index": 1, label: "", "font-size": 9.5, color: "#c9d6e8", "text-wrap": "wrap", "text-max-width": 190,
        "text-background-color": "#0b0f15", "text-background-opacity": 0.95, "text-background-padding": 3,
        "font-family": "SFMono-Regular, Menlo, monospace", "transition-property": "opacity, line-color", "transition-duration": "150ms",
      } },
      { selector: "edge[kind = 'variant']", style: { "line-style": "dashed", "line-dash-pattern": [5, 4] } },
      { selector: "edge[cross = 1]", style: { width: 2.4, "line-color": "#5d6f88", "target-arrow-color": "#5d6f88",
        "taxi-direction": "downward", "taxi-turn": "data(turn)", "taxi-turn-min-distance": 4 } },
      { selector: ".faded", style: { opacity: 0.2 } },
      { selector: "node.filtered", style: { opacity: 0.15 } },
      { selector: ".instant", style: { "transition-duration": "0ms" } }, // see graphHighlightInstant
      // the selected run: a bright ring outside its box
      { selector: "node.sel", style: { "z-index": 20 } },
      { selector: "edge.lineage", style: { "line-color": "#4c9aff", "target-arrow-color": "#4c9aff", width: 2.2, "z-index": 3 } },
      { selector: "node.hover", style: { "overlay-color": "#ffffff", "overlay-opacity": 0.05, "overlay-padding": 2 } },
    ],
  });
  cy.on("tap", "node.run", (ev) => graphSelect(ev.target.id()));
  // Double-click: open the run in the Library (its first click already selected it there, as the run list would)
  cy.on("dbltap", "node.run", async (ev) => {
    const run = ev.target.id();
    if (graphRun !== run) await graphSelect(run);
    await setGraphMode(false);
  });
  cy.on("viewport resize", () => requestAnimationFrame(graphSelLine));
  cy.on("viewport", graphSimsMoved);
  cy.on("render", graphSimsPaint); // same frame as the graph, so the sims never lag their boxes
  cy.on("resize", () => { graphSimsBox = null; graphSelOffset = null; });
  cy.on("tap", (ev) => { if (ev.target === cy) graphSelect(null); });
  cy.on("mouseover", "node.run", (ev) => {
    ev.target.addClass("hover"); graphTip(ev.target.id());
    ev.target.incomers("edge").addClass("show");
  });
  cy.on("mouseout", "node.run", (ev) => {
    ev.target.removeClass("hover"); graphTip(null);
    cy.edges().removeClass("show");
    if (graphRun) cy.getElementById(graphRun).incomers("edge").addClass("show");
  });
  let compact = null;
  const syncZoom = () => {
    const c = cy.zoom() < 0.72;
    if (c !== compact) { compact = c; cy.batch(() => cy.nodes(".run").toggleClass("compact", c)); }
  };
  cy.on("viewport", () => { graphTip(null); graphPlaceLanes(); });
  cy.on("zoom", syncZoom);
  syncZoom();
  renderGraphLanes();
  renderGraphKey();
  graphHighlightInstant();
  graphSimsSync(); // after the highlight: its first paint must already fade the runs outside the selection
}

// ---- every node's sim at once ("Sims" toggle) ----
// One canvas over the graph; each frame draws every visible node's sprite into the square at the top of
// its node. Sprites come from /api/runs/preview (the hover previews), fetched once per run.
let graphSimsRaf = 0;
const graphSprites = new Map(); // run -> { d, img, order } | { d } when there's no sim | null while loading

// A run's preview sim as a sprite sheet: one frame per row, played case after case (shared by the graph and search).
function loadSprite(run) {
  const ver = previewVer(run), cur = graphSprites.get(run);
  if (graphSprites.has(run) && (cur === null || cur.ver === ver)) return; // loading, or already this version
  if (!cur) graphSprites.set(run, null); // a newer version keeps showing the old sim until it arrives
  fetchPreview(run, ver).then((d) => {
    if (!d.ok) { if (!cur?.img) graphSprites.set(run, { d, ver }); else graphSprites.set(run, { ...cur, ver }); return; }
    const img = new Image();
    img.onload = () => {
      const order = [];
      for (const c of d.cases) { for (let f = c.start; f < c.end; f++) order.push(f); for (let k = 0; k < 12; k++) order.push(c.end - 1); }
      graphSprites.set(run, { d, img, order, ver });
    };
    img.src = d.sprite;
  }).catch(() => graphSprites.delete(run));
}

function graphSimsSync() {
  const layer = document.getElementById("graphSims");
  if (layer) layer.hidden = !graphSims;
  cancelAnimationFrame(graphSimsRaf);
  graphSimsBox = null; graphSelOffset = null;
  if (layer && !layer._sized) { // any change to the graph's size re-measures (notes opening, window resize)
    layer._sized = true;
    new ResizeObserver(() => { graphSimsBox = null; graphSelOffset = null; graphSimsPaint(); }).observe(layer.parentElement);
  }
  if (!graphSims || !graphMode || !cy) return;
  // nearest the screen first, so what you're looking at fills in first
  const ext = cy.extent(), cx = (ext.x1 + ext.x2) / 2, cyy = (ext.y1 + ext.y2) / 2;
  const runs = graphData.nodes.map((n) => n.run)
    .sort((a, b) => {
      const pa = cy.getElementById(a).position(), pb = cy.getElementById(b).position();
      return Math.hypot(pa.x - cx, pa.y - cyy) - Math.hypot(pb.x - cx, pb.y - cyy);
    });
  for (const run of runs) loadSprite(run);
  // The sims advance 24 times a second, but are repainted on every frame the graph draws, so while you pan
  // or zoom they move with their boxes instead of trailing behind. While the graph is moving they hold their
  // current frame: only their position changes, and one repaint per graph frame is all the work.
  let last = 0;
  const step = (now) => {
    graphSimsRaf = requestAnimationFrame(step);
    if (graphMoving || now - last < 1000 / 24) return;
    last = now; graphSimsTick++;
    graphSimsPaint();
  };
  graphSimsRaf = requestAnimationFrame(step);
  graphSimsPaint();
}

// The stage loader's pill, drawn on the graph's sims layer: a dark rounded label with a turning accent arc.
function graphLoadingPill(g, cx, cy0, side, withText = true) {
  const fs = Math.max(8, Math.min(11, side / 14)), text = withText ? "Loading sim…" : "";
  g.save();
  g.font = `${fs}px ui-monospace, SFMono-Regular, Menlo, monospace`;
  const r = fs * 0.55, pad = fs * 0.7, tw = text ? g.measureText(text).width : 0;
  const w = text ? tw + r * 2 + pad * 2.6 : r * 2 + pad * 2, h = fs * 2;
  const x0 = cx - w / 2, y0 = cy0 - h / 2;
  g.fillStyle = "rgba(1, 4, 9, 0.8)"; g.strokeStyle = "rgba(48, 54, 61, 1)"; g.lineWidth = 1;
  g.beginPath(); g.roundRect(x0, y0, w, h, h / 2); g.fill(); g.stroke();
  const a = (performance.now() / 750) * Math.PI * 2;
  g.strokeStyle = getComputedStyle(document.documentElement).getPropertyValue("--ws-accent").trim() || "#58a6ff";
  g.lineWidth = Math.max(1.5, fs * 0.15);
  g.beginPath(); g.arc(x0 + pad + r, cy0, r, a, a + Math.PI * 1.5); g.stroke();
  if (text) {
    g.fillStyle = "#c9d1d9"; g.textAlign = "left"; g.textBaseline = "middle";
    g.fillText(text, x0 + pad * 1.6 + r * 2, cy0 + 0.5);
  }
  g.restore();
}

let graphSimsTick = 0, graphMoving = false, graphMovingTimer = 0, graphSimsBox = null;
function graphSimsMoved() { // from the graph's viewport event
  graphMoving = true;
  clearTimeout(graphMovingTimer);
  graphMovingTimer = setTimeout(() => { graphMoving = false; }, 160);
}
function graphSimsPaint() {
  const cv = document.getElementById("graphSims");
  if (!cv || cv.hidden || !cy || !graphMode || !graphData) return;
  if (!graphSimsBox) { // measured once per resize, not on every frame (reading layout each frame stalls the page)
    const r = cv.parentElement.getBoundingClientRect();
    graphSimsBox = { width: r.width, height: r.height };
  }
  const box = graphSimsBox;
  const dpr = window.devicePixelRatio || 1;
  if (cv.width !== Math.round(box.width * dpr) || cv.height !== Math.round(box.height * dpr)) {
    cv.width = Math.round(box.width * dpr); cv.height = Math.round(box.height * dpr);
  }
  const g = cv.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, box.width, box.height);
  g.imageSmoothingEnabled = false;
  const z = cy.zoom(), { x: px, y: py } = cy.pan(), side = (NODE_W - 2 * SIM_PAD) * z;
  for (const n of graphData.nodes) {
    const el = cy.getElementById(n.run);
    if (el.empty()) continue;
    const q = el.position(), x = q.x * z + px - side / 2, y = (q.y - NODE_H / 2 + SIM_PAD) * z + py;
    if (x > box.width || y > box.height || x + side < 0 || y + side < 0) continue;
    const sp = graphSprites.get(n.run);
    g.globalAlpha = el.hasClass("filtered") || el.hasClass("faded") ? 0.15 : 1;
    g.fillStyle = "#0b0f14";
    g.fillRect(x, y, side, side);
    if (sp?.img) {
      const f = sp.order[graphSimsTick % sp.order.length];
      g.drawImage(sp.img, 0, f * sp.d.h, sp.d.w, sp.d.h, x, y, side, side);
    } else if (sp === null || sp === undefined) { // loading: the sim stage's loading pattern and pill
      const cell = side / Math.max(4, Math.min(64, Math.floor(side / 6))); // its map's cells, or fewer: ≥ 6 px each
      loadingCells(g, x, y, side, side, cell, cell, performance.now());
      if (side > 28) graphLoadingPill(g, x + side / 2, y + side / 2, side, side > 110);
    } else if (side > 40) {
      g.fillStyle = "#4b5563";
      g.font = `${Math.max(9, Math.min(13, side / 10))}px Inter, system-ui, sans-serif`;
      g.textAlign = "center"; g.textBaseline = "middle";
      g.fillText("no sim", x + side / 2, y + side / 2);
    }
  }
  g.globalAlpha = 1;
}


// One-row key: what the colours and line styles mean.
function renderGraphKey() {
  const key = document.getElementById("graphKey");
  if (!key || key.childElementCount) return;
  for (const b of [...GRAPH_SOLVE, GRAPH_NOSCORE]) {
    const it = document.createElement("span");
    it.className = "gk-item";
    it.innerHTML = `<span class="gk-sw"></span><span></span>`;
    it.firstChild.style.cssText = `border-color:${b.color};background:${b.bg}`;
    it.lastChild.textContent = b.label.replace("solved ≥ 99%", "≥ 99%").replace("no comparable score", "no score");
    key.append(it);
  }
  const lines = document.createElement("span");
  lines.className = "gk-item gk-lines";
  lines.innerHTML = `<span class="lg-solid"></span>continues<span class="lg-dash"></span>branched`;
  key.append(lines);
}

// Area labels: HTML on each family area's header band, following it as the graph pans and zooms.
function renderGraphLanes() {
  const box = document.getElementById("graphLanes");
  if (!box) return;
  box.replaceChildren();
  graphAreas.forEach((a, i) => {
    const el = graphLaneLabel(a);
    el.style.height = `${a.head - 1}px`;
    el.classList.toggle("is-odd", a.depth % 2 === 1);
    el.onclick = () => {
      const eles = cy.nodes(".lane").filter((n) => n.id() === `area:${i}`);
      cy.animate({ fit: { eles, padding: 40 }, duration: 350, easing: "ease-out-cubic" });
    };
    el.dataset.i = i;
    box.append(el);
  });
  graphPlaceLanes();
}

function graphPlaceLanes() {
  const box = document.getElementById("graphLanes");
  if (!box || !cy) return;
  const z = cy.zoom(), { x: px, y: py } = cy.pan();
  for (const el of box.children) {
    const a = graphAreas[+el.dataset.i];
    // Laid out at graph scale, then scaled with the graph like everything else: it covers the area's header
    // (inset by the area's border), so lines into the area pass behind it.
    el.style.transform = `translate(${a.x0 * z + px + z}px, ${a.y0 * z + py + z}px) scale(${z})`;
  }
}

// ---- hover preview: the run's best checkpoint playing case 10 then case 11 ----
const previewCache = new Map(); // run -> Promise<preview>
let previewAnim = null;

// A run's progress (step and best score): a training run's preview is fetched again whenever it moves,
// so it picks up the newest best checkpoint instead of keeping an early "no sim".
function previewVer(run) {
  const n = graphData?.nodes.find((x) => x.run === run) || runMeta?.[run];
  return n ? `${n.gen ?? ""}:${n.best ?? ""}` : "";
}
function fetchPreview(run, ver = previewVer(run)) {
  const hit = previewCache.get(run);
  if (!hit || hit.ver !== ver) {
    const p = api(`/api/runs/preview?run=${encodeURIComponent(run)}`).catch((e) => {
      previewCache.delete(run);
      throw e;
    });
    previewCache.set(run, { ver, p });
  }
  return previewCache.get(run).p;
}

function stopPreview() {
  stopSim(previewAnim);
  previewAnim = null;
}

function stopSim(anim) {
  if (!anim) return;
  cancelAnimationFrame(anim.raf);
  if (anim.box._anim === anim) anim.box._anim = null;
}

function playPreview(box, run) {
  stopPreview();
  previewAnim = playSim(box, run);
}

// Loop a run's sim preview (its best checkpoint, every case in turn) in a .graph-preview box.
function playSim(box, run) {
  stopSim(box._anim);
  const cv = box.querySelector("canvas");
  const cap = box.querySelector(".gp-cap");
  const ctx2 = cv.getContext("2d");
  const anim = { raf: 0, run, box };
  box._anim = anim;
  box.classList.remove("is-none");
  ctx2.clearRect(0, 0, cv.width, cv.height);
  const stage = box.querySelector(".gp-stage") || box; // the sim's square: the loader covers it while loading
  if (!stage._loader) stage._loader = attachLoader(stage, "Loading sim…", (w) => [w / 64, w / 64]);
  stage.classList.add("is-loading");
  cap.textContent = "";
  fetchPreview(run).then((d) => {
    if (box._anim !== anim) return;
    stage.classList.remove("is-loading");
    if (!d.ok) { box.classList.add("is-none"); cap.textContent = d.reason || "No sim preview for this run"; return; }
    const img = new Image();
    img.onload = () => {
      if (box._anim !== anim) return;
      const S = cv.width, cell = S / d.w;
      const FPS = 30, HOLD = 18; // frames to hold on the last tick of each case
      const order = [];
      for (const c of d.cases) { for (let f = c.start; f < c.end; f++) order.push([f, c]); for (let k = 0; k < HOLD; k++) order.push([c.end - 1, c]); }
      let i = 0, last = 0;
      const mark = (label, pos, color) => {
        const [y, x] = pos;
        ctx2.strokeStyle = color; ctx2.lineWidth = 1.5;
        ctx2.strokeRect((x - 1.5) * cell, (y - 1.5) * cell, 3 * cell, 3 * cell);
        ctx2.fillStyle = color; ctx2.font = `700 ${Math.round(cell * 3.2)}px "DIN Alternate", "Helvetica Neue", Arial, sans-serif`;
        ctx2.textAlign = "center"; ctx2.textBaseline = "bottom";
        ctx2.fillText(label, x * cell, (y - 1.8) * cell);
      };
      const draw = (now) => {
        if (box._anim !== anim) return;
        anim.raf = requestAnimationFrame(draw);
        if (now - last < 1000 / FPS) return;
        last = now;
        const [f, c] = order[i];
        i = (i + 1) % order.length;
        ctx2.imageSmoothingEnabled = false;
        ctx2.drawImage(img, 0, f * d.h, d.w, d.h, 0, 0, S, S);
        for (const m of c.markers) if (m.on || m.role !== "input") mark(m.label, m.pos, m.color);
        const verdict = c.correct == null ? "" : c.correct ? "  ✓" : "  ✗";
        cap.textContent = `${c.label}${verdict}${d.layout === "random" ? "  · new layout" : ""}${d.fidelity === "approximate" ? "  · approximate" : ""}`;
        cap.classList.toggle("bad", c.correct === false);
      };
      anim.raf = requestAnimationFrame(draw);
    };
    img.src = d.sprite;
  }).catch(() => { if (box._anim === anim) { stage.classList.remove("is-loading"); cap.textContent = "Couldn't render the sim preview."; } });
  return anim;
}

function graphTip(run) {
  const tip = document.getElementById("graphTip");
  if (!tip) return;
  const n = run && graphData?.nodes.find((x) => x.run === run);
  if (!n || !cy) { tip.hidden = true; stopPreview(); return; }
  const e = graphData.edges.find((x) => x.to === run);
  const sc = graphScore(n);
  tip.replaceChildren();
  const line = (cls, text) => { const d = document.createElement("div"); d.className = cls; d.textContent = text; tip.append(d); return d; };
  const head = line("gt-head", "");
  head.innerHTML = `<span class="gt-run"></span><span class="gt-score"></span>`;
  head.firstChild.textContent = graphRunName(n);
  head.lastChild.textContent = sc.text;
  head.lastChild.style.color = graphSolve(sc.v).color;
  if (n.name) line("gt-title", n.title);
  const pv = document.createElement("div");
  pv.className = "graph-preview";
  pv.innerHTML = `<div class="gp-stage"><canvas width="220" height="220"></canvas></div><div class="gp-cap"></div>`;
  tip.append(pv);
  if (e) {
    const from = graphRunName(graphData.nodes.find((x) => x.run === e.from) || { run: e.from });
    line("gt-from", e.kind === "continue" ? `continues “${from}”` : `branched from “${from}”`);
  }
  tip.hidden = false;
  playPreview(pv, run);
  graphPlaceTip(run);
}

function graphPlaceTip(run) {
  const tip = document.getElementById("graphTip");
  const vp = document.getElementById("graphViewport");
  if (!tip || tip.hidden || !cy) return;
  const bb = cy.getElementById(run).renderedBoundingBox();
  const W = tip.offsetWidth, H = tip.offsetHeight, pad = 8;
  let x = bb.x2 + 12;
  if (x + W > vp.clientWidth - pad) x = bb.x1 - W - 12;          // flip to the left side
  x = Math.max(pad, Math.min(vp.clientWidth - W - pad, x));
  const y = Math.max(pad, Math.min(vp.clientHeight - H - pad, (bb.y1 + bb.y2) / 2 - H / 2));
  tip.style.left = `${x}px`;
  tip.style.top = `${y}px`;
}

// The selected run's mark: a short soft-blue line just under its box, kept in place as the graph pans and zooms.
let graphSelOffset = null; // measured once per resize
function graphSelLine() {
  const vp = document.getElementById("graphViewport");
  if (!vp || !cy) return;
  let el = document.getElementById("graphSelLine");
  if (!el) { el = document.createElement("div"); el.id = "graphSelLine"; el.className = "graph-sel-line"; vp.appendChild(el); }
  const n = cy.nodes(".sel").first();
  if (!n.nonempty() || !graphMode) { el.hidden = true; return; }
  const bb = n.renderedBoundingBox({ includeLabels: false, includeOverlays: false });
  if (!graphSelOffset) { const cv = cy.container(); graphSelOffset = { x: cv.offsetLeft, y: cv.offsetTop }; } // the canvas sits below the viewport's top edge
  const ox = graphSelOffset.x, oy = graphSelOffset.y;
  const w = Math.max(16, (bb.x2 - bb.x1) * 0.34);
  el.hidden = false;
  el.style.width = `${w}px`;
  el.style.transform = `translate(${Math.round(ox + (bb.x1 + bb.x2) / 2 - w / 2)}px, ${Math.round(oy + bb.y2 + Math.max(3, 6 * cy.zoom()))}px)`;
}

function graphHighlight() {
  if (!cy) return;
  graphApplyFilter();
  cy.batch(() => {
    cy.elements().removeClass("faded sel lineage show");
    const cur = graphRun || currentRunId(); // with nothing clicked, the run in the sim
    if (!graphRun) { if (cur) cy.getElementById(cur).addClass("sel"); requestAnimationFrame(graphSelLine); return; }
    const node = cy.getElementById(graphRun);
    if (!node.nonempty()) return;
    const line = node.union(node.predecessors()).union(node.successors());
    cy.elements().not(line).not(".lane").addClass("faded");
    line.edges().addClass("lineage");
    node.incomers("edge").addClass("show"); // what changed to make this run
    node.addClass("sel");
  });
  graphSelLine();
}

// Apply the selection with no fade: on a freshly built (or just reshown) graph every box would otherwise
// start bright and fade out over 150 ms, a flash. Clicks inside the graph still fade.
function graphHighlightInstant() {
  if (!cy) return;
  cy.batch(() => cy.elements().addClass("instant"));
  graphHighlight();
  graphSimsPaint();
  requestAnimationFrame(() => requestAnimationFrame(() => cy?.batch(() => cy.elements().removeClass("instant"))));
}

// Fit the whole tree of areas.
function graphFit(animate = false) {
  if (!cy) return;
  cy.resize();
  const vp = document.getElementById("graphViewport");
  const bb = cy.nodes(".lane").boundingBox();
  // room above the top area for its label, which can grow upward past the area's header
  const top = 56, h = vp.clientHeight - top - 16;
  const z = Math.max(0.08, Math.min(1, (vp.clientWidth - 32) / bb.w, h / bb.h));
  const view = { zoom: z, pan: { x: (vp.clientWidth - bb.w * z) / 2 - bb.x1 * z, y: top + (h - bb.h * z) / 2 - bb.y1 * z } };
  if (animate) cy.animate({ ...view, duration: 350, easing: "ease-out-cubic" });
  else { cy.zoom(z); cy.pan(view.pan); }
}

function graphCenterOn(run, animate = true) {
  if (!cy) return;
  const node = cy.getElementById(run);
  if (!node.nonempty()) return;
  const zoom = Math.max(cy.zoom(), 0.425); // close enough to read the run, with its neighbours in view
  const vp = document.getElementById("graphViewport");
  const p = node.position();
  const pan = { x: vp.clientWidth / 2 - p.x * zoom, y: vp.clientHeight / 2 - p.y * zoom };
  if (animate) cy.animate({ zoom, pan, duration: 350, easing: "ease-out-cubic" });
  else { cy.zoom(zoom); cy.pan(pan); }
}

// Zoom in on the selected run (or, with none selected, the run loaded in the sim) and center it.
function graphRecenter() {
  const run = graphRun || currentRunId();
  if (!cy || !run || !cy.getElementById(run).nonempty()) return;
  graphCenterOn(run);
}

function graphShowNotes(on) {
  const view = document.getElementById("docView");
  const split = document.getElementById("docSplit");
  if (view) view.hidden = !on;
  if (split) split.hidden = !on;
  applyNotesWidth();
  if (cy) requestAnimationFrame(() => cy.resize());
}

async function graphSelect(run) {
  const wasOpen = !!graphRun;
  graphRun = run;
  graphHighlight();
  graphShowNotes(!!run);
  graphTip(null);
  if (!run) return;
  if (!wasOpen) requestAnimationFrame(() => graphCenterOn(run)); // the notes just took part of the width
  loadDoc(run);
  const n = graphData?.nodes.find((x) => x.run === run);
  if (n) pinnedPastItem = { path: n.path, run: n.run, best: n.best, status: n.status, gen: n.gen, total: n.total };
  if (n && String(currentRunId()) !== String(run)) {
    // Select the run in the training panel too, as clicking it in the run list would.
    openRunCheckpoints({ path: n.path, run: n.run }).catch((e) => console.error(e));
  }
}

let graphView = null; // the graph's pan and zoom when it was last closed
async function setGraphMode(on) {
  on = !!on;
  if (on === graphMode) return;
  const view = document.getElementById("graphView");
  if (!view) return;
  const fromNotes = on && docsMode;
  if (on) {
    if (docsMode) setDocsState(false); // the notes stay; the graph takes the run list's + panel's place
    if (playing) stopPlay();
  }
  graphMode = on;
  document.body.classList.toggle("graph-mode", on);
  requestAnimationFrame(fitTopHead); // the shared header now spans the map
  view.hidden = !on;
  document.querySelectorAll(".mode-switch").forEach((sw) => { // History / Ideas only, not the notes tabs
    sw.classList.toggle("is-ideas", on);
    sw.querySelectorAll(".vs-opt").forEach((b) => b.setAttribute("aria-pressed", String((b.dataset.view === "ideas") === on)));
  });
  graphTip(null);
  if (!on) {
    if (cy) graphView = { zoom: cy.zoom(), pan: { ...cy.pan() } }; // back where it was next time
    cancelAnimationFrame(graphSimsRaf);
    graphRun = null;
    setDocsState(true); // the notes are always open beside the sim
    graphShowNotes(true);
    if (docRun !== currentRunId()) loadDoc(currentRunId());
    if (lastCatalog) renderRail(lastCatalog);
    requestAnimationFrame(() => {
      fitLattice(); resizeCharts();
      document.querySelector("#pastList .run-link.active")?.scrollIntoView({ block: "nearest" });
      if (!playing) startPlay();
    });
    return;
  }
  // the notes stay open only if they were open; the graph still centres on the current run
  const focus = fromNotes ? (docRun || currentRunId()) : currentRunId();
  graphRun = fromNotes ? focus : null;
  // The graph from last time shows while the new one loads: give it this visit's selection right away,
  // so it doesn't show the old one (or none) and then jump.
  if (cy) graphHighlightInstant();
  graphShowNotes(!!graphRun);
  watchDoc(true);
  view.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 260, easing: "ease-out" });
  const vp = document.getElementById("graphViewport");
  if (!vp._loader) vp._loader = attachLoader(vp, "Loading runs…", () => [12, 12]);
  if (!graphData) vp.classList.add("is-loading"); // a graph from last time shows as is while the new one loads
  try {
    graphData = await api("/api/runs/graph");
    graphStamp = graphData.stamp;
  } catch (e) {
    console.error(e);
    document.getElementById("graphCanvas").textContent = "Couldn't load the run graph.";
    return;
  } finally {
    vp.classList.remove("is-loading");
  }
  if (!graphMode) return;
  renderGraph();
  if (graphView && cy) { // reopened: the pan and zoom it was left at
    cy.zoom(graphView.zoom);
    cy.pan(graphView.pan);
    if (graphRun && docRun !== graphRun) loadDoc(graphRun);
  } else graphFit();
  if (!graphView && focus && cy?.getElementById(focus).nonempty()) {
    graphCenterOn(focus, false);
    if (graphRun && docRun !== graphRun) loadDoc(graphRun); // already showing (came from notes mode): leave it be
  }
}

function initGraph() {
  if (window.cytoscape && window.cytoscapeDagre) cytoscape.use(cytoscapeDagre);
  // History / Ideas: the run list and sim, or the graph of every run
  document.querySelectorAll(".mode-switch .vs-opt").forEach((b) => b.addEventListener("click", (ev) => {
    ev.stopPropagation();
    setGraphMode(b.dataset.view === "ideas");
  }));
  document.getElementById("btnGraphCenter")?.addEventListener("click", graphRecenter);
  document.getElementById("btnGraphFit")?.addEventListener("click", () => {
    if (!cy) return;
    graphFit(true); // zoom only: the selected run and its notes stay
  });
  window.addEventListener("resize", () => { if (graphMode && cy) cy.resize(); });
}

function initDocs() {
  initDocSplit();
}

// Notes / Evaluations / Training: what the right-hand column shows for the selected run.
let docTab = "notes";
function setDocTab(tab) {
  docTab = tab;
  const sw = document.getElementById("docTabs");
  const opts = [...(sw?.querySelectorAll(".vs-opt") || [])];
  opts.forEach((b, i) => {
    const on = b.dataset.tab === tab;
    b.setAttribute("aria-pressed", String(on));
    if (on) sw.style.setProperty("--i", String(i));
  });
  document.querySelectorAll("#docView [data-tab]:not(.vs-opt)").forEach((el) => { el.hidden = el.dataset.tab !== tab; });
  const act = document.getElementById("evActions");
  if (act) act.hidden = tab !== "evals";
  if (tab === "train") resizeCharts(); // the charts were laid out while hidden
  if (tab === "evals" && evRun) loadEvals(evRun, { quiet: true });
}
function initDocTabs() {
  document.querySelectorAll("#docTabs .vs-opt").forEach((b) => b.addEventListener("click", () => setDocTab(b.dataset.tab)));
  setDocTab("notes");
}

// Every few seconds while the Evaluations pane is open, check for a suite started elsewhere
// (terminal, /whatif) so its progress shows and its rows fill in.
setInterval(() => {
  const open = docTab === "evals" && !document.getElementById("docView")?.hidden;
  if (open && evRun && !evPoll && !document.hidden) loadEvals(evRun, { quiet: true });
}, 4000);

function initEvalPane() {
  const btn = document.getElementById("btnEvRun");
  if (btn) btn.onclick = (ev) => {
    ev.stopPropagation();
    runBusy(btn, runEval).finally(updateEvalButton);
  };
  updateEvalButton();
}

(async () => {
  fitLattice();
  const shellEl = document.querySelector(".app-shell");
  if (window.ResizeObserver && shellEl) {
    new ResizeObserver(() => fitLattice()).observe(shellEl);
  }
  window.addEventListener("resize", fitLattice);
  initCharts();
  initEvalPane();
  initDocTabs();
  initDocs();
  initGraph();
  initScrub();
  buildLayers({ waves: true, port_glow: true });
  await refreshCatalog();
  let latest = null; // opened with its notes: the live run, else the most recently updated past run
  try {
    const cat = await api("/api/catalog");
    const live = (cat.live || []).find((j) => j.run && j.run !== "…") || (cat.live || [])[0];
    if (live?.path) {
      selectedJobPath = live.path;
      await api("/api/show/job", { method: "POST", body: JSON.stringify({ path: live.path }) });
      await api("/api/watch", { method: "POST", body: JSON.stringify({ run: live.run }) });
    } else {
      latest = (cat.past || []).reduce((b, j) => (j.path && (!b || (j.mtime || 0) > (b.mtime || 0)) ? j : b), null);
    }
  } catch (e) {
    console.warn(e);
  }
  if (latest) await openRunCheckpoints({ path: latest.path, run: latest.run }).catch((e) => console.warn(e));
  await applyFrame(await api("/api/frame"));
  setDocsMode(true);
  setInterval(async () => {
    if (playing) return; // never contend with the play loop
    try {
      if (viewTick != null) renderPanel((await api("/api/panel")).panel); // don't yank a scrubbed view
      else if (frame?.watching || frame?.training) await applyFrame(await api("/api/frame"));
      else renderPanel((await api("/api/panel")).panel);
    } catch (e) {
      console.error(e);
    }
  }, 2500);
  // The run list (live and past runs) on its own timer, playing or not: the Library's sim loops, so a refresh
  // that waited for play to stop would never come. It is a separate small request, so it doesn't hold up play.
  setInterval(() => {
    if (!document.hidden) refreshCatalog({ force: false }).catch((e) => console.warn(e));
  }, 2500);
})().catch((e) => {
  document.body.classList.remove("is-booting-frame", "is-booting-panel");
  const label = document.getElementById("stageLoadingText");
  if (label) label.textContent = `Failed to start: ${e}`;
  document.getElementById("latticeStage")?.classList.add("is-loading");
  console.error(e);
});


// ---- Tooltips: one styled tooltip for every button ----
// Reads the button's title (moved to data-tip so the slow native tooltip never shows),
// then aria-label; collapsible headings get "Expand …" / "Collapse …".
(function initTooltips() {
  const tip = document.createElement("div");
  tip.className = "ws-tip";
  tip.setAttribute("role", "tooltip");
  document.body.appendChild(tip);
  let target = null;
  let timer = null;
  let px = -1, py = -1; // last pointer position, to re-find a row button after the list redraws
  document.addEventListener("pointermove", (ev) => { px = ev.clientX; py = ev.clientY; }, { passive: true });

  const textFor = (el) => {
    if (el.hasAttribute("title")) {
      el.dataset.tip = el.getAttribute("title");
      el.removeAttribute("title");
    }
    if (el.dataset.tip) return el.dataset.tip;
    if (el.hasAttribute("aria-expanded")) {
      const name = el.textContent.trim().replace(/\s+/g, " ");
      return `${el.getAttribute("aria-expanded") === "true" ? "Collapse" : "Expand"} ${name}`;
    }
    return el.getAttribute("aria-label") || "";
  };
  const place = () => {
    if (!target) return;
    const r = target.getBoundingClientRect();
    const t = tip.getBoundingClientRect();
    let top = r.bottom + 6;
    if (top + t.height > innerHeight - 4) top = r.top - t.height - 6;
    let left = r.left + r.width / 2 - t.width / 2;
    left = Math.max(4, Math.min(innerWidth - t.width - 4, left));
    tip.style.transform = `translate(${Math.round(left)}px, ${Math.round(top)}px)`;
  };
  const hide = () => {
    clearTimeout(timer);
    target = null;
    tip.classList.remove("show");
  };
  const show = (el) => {
    const text = textFor(el);
    if (!text) return hide();
    target = el;
    tip.textContent = text;
    tip.classList.add("show");
    place();
  };

  document.addEventListener("pointerover", (ev) => {
    const el = ev.target.closest?.("button, .btn");
    if (el === target) return;
    if (!el) return hide();
    clearTimeout(timer);
    const quick = tip.classList.contains("show"); // moving between buttons: no delay
    if (el.hasAttribute("title")) textFor(el); // suppress the native tooltip right away
    timer = setTimeout(() => show(el), quick ? 0 : 350);
  });
  document.addEventListener("pointerout", (ev) => {
    if (target && !target.contains(ev.relatedTarget)) {
      const next = ev.relatedTarget?.closest?.("button, .btn");
      if (!next) hide();
    } else if (!target) {
      clearTimeout(timer);
    }
  });
  document.addEventListener("pointerdown", () => { if (target) show(target); }, true);
  document.addEventListener("click", () => setTimeout(() => target && show(target), 0), true);
  document.addEventListener("focusin", (ev) => {
    const el = ev.target.closest?.("button, .btn");
    if (el && el.matches(":focus-visible")) show(el);
  });
  document.addEventListener("focusout", hide);
  window.addEventListener("scroll", hide, true);
  window.addEventListener("blur", hide);
  // Text changes on the hovered button (Play <-> Pause, Bookmark <-> Remove) refresh the tip.
  new MutationObserver(() => {
    if (!target) return; // nothing shown yet: leave any pending show alone
    if (target.isConnected) return show(target);
    const again = document.elementFromPoint(px, py)?.closest?.("button, .btn");
    again ? show(again) : hide();
  })
    .observe(document.body, { subtree: true, attributes: true, attributeFilter: ["title", "aria-expanded"] });
})();


// ---- Sim loading pattern: a grid of grey squares, each fading lighter/darker on its own
// sine wave (its own phase and period). The sim stage, the Explorer, its thumbnails and the hover preview all
// draw it with loadingCells, so every place a sim is loading looks the same.
const loadingReduce = matchMedia("(prefers-reduced-motion: reduce)");
function loadingHash(i, k) { // 0..1, fixed per cell
  let h = (i * 374761393 + k * 668265263) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}
// Paint the pattern in (x, y, w, h): cells of cw × ch, the first cell's corner at (ox, oy) (may be negative).
function loadingCells(ctx, x, y, w, h, cw, ch, ms, ox = 0, oy = 0) {
  const t = loadingReduce.matches ? 0 : ms / 1000;
  const gap = Math.min(cw, ch) >= 6 ? 1 : 0; // a hairline between cells, if they're big enough
  const cols = Math.ceil((w - ox) / cw) + 1, rows = Math.ceil((h - oy) / ch) + 1;
  ctx.save();
  ctx.beginPath(); ctx.rect(x, y, w, h); ctx.clip();
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const i = r * 4096 + c;
      const phase = loadingHash(i, 1) * Math.PI * 2;
      const speed = (Math.PI * 2) / (1.6 + loadingHash(i, 2) * 2.8); // 1.6–4.4 s per cycle
      const v = 0.5 + 0.5 * Math.sin(t * speed + phase); // 0..1
      const a = 0.025 + 0.075 * v * v; // mostly faint, a few cells brighten
      ctx.fillStyle = `rgba(200, 209, 217, ${a.toFixed(3)})`;
      const x0 = Math.round(x + ox + c * cw), y0 = Math.round(y + oy + r * ch);
      const x1 = Math.round(x + ox + (c + 1) * cw), y1 = Math.round(y + oy + (r + 1) * ch);
      ctx.fillRect(x0, y0, x1 - x0 - gap, y1 - y0 - gap);
    }
  }
  ctx.restore();
}
// The stage's loading overlay (cells + spinner pill) on any other box: shown while host has .is-loading.
// cells(w, h) gives the cell size for a box of that size. Returns the overlay; set its text with .setText.
function attachLoader(host, text, cells) {
  const ov = document.createElement("div");
  ov.className = "stage-loading sim-loader";
  ov.setAttribute("aria-live", "polite");
  ov.innerHTML = `<canvas class="stage-loading-canvas" aria-hidden="true"></canvas><div class="stage-loading-label"><span class="spinner-border spinner-border-sm" aria-hidden="true"></span><span></span></div>`;
  const cvs = ov.firstChild, label = ov.querySelector(".stage-loading-label span:last-child");
  label.textContent = text;
  ov.setText = (t) => { label.textContent = t; };
  host.append(ov);
  const ctx = cvs.getContext("2d");
  let raf = 0;
  const loop = (ms) => {
    const dpr = devicePixelRatio || 1, w = ov.clientWidth, h = ov.clientHeight;
    if (cvs.width !== Math.round(w * dpr) || cvs.height !== Math.round(h * dpr)) {
      cvs.width = Math.max(1, Math.round(w * dpr)); cvs.height = Math.max(1, Math.round(h * dpr));
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const [cw, ch] = cells(w, h);
    loadingCells(ctx, 0, 0, w, h, cw, ch, ms);
    raf = requestAnimationFrame(loop);
  };
  const sync = () => {
    const on = host.classList.contains("is-loading") && host.isConnected;
    if (on && !raf) raf = requestAnimationFrame(loop);
    else if (!on && raf) { cancelAnimationFrame(raf); raf = 0; }
  };
  new MutationObserver(sync).observe(host, { attributes: true, attributeFilter: ["class"] });
  sync();
  return ov;
}

(function initLoadingGrid() {
  const overlay = document.getElementById("stageLoading");
  const cvs = document.getElementById("stageLoadingCanvas");
  const stage = document.getElementById("latticeStage");
  if (!overlay || !cvs || !stage) return;
  const ctx = cvs.getContext("2d");
  // One square per map cell: the grid lines up with the sim's own cells (e.g. 64×64).
  let raf = 0;
  let cw = 10, ch = 10, ox = 0, oy = 0;

  const resize = () => {
    const dpr = devicePixelRatio || 1;
    const w = overlay.clientWidth, h = overlay.clientHeight;
    cvs.width = Math.max(1, Math.round(w * dpr));
    cvs.height = Math.max(1, Math.round(h * dpr));
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const n = Number(frame?.grid) || lattice.width || 64;
    const o = overlay.getBoundingClientRect();
    const g = canvas.getBoundingClientRect(); // the sim canvas
    cw = (g.width || w) / n; // same cell size as the map, even if the map is drawn non-square
    ch = (g.height || h) / n;
    // Anchor the pattern on the map's top-left cell, then extend it over the whole overlay.
    const gx = (g.width ? g.left - o.left : 0), gy = (g.height ? g.top - o.top : 0);
    ox = gx - Math.ceil(gx / cw) * cw;
    oy = gy - Math.ceil(gy / ch) * ch;
  };
  const draw = (ms) => {
    const w = overlay.clientWidth, h = overlay.clientHeight;
    ctx.clearRect(0, 0, w, h);
    loadingCells(ctx, 0, 0, w, h, cw, ch, ms, ox, oy);
  };
  const loop = (ms) => {
    draw(ms);
    raf = requestAnimationFrame(loop);
  };
  const visible = () => stage.classList.contains("is-loading") || document.body.classList.contains("is-booting-frame");
  const sync = () => {
    if (visible() && !raf) {
      resize();
      raf = requestAnimationFrame(loop);
    } else if (!visible() && raf) {
      // let the overlay fade out over the last frame, then stop drawing
      cancelAnimationFrame(raf);
      raf = 0;
    }
  };
  new MutationObserver(sync).observe(stage, { attributes: true, attributeFilter: ["class"] });
  new MutationObserver(sync).observe(document.body, { attributes: true, attributeFilter: ["class"] });
  new ResizeObserver(() => raf && resize()).observe(overlay);
  sync();
})();

// ---- hot reload ----
// Polls /api/version. A new server boot or a changed JS/HTML file reloads the page; a CSS-only change
// swaps the stylesheet in place. Waits while you're typing in a field, so nothing you type is lost.
(function hotReload() {
  let last = null;
  const typing = () => /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement?.tagName || "");
  const swapCss = () => {
    for (const link of document.querySelectorAll('link[rel="stylesheet"][href*="style.css"]')) {
      const url = new URL(link.href);
      url.searchParams.set("hot", Date.now());
      link.href = url.toString();
    }
  };
  const tick = async () => {
    try {
      const v = await (await fetch("/api/version", { cache: "no-store" })).json();
      if (last && !typing()) {
        const changed = Object.keys(v.files).filter((f) => v.files[f] !== last.files[f]);
        if (v.boot !== last.boot || changed.some((f) => !f.endsWith(".css"))) { location.reload(); return; }
        if (changed.length) swapCss();
      }
      if (!typing()) last = v;
    } catch (_) { /* server restarting: try again */ }
    setTimeout(tick, 1200);
  };
  tick();
})();


// ---- Run search: a spotlight-style box. Name / description matches first, then notes matches.
// Arrow keys or Tab move through results, Enter opens one, Esc or a click outside closes.
let rsReq = 0, rsTimer = null;
function openRunSearch() {
  const box = document.getElementById("runSearch"), input = document.getElementById("rsInput");
  if (!box) return;
  box.hidden = false;
  input.select();
  input.focus();
  if (input.value.trim()) runSearch(input.value);
  else renderRunSearch(null);
}
function closeRunSearch() {
  const box = document.getElementById("runSearch");
  if (box) box.hidden = true;
  if (box?.contains(document.activeElement)) document.activeElement.blur(); // shortcuts work again
}
function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}
function rsMark(text, terms) {
  let h = escapeHtml(text || "");
  for (const t of terms) {
    if (!t) continue;
    h = h.replace(new RegExp(`(${t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")})`, "gi"), "<mark>$1</mark>");
  }
  return h;
}
function renderRunSearch(d, q = "") {
  const out = document.getElementById("rsResults");
  out.replaceChildren();
  if (!d) { out.innerHTML = `<div class="rs-empty">Search run names, descriptions and notes.</div>`; return; }
  const terms = q.toLowerCase().split(/\s+/).filter(Boolean);
  const group = (label, rows) => {
    if (!rows.length) return;
    const h = document.createElement("div");
    h.className = "rs-group";
    h.textContent = label;
    out.appendChild(h);
    for (const r of rows) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "rs-item";
      b.setAttribute("role", "option");
      b.innerHTML = `<canvas class="rs-sim" width="88" height="88" data-run="${escapeHtml(r.run)}"></canvas><span class="rs-text">`
        + `<span class="rs-name">${rsMark(r.name, terms)}</span>`
        + (r.family ? `<span class="rs-family">${rsMark(r.family, terms)}</span>` : "")
        + (r.snippet ? `<span class="rs-snippet">${rsMark(r.snippet, terms)}</span>` : "") + "</span>";
      loadSprite(r.run);
      b.addEventListener("click", () => openSearchResult(r));
      b.addEventListener("mousemove", () => { if (document.activeElement !== b) rsActive(b); });
      out.appendChild(b);
    }
  };
  group("Runs", d.meta || []);
  group("In notes", d.notes || []);
  if (!out.children.length) out.innerHTML = `<div class="rs-empty">No runs match.</div>`;
  else rsActive(out.querySelector(".rs-item"), false);
  rsPlaySims();
}
// Play the result previews while the search box is open.
let rsRaf = 0;
function rsPlaySims() {
  cancelAnimationFrame(rsRaf);
  let last = 0, tick = 0;
  const draw = (now) => {
    if (document.getElementById("runSearch")?.hidden) return;
    rsRaf = requestAnimationFrame(draw);
    if (now - last < 1000 / 24) return;
    last = now; tick++;
    document.querySelectorAll("#rsResults .rs-sim").forEach((cv) => {
      const sp = graphSprites.get(cv.dataset.run);
      const g = cv.getContext("2d");
      g.imageSmoothingEnabled = false;
      g.fillStyle = "#0b0f14";
      g.fillRect(0, 0, cv.width, cv.height);
      if (sp?.img) {
        const f = sp.order[tick % sp.order.length];
        g.drawImage(sp.img, 0, f * sp.d.h, sp.d.w, sp.d.h, 0, 0, cv.width, cv.height);
      }
    });
  };
  rsRaf = requestAnimationFrame(draw);
}
function rsActive(el, focus = false) {
  document.querySelectorAll("#rsResults .rs-item.is-active").forEach((x) => x.classList.remove("is-active"));
  if (!el) return;
  el.classList.add("is-active");
  if (focus) el.focus();
  el.scrollIntoView({ block: "nearest" });
}
async function runSearch(q) {
  const req = ++rsReq;
  if (!q.trim()) { renderRunSearch(null); return; }
  try {
    const d = await api(`/api/search?q=${encodeURIComponent(q)}`);
    if (req === rsReq) renderRunSearch(d, q);
  } catch (e) {
    console.error(e);
  }
}
async function openSearchResult(r) {
  closeRunSearch();
  if (graphMode) {
    await graphSelect(r.run);
    graphCenterOn(r.run);
    return;
  }
  if (r.path && String(currentRunId()) !== String(r.run)) await openRunCheckpoints({ path: r.path, run: r.run }).catch((e) => console.error(e));
  if (docRun !== r.run) loadDoc(r.run);
}
(function initRunSearch() {
  const box = document.getElementById("runSearch"), input = document.getElementById("rsInput");
  if (!box || !input) return;
  document.querySelectorAll(".btn-search").forEach((b) => b.addEventListener("click", openRunSearch));
  input.addEventListener("input", () => {
    clearTimeout(rsTimer);
    rsTimer = setTimeout(() => runSearch(input.value), 120);
  });
  box.addEventListener("mousedown", (ev) => { if (ev.target === box) closeRunSearch(); });
  box.addEventListener("keydown", (ev) => {
    const items = [...box.querySelectorAll(".rs-item")];
    const cur = box.querySelector(".rs-item.is-active");
    const i = items.indexOf(cur);
    if (ev.key === "Escape") { ev.preventDefault(); closeRunSearch(); return; }
    if (ev.key === "Enter") {
      ev.preventDefault();
      const el = document.activeElement?.classList.contains("rs-item") ? document.activeElement : cur;
      el?.click();
      return;
    }
    if (ev.key === "ArrowDown" || ev.key === "ArrowUp" || ev.key === "Tab") {
      if (!items.length) return;
      ev.preventDefault();
      const back = ev.key === "ArrowUp" || (ev.key === "Tab" && ev.shiftKey);
      const onInput = document.activeElement === input;
      let n = back ? i - 1 : (onInput && ev.key === "Tab" ? Math.max(0, i) : i + 1);
      if (n < 0) { rsActive(items[0]); input.focus(); return; } // back up to the box
      n = Math.min(items.length - 1, n);
      if (onInput && ev.key !== "Tab") rsActive(items[n]); // arrows from the box: keep typing
      else rsActive(items[n], true);
    }
  });
})();


// ---- Run filters: created / updated ranges, bookmarked, accuracy, tags, family, status.
// The run list hides runs that don't match; the graph fades them so the tree keeps its shape.
let runFilter = (() => { try { return JSON.parse(localStorage.getItem("runFilter1")) || {}; } catch { return {}; } })();
let runMeta = null; // run -> graph node (tags, times, family), loaded once
const RF_TAGS = [["layout", "Layout"], ["medium", "Medium"], ["channels", "Channels"]];
const RF_STATUS = { done: "Finished", stopped: "Stopped", stopped_at_peak: "Stopped", running: "Stopped" };
// Running means training right now (in the Live list); an old job file still saying "running" was stopped.
function rfStatus(n) {
  if ((lastCatalog?.live || []).some((j) => String(j.run) === String(n.run))) return "Running";
  return RF_STATUS[n.status] || n.status;
}
function rfAccuracy(n) { return n?.best != null && n.best <= 1 ? n.best : null; } // organism scores aren't accuracies
function rfActiveCount() {
  const f = runFilter;
  return ["createdFrom", "createdTo", "updatedFrom", "updatedTo"].filter((k) => f[k]).length
    + (f.bookmarked ? 1 : 0) + (f.minAcc ? 1 : 0) + (f.family ? 1 : 0) + (f.status ? 1 : 0)
    + Object.values(f.tags || {}).filter(Boolean).length;
}
function runPasses(run, cat = lastCatalog) {
  const f = runFilter;
  if (!rfActiveCount()) return true;
  const n = runMeta?.[run] || graphData?.nodes.find((x) => x.run === run);
  if (!n) return false;
  const day = (t) => new Date(t * 1000).toISOString().slice(0, 10);
  if (f.createdFrom && day(n.started ?? n.mtime) < f.createdFrom) return false;
  if (f.createdTo && day(n.started ?? n.mtime) > f.createdTo) return false;
  if (f.updatedFrom && day(n.mtime) < f.updatedFrom) return false;
  if (f.updatedTo && day(n.mtime) > f.updatedTo) return false;
  if (f.bookmarked && !(cat && libraryEntriesForRun(cat, run).length)) return false;
  if (f.minAcc) { const a = rfAccuracy(n); if (a == null || a * 100 < f.minAcc) return false; }
  if (f.family && n.family !== f.family) return false;
  if (f.status && rfStatus(n) !== f.status) return false;
  for (const [k] of RF_TAGS) if (f.tags?.[k] && String(n[k] ?? "") !== f.tags[k]) return false;
  return true;
}
function graphApplyFilter() {
  if (!cy) return;
  cy.batch(() => cy.nodes(".run").forEach((n) => n.toggleClass("filtered", !runPasses(n.id()))));
}
function rfApply() {
  localStorage.setItem("runFilter1", JSON.stringify(runFilter));
  const k = rfActiveCount();
  document.querySelectorAll(".btn-filter").forEach((b) => {
    b.classList.toggle("is-on", k > 0);
    const c = b.querySelector(".filter-count");
    c.hidden = !k;
    c.textContent = k ? String(k) : "";
  });
  if (lastCatalog) renderRail(lastCatalog);
  if (cy) graphHighlight();
}
function rfRender() {
  const body = document.getElementById("rfBody");
  if (!body || !runMeta) return;
  const nodes = Object.values(runMeta);
  const f = runFilter;
  const chips = (key, vals, cur) => `<div class="rf-chips" data-chips="${key}">` + vals.map((v) =>
    `<button type="button" class="rf-chip${v === cur ? " is-on" : ""}" data-v="${escapeHtml(v)}">${escapeHtml(v)}</button>`).join("") + "</div>";
  const uniq = (fn) => [...new Set(nodes.map(fn).filter((v) => v != null && v !== ""))].sort((a, b) => String(a).localeCompare(String(b), undefined, { numeric: true }));
  body.innerHTML = `
    <div class="rf-row"><label>Created</label><div class="rf-range"><input type="date" data-k="createdFrom" value="${f.createdFrom || ""}"><span>–</span><input type="date" data-k="createdTo" value="${f.createdTo || ""}"></div></div>
    <div class="rf-row"><label>Updated</label><div class="rf-range"><input type="date" data-k="updatedFrom" value="${f.updatedFrom || ""}"><span>–</span><input type="date" data-k="updatedTo" value="${f.updatedTo || ""}"></div></div>
    <div class="rf-row"><label>Accuracy</label><div class="rf-acc"><input type="range" min="0" max="100" step="5" data-k="minAcc" value="${f.minAcc || 0}"><span id="rfAccVal">${f.minAcc ? `≥ ${f.minAcc}%` : "Any"}</span></div></div>
    <div class="rf-row"><label>Bookmarked</label><div><input type="checkbox" class="form-check-input" data-k="bookmarked"${f.bookmarked ? " checked" : ""}></div></div>
    <div class="rf-row"><label>Status</label>${chips("status", [...new Set(nodes.map(rfStatus).filter(Boolean))].sort(), f.status)}</div>
    ${RF_TAGS.map(([k, label]) => `<div class="rf-row"><label>${label}</label>${chips(`tag:${k}`, uniq((n) => n[k]).map(String), f.tags?.[k])}</div>`).join("")}
    <div class="rf-row rf-row-top"><label>Family</label><div class="rf-pick" data-pick="family">
      <button type="button" class="rf-pick-btn${f.family ? " is-set" : ""}"><span>${escapeHtml(f.family || "Any")}</span><i class="bi bi-chevron-down"></i></button>
      <div class="rf-pick-menu" hidden>${["", ...uniq((n) => n.family)].map((v) =>
        `<button type="button" class="rf-pick-opt${(f.family || "") === v ? " is-on" : ""}" data-v="${escapeHtml(v)}">${escapeHtml(v || "Any")}</button>`).join("")}</div>
    </div></div>`;
  // chips: click one to filter by it, click it again to clear
  body.querySelectorAll(".rf-chip").forEach((c) => c.addEventListener("click", () => {
    const key = c.parentElement.dataset.chips, v = c.classList.contains("is-on") ? "" : c.dataset.v;
    if (key.startsWith("tag:")) runFilter.tags = { ...(runFilter.tags || {}), [key.slice(4)]: v || undefined };
    else if (v) runFilter[key] = v; else delete runFilter[key];
    c.parentElement.querySelectorAll(".rf-chip").forEach((x) => x.classList.toggle("is-on", x === c && !!v));
    rfApply();
  }));
  const pick = body.querySelector(".rf-pick");
  pick.querySelector(".rf-pick-btn").addEventListener("click", () => { const m = pick.querySelector(".rf-pick-menu"); m.hidden = !m.hidden; });
  pick.querySelectorAll(".rf-pick-opt").forEach((o) => o.addEventListener("click", () => {
    if (o.dataset.v) runFilter.family = o.dataset.v; else delete runFilter.family;
    rfRender();
    rfApply();
  }));
  body.querySelectorAll("[data-k], [data-tag]").forEach((el) => el.addEventListener(el.type === "range" ? "input" : "change", () => {
    if (el.dataset.tag) {
      runFilter.tags = { ...(runFilter.tags || {}), [el.dataset.tag]: el.value || undefined };
    } else {
      const k = el.dataset.k;
      runFilter[k] = el.type === "checkbox" ? el.checked : el.type === "range" ? Number(el.value) : el.value;
      if (!runFilter[k]) delete runFilter[k];
      if (k === "minAcc") document.getElementById("rfAccVal").textContent = runFilter.minAcc ? `≥ ${runFilter.minAcc}%` : "Any";
    }
    rfApply();
  }));
}
async function rfLoadMeta() {
  if (runMeta) return;
  try {
    const g = graphData || await api("/api/runs/graph");
    runMeta = Object.fromEntries(g.nodes.map((n) => [n.run, n]));
  } catch (e) {
    console.error(e);
  }
}
function closeRunFilter() {
  const panel = document.getElementById("runFilter");
  if (!panel) return;
  panel.hidden = true;
  if (panel.contains(document.activeElement)) document.activeElement.blur(); // shortcuts work again
}
async function toggleRunFilter(btn) {
  const panel = document.getElementById("runFilter");
  if (!panel) return;
  if (!panel.hidden) { closeRunFilter(); return; }
  await rfLoadMeta();
  rfRender();
  panel.hidden = false;
  const r = btn.getBoundingClientRect(), w = panel.offsetWidth;
  panel.style.left = `${Math.round(Math.max(8, Math.min(innerWidth - w - 8, r.right - w)))}px`;
  panel.style.top = `${Math.round(r.bottom + 8)}px`;
}
(async function initRunFilter() {
  document.querySelectorAll(".btn-filter").forEach((b) => b.addEventListener("click", (ev) => { ev.stopPropagation(); toggleRunFilter(b); }));
  document.getElementById("rfClear")?.addEventListener("click", () => { runFilter = {}; rfRender(); rfApply(); });
  document.addEventListener("pointerdown", (ev) => { // capture: the sim canvas stops its own events
    const panel = document.getElementById("runFilter");
    if (panel && !panel.hidden && !panel.contains(ev.target) && !ev.target.closest(".btn-filter")) closeRunFilter();
  }, true);
  document.addEventListener("keydown", (ev) => {
    const panel = document.getElementById("runFilter");
    if (ev.key === "Escape" && panel && !panel.hidden) closeRunFilter();
  });
  if (rfActiveCount()) { await rfLoadMeta(); rfApply(); } // filters saved from last time
})();


// ---- Explorer live updates: anything that changes the graph (a job's progress, a run starting or stopping
// training or evaluation, a new note or planned area) moves the server's stamp; when it moves, refetch and
// redraw in place, keeping the pan, zoom and selection.
let graphStamp = null, graphRefreshing = false;
async function graphRefresh() {
  if (!graphMode || !cy || graphRefreshing || document.hidden) return;
  graphRefreshing = true;
  try {
    const { stamp } = await api("/api/runs/graph/stamp");
    if (graphStamp === null) { graphStamp = stamp; return; }
    if (stamp === graphStamp) return;
    const d = await api("/api/runs/graph");
    graphStamp = d.stamp;
    if (!graphMode) return;
    const view = { zoom: cy.zoom(), pan: { ...cy.pan() } };
    graphData = d;
    runMeta = Object.fromEntries(d.nodes.map((n) => [n.run, n]));
    renderGraph();
    cy.zoom(view.zoom);
    cy.pan(view.pan);
    graphHighlight();
  } catch (e) {
    console.warn(e);
  } finally {
    graphRefreshing = false;
  }
}
setInterval(graphRefresh, 2000);
