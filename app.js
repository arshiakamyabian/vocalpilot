// VocalPilot VP-1: the page's behaviour.
// No framework, no build step: plain JavaScript that talks to the local server (server.py).
// Main parts: status LEDs, page switching, the A/B Player (synced RAW / VOCALPILOT / VOCALS ONLY with VU meters,
// signal chain, tonal-balance chart and numbers), the Demo page, the Studio (upload, record, knobs, MIX)
// and the Research page (data status and training-pair examples).

"use strict"; // catch silly mistakes early

// ---------- Small helpers ----------
const $ = (sel, root = document) => root.querySelector(sel); // first match
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)]; // all matches as an array
const getJSON = async (url) => { // fetch JSON or throw a readable error (URLs are relative: works at / and at /vocalpilot/)
  const r = await fetch(url); // ask the server
  if (!r.ok) throw new Error(`${url}: ${r.status}`); // HTTP error
  return r.json(); // parsed body
};
const el = (tag, attrs = {}, ...kids) => { // tiny element builder
  const n = document.createElement(tag); // the element
  for (const [k, v] of Object.entries(attrs)) { // attributes
    if (k === "class") n.className = v; // class names
    else if (k === "text") n.textContent = v; // plain text (safe: never parsed as HTML)
    else n.setAttribute(k, v); // anything else
  }
  for (const k of kids) n.append(k); // children
  return n; // done
};
const fmtTime = (s) => { // 83.4 -> "01:23.4"
  s = Math.max(0, s || 0); // never negative
  const m = Math.floor(s / 60); // minutes
  return `${String(m).padStart(2, "0")}:${(s - m * 60).toFixed(1).padStart(4, "0")}`; // mm:ss.t
};
const signed = (v, digits = 1) => (v > 0 ? "+" : v < 0 ? "−" : "±") + Math.abs(v).toFixed(digits); // +1.0 / −2.5
const minus = (s) => String(s).replace(/-/g, "−"); // typographic minus signs for display

// ---------- Status LEDs (header, system diagram, data list) ----------
const STATE = { // how each state looks
  live: { led: "green", text: "LIVE" },
  trained: { led: "green", text: "TRAINED" },
  awaiting_gpu: { led: "amber", text: "READY · NEEDS GPU" },
  planned: { led: "", text: "PLANNED" },
  ready: { led: "green", text: "READY" },
  waiting: { led: "amber", text: "WAITING" },
  requested: { led: "amber", text: "REQUESTED" },
  partial: { led: "amber", text: "SAMPLE READY" },
};
const setLed = (led, state) => { led.className = `led ${STATE[state]?.led || ""}`; }; // colour an LED

async function loadStatus() { // read /api/status and light the LEDs
  let st; // the status
  try { st = await getJSON("api/status"); } catch { return; } // server not reachable: leave the dots dark
  if (st.mode === "static") enterStaticMode(); // the online showcase: no Python engine behind it
  const dataState = st.data?.state || "waiting"; // data pipeline state
  const items = { engine: st.engine.state, model: st.model.state, data: dataState }; // header LEDs
  for (const [key, state] of Object.entries(items)) { // each header LED
    const item = $(`.led-item[data-key="${key}"]`); // its element
    setLed($(".led", item), state); // colour
    $("em", item).textContent = key === "data" && st.data?.summary ? st.data.summary : STATE[state]?.text || state; // caption
  }
  for (const block of $$(".block[data-part]")) { // the system diagram blocks
    const state = st[block.dataset.part]?.state || "planned"; // engine / model / critic
    setLed($(".led", block), state); // colour
    const what = block.dataset.part === "engine" ? "LIVE · rule-based settings (baseline)" : STATE[state]?.text; // caption
    $(".state", block).textContent = what; // show it
  }
  renderSources(st.data); // the Research page data list
}

function renderSources(data) { // the DATA panel on the Research page
  const list = $("#data-sources"); // the <ul>
  const sources = data?.sources || [ // defaults until the data pipeline has run
    { name: "MUSDB18 sample", detail: "7-second clips, 144 songs, to test the pipeline locally", state: "waiting", amount: "" },
    { name: "MUSDB18-HQ", detail: "150 songs, vocal stems; downloaded and processed on TRUBA", state: "waiting", amount: "22.7 GB" },
    { name: "MedleyDB", detail: "Multitracks with vocal stems; access requested on Zenodo", state: "requested", amount: "" },
    { name: "Own recordings", detail: "Locked test set (never trained on), English + Farsi", state: "ready", amount: "" },
  ];
  list.replaceChildren(...sources.map((s) => { // one row per source
    const led = el("i", { class: "led" }); // status light
    setLed(led, s.state); // its colour
    return el("li", {}, led, el("div", {}, el("b", { text: s.name }), el("small", { text: s.detail })), el("span", { class: "mono", text: s.amount || (STATE[s.state]?.text ?? "") }));
  }));
}

// ---------- Online showcase (static copy on Vercel: no Python engine behind it) ----------
const REPO = "https://github.com/arshiakamyabian/vocalpilot"; // the code
function enterStaticMode() {
  if (studio.static) return; // once
  studio.static = true; // MIX stays off
  document.body.classList.add("static"); // for styling
  const note = el("div", { class: "panel static-note" }, // explanation on the Studio page
    el("h2", { class: "label", text: "ONLINE SHOWCASE" }),
    el("p", { text: "Mixing your own vocal needs VocalPilot's Python engine, which runs in the local version (and, later, on the trained model). Listen to the Demo page, or get the code: " }),
  );
  $("p", note).append(el("a", { href: REPO, text: "github.com/arshiakamyabian/vocalpilot" })); // link
  $("#studio").prepend(note); // top of the Studio page
  $(".sessions .hint").textContent = "Open-licence excerpts (MUSDB18, CC BY 4.0). Each vocal was damaged on purpose, then mixed by VocalPilot over the song's own instrumental."; // what the demos are
  const build = $(".sessions .hint.small"); // the local build command is not useful online
  if (build) build.hidden = true; // hide it
  const foot = $$(".foot .mono").at(-1); // "LOCAL BUILD · RUNS OFFLINE"
  if (foot) foot.textContent = "ONLINE SHOWCASE · STUDIO RUNS LOCALLY"; // honest footer
  renderFiles(); // MIX button state
}

// ---------- Page switching ----------
function showPage() { // show the page named in the URL (#demo, #studio, ...)
  const name = (location.hash || "#demo").slice(1); // page name
  for (const p of $$(".page")) p.classList.toggle("active", p.id === name); // show one
  for (const a of $$(".tabs a")) { // light its tab
    const on = a.dataset.tab === name; // is this the tab?
    a.classList.toggle("active", on); // lit bar
    if (on) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current"); // for screen readers
  }
  Player.pauseAll(); // never play audio from a hidden page
  if (name === "research") loadExamples(); // load examples when needed
}

// ---------- The chain strip: turn the plain-language steps into processor modules ----------
const MAIN_RULES = [ // steps of the main lead's chain, in signal order
  [/^Input gain ([-+]?[\d.]+) dB/, "GAIN", (m) => `${minus(m[1])} dB`],
  [/^High-pass at (\d+) Hz/, "HPF", (m) => `${m[1]} Hz`],
  [/^Corrective EQ: ([-+]?[\d.]+) dB at (\d+) Hz/, "CUT EQ", (m) => `${minus(m[1])} @${m[2]}`],
  [/^Strong S's.*up to ([\d.]+) dB/, "PRE-DS", (m) => `−${m[1]} dB`],
  [/^Compression (\d+):1.*about ([\d.]+) dB of gain/, "COMP", (m) => `${m[1]}:1 · ${m[2]} GR`],
  [/^De-esser above .*up to ([\d.]+) dB/, "DE-ESS", (m) => `−${m[1]} dB`],
  [/^De-esser: sibilance was already/, "DE-ESS", () => "idle"],
  [/^Tone EQ: ([-+]?[\d.]+) dB .*?([-+]?[\d.]+) dB shelf/, "TONE", (m) => `${minus(m[1])} / ${minus(m[2])}`],
  [/^Light saturation \((\d+)% blend\)/, "SAT", (m) => `${m[1]}% mix`],
  [/^Gain ([-+]?[\d.]+) dB to reach ([-+]?[\d.]+) LUFS/, "LEVEL", (m) => `${minus(m[2])} LUFS`],
  [/^Tone match .*?: (.*)\.$/, "MATCH", (m) => (m[1].startsWith("no change") ? "close" : minus(m[1].split(",")[0].split(" around")[0]))],
];
const BUS_RULES = [ // whole-mix steps (no track prefix)
  [/^(Heavy low end|The beat is busy|Dark beat)/, "BEAT FIT", () => "adapted"],
  [/^Space: short reverb \(([-+]?[\d.]+) dB/, "SPACE", (m) => `${minus(m[1])} dB`],
  [/^Ducking: .*up to (\d+) dB/, "DUCK", (m) => `${m[1]} dB`],
  [/^Carving: .*up to (\d+) dB/, "POCKET", (m) => `−${m[1]} dB`],
  [/^Beat fader ([-+]?[\d.]+) dB so the lead sits ([-+]?[\d.]+) LU/, "BALANCE", (m) => `${minus(m[2])} LU`],
];
function parseChain(steps, main) { // -> [{code, value, text}] in the order the signal passes
  const prefix = `[${main}] `; // the main lead's lines start like this
  const out = []; // modules
  for (const line of steps) { // every explanation line
    const isMain = line.startsWith(prefix); // a main-lead step?
    const text = isMain ? line.slice(prefix.length) : line; // without the prefix
    const rules = isMain ? MAIN_RULES : line.startsWith("[") ? [] : BUS_RULES; // which rules apply
    for (const [re, code, fmt] of rules) { // try each rule
      const m = text.match(re); // does it match?
      if (!m) continue; // no
      const same = out.find((x) => x.code === code && code === "BEAT FIT"); // beat-fit lines join one module
      if (same) same.text += " " + text; // add the sentence
      else out.push({ code, value: fmt(m), text }); // a new module
      break; // one module per line
    }
  }
  const fit = out.findIndex((x) => x.code === "BEAT FIT"); // the beat-fit module goes first
  if (fit > 0) out.unshift(...out.splice(fit, 1)); // move it
  return out; // the strip
}

// ---------- Tonal-balance chart (SVG, with hover read-out) ----------
function drawChart(host, curves) {
  const W = 640, H = 330, L = 42, R = 92, T = 12, B = 28; // size and margins (right margin holds the end labels)
  const f0 = Math.log10(40), f1 = Math.log10(16000); // x range in log-frequency
  const x = (f) => L + ((Math.log10(f) - f0) / (f1 - f0)) * (W - L - R); // frequency -> pixel
  const pts = (arr) => curves.freqs.map((f, i) => [f, arr[i]]).filter(([f, v]) => v !== null && f >= 40 && f <= 16000); // usable points
  const all = [...pts(curves.before), ...pts(curves.after)].map((p) => p[1]); // every value
  const lo = Math.floor(Math.min(...all) / 10) * 10, hi = Math.ceil(Math.max(...all) / 10) * 10; // y range in 10 dB steps
  const y = (v) => T + ((hi - v) / (hi - lo)) * (H - T - B); // dB -> pixel
  const ns = "http://www.w3.org/2000/svg"; // SVG namespace
  const svg = document.createElementNS(ns, "svg"); // the chart
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`); // scales with the panel
  svg.setAttribute("role", "img"); // one picture for screen readers
  svg.setAttribute("aria-label", "Tonal balance of the main lead, raw versus VocalPilot; the numbers are in the table next to it");
  const add = (tag, attrs, parent = svg) => { const n = document.createElementNS(ns, tag); for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v); parent.append(n); return n; };
  add("rect", { class: "mud", x: x(120), y: T, width: x(500) - x(120), height: H - T - B }); // mud region shading (same band as the Mud measurement)
  add("text", { class: "mud-label", x: (x(120) + x(500)) / 2, y: H - B - 6, "text-anchor": "middle" }).textContent = "MUD";
  const grid = add("g", { class: "grid" }), axis = add("g", { class: "axis" }); // grid and labels
  for (let v = lo; v <= hi; v += 10) { // horizontal lines every 10 dB
    add("line", { x1: L, x2: W - R, y1: y(v), y2: y(v) }, grid);
    add("text", { x: L - 6, y: y(v) + 3, "text-anchor": "end" }, axis).textContent = v > 0 ? `+${v}` : `${v}`;
  }
  for (const f of [50, 100, 200, 500, 1000, 2000, 5000, 10000]) { // frequency ticks
    add("line", { x1: x(f), x2: x(f), y1: T, y2: H - B }, grid);
    add("text", { x: x(f), y: H - 9, "text-anchor": "middle" }, axis).textContent = f >= 1000 ? `${f / 1000}k` : `${f}`;
  }
  const path = (arr) => pts(arr).map(([f, v], i) => `${i ? "L" : "M"}${x(f).toFixed(1)},${y(v).toFixed(1)}`).join(""); // line path
  add("path", { class: "before", d: path(curves.before) }); // raw: dashed
  add("path", { class: "after", d: path(curves.after) }); // VocalPilot: solid accent
  const lastB = pts(curves.before).at(-1), lastA = pts(curves.after).at(-1); // line ends
  let yb = y(lastB[1]), ya = y(lastA[1]); // label heights
  if (Math.abs(yb - ya) < 13) { const mid = (yb + ya) / 2; const up = ya < yb ? -7 : 7; ya = mid + up; yb = mid - up; } // keep labels apart
  add("text", { class: "end-label", x: x(lastB[0]) + 8, y: yb + 4 }).textContent = "RAW"; // direct labels
  add("text", { class: "end-label", x: x(lastA[0]) + 8, y: ya + 4 }).textContent = "VOCALPILOT";
  const hover = add("g", { visibility: "hidden" }); // crosshair (hidden until hover)
  const hl = add("line", { class: "hover-line", y1: T, y2: H - B }, hover); // vertical line
  const db = add("circle", { class: "dot", r: 4, fill: "var(--before)" }, hover); // raw dot
  const da = add("circle", { class: "dot", r: 4, fill: "var(--after)" }, hover); // VocalPilot dot
  const tip = el("div", { class: "tooltip", hidden: "" }); // read-out box
  const catcher = add("rect", { x: L, y: T, width: W - L - R, height: H - T - B, fill: "transparent" }); // big hover target
  catcher.addEventListener("pointermove", (e) => { // follow the pointer
    const box = svg.getBoundingClientRect(); // chart position
    const px = ((e.clientX - box.left) / box.width) * W; // pointer x in chart units
    const f = 10 ** (f0 + ((px - L) / (W - L - R)) * (f1 - f0)); // frequency under the pointer
    let i = 0; // nearest band
    curves.freqs.forEach((ff, k) => { if (Math.abs(Math.log(ff / f)) < Math.abs(Math.log(curves.freqs[i] / f))) i = k; });
    const fb = curves.freqs[i], vb = curves.before[i], va = curves.after[i]; // values there
    if (vb === null || va === null) return; // unknown band
    hover.setAttribute("visibility", "visible"); // show crosshair
    hl.setAttribute("x1", x(fb)); hl.setAttribute("x2", x(fb)); // line
    db.setAttribute("cx", x(fb)); db.setAttribute("cy", y(vb)); da.setAttribute("cx", x(fb)); da.setAttribute("cy", y(va)); // dots
    tip.hidden = false; // show the box
    tip.textContent = ""; // rebuild its text
    tip.append(el("div", { text: fb >= 1000 ? `${fb / 1000} kHz` : `${fb} Hz` }), el("div", { text: `RAW        ${signed(vb)} dB` }), el("div", { text: `VOCALPILOT ${signed(va)} dB` }));
    const left = (x(fb) / W) * box.width; // box position in pixels
    tip.style.left = `${Math.min(left + 12, box.width - 150)}px`; tip.style.top = "8px"; // next to the line
  });
  catcher.addEventListener("pointerleave", () => { hover.setAttribute("visibility", "hidden"); tip.hidden = true; }); // hide
  const legend = el("div", { class: "chart-legend" }, el("span", {}, el("i", { class: "dash" }), "RAW RECORDING"), el("span", {}, el("i"), "VOCALPILOT"), el("span", { text: "0 dB = average of 250 Hz–4 kHz" }));
  host.replaceChildren(svg, tip, legend); // put it on the page
}

// ---------- The Player: synced A/B playback, VU meters, chain, chart, numbers ----------
class Player {
  static all = new Set(); // every player on the page
  static ctx = null; // one shared AudioContext
  static master = null; // shared output
  static analysers = []; // left/right meters

  static audio() { // create the audio graph on first use (browsers require a click first)
    if (Player.ctx) return Player.ctx; // already made
    const ctx = new (window.AudioContext || window.webkitAudioContext)(); // the audio engine
    const master = ctx.createGain(); // everything goes through here
    const split = ctx.createChannelSplitter(2); // left / right for the meters
    master.connect(ctx.destination); // to the speakers
    master.connect(split); // and to the meters
    Player.analysers = [0, 1].map((ch) => { const a = ctx.createAnalyser(); a.fftSize = 2048; split.connect(a, ch); return a; }); // L, R
    Player.ctx = ctx; Player.master = master; // keep them
    return ctx; // ready
  }
  static pauseAll() { for (const p of Player.all) p.pause(); } // stop every player

  constructor(host) {
    this.host = host; // where the player lives
    host.replaceChildren($("#player-template").content.cloneNode(true)); // build it from the template
    this.q = (s) => $(s, host); // find inside this player
    this.mode = "vp"; // RAW / VOCALPILOT / VOCALS ONLY
    this.buffers = {}; this.sources = {}; this.gains = {}; this.peaks = {}; // audio data per version
    this.playing = false; this.offset = 0; this.startedAt = 0; this.duration = 0; // transport state
    this.vu = [-40, -40]; this.lastFrame = 0; // meter needles
    this.q(".play").addEventListener("click", () => this.toggle()); // play / pause
    this.q(".ab-raw").addEventListener("click", () => this.setMode("raw")); // monitor switches
    this.q(".ab-vp").addEventListener("click", () => this.setMode("vp"));
    this.q(".ab-vox").addEventListener("click", () => this.setMode("vox"));
    this.q(".wave").addEventListener("click", (e) => { // click the waveform to jump
      const r = e.currentTarget.getBoundingClientRect(); // its size
      this.seek(((e.clientX - r.left) / r.width) * this.duration); // jump there
    });
    new ResizeObserver(() => this.drawWave()).observe(this.q(".wave")); // redraw when the window changes
    Player.all.add(this); // register
    this.drawMeters(); // empty meters
  }

  async load(report) { // show a mix report and load its audio
    this.pause(); this.offset = 0; this.buffers = {}; this.peaks = {}; this.report = report; // reset
    this.q(".title").textContent = report.title; // song name
    const info = report.info || {}; // bpm, balance
    const facts = [`${report.tracks.length} VOCAL TRACK${report.tracks.length > 1 ? "S" : ""}`]; // meta line
    if (info.has_beat) facts.push(`${Math.round(info.bpm)} BPM`, `LEAD ${signed(info.gap_lu)} LU OVER BEAT`); else facts.push("VOCALS ONLY");
    facts.push(fmtTime(report.duration).slice(0, 5)); // length
    this.q(".meta").textContent = facts.join("  ·  "); // show it
    this.q(".loudness-note").textContent = report.ab_lufs !== undefined && report.ab_lufs !== null
      ? `RAW and VOCALPILOT play at exactly ${minus(report.ab_lufs.toFixed(1))} LUFS, so you hear the mixing, not the volume. Keys: SPACE play · B switch · V vocals only.`
      : "Keys: SPACE play · B switch · V vocals only."; // fairness note
    if (report.damage) { // public demo: RAW is a vocal damaged on purpose
      const what = report.damage.filter((d) => !d.startsWith("Level")).join("; "); // the tonal/dynamic damage
      this.q(".loudness-note").textContent = `RAW = the original vocal damaged on purpose (${what}). ${this.q(".loudness-note").textContent} Source: ${report.credit}.`;
    }
    this.renderChain(report); this.renderNumbers(report); this.renderTracks(report); // panels
    drawChart(this.q(".chart"), report.curves); // tonal balance
    this.q(".steps").replaceChildren(...report.steps.map((s) => el("li", { text: s }))); // full log
    this.loading = true; this.drawWave(); // "loading" on the waveform
    const ctx = Player.audio(); // audio engine
    const decode = async (url) => ctx.decodeAudioData(await (await fetch(url)).arrayBuffer()); // download + decode
    const [raw, vp] = await Promise.all([decode(report.audio.before), decode(report.audio.after)]); // both versions
    if (this.report !== report) return; // another song was chosen meanwhile
    this.buffers = { raw, vp }; // keep them
    this.duration = vp.duration; // length
    this.loading = false; this.drawWave(); this.updateClock(); // ready
    this.setMode(this.mode, true); // light the chain for the current mode
  }

  renderChain(report) { // the processor modules
    const mods = parseChain(report.steps, report.main); // parse the explanation
    const chain = this.q(".chain"), manual = this.q(".manual"); // elements
    chain.replaceChildren(...mods.map((m, i) => { // one button per module
      const b = el("button", { class: "module", "aria-pressed": "false", title: m.text }); // the module
      b.append(el("span", { class: "top" }, el("span", { class: "code", text: m.code }), el("i", { class: "led" })), el("span", { class: "val", text: m.value })); // label, LED, value
      b.addEventListener("click", () => { // show what it did
        $$(".module", chain).forEach((x) => x.setAttribute("aria-pressed", "false")); // unselect others
        b.setAttribute("aria-pressed", "true"); // select
        manual.textContent = `${String(i + 1).padStart(2, "0")} ${m.code} — ${m.text.replace(/(^|[\s(])-(?=\d)/g, "$1−")}`; // the explanation (typographic minus before numbers)
      });
      return b;
    }));
    manual.textContent = "Select a module to read what it did to this vocal, and why."; // starting text
  }

  renderNumbers(report) { // the spec table: raw vs. VocalPilot
    const b = report.metrics.before, a = report.metrics.after; // the numbers
    const rows = [ // [label, key, unit, digits]
      ["Loudness", "lufs", "LUFS", 1], ["True peak", "true_peak", "dBTP", 1], ["Loudness range", "lra", "LU", 1],
      ["Brightness", "brightness", "Hz", 0], ["Mud 120–500 Hz", "mud", "%", 1], ["Presence 2–5 kHz", "presence", "%", 1],
      ["Sibilance 5–10 kHz", "sibilance", "%", 1], ["Air 10 kHz+", "air", "%", 1],
    ];
    const head = el("thead", {}, el("tr", {}, el("th", { text: "MEASURE" }), el("th", { text: "RAW" }), el("th", { text: "VP" }), el("th", { text: "CHANGE" })));
    const body = el("tbody", {}, ...rows.map(([label, k, unit, d]) => el("tr", {},
      el("th", { text: `${label} (${unit})` }),
      el("td", { text: minus(b[k].toFixed(d)) }),
      el("td", { class: "vp", text: minus(a[k].toFixed(d)) }),
      el("td", { class: "delta", text: signed(a[k] - b[k], d) }))));
    this.q(".numbers").replaceChildren(head, body); // show it
  }

  renderTracks(report) { // which track did what
    const what = { // plain description per role
      main: "Main lead: full chain, centre",
      section: "Lead section: full chain, tone matched to the other sections",
      double: "Double: under the lead (−6 dB), centre",
      back: "Backing / ad-lib: −7 dB, panned, thinner, more reverb",
    };
    const head = el("thead", {}, el("tr", {}, el("th", { text: "TRACK" }), el("th", { text: "ROLE" }), el("th", { text: "TREATMENT" })));
    const body = el("tbody", {}, ...report.tracks.map((t) => el("tr", {},
      el("td", { text: t.name }), el("td", {}, el("span", { class: `role ${t.role}`, text: t.role.toUpperCase() })), el("td", { text: what[t.role] || "" }))));
    this.q(".tracks").replaceChildren(head, body); // show it
  }

  position() { // where the playhead is, in seconds
    return this.playing ? Math.min(this.duration, Player.ctx.currentTime - this.startedAt) : this.offset; // live or paused
  }

  startSources(at) { // start every loaded version at the same point: switching is then instant and in sync
    const ctx = Player.audio(); // audio engine
    this.stopSources(); // clean start
    for (const [k, buf] of Object.entries(this.buffers)) { // RAW, VP (and VOX if loaded)
      const src = ctx.createBufferSource(); src.buffer = buf; // a one-shot player for this version
      const g = ctx.createGain(); g.gain.value = k === this.mode ? 1 : 0; // only the monitored one is heard
      src.connect(g).connect(Player.master); // to the output
      src.start(0, Math.min(at, buf.duration - 0.01)); // all at the same position
      this.sources[k] = src; this.gains[k] = g; // keep them
    }
    this.startedAt = ctx.currentTime - at; // reference for position()
  }
  stopSources() { for (const s of Object.values(this.sources)) { try { s.stop(); } catch {} } this.sources = {}; this.gains = {}; } // stop all

  async play() { // start playback
    if (!this.buffers.vp || this.playing) return; // not ready, or already playing
    Player.pauseAll(); // only one player at a time
    await Player.audio().resume(); // browsers start the audio engine suspended
    if (this.offset >= this.duration - 0.05) this.offset = 0; // at the end: start over
    this.startSources(this.offset); // go
    this.playing = true; this.q(".play").textContent = "❚❚"; this.q(".play").setAttribute("aria-label", "Pause"); // button shows pause
    this.tick(); // start the animation loop
  }
  pause() { // stop playback, remember the position
    if (!this.playing) return; // nothing to do
    this.offset = this.position(); this.playing = false; this.stopSources(); // remember and stop
    this.q(".play").textContent = "▶"; this.q(".play").setAttribute("aria-label", "Play"); // button shows play
  }
  toggle() { this.playing ? this.pause() : this.play(); } // play/pause
  seek(t) { // jump to a time
    this.offset = Math.max(0, Math.min(this.duration, t)); // keep it in range
    if (this.playing) this.startSources(this.offset); // restart all versions there
    this.drawWave(); this.updateClock(); // show it
  }

  async setMode(mode, quiet = false) { // RAW / VOCALPILOT / VOCALS ONLY
    if (mode === "vox" && !this.buffers.vox && this.report) { // vocals-only not loaded yet
      this.q(".ab-vox").textContent = "LOADING…"; // feedback
      const ctx = Player.audio(); // audio engine
      this.buffers.vox = await ctx.decodeAudioData(await (await fetch(this.report.audio.vocals)).arrayBuffer()); // load it
      this.q(".ab-vox").textContent = "VOCALS ONLY"; // done
      if (this.playing) this.startSources(this.position()); // add it to the synced set
    }
    this.mode = mode; // remember
    const now = Player.ctx ? Player.ctx.currentTime : 0; // for smooth gain changes
    for (const [k, g] of Object.entries(this.gains)) g.gain.setTargetAtTime(k === mode ? 1 : 0, now, 0.008); // 8 ms crossfade, no click
    this.q(".ab-raw").setAttribute("aria-pressed", String(mode === "raw")); // light the right switch
    this.q(".ab-vp").setAttribute("aria-pressed", String(mode === "vp"));
    this.q(".ab-vox").setAttribute("aria-pressed", String(mode === "vox"));
    const leds = $$(".module .led", this.host); // the chain's LEDs
    clearTimeout(this.ledTimer); // stop a running sweep
    if (mode === "raw") leds.forEach((l) => (l.className = "led")); // bypass: every module dark
    else { // signal passes through the chain, one module after another
      leds.forEach((l) => (l.className = "led"));
      let i = 0; // next LED
      const step = () => { if (i < leds.length) { leds[i++].className = "led orange"; this.ledTimer = setTimeout(step, quiet ? 0 : 55); } };
      step(); // start the sweep
    }
    this.drawWave(); // waveform colour follows the mode
  }

  computePeaks(buf, width) { // min/max per pixel column, for drawing the waveform
    const data = buf.getChannelData(0); // left channel is enough to draw
    const per = Math.max(1, Math.floor(data.length / width)); // samples per column
    const out = new Float32Array(width * 2); // min, max pairs
    for (let c = 0; c < width; c++) { // each column
      let lo = 1, hi = -1; // extremes
      for (let i = c * per, e = Math.min(data.length, i + per); i < e; i += 4) { const v = data[i]; if (v < lo) lo = v; if (v > hi) hi = v; } // every 4th sample is plenty
      out[c * 2] = lo; out[c * 2 + 1] = hi; // store
    }
    return out; // peaks
  }

  drawWave() { // waveform + playhead
    const cv = this.q(".wave"), dpr = window.devicePixelRatio || 1; // canvas and screen density
    const w = Math.max(10, Math.floor(cv.clientWidth * dpr)), h = Math.floor(120 * dpr); // pixel size
    if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; this.peaks = {}; } // resize: recompute peaks
    const g = cv.getContext("2d"); // drawing tool
    g.fillStyle = "#141413"; g.fillRect(0, 0, w, h); // background
    g.fillStyle = "#2b2a27"; g.fillRect(0, h / 2, w, 1 * dpr); // centre line
    const key = this.mode in this.buffers ? this.mode : "vp"; // which version to draw
    const buf = this.buffers[key]; // its audio
    if (!buf) { // nothing loaded yet
      g.fillStyle = "#747068"; g.font = `${11 * dpr}px Menlo, monospace`; // text style
      g.fillText(this.loading ? "LOADING AUDIO…" : "NO AUDIO", 12 * dpr, 20 * dpr); // message
      return; // done
    }
    const peaks = this.peaks[key] || (this.peaks[key] = this.computePeaks(buf, w)); // cached peaks
    const play = (this.position() / this.duration) * w; // playhead x
    const colour = key === "raw" ? ["#a8a397", "#57544d"] : ["#ff6a13", "#7a3610"]; // played / not yet played
    for (let c = 0; c < w; c++) { // one column at a time
      const lo = peaks[c * 2], hi = peaks[c * 2 + 1]; // extremes
      g.fillStyle = c < play ? colour[0] : colour[1]; // brighter where already played
      g.fillRect(c, h / 2 - hi * (h / 2) * 0.92, 1, Math.max(1, (hi - lo) * (h / 2) * 0.92)); // the bar
    }
    g.fillStyle = "#ebe6da"; g.fillRect(Math.floor(play), 0, Math.max(1, dpr), h); // playhead
  }

  updateClock() { this.q(".clock").textContent = `${fmtTime(this.position())} / ${fmtTime(this.duration)}`; } // time read-out

  drawMeters() { // two analog VU meters (0 VU = −18 dBFS RMS)
    $$(".vu", this.host).forEach((cv, ch) => {
      const g = cv.getContext("2d"), W = cv.width, H = cv.height; // drawing tool
      g.fillStyle = "#e9e1c9"; g.fillRect(0, 0, W, H); // meter face
      const cx = W / 2, cy = H + 26, r = H + 6; // needle pivot below the face
      const vuToAngle = (v) => { // VU scale is linear in voltage
        const lin = (10 ** (v / 20) - 10 ** (-20 / 20)) / (10 ** (3 / 20) - 10 ** (-20 / 20)); // 0..1
        return -0.82 + Math.max(0, Math.min(1.05, lin)) * 1.64; // radians from vertical
      };
      g.lineWidth = 1; g.strokeStyle = "#2b261c"; g.fillStyle = "#2b261c"; g.font = "9px Menlo, monospace"; g.textAlign = "center"; // ink
      for (const v of [-20, -10, -7, -5, -3, -1, 0, 1, 2, 3]) { // scale marks
        const a = vuToAngle(v), sx = cx + Math.sin(a) * (r - 30), sy = cy - Math.cos(a) * (r - 30); // inner end
        const ex = cx + Math.sin(a) * (r - 22), ey = cy - Math.cos(a) * (r - 22); // outer end
        g.strokeStyle = v > 0 ? "#c0392b" : "#2b261c"; g.beginPath(); g.moveTo(sx, sy); g.lineTo(ex, ey); g.stroke(); // tick
        if ([-20, -10, -5, 0, 3].includes(v)) { g.fillStyle = v > 0 ? "#c0392b" : "#2b261c"; g.fillText(v > 0 ? `+${v}` : `${v}`, cx + Math.sin(a) * (r - 14), cy - Math.cos(a) * (r - 14) + 3); } // number
      }
      g.strokeStyle = "#c0392b"; g.lineWidth = 3; g.beginPath(); g.arc(cx, cy, r - 26, -Math.PI / 2 + vuToAngle(0), -Math.PI / 2 + vuToAngle(3)); g.stroke(); // red zone
      g.fillStyle = "#2b261c"; g.font = "bold 11px 'DIN Condensed', sans-serif"; g.fillText(`VU  ${ch ? "R" : "L"}`, cx, H - 10); // label
      const a = vuToAngle(this.vu[ch]); // needle angle
      g.strokeStyle = "#111"; g.lineWidth = 1.4; g.beginPath(); g.moveTo(cx, cy); g.lineTo(cx + Math.sin(a) * (r - 12), cy - Math.cos(a) * (r - 12)); g.stroke(); // needle
    });
  }

  tick() { // animation loop while playing: clock, playhead, meters
    if (!this.playing) { this.vu = [-40, -40]; this.drawMeters(); return; } // stopped: needles rest
    const now = performance.now(), dt = Math.min(0.1, (now - (this.lastFrame || now)) / 1000); this.lastFrame = now; // frame time
    const buf = new Float32Array(2048); // samples for the meters
    Player.analysers.forEach((an, ch) => { // left and right
      an.getFloatTimeDomainData(buf); // the latest audio
      let sum = 0; for (const v of buf) sum += v * v; // energy
      const vu = 20 * Math.log10(Math.sqrt(sum / buf.length) + 1e-9) + 18; // RMS dBFS -> VU
      this.vu[ch] += (Math.max(-25, vu) - this.vu[ch]) * (1 - Math.exp(-dt / 0.3)); // 300 ms ballistics, like a real VU
    });
    this.drawMeters(); this.drawWave(); this.updateClock(); // redraw
    if (this.position() >= this.duration - 0.02) { this.pause(); this.offset = 0; this.drawWave(); this.updateClock(); return; } // the end
    requestAnimationFrame(() => this.tick()); // next frame
  }
}

// ---------- Demo page ----------
let demoPlayer = null; // the demo page's player
async function loadDemos() {
  const list = $("#session-list"); // the session buttons
  let demos = []; // reports
  try { demos = await getJSON("api/demos"); } catch { list.replaceChildren(el("li", { class: "empty", text: "Server not reachable." })); return; }
  if (!demos.length) { list.replaceChildren(el("li", { class: "empty", text: "No demo songs built yet." })); return; } // nothing yet
  demoPlayer = new Player($("#demo-player")); // one player for all demos
  const buttons = demos.map((d, i) => { // one button per song
    const n = d.tracks.length; // vocal tracks
    const facts = `${n} TRACK${n > 1 ? "S" : ""} · ${Math.round(d.info.bpm)} BPM · ${fmtTime(d.duration).slice(0, 5)}`; // details
    const b = el("button", { "aria-current": "false" }, el("span", { class: "num", text: String(i + 1).padStart(2, "0") }), el("span", { class: "name", text: d.title.toUpperCase() }), el("span", { class: "facts", text: facts }));
    b.addEventListener("click", () => { // choose this song
      buttons.forEach((x) => x.setAttribute("aria-current", "false")); b.setAttribute("aria-current", "true"); // highlight
      demoPlayer.load(d); // load it
    });
    return b;
  });
  list.replaceChildren(...buttons.map((b) => el("li", {}, b))); // show the list
  buttons[0].click(); // start with the first song
}

// ---------- Studio page ----------
const studio = { vocals: [], beat: null, addons: { space: 0, echo: 0, presence: 0, width: 0 }, recorder: null }; // state
let studioPlayer = null; // the result player

function renderFiles() { // the file lists under the jacks
  const row = (f, remove) => { // one file
    const x = el("button", { "aria-label": `Remove ${f.name}`, text: "×" }); // remove button
    x.addEventListener("click", remove); // remove it
    return el("li", {}, el("span", { text: `${f.name} · ${(f.size / 1e6).toFixed(1)} MB` }), x);
  };
  $("#vocal-list").replaceChildren(...studio.vocals.map((f, i) => row(f, () => { studio.vocals.splice(i, 1); renderFiles(); })));
  $("#beat-list").replaceChildren(...(studio.beat ? [row(studio.beat, () => { studio.beat = null; renderFiles(); })] : []));
  $("#mix-btn").disabled = studio.vocals.length === 0 || studio.static; // MIX needs a vocal (and the local engine)
  if (studio.static) $("#mix-stage").textContent = "Runs in the local version"; // online: explain why MIX is off
  else if (!studioBusy) $("#mix-stage").textContent = studio.vocals.length ? "Ready" : "Add a vocal to start"; // hint
}

function wireJack(zone, input, onFiles) { // a drop zone that also opens a file picker
  zone.addEventListener("click", () => input.click()); // click: choose files
  zone.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } }); // keyboard
  input.addEventListener("change", () => { onFiles([...input.files]); input.value = ""; }); // chosen
  zone.addEventListener("dragover", (e) => { e.preventDefault(); zone.classList.add("over"); }); // highlight while dragging
  zone.addEventListener("dragleave", () => zone.classList.remove("over")); // un-highlight
  zone.addEventListener("drop", (e) => { e.preventDefault(); zone.classList.remove("over"); onFiles([...e.dataTransfer.files]); }); // dropped
}

async function toggleRecording() { // record a vocal from the microphone
  const btn = $("#rec-btn"); // the REC button
  if (studio.recorder) { studio.recorder.stop(); return; } // already recording: stop
  let stream; // the microphone
  try { stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } }); } // raw mic: no phone-call processing
  catch { $("#mix-stage").textContent = "Microphone not allowed"; return; } // refused
  const rec = new MediaRecorder(stream); // the recorder
  const chunks = []; const t0 = Date.now(); // data and start time
  rec.ondataavailable = (e) => chunks.push(e.data); // collect
  rec.onstop = () => { // finished
    stream.getTracks().forEach((t) => t.stop()); // release the mic
    clearInterval(studio.recTimer); studio.recorder = null; // reset
    $(".led", btn).className = "led"; btn.setAttribute("aria-pressed", "false"); // LED off
    const type = rec.mimeType || "audio/webm"; // what the browser recorded
    const ext = type.includes("mp4") ? "m4a" : type.includes("ogg") ? "ogg" : "webm"; // file ending the server understands
    studio.vocals.push(new File(chunks, `recording-${studio.vocals.length + 1}.${ext}`, { type })); // add as a vocal track
    renderFiles(); // show it
  };
  rec.start(); studio.recorder = rec; // go
  $(".led", btn).className = "led red"; btn.setAttribute("aria-pressed", "true"); // LED on
  studio.recTimer = setInterval(() => { $("#rec-time").textContent = fmtTime((Date.now() - t0) / 1000).slice(0, 5); }, 200); // timer
}

function makeKnob(name, key, help) { // a bipolar rotary knob, -1..+1, centre = AUTO
  const ns = "http://www.w3.org/2000/svg"; // SVG namespace
  const svg = document.createElementNS(ns, "svg"); // the knob drawing
  svg.setAttribute("viewBox", "0 0 100 100"); svg.setAttribute("tabindex", "0"); svg.setAttribute("role", "slider"); // keyboard + screen reader
  svg.setAttribute("aria-label", `${name}: ${help}`); svg.setAttribute("aria-valuemin", "-1"); svg.setAttribute("aria-valuemax", "1");
  const add = (tag, attrs) => { const n = document.createElementNS(ns, tag); for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v); svg.append(n); return n; };
  const polar = (deg, r) => [50 + r * Math.sin((deg * Math.PI) / 180), 50 - r * Math.cos((deg * Math.PI) / 180)]; // angle -> point
  for (let i = 0; i <= 10; i++) { const d = -135 + i * 27, [x1, y1] = polar(d, 44), [x2, y2] = polar(d, i % 5 ? 41 : 38); add("line", { x1, y1, x2, y2, stroke: "#747068", "stroke-width": 1.5 }); } // scale ticks
  const arc = add("path", { fill: "none", stroke: "var(--accent)", "stroke-width": 3.5, "stroke-linecap": "butt" }); // value arc from the centre
  add("circle", { cx: 50, cy: 50, r: 31, fill: "#2a2a27", stroke: "#0c0c0b", "stroke-width": 1.5 }); // knob body
  add("circle", { cx: 50, cy: 50, r: 25, fill: "#232321" }); // knob cap
  const pointer = add("line", { x1: 50, y1: 50, x2: 50, y2: 24, stroke: "var(--ink)", "stroke-width": 3, "stroke-linecap": "round" }); // indicator
  const value = el("span", { class: "value" }); // read-out under the knob
  const set = (v) => { // move the knob
    v = Math.max(-1, Math.min(1, Math.round(v * 100) / 100)); // clamp and round
    studio.addons[key] = v; // remember
    const deg = v * 135; // angle
    pointer.setAttribute("transform", `rotate(${deg} 50 50)`); // turn the indicator
    const [sx, sy] = polar(0, 40), [ex, ey] = polar(deg, 40); // arc ends
    arc.setAttribute("d", Math.abs(v) < 0.005 ? "" : `M${sx},${sy} A40,40 0 0 ${v > 0 ? 1 : 0} ${ex},${ey}`); // arc from the top
    const text = Math.abs(v) < 0.005 ? "AUTO" : signed(v, 2); // AUTO at the centre
    value.textContent = text; svg.setAttribute("aria-valuenow", String(v)); svg.setAttribute("aria-valuetext", text); // show it
  };
  let drag = null; // drag start
  svg.addEventListener("pointerdown", (e) => { drag = { y: e.clientY, v: studio.addons[key] }; svg.setPointerCapture(e.pointerId); }); // grab
  svg.addEventListener("pointermove", (e) => { if (drag) set(drag.v + (drag.y - e.clientY) / 120); }); // drag up = more
  svg.addEventListener("pointerup", () => (drag = null)); // let go
  svg.addEventListener("wheel", (e) => { e.preventDefault(); set(studio.addons[key] - e.deltaY / 600); }, { passive: false }); // scroll
  svg.addEventListener("dblclick", () => set(0)); // reset to AUTO
  svg.addEventListener("keydown", (e) => { // keyboard
    const steps = { ArrowUp: 0.05, ArrowRight: 0.05, ArrowDown: -0.05, ArrowLeft: -0.05 }; // small steps
    if (e.key in steps) { e.preventDefault(); set(studio.addons[key] + steps[e.key]); }
    if (e.key === "Home" || e.key === "0") { e.preventDefault(); set(0); } // back to AUTO
  });
  set(0); // start at AUTO
  return el("div", { class: "knob" }, svg, el("span", { class: "name", text: name }), value); // the knob with its label
}

let studioBusy = false; // a mix is running
async function startMix() { // send everything to the server and wait for the result
  if (!studio.vocals.length || studioBusy) return; // nothing to do
  studioBusy = true; const btn = $("#mix-btn"); btn.disabled = true; btn.classList.add("busy"); // busy look
  const form = new FormData(); // multipart upload
  studio.vocals.forEach((f) => form.append("vocals", f, f.name)); // every vocal track
  if (studio.beat) form.append("beat", studio.beat, studio.beat.name); // the beat
  form.append("addons", JSON.stringify(studio.addons)); // knobs
  form.append("glue", $("#glue-toggle").checked ? "true" : "false"); // glue switch
  const t0 = performance.now(); // stopwatch
  const clock = setInterval(() => { $("#mix-clock").textContent = ((performance.now() - t0) / 1000).toFixed(1).padStart(4, "0"); }, 100); // tape counter
  const done = () => { clearInterval(clock); studioBusy = false; btn.classList.remove("busy"); btn.disabled = studio.vocals.length === 0; }; // reset
  try {
    $("#mix-stage").textContent = "Uploading"; // first stage
    const r = await fetch("api/mix", { method: "POST", body: form }); // send
    if (!r.ok) throw new Error((await r.json()).detail || r.statusText); // refused
    const { job_id } = await r.json(); // the job
    for (;;) { // poll until finished
      await new Promise((res) => setTimeout(res, 700)); // wait a moment
      const job = await getJSON(`api/jobs/${job_id}`); // ask
      $("#mix-stage").textContent = job.stage; // show the stage
      if (job.status === "error") throw new Error(job.error); // failed
      if (job.status === "done") { // finished
        done(); $("#mix-stage").textContent = `Done in ${job.elapsed} s`; // report
        const host = $("#studio-player"); host.hidden = false; // show the result
        studioPlayer = studioPlayer || new Player(host); // one result player
        await studioPlayer.load(job.report); // load it
        host.scrollIntoView({ behavior: "smooth", block: "start" }); // bring it into view
        return;
      }
    }
  } catch (err) { done(); $("#mix-stage").textContent = `Error: ${err.message}`; } // explain the problem
}

function setupStudio() { // wire the Studio page
  wireJack($("#vocal-drop"), $("#vocal-file"), (files) => { studio.vocals.push(...files); renderFiles(); }); // vocals
  wireJack($("#beat-drop"), $("#beat-file"), (files) => { if (files[0]) studio.beat = files[0]; renderFiles(); }); // beat (one)
  $("#rec-btn").addEventListener("click", toggleRecording); // record
  $("#knobs").replaceChildren( // the four character knobs
    makeKnob("SPACE", "space", "reverb amount and room size"),
    makeKnob("ECHO", "echo", "tempo delay amount, minimum switches it off"),
    makeKnob("PRESENCE", "presence", "how forward and bright the voice is"),
    makeKnob("WIDTH", "width", "stereo spread of backing vocals and reverb"),
  );
  $("#mix-btn").addEventListener("click", startMix); // THE button
  renderFiles(); // initial state
}

// ---------- Research page: training-pair examples ----------
let examplesLoaded = false; // load once
const exampleAudio = new Audio(); // one shared player for the examples
async function loadExamples() {
  if (examplesLoaded) return; examplesLoaded = true; // once
  let list = []; // examples
  try { list = await getJSON("api/examples"); } catch { return; } // none
  if (!list.length) return; // keep the placeholder
  $("#examples").replaceChildren(...list.map((ex) => { // one card per pair
    const orig = el("button", { class: "hw small", "aria-pressed": "false", text: "ORIGINAL" }); // play the clean vocal
    const dmg = el("button", { class: "hw small", "aria-pressed": "false", text: "DAMAGED" }); // play the damaged one
    const play = (btn, url) => { // switch at the same position
      const t = exampleAudio.src.includes(ex.id) ? exampleAudio.currentTime : 0; // keep the position within this pair
      $$(".example .pair button").forEach((b) => b.setAttribute("aria-pressed", "false")); // unlight all
      if (btn.dataset.on === "1") { exampleAudio.pause(); btn.dataset.on = "0"; return; } // second click: stop
      $$(".example .pair button").forEach((b) => (b.dataset.on = "0")); btn.dataset.on = "1"; btn.setAttribute("aria-pressed", "true"); // light this one
      Player.pauseAll(); exampleAudio.src = url; exampleAudio.currentTime = t; exampleAudio.play(); // play
    };
    orig.addEventListener("click", () => play(orig, ex.original)); dmg.addEventListener("click", () => play(dmg, ex.damaged)); // wire
    return el("div", { class: "example" }, el("h5", { text: ex.title }), el("div", { class: "song", text: ex.song }), el("div", { class: "pair" }, orig, dmg), el("ul", {}, ...ex.damage.map((d) => el("li", { text: d }))));
  }));
}

// ---------- Keyboard shortcuts ----------
document.addEventListener("keydown", (e) => {
  if (e.target.closest("input, textarea, [role=slider]")) return; // typing or turning a knob: ignore
  const page = $(".page.active")?.id; // which page is visible
  const p = page === "demo" ? demoPlayer : page === "studio" ? studioPlayer : null; // its player
  if (!p) return; // none
  if (e.code === "Space") { e.preventDefault(); p.toggle(); } // play / pause
  if (e.key === "b" || e.key === "B") p.setMode(p.mode === "raw" ? "vp" : "raw"); // A/B
  if (e.key === "v" || e.key === "V") p.setMode(p.mode === "vox" ? "vp" : "vox"); // vocals only
});

// ---------- Start ----------
window.addEventListener("hashchange", showPage); // tab clicks change the URL hash
showPage(); // show the first page
loadStatus(); // LEDs
loadDemos(); // demo songs
setupStudio(); // studio controls
