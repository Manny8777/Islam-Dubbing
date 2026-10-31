/* Output tab timeline: one clip per dubbed line, plus the background and the original audio as lanes.
   Edits (mute, delete, trim, move, volume; lane mute, volume and cuts) are saved with the job and applied on the
   next render; the timeline plays them right away from the takes and lanes the last render left. Uses app.js's
   globals ($, $$, esc, api, toast, startRun, enc, fmtT). */
"use strict";

const TL = { job: null, data: null, edits: null, pps: 40, ctx: null, bufs: {}, peaks: {}, playing: null, pos: 0,
  sel: null, range: null, saveTimer: null, loadId: 0 };
const TL_LANES = [["dub", "Dub"], ["bg", "Background"], ["orig", "Original"], ["bed", "Nasheed"]];
const TL_AUDIO = ["bg", "orig", "bed"];     // lanes played from one file each (the dub is played line by line)
// A lane's mute: null = as this run's settings have it (left out = muted), true / false = set on the timeline
const tlMuted = k => { const L = TL.edits.lanes[k]; return k === "dub" ? !!L.mute : (L.mute ?? !TL.data.lanes[k]?.in_run); };

function tlClose() {
  tlStop();
  clearTimeout(TL.saveTimer);
  TL.job = TL.data = null;
}

async function mountTimeline(j) {
  const host = $("#timeline"); if (!host) return;
  tlStop();
  const loadId = ++TL.loadId;
  TL.job = j; TL.sel = TL.range = null; TL.pos = 0;
  host.innerHTML = `<div class="tl-headline"><div><span class="eyebrow">Edit the mix</span><h3>Timeline</h3></div>
    <span class="muted">Loading the tracks…</span></div>`;
  let d;
  try { d = await api(`/api/jobs/${enc(j.id)}/timeline`); } catch (e) { host.innerHTML = `<p class="muted">Timeline unavailable: ${esc(e.message)}</p>`; return; }
  if (loadId !== TL.loadId) return;
  TL.data = d;
  if (!d.ready) {
    host.innerHTML = `<div class="tl-headline"><div><span class="eyebrow">Edit the mix</span><h3>Timeline</h3></div></div>
      <p class="muted">This video was made before the timeline existed. Render it once (keeps the voices, about 10 s) to load its tracks here.</p>
      <button class="btn primary" id="tlFirstRender">Render to load the timeline</button>`;
    $("#tlFirstRender").onclick = () => startRun("render");
    return;
  }
  TL.edits = { clips: Object.fromEntries(d.clips.map(c => [c.id, { ...c.edit }])),
    lanes: Object.fromEntries(TL_LANES.map(([k]) => [k, { mute: k === "dub" ? !!d.lanes[k]?.mute : (d.lanes[k]?.mute ?? null), db: d.lanes[k]?.db || 0, cuts: (d.lanes[k]?.cuts || []).map(x => [...x]) }])) };
  host.innerHTML = tlShell(d);
  TL.fit = true;               // fitted to the width until the user zooms
  tlBind();
  requestAnimationFrame(() => { if (loadId === TL.loadId) tlFitNow(); });   // measure once laid out
  tlLoadAudio(loadId);
}

function tlShell(d) {
  return `<div class="tl-headline"><div><span class="eyebrow">Edit the mix</span><h3>Timeline</h3></div>
    <div class="tl-tools">
      <button class="btn sm" id="tlPlay" title="Play / pause (Space)">▶ Play</button>
      <span class="tl-time" id="tlTime">0:00.0 / ${fmtT(d.duration)}</span>
      <button class="btn sm ghost" id="tlZoomOut" title="Zoom out">－</button>
      <button class="btn sm ghost" id="tlZoomIn" title="Zoom in">＋</button>
      <button class="btn sm ghost" id="tlFit" title="Fit the whole video">Fit</button>
      <span class="tl-save faint" id="tlSave">Saved</span>
      <button class="btn primary sm" id="tlRender">Render with edits</button></div></div>
    <div class="tl-sel" id="tlSel"><span class="faint">Click a line to mute, delete or trim it (drag its edges${d.flex ? "" : ", or drag it to move"}). Drag across Background, Original or Nasheed to cut a stretch.</span></div>
    <div class="tl" id="tl" tabindex="0">
      <div class="tl-labels"><div class="tl-ruler-gap"></div>
        ${TL_LANES.map(([k, l]) => `<div class="tl-label" data-lane="${k}"><b>${l}</b>${k !== "dub" && !d.lanes[k]?.in_run ? `<small class="tl-off" title="This run's settings leave it out. Unmute it here to put it in the next render.">off in this run</small>` : ""}
          <button class="tl-mute" data-lane="${k}" title="Mute this lane">M</button>
          <label title="Lane volume (dB)"><input type="number" class="tl-db" data-lane="${k}" min="-40" max="20" step="1"> dB</label></div>`).join("")}</div>
      <div class="tl-scroll" id="tlScroll"><div class="tl-inner" id="tlInner">
        <canvas class="tl-ruler" id="tlRuler" height="22"></canvas>
        <div class="tl-lane" data-lane="dub" id="tlDub"></div>
        <div class="tl-lane" data-lane="bg"><canvas class="tl-wave" data-lane="bg"></canvas></div>
        <div class="tl-lane" data-lane="orig"><canvas class="tl-wave" data-lane="orig"></canvas></div>
        <div class="tl-lane" data-lane="bed"><canvas class="tl-wave" data-lane="bed"></canvas></div>
        <div class="tl-playhead" id="tlHead"></div></div></div></div>
    <p class="hint">Edits are saved as you go and go into the video on the next render (voices are kept). ${d.flex ? "The video follows the dub here, so lines can be trimmed but not moved." : ""}
      Lanes this run's settings leave out are shown muted: unmute one to put it in the next render. Space plays, Delete removes the selected line or cut, M mutes the selected line.</p>`;
}

// ------------------------------------------------------------------ geometry
const tlX = t => t * TL.pps;
const tlT = x => x / TL.pps;
function tlClipSpan(c) {
  const e = TL.edits.clips[c.id] || {}, ti = +e.trim_in || 0, to = +e.trim_out || 0;
  const at = c.place + ti + (TL.data.flex ? 0 : (+e.shift || 0));
  return { at, len: Math.max(0.02, c.length - ti - to), ti, to, e };
}

function tlLayout() {
  const d = TL.data, inner = $("#tlInner"); if (!inner) return;
  inner.style.width = Math.ceil(tlX(d.duration) + 40) + "px";
  const lane = $("#tlDub");
  lane.innerHTML = d.clips.map((c, i) => {
    const s = tlClipSpan(c), cls = [s.e.delete ? "del" : "", s.e.mute ? "muted" : "", TL.sel === c.id ? "sel" : ""].join(" ");
    return `<div class="tl-clip ${cls}" data-id="${c.id}" style="left:${tlX(s.at)}px;width:${Math.max(3, tlX(s.len))}px" title="${esc(c.en)}">
      <canvas></canvas><span class="tl-num">${i + 1}</span>${s.e.delete ? `<span class="tl-tag">deleted</span>` : s.e.mute ? `<span class="tl-tag">muted</span>` : ""}
      <i class="tl-h l"></i><i class="tl-h r"></i></div>`;
  }).join("");
  for (const [k] of TL_LANES) {
    const L = TL.edits.lanes[k], muted = tlMuted(k);
    $(`.tl-mute[data-lane="${k}"]`).classList.toggle("on", muted);
    $(`.tl-mute[data-lane="${k}"]`).title = muted ? "Muted: click to put this lane in the mix" : "Mute this lane";
    $(`.tl-db[data-lane="${k}"]`).value = L.db;
    $(`.tl-label[data-lane="${k}"]`).classList.toggle("muted", muted);
    $(`.tl-lane[data-lane="${k}"]`).classList.toggle("muted", muted);
    if (k === "dub") continue;
    const el = $(`.tl-lane[data-lane="${k}"]`);
    $$(".tl-cut, .tl-range", el).forEach(x => x.remove());
    if (!d.lanes[k]?.url) el.dataset.empty = { bg: "No separated background for this video yet: render again to make it", orig: "No original audio between the lines", bed: "No nasheed chosen (Output settings: Background nasheed)" }[k];
    else delete el.dataset.empty;
    L.cuts.forEach(([a, b], n) => el.insertAdjacentHTML("beforeend",
      `<div class="tl-cut" data-lane="${k}" data-n="${n}" style="left:${tlX(a)}px;width:${tlX(b - a)}px" title="Cut ${fmtT(a)}–${fmtT(b)}: silent in the render"><button title="Remove this cut">✕</button></div>`));
    if (TL.range && TL.range.lane === k) el.insertAdjacentHTML("beforeend",
      `<div class="tl-range" style="left:${tlX(Math.min(TL.range.a, TL.range.b))}px;width:${tlX(Math.abs(TL.range.b - TL.range.a))}px"></div>`);
  }
  tlDrawClips(); tlDrawLanes(); tlHead(); tlSelBar();
}

// ------------------------------------------------------------------ drawing
function tlColors() {
  const cs = getComputedStyle(document.documentElement);
  return { wave: cs.getPropertyValue("--accent2").trim() || "#34d399", faint: cs.getPropertyValue("--faint").trim() || "#5f7387",
    line: cs.getPropertyValue("--line2").trim() || "#33465c", text: cs.getPropertyValue("--muted").trim() || "#8fa1b3" };
}
function tlPeaks(key, buf, perSec) {
  if (TL.peaks[key]) return TL.peaks[key];
  const ch = buf.getChannelData(0), step = Math.max(1, Math.floor(buf.sampleRate / perSec)), n = Math.ceil(ch.length / step);
  const p = new Float32Array(n);
  for (let i = 0; i < n; i++) { let m = 0; const end = Math.min(ch.length, (i + 1) * step); for (let k = i * step; k < end; k++) { const v = Math.abs(ch[k]); if (v > m) m = v; } p[i] = m; }
  let top = 0; for (const v of p) if (v > top) top = v;
  return (TL.peaks[key] = { p, perSec, top: top || 1 });
}
function tlWave(ctx, pk, t0, t1, w, h, color) {
  ctx.clearRect(0, 0, w, h); if (!pk) return;
  ctx.fillStyle = color;
  const mid = h / 2;
  for (let x = 0; x < w; x++) {
    const a = Math.floor((t0 + (x / w) * (t1 - t0)) * pk.perSec), b = Math.max(a + 1, Math.floor((t0 + ((x + 1) / w) * (t1 - t0)) * pk.perSec));
    let m = 0; for (let i = a; i < b && i < pk.p.length; i++) if (pk.p[i] > m) m = pk.p[i];
    const y = Math.max(0.5, (m / pk.top) * (mid - 2));
    ctx.fillRect(x, mid - y, 1, 2 * y);
  }
}
function tlDrawClips() {
  const col = tlColors().wave;
  for (const el of $$(".tl-clip")) {
    const c = TL.data.clips.find(x => x.id == el.dataset.id), buf = TL.bufs["c" + c.id], cv = $("canvas", el);
    const w = Math.min(8000, Math.max(1, Math.round(el.clientWidth))), h = cv.clientHeight || 40;
    cv.width = w; cv.height = h;
    if (!buf) continue;
    const s = tlClipSpan(c);
    tlWave(cv.getContext("2d"), tlPeaks("c" + c.id, buf, 200), s.ti, s.ti + s.len, w, h, col);
  }
}
function tlDrawLanes() {
  const scroll = $("#tlScroll"); if (!scroll) return;
  const x0 = scroll.scrollLeft, w = scroll.clientWidth, t0 = tlT(x0), t1 = tlT(x0 + w), col = tlColors();
  for (const cv of $$(".tl-wave")) {
    cv.style.left = x0 + "px"; cv.width = w; cv.height = cv.clientHeight || 46;
    const buf = TL.bufs[cv.dataset.lane];
    tlWave(cv.getContext("2d"), buf ? tlPeaks(cv.dataset.lane, buf, 100) : null, t0, t1, w, cv.height, col.wave);
  }
  const r = $("#tlRuler"); r.style.left = x0 + "px"; r.width = w; r.height = 22;
  const g = r.getContext("2d"); g.clearRect(0, 0, w, 22); g.fillStyle = col.text; g.strokeStyle = col.line; g.font = "11px ui-monospace, monospace";
  const step = [0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300].find(s => s * TL.pps >= 70) || 600;
  for (let t = Math.floor(t0 / step) * step; t <= t1; t += step) {
    const x = Math.round(tlX(t) - x0) + 0.5;
    g.beginPath(); g.moveTo(x, 14); g.lineTo(x, 22); g.stroke();
    g.fillText(fmtT(t), x + 3, 11);
  }
}
function tlHead() {
  const h = $("#tlHead"); if (h) h.style.left = tlX(TL.pos) + "px";
  const tm = $("#tlTime"); if (tm && TL.data) tm.textContent = `${fmtT(TL.pos)} / ${fmtT(TL.data.duration)}`;
}

// ------------------------------------------------------------------ selection bar
function tlSelBar() {
  const bar = $("#tlSel"); if (!bar) return;
  if (TL.range) {
    const a = Math.min(TL.range.a, TL.range.b), b = Math.max(TL.range.a, TL.range.b);
    bar.innerHTML = `<b>${({ bg: "Background", orig: "Original", bed: "Nasheed" })[TL.range.lane]} · ${fmtT(a)}–${fmtT(b)}</b>
      <button class="btn sm primary" id="tlCut">Cut this stretch (silent)</button><button class="btn sm ghost" id="tlCancel">Cancel</button>`;
    $("#tlCut").onclick = () => { tlEdit(() => { TL.edits.lanes[TL.range.lane].cuts.push([+a.toFixed(3), +b.toFixed(3)]); tlMergeCuts(TL.range.lane); TL.range = null; }); };
    $("#tlCancel").onclick = () => { TL.range = null; tlLayout(); };
    return;
  }
  const c = TL.sel != null && TL.data.clips.find(x => x.id === TL.sel);
  if (!c) { bar.innerHTML = `<span class="faint">Click a line to mute, delete or trim it (drag its edges${TL.data.flex ? "" : ", or drag it to move"}). Drag across Background, Original or Nasheed to cut a stretch.</span>`; return; }
  const n = TL.data.clips.indexOf(c) + 1, e = TL.edits.clips[c.id];
  bar.innerHTML = `<b>Line ${n}</b><span class="tl-sel-text" title="${esc(c.en)}">${esc(c.en)}</span>
    <button class="btn sm" id="tlClipMute">${e.mute ? "Unmute" : "Mute"}</button>
    <button class="btn sm ${e.delete ? "" : "danger"}" id="tlClipDel">${e.delete ? "Restore" : "Delete"}</button>
    <label class="tl-sel-db">Volume <input type="number" id="tlClipDb" min="-40" max="20" step="1" value="${+e.db || 0}"> dB</label>
    ${e.trim_in || e.trim_out || e.shift ? `<span class="faint">${e.trim_in ? `trim start ${(+e.trim_in).toFixed(2)} s · ` : ""}${e.trim_out ? `trim end ${(+e.trim_out).toFixed(2)} s · ` : ""}${e.shift ? `moved ${(+e.shift > 0 ? "+" : "")}${(+e.shift).toFixed(2)} s` : ""}</span>` : ""}
    <button class="btn sm ghost" id="tlClipReset">Reset</button>`;
  $("#tlClipMute").onclick = () => tlEdit(() => { e.mute = !e.mute; });
  $("#tlClipDel").onclick = () => tlEdit(() => { e.delete = !e.delete; });
  $("#tlClipDb").onchange = ev => tlEdit(() => { e.db = Math.max(-40, Math.min(20, +ev.target.value || 0)); });
  $("#tlClipReset").onclick = () => tlEdit(() => { TL.edits.clips[c.id] = {}; });
}
function tlMergeCuts(k) {
  const cuts = TL.edits.lanes[k].cuts.sort((x, y) => x[0] - y[0]), out = [];
  for (const c of cuts) { const last = out[out.length - 1]; if (last && c[0] <= last[1]) last[1] = Math.max(last[1], c[1]); else out.push([...c]); }
  TL.edits.lanes[k].cuts = out;
}

// ------------------------------------------------------------------ editing
function tlEdit(fn) {
  fn();
  tlLayout();
  if (TL.playing) tlPlay(TL.pos);          // hear the change straight away
  tlQueueSave();
}
function tlQueueSave() {
  const s = $("#tlSave"); if (s) s.textContent = "Saving…";
  clearTimeout(TL.saveTimer);
  TL.saveTimer = setTimeout(tlSaveNow, 500);
}
async function tlSaveNow() {
  clearTimeout(TL.saveTimer);
  if (!TL.job || !TL.edits) return;
  try {
    await api(`/api/jobs/${enc(TL.job.id)}/timeline`, { method: "PUT", json: TL.edits });
    const s = $("#tlSave"); if (s) s.textContent = "Saved · render to apply";
  } catch (e) { const s = $("#tlSave"); if (s) s.textContent = "Not saved"; toast(e.message, true); }
}

function tlBind() {
  const scroll = $("#tlScroll"), tl = $("#tl");
  scroll.onscroll = () => tlDrawLanes();
  $("#tlPlay").onclick = () => TL.playing ? tlStop() : tlPlay(TL.pos);
  const zoom = f => { TL.fit = false; const mid = tlT(scroll.scrollLeft + scroll.clientWidth / 2); TL.pps = Math.max(2, Math.min(400, TL.pps * f)); tlLayout(); scroll.scrollLeft = tlX(mid) - scroll.clientWidth / 2; tlDrawLanes(); };
  $("#tlZoomIn").onclick = () => zoom(1.6);
  $("#tlZoomOut").onclick = () => zoom(1 / 1.6);
  $("#tlFit").onclick = () => { TL.fit = true; tlFitNow(); };
  $("#tlRender").onclick = async () => { tlStop(); await tlSaveNow(); startRun("render"); };
  $$(".tl-mute").forEach(b => b.onclick = () => tlEdit(() => { const k = b.dataset.lane; TL.edits.lanes[k].mute = !tlMuted(k); }));
  $$(".tl-db").forEach(i => i.onchange = () => tlEdit(() => { TL.edits.lanes[i.dataset.lane].db = Math.max(-40, Math.min(20, +i.value || 0)); }));
  scroll.addEventListener("wheel", ev => { if (ev.ctrlKey) { ev.preventDefault(); zoom(ev.deltaY < 0 ? 1.25 : 0.8); } }, { passive: false });

  const timeAt = ev => tlT(ev.clientX - $("#tlInner").getBoundingClientRect().left);
  $("#tlRuler").onpointerdown = ev => { tlSeek(timeAt(ev)); };
  $("#tlInner").addEventListener("pointerdown", ev => {
    if (ev.button !== 0) return;
    tl.focus({ preventScroll: true });
    const cutX = ev.target.closest(".tl-cut button");
    if (cutX) { const c = cutX.parentElement; tlEdit(() => TL.edits.lanes[c.dataset.lane].cuts.splice(+c.dataset.n, 1)); return; }
    const clipEl = ev.target.closest(".tl-clip"), laneEl = ev.target.closest(".tl-lane");
    if (clipEl) return tlDragClip(ev, clipEl);
    if (laneEl && laneEl.dataset.lane !== "dub" && TL.data.lanes[laneEl.dataset.lane]?.url) return tlDragRange(ev, laneEl.dataset.lane, timeAt);
    if (ev.target.closest(".tl-ruler")) return;
    TL.sel = null; TL.range = null; tlSeek(timeAt(ev)); tlLayout();
  });
  tl.onkeydown = ev => {
    if (ev.target.matches("input")) return;
    if (ev.code === "Space") { ev.preventDefault(); TL.playing ? tlStop() : tlPlay(TL.pos); }
    else if (ev.key === "Escape") { TL.sel = TL.range = null; tlLayout(); }
    else if ((ev.key === "Delete" || ev.key === "Backspace") && TL.sel != null) { ev.preventDefault(); tlEdit(() => { const e = TL.edits.clips[TL.sel]; e.delete = !e.delete; }); }
    else if (ev.key.toLowerCase() === "m" && TL.sel != null) tlEdit(() => { const e = TL.edits.clips[TL.sel]; e.mute = !e.mute; });
  };
  // app.js owns window.onresize (the caption box); this listener is added once, beside it
  if (!TL.resizeBound) { TL.resizeBound = true; window.addEventListener("resize", () => { if (!TL.data || !$("#tlScroll")) return; TL.fit ? tlFitNow() : tlDrawLanes(); }); }
}

function tlFitNow() {
  const scroll = $("#tlScroll"); if (!scroll || !TL.data) return;
  TL.pps = Math.max(2, (scroll.clientWidth - 12) / Math.max(1, TL.data.duration));
  tlLayout(); scroll.scrollLeft = 0; tlDrawLanes();
}

function tlDragClip(ev, el) {
  const c = TL.data.clips.find(x => x.id == el.dataset.id), e = TL.edits.clips[c.id];
  const mode = ev.target.classList.contains("l") ? "in" : ev.target.classList.contains("r") ? "out" : (TL.data.flex ? "none" : "move");
  const x0 = ev.clientX, start = { ti: +e.trim_in || 0, to: +e.trim_out || 0, sh: +e.shift || 0 };
  TL.sel = c.id; TL.range = null;
  let moved = false;
  el.setPointerCapture(ev.pointerId);
  el.onpointermove = m => {
    const dt = tlT(m.clientX - x0); if (Math.abs(m.clientX - x0) > 2) moved = true;
    if (!moved) return;
    const keep = 0.1;
    if (mode === "in") e.trim_in = +Math.max(0, Math.min(c.length - start.to - keep, start.ti + dt)).toFixed(3);
    else if (mode === "out") e.trim_out = +Math.max(0, Math.min(c.length - start.ti - keep, start.to - dt)).toFixed(3);
    else if (mode === "move") e.shift = +Math.max(-c.place - start.ti, start.sh + dt).toFixed(3);
    const s = tlClipSpan(c); el.style.left = tlX(s.at) + "px"; el.style.width = Math.max(3, tlX(s.len)) + "px";
  };
  el.onpointerup = () => {
    el.onpointermove = el.onpointerup = null;
    if (moved) tlEdit(() => {}); else { tlSeek(tlClipSpan(c).at); tlLayout(); }
  };
}

function tlDragRange(ev, lane, timeAt) {
  const a = timeAt(ev), laneEl = ev.target.closest(".tl-lane");
  TL.sel = null; TL.range = { lane, a, b: a };
  laneEl.setPointerCapture(ev.pointerId);
  laneEl.onpointermove = m => { TL.range.b = Math.max(0, Math.min(TL.data.duration, timeAt(m))); tlLayout(); };
  laneEl.onpointerup = () => {
    laneEl.onpointermove = laneEl.onpointerup = null;
    if (Math.abs(TL.range.b - TL.range.a) < 0.05) { TL.range = null; tlSeek(a); }
    tlLayout();
  };
}

// ------------------------------------------------------------------ playback (Web Audio, with the edits applied)
async function tlLoadAudio(loadId) {
  TL.bufs = {}; TL.peaks = {};
  const ctx = TL.ctx || (TL.ctx = new (window.AudioContext || window.webkitAudioContext)());
  const want = [...TL.data.clips.map(c => ["c" + c.id, c.url]), ...TL_AUDIO.map(k => [k, TL.data.lanes[k]?.url])].filter(x => x[1]);
  let done = 0;
  const one = async ([k, url]) => {
    try { const r = await fetch(url); TL.bufs[k] = await ctx.decodeAudioData(await r.arrayBuffer()); } catch { /* drawn empty */ }
    if (loadId !== TL.loadId) return;
    done++;
    if (k[0] === "c") { const el = $(`.tl-clip[data-id="${k.slice(1)}"]`); if (el) tlDrawClips(); } else tlDrawLanes();
    const s = $("#tlSave"); if (s && done < want.length) s.textContent = `Loading ${done}/${want.length}…`; else if (s) s.textContent = "Saved";
  };
  const queue = [...want];
  await Promise.all(Array.from({ length: 4 }, async () => { while (queue.length) await one(queue.shift()); }));
}

function tlGainNode(db, mute) {
  const g = TL.ctx.createGain(); g.gain.value = mute ? 0 : Math.pow(10, (db || 0) / 20); g.connect(TL.ctx.destination); return g;
}

function tlPlay(from) {
  tlStop(true);
  const ctx = TL.ctx; if (!ctx || !TL.data) return;
  if (ctx.state === "suspended") ctx.resume();
  const t0 = Math.max(0, Math.min(from, TL.data.duration)), now = ctx.currentTime + 0.05, nodes = [];
  const L = TL.edits.lanes;
  for (const c of TL.data.clips) {
    const s = tlClipSpan(c), buf = TL.bufs["c" + c.id];
    if (!buf || s.e.mute || s.e.delete || tlMuted("dub") || s.at + s.len <= t0) continue;
    const src = ctx.createBufferSource(); src.buffer = buf;
    src.connect(tlGainNode((+s.e.db || 0) + (+L.dub.db || 0), false));
    const skip = Math.max(0, t0 - s.at);
    src.start(now + Math.max(0, s.at - t0), s.ti + skip, s.len - skip);
    nodes.push(src);
  }
  for (const k of TL_AUDIO) {
    const buf = TL.bufs[k]; if (!buf || tlMuted(k) || t0 >= buf.duration) continue;
    const g = tlGainNode(L[k].db, false), on = g.gain.value, f = 0.03;
    for (const [a, b] of L[k].cuts) {          // the cuts: silent stretches, with the render's short ramps
      if (b <= t0) continue;
      const ta = now + Math.max(0, a - t0), tb = now + Math.max(0, b - t0);
      if (a <= t0) g.gain.setValueAtTime(0, now); else { g.gain.setValueAtTime(on, Math.max(now, ta - f)); g.gain.linearRampToValueAtTime(0, ta); }
      g.gain.setValueAtTime(0, tb); g.gain.linearRampToValueAtTime(on, tb + f);
    }
    const src = ctx.createBufferSource(); src.buffer = buf; src.connect(g); src.start(now, t0); nodes.push(src);
  }
  const vid = $("#outVid");
  if (vid) { TL.vidMuted = vid.muted; vid.muted = true; vid.currentTime = t0; vid.play().catch(() => {}); }
  TL.playing = { nodes, ctxStart: now, t0 };
  const btn = $("#tlPlay"); if (btn) btn.textContent = "❚❚ Pause";
  const tick = () => {
    if (!TL.playing) return;
    TL.pos = TL.playing.t0 + Math.max(0, ctx.currentTime - TL.playing.ctxStart);
    if (TL.pos >= TL.data.duration) { TL.pos = TL.data.duration; tlStop(); return; }
    tlHead(); tlFollow();
    TL.raf = requestAnimationFrame(tick);
  };
  TL.raf = requestAnimationFrame(tick);
}
function tlFollow() {
  const scroll = $("#tlScroll"); if (!scroll) return;
  const x = tlX(TL.pos);
  if (x > scroll.scrollLeft + scroll.clientWidth - 40) scroll.scrollLeft = x - 40;
}
function tlStop(restarting) {
  if (TL.playing) {
    for (const n of TL.playing.nodes) { try { n.stop(); } catch { /* already ended */ } }
    TL.playing = null;
  }
  cancelAnimationFrame(TL.raf);
  const vid = $("#outVid");
  if (vid && !restarting && TL.vidMuted !== undefined) { vid.pause(); vid.muted = TL.vidMuted; TL.vidMuted = undefined; }
  const btn = $("#tlPlay"); if (btn) btn.textContent = "▶ Play";
  tlHead();
}
function tlSeek(t) {
  TL.pos = Math.max(0, Math.min(t, TL.data?.duration || 0));
  if (TL.playing) tlPlay(TL.pos); else { const vid = $("#outVid"); if (vid) vid.currentTime = TL.pos; tlHead(); }
}
