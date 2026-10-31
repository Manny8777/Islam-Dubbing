/* Short studio: cut a part of the finished video into a short, like a small video editor. A source monitor (drag
   the lime frame, scroll to zoom), a live preview of the short in its shape, and a timeline with thumbnails, the
   waveform, In / Out handles, a playhead and zoom points (diamonds). Nothing is typed. "Make short" sends the
   selection to POST /api/jobs/{id}/shorts, which makes the short as a project of its own.
   Uses app.js's globals ($, $$, esc, api, act, toast, enc, state, runCfg, renderProgress, schedulePoll). */
"use strict";

const SS_SHAPES = [["9:16", "9:16", "Reels · Shorts · TikTok"], ["4:5", "4:5", "Feed"], ["1:1", "1:1", "Square"], ["16:9", "16:9", "Wide"], ["", "Full", "As it is"]];
const SS_AR = { "9:16": 9 / 16, "4:5": 4 / 5, "1:1": 1, "16:9": 16 / 9 };
const SS_MOVE = 0.6;                    // as shorts.MOVE_S: a zoom point is reached this long after its time
const SS_ROWS = { ruler: 24, video: 56, audio: 44, zoom: 34 };
const ssDrafts = new Map();             // job id -> the short being set up (kept while the app is open)
let SS = null;

const ssClock = t => {
  if (t == null || !isFinite(t)) return "–";
  const s = Math.max(0, t), h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60), sec = (s % 60).toFixed(1).padStart(4, "0");
  return h ? `${h}:${String(m).padStart(2, "0")}:${sec}` : `${m}:${sec}`;
};

// ---- the Output tab: a button that opens the studio, and the shorts already made
function shortOfHtml(j) {
  const o = j.short_of;
  return `<div class="card panel short-of"><span class="eyebrow">Short</span><p>From <a href="#/${esc(o.job)}">the full video</a>, ${ssClock(o.start)} to ${ssClock(o.end)}${o.aspect ? ` · ${esc(o.aspect)}` : ""}.
    Give it its own title and description, then publish it like any video.</p></div>`;
}
function shortMakerHtml(j) {
  return `<section class="card panel short-maker"><div class="short-maker-row"><div><span class="eyebrow">Shorts</span><h3>Cut a part for social media</h3>
      <p class="hint">Opens an editor: drag the In and Out handles on the timeline, frame and zoom on the video, then make the short.</p></div>
      <button class="btn primary" id="sh_open" type="button">✂ Open short studio</button></div>
    ${(j.shorts || []).length ? `<div class="short-list">${j.shorts.map(x => `<a class="file" href="#/${esc(x.id)}"><span>✂️</span><span style="flex:1">${ssClock(x.start)} – ${ssClock(x.end)}${x.aspect ? ` · ${esc(x.aspect)}` : ""}</span><span class="faint">open</span></a>`).join("")}</div>` : ""}
  </section>`;
}
function wireShortMaker(j) {
  const b = $("#sh_open"); if (!b) return;
  b.onclick = () => openShortStudio(j, $("#outVid")?.currentTime || 0);
}

// ---- framing at a time: zoom points eased like the render does
function ssValues(d, rel) {
  const ks = d.keys; let v = { x: ks[0].x, y: ks[0].y, zoom: ks[0].zoom };
  for (let i = 1; i < ks.length; i++) {
    const k = ks[i]; if (rel < k.t) break;
    const span = Math.max(0.05, Math.min(SS_MOVE, i + 1 < ks.length ? ks[i + 1].t - k.t : SS_MOVE));
    const p = Math.min(1, (rel - k.t) / span), e = 3 * p * p - 2 * p * p * p, a = ks[i - 1];
    v = { x: a.x + (k.x - a.x) * e, y: a.y + (k.y - a.y) * e, zoom: a.zoom + (k.zoom - a.zoom) * e };
  }
  return v;
}
function ssCrop(d, vw, vh, rel) {
  const ar = SS_AR[d.aspect], val = ssValues(d, rel);
  const [cw, ch] = !ar ? [vw, vh] : vh * ar <= vw ? [vh * ar, vh] : [vw, vw / ar];
  const cx = Math.min(Math.max(val.x * vw - cw / 2, 0), vw - cw), cy = Math.min(Math.max(val.y * vh - ch / 2, 0), vh - ch);
  const zw = cw / val.zoom, zh = ch / val.zoom;
  return { x: cx + (cw - zw) / 2, y: cy + (ch - zh) / 2, w: zw, h: zh, cw, ch, zoom: val.zoom };
}

// ---- open / close
async function openShortStudio(j, at) {
  closeShortStudio();
  let d = ssDrafts.get(j.id);
  const host = document.createElement("div");
  host.id = "shortStudio"; host.className = "ss"; host.setAttribute("role", "dialog"); host.setAttribute("aria-label", "Short studio");
  host.innerHTML = `<div class="ss-loading"><span class="spin"></span><p>Preparing the timeline…</p></div>`;
  document.body.appendChild(host); document.body.classList.add("ss-open");
  let meta;
  try { meta = await api(`/api/jobs/${enc(j.id)}/strip`); } catch (e) { toast(e.message, true); closeShortStudio(); return; }
  if (!document.body.contains(host)) return;
  if (!d) {
    const s = Math.max(0, Math.min(at || 0, meta.duration - 5));
    d = { start: s, end: Math.min(meta.duration, s + 60), aspect: "9:16", keys: [{ t: 0, x: 0.5, y: 0.5, zoom: 1 }],
      endCard: !!runCfg().end_card, langs: (j.publish_languages || []).filter(p => p.ready).map(p => p.direction) };
    ssDrafts.set(j.id, d);
  }
  const peaks = Uint8Array.from(atob(meta.peaks), c => c.charCodeAt(0));
  const sheets = meta.sheets.map(src => { const im = new Image(); im.src = src; return im; });
  SS = { j, d, meta, peaks, sheets, host, pps: 0, t0: 0, sel: null, drag: null, raf: 0, playSel: false, fps: 25 };
  host.innerHTML = ssShell(j, d);
  sheets.forEach(im => im.onload = () => ssDraw());
  ssBind();
  const v = $("#ssVid"); v.currentTime = d.start;
  ssFit(Math.max(d.end - d.start, 30) * 2.5, (d.start + d.end) / 2);
  ssLoop();
}
function closeShortStudio() {
  if (!SS) { $("#shortStudio")?.remove(); document.body.classList.remove("ss-open"); return; }
  cancelAnimationFrame(SS.raf); $("#ssVid")?.pause();
  document.removeEventListener("keydown", ssKeys, true);
  SS.host.remove(); document.body.classList.remove("ss-open"); SS = null;
}

function ssShell(j, d) {
  const ready = (j.publish_languages || []).filter(p => p.ready);
  return `<header class="ss-head">
      <div class="ss-title"><span class="eyebrow">Short studio</span><b>${esc(j.name || j.id)}</b></div>
      <div class="ss-shapes" role="group" aria-label="Shape">${SS_SHAPES.map(([v, l, hint]) => `<button type="button" data-shape="${v}" class="${d.aspect === v ? "on" : ""}" title="${esc(hint)}"><i class="ss-shape-ico" style="${v ? `aspect-ratio:${v.replace(":", "/")}` : "aspect-ratio:4/3"}"></i>${l}</button>`).join("")}</div>
      <div class="ss-opts">${ready.length > 1 ? ready.map(p => `<button type="button" class="ss-chip ${d.langs.includes(p.direction) ? "on" : ""}" data-lang="${esc(p.direction)}">${esc(p.label)}</button>`).join("") : ""}
        <button type="button" class="ss-chip ${d.endCard ? "on" : ""}" id="ssEndCard" title="10 s after the short">End card</button></div>
      <div class="ss-actions"><button class="btn" id="ssClose" type="button">Close</button><button class="btn primary" id="ssMake" type="button">Make short</button></div>
    </header>
    <div class="ss-monitors">
      <div class="ss-mon"><div class="ss-mon-label">Source <span class="faint">· drag the frame, scroll to zoom</span></div>
        <div class="ss-src" id="ssSrc"><video id="ssVid" src="${esc(SS.meta.video)}" playsinline preload="auto"></video><div class="ss-frame" id="ssFrame"><span class="ss-zoomtag" id="ssZoomTag"></span></div></div></div>
      <div class="ss-mon ss-mon-prog"><div class="ss-mon-label">Short <span class="faint">· captions are redrawn to fit</span></div>
        <div class="ss-prog" id="ssProgBox"><canvas id="ssProg"></canvas></div></div>
    </div>
    <div class="ss-transport">
      <div class="ss-tbtns">
        <button class="ss-ib" data-go="in" title="Go to In (Home)">⇤</button>
        <button class="ss-ib" data-step="-5" title="Back 5 s (Shift+←)">«</button>
        <button class="ss-ib" data-step="-0.04" title="Back one frame (←)">‹</button>
        <button class="ss-ib ss-play" id="ssPlay" title="Play / pause (Space)">▶</button>
        <button class="ss-ib" data-step="0.04" title="Forward one frame (→)">›</button>
        <button class="ss-ib" data-step="5" title="Forward 5 s (Shift+→)">»</button>
        <button class="ss-ib" data-go="out" title="Go to Out (End)">⇥</button>
        <span class="ss-time" id="ssTime"></span>
      </div>
      <div class="ss-tbtns">
        <button class="btn sm" id="ssIn" title="Set In at the playhead (I)">[ Mark In</button>
        <button class="btn sm" id="ssOut" title="Set Out at the playhead (O)">Mark Out ]</button>
        <button class="btn sm" id="ssPlaySel" title="Play from In to Out">▶ Play In → Out</button>
        <span class="ss-len" id="ssLen"></span>
      </div>
      <div class="ss-tbtns">
        <button class="btn sm" id="ssKey" title="Add a zoom point at the playhead (K)">◆ Zoom point</button>
        <button class="ss-ib" id="ssZoomOut" title="Zoom the picture out">－</button><span class="ss-zoomval" id="ssZoomVal"></span><button class="ss-ib" id="ssZoomIn" title="Zoom the picture in">＋</button>
        <button class="btn sm ghost" id="ssDelKey" title="Remove the selected zoom point (Delete)" disabled>Remove point</button>
      </div>
    </div>
    <div class="ss-tl">
      <div class="ss-tl-labels"><div style="height:${SS_ROWS.ruler}px"></div><div style="height:${SS_ROWS.video}px">Video</div><div style="height:${SS_ROWS.audio}px">Audio</div><div style="height:${SS_ROWS.zoom}px">Zoom</div></div>
      <div class="ss-tl-main"><canvas id="ssTl" tabindex="0" aria-label="Timeline"></canvas>
        <div class="ss-tl-bar"><button class="ss-ib" id="ssTlOut" title="Show more of the video (−)">－</button>
          <input type="range" id="ssScroll" min="0" max="1000" value="0" aria-label="Scroll the timeline">
          <button class="ss-ib" id="ssTlIn" title="Show less, in more detail (+)">＋</button>
          <button class="btn sm ghost" id="ssTlSel" title="Fit the short on the timeline">Fit short</button>
          <button class="btn sm ghost" id="ssTlAll" title="Show the whole video">Whole video</button></div></div>
    </div>
    <p class="ss-help faint">Drag the yellow handles to set where the short starts and ends · drag the playhead or click anywhere on the timeline · scroll on the timeline to zoom it · ◆ adds a zoom point: frame and zoom the video there, and the short moves smoothly to it.</p>`;
}

// ---- timeline geometry
const ssTlH = () => SS_ROWS.ruler + SS_ROWS.video + SS_ROWS.audio + SS_ROWS.zoom;
const ssX = t => (t - SS.t0) * SS.pps;
const ssT = x => SS.t0 + x / SS.pps;
function ssAt(e) { const b = $("#ssTl").getBoundingClientRect(); return { x: e.clientX - b.left, y: e.clientY - b.top }; }
function ssViewW() { return $("#ssTl")?.clientWidth || 800; }
function ssFit(span, center) {
  const dur = SS.meta.duration, w = ssViewW();
  span = Math.min(dur, Math.max(4, span));
  SS.pps = w / span;
  SS.t0 = Math.max(0, Math.min(dur - span, center - span / 2));
  ssScrollSync(); ssDraw();
}
function ssZoomAt(factor, t) {
  const dur = SS.meta.duration, w = ssViewW();
  const pps = Math.max(w / dur, Math.min(400, SS.pps * factor));
  const x = ssX(t); SS.pps = pps;
  SS.t0 = Math.max(0, Math.min(dur - w / pps, t - x / pps));
  ssScrollSync(); ssDraw();
}
function ssScrollSync() {
  const r = $("#ssScroll"); if (!r) return;
  const span = ssViewW() / SS.pps, room = SS.meta.duration - span;
  r.value = room > 0 ? Math.round(SS.t0 / room * 1000) : 0; r.disabled = room <= 0;
}

// ---- drawing
function ssDraw() {
  const c = $("#ssTl"); if (!c || !SS) return;
  const W = c.clientWidth, H = ssTlH(), dpr = window.devicePixelRatio || 1;
  if (c.width !== Math.round(W * dpr) || c.height !== Math.round(H * dpr)) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); c.style.height = H + "px"; }
  const g = c.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
  const css = getComputedStyle(SS.host), ink = css.getPropertyValue("--text") || "#ddd", faint = css.getPropertyValue("--faint") || "#888";
  const { meta, d } = SS, R = SS_ROWS, yV = R.ruler, yA = yV + R.video, yZ = yA + R.audio;
  // ruler: ticks at a step that keeps labels apart
  const steps = [0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600];
  const step = steps.find(s => s * SS.pps >= 70) || 3600;
  g.fillStyle = faint; g.strokeStyle = faint; g.font = "11px system-ui, sans-serif"; g.textBaseline = "top";
  for (let t = Math.floor(SS.t0 / step) * step; ssX(t) < W; t += step) {
    const x = Math.round(ssX(t)) + 0.5; if (x < 0) continue;
    g.globalAlpha = 0.6; g.beginPath(); g.moveTo(x, R.ruler - 8); g.lineTo(x, R.ruler); g.stroke();
    g.globalAlpha = 1; g.fillText(ssClock(t).replace(/\.0$/, ""), x + 3, 4);
  }
  // video row: thumbnails at their own width, each showing the frame under its left edge
  const th = R.video - 6, tw = th * meta.tw / meta.th, per = meta.cols * meta.rows;
  for (let x = -((ssX(0)) % tw + tw) % tw; x < W; x += tw) {
    const t = ssT(x + tw / 2); if (t < 0 || t > meta.duration) continue;
    const i = Math.min(meta.count - 1, Math.floor(t / meta.every)), sheet = SS.sheets[Math.floor(i / per)], k = i % per;
    if (sheet?.complete && sheet.naturalWidth) g.drawImage(sheet, (k % meta.cols) * meta.tw, Math.floor(k / meta.cols) * meta.th, meta.tw, meta.th, x, yV + 3, tw - 1, th);
    else { g.fillStyle = "rgba(127,127,127,.15)"; g.fillRect(x, yV + 3, tw - 1, th); }
  }
  // audio row: the waveform
  const mid = yA + R.audio / 2, amp = R.audio / 2 - 3, pk = SS.peaks, n = meta.peaks_per_s;
  g.fillStyle = css.getPropertyValue("--accent") || "#10b981"; g.globalAlpha = 0.85;
  for (let x = 0; x < W; x++) {
    const a = Math.floor(ssT(x) * n), b = Math.max(a + 1, Math.floor(ssT(x + 1) * n));
    let m = 0; for (let i = Math.max(0, a); i < Math.min(pk.length, b); i++) if (pk[i] > m) m = pk[i];
    const h = m / 255 * amp; if (h > 0.3) g.fillRect(x, mid - h, 1, h * 2);
  }
  g.globalAlpha = 1;
  // zoom row: the zoom level as a line, the points as diamonds
  g.strokeStyle = "#c5fa14"; g.lineWidth = 1.5; g.beginPath();
  const zy = z => yZ + R.zoom - 6 - (z - 1) / 2 * (R.zoom - 12);
  const xs = Math.max(0, ssX(d.start)), xe = Math.min(W, ssX(d.end));
  for (let x = xs; x <= xe; x += 2) { const y = zy(ssValues(d, ssT(x) - d.start).zoom); x === xs ? g.moveTo(x, y) : g.lineTo(x, y); }
  g.stroke();
  d.keys.forEach((k, i) => {
    const x = ssX(d.start + k.t), y = yZ + R.zoom / 2; if (x < -8 || x > W + 8) return;
    g.save(); g.translate(x, y); g.rotate(Math.PI / 4);
    g.fillStyle = SS.sel === i ? "#ffffff" : "#c5fa14"; g.strokeStyle = "#0a0c14"; g.lineWidth = 1.5;
    g.fillRect(-6, -6, 12, 12); g.strokeRect(-6, -6, 12, 12); g.restore();
  });
  // the short: dim outside, yellow handles
  g.fillStyle = "rgba(0,0,0,.55)";
  if (ssX(d.start) > 0) g.fillRect(0, R.ruler, Math.min(W, ssX(d.start)), H - R.ruler);
  if (ssX(d.end) < W) g.fillRect(Math.max(0, ssX(d.end)), R.ruler, W, H - R.ruler);
  const x0 = ssX(d.start), x1 = ssX(d.end);
  g.fillStyle = "rgba(250, 204, 21, .9)"; g.fillRect(Math.max(0, x0), R.ruler - 6, Math.max(0, Math.min(W, x1) - Math.max(0, x0)), 6);
  [[x0, 1], [x1, -1]].forEach(([x, dir]) => {
    if (x < -12 || x > W + 12) return;
    g.fillStyle = "#facc15"; g.fillRect(dir > 0 ? x : x - 4, R.ruler - 6, 4, H - R.ruler + 6);
    g.beginPath(); g.moveTo(x, R.ruler - 6); g.lineTo(x + 12 * dir, R.ruler - 6); g.lineTo(x + 12 * dir, R.ruler + 8); g.lineTo(x, R.ruler + 14); g.closePath(); g.fill();
  });
  // playhead
  const v = $("#ssVid"), xp = ssX(v ? v.currentTime : 0);
  if (xp >= -2 && xp <= W + 2) {
    g.fillStyle = "#ef4444"; g.fillRect(Math.round(xp) - 1, 0, 2, H);
    g.beginPath(); g.moveTo(xp - 7, 0); g.lineTo(xp + 7, 0); g.lineTo(xp, 10); g.closePath(); g.fill();
  }
  ssInfo();
}
function ssInfo() {
  const v = $("#ssVid"); if (!v || !SS) return;
  const { d } = SS;
  $("#ssTime").textContent = `${ssClock(v.currentTime)} / ${ssClock(SS.meta.duration)}`;
  $("#ssLen").innerHTML = `Short <b>${ssClock(d.end - d.start)}</b>${d.endCard ? " + 10 s end card" : ""}`;
  const z = ssValues(d, v.currentTime - d.start).zoom;
  $("#ssZoomVal").textContent = Math.round(z * 100) + "%";
  $("#ssPlay").textContent = v.paused ? "▶" : "❚❚";
  $("#ssDelKey").disabled = !(SS.sel > 0);
}

// ---- monitors, redrawn every frame
function ssLoop() {
  if (!SS) return;
  const v = $("#ssVid"), { d } = SS;
  if (v && v.videoWidth) {
    if (SS.playSel && v.currentTime >= d.end) { v.pause(); SS.playSel = false; }
    const rel = v.currentTime - d.start, crop = ssCrop(d, v.videoWidth, v.videoHeight, rel);
    // source: the lime frame over the picture
    const box = $("#ssSrc"), W = box.clientWidth, H = box.clientHeight, k = Math.min(W / v.videoWidth, H / v.videoHeight);
    const ox = (W - v.videoWidth * k) / 2, oy = (H - v.videoHeight * k) / 2, f = $("#ssFrame");
    Object.assign(f.style, { left: `${ox + crop.x * k}px`, top: `${oy + crop.y * k}px`, width: `${crop.w * k}px`, height: `${crop.h * k}px` });
    f.classList.toggle("outside", v.currentTime < d.start - 0.02 || v.currentTime > d.end + 0.02);
    $("#ssZoomTag").textContent = crop.zoom > 1.005 ? Math.round(crop.zoom * 100) + "%" : "";
    // the short: that part of the picture, in its shape
    const pb = $("#ssProgBox"), c = $("#ssProg"), ar = crop.cw / crop.ch;
    const bw = pb.clientWidth, bh = pb.clientHeight, cw = Math.floor(Math.min(bw, bh * ar)), ch = Math.floor(cw / ar);
    if (c.width !== cw || c.height !== ch) { c.width = cw; c.height = ch; }
    c.getContext("2d").drawImage(v, crop.x, crop.y, crop.w, crop.h, 0, 0, cw, ch);
    if (!v.paused) {                                      // keep the playhead in view while playing
      const span = ssViewW() / SS.pps;
      if (v.currentTime > SS.t0 + span * 0.92 || v.currentTime < SS.t0) { SS.t0 = Math.max(0, Math.min(SS.meta.duration - span, v.currentTime - span * 0.1)); ssScrollSync(); }
    }
  }
  ssDraw();
  SS.raf = requestAnimationFrame(ssLoop);
}

// ---- editing
function ssSeek(t) { const v = $("#ssVid"); v.currentTime = Math.max(0, Math.min(SS.meta.duration, t)); }
function ssSetIn(t) {
  const { d } = SS; t = Math.max(0, Math.min(t, d.end - 1));
  const shift = t - d.start;                 // zoom points keep their place in the video
  d.keys.forEach((k, i) => { if (i) k.t -= shift; });
  d.start = t; d.keys = [d.keys[0], ...d.keys.slice(1).filter(k => k.t > 0.05 && k.t < d.end - d.start)];
  SS.sel = null;
}
function ssSetOut(t) {
  const { d } = SS; d.end = Math.min(SS.meta.duration, Math.max(t, d.start + 1));
  d.keys = [d.keys[0], ...d.keys.slice(1).filter(k => k.t < d.end - d.start)];
}
function ssAddKey() {
  const { d } = SS, rel = Math.round(($("#ssVid").currentTime - d.start) * 10) / 10;
  if (rel <= 0.05 || rel >= d.end - d.start) { toast("Move the playhead inside the short (between the yellow handles), then add the point.", true); return; }
  const near = d.keys.findIndex(k => Math.abs(k.t - rel) < 0.15);
  if (near >= 0) { SS.sel = near; return; }
  const cur = ssValues(d, rel);
  d.keys.push({ t: rel, x: cur.x, y: cur.y, zoom: Math.min(3, Math.round((cur.zoom + 0.3) * 20) / 20) });
  d.keys.sort((a, b) => a.t - b.t); SS.sel = d.keys.findIndex(k => k.t === rel);
}
// Framing changes go to the zoom point at the playhead; with points in the short and none here, one is added here.
function ssFraming(fn) {
  const { d } = SS, rel = $("#ssVid").currentTime - d.start;
  let i = d.keys.findIndex(k => Math.abs(k.t - rel) < 0.15);
  if (i < 0 && SS.sel != null && d.keys[SS.sel]) i = Math.abs(d.keys[SS.sel].t - rel) < 0.15 ? SS.sel : -1;
  if (i < 0) {
    if (d.keys.length === 1 || rel <= 0.05) i = 0;
    else {
      const cur = ssValues(d, rel), t = Math.round(Math.min(d.end - d.start - 0.1, Math.max(0.1, rel)) * 10) / 10;
      d.keys.push({ t, ...cur }); d.keys.sort((a, b) => a.t - b.t); i = d.keys.findIndex(k => k.t === t);
    }
  }
  SS.sel = i; fn(d.keys[i]);
}

function ssBind() {
  const v = $("#ssVid"), tl = $("#ssTl"), { d, j } = SS;
  $("#ssClose").onclick = closeShortStudio;
  $$(".ss-shapes [data-shape]").forEach(b => b.onclick = () => { d.aspect = b.dataset.shape; $$(".ss-shapes button").forEach(x => x.classList.toggle("on", x === b)); });
  $$(".ss-chip[data-lang]").forEach(b => b.onclick = () => {
    const on = !d.langs.includes(b.dataset.lang);
    if (!on && d.langs.length === 1) return toast("Keep at least one language.", true);
    d.langs = on ? [...d.langs, b.dataset.lang] : d.langs.filter(x => x !== b.dataset.lang); b.classList.toggle("on", on);
  });
  $("#ssEndCard").onclick = e => { d.endCard = !d.endCard; e.currentTarget.classList.toggle("on", d.endCard); };
  $("#ssPlay").onclick = () => { SS.playSel = false; v.paused ? v.play() : v.pause(); };
  $("#ssPlaySel").onclick = () => { ssSeek(d.start); SS.playSel = true; v.play(); };
  $$("[data-step]").forEach(b => b.onclick = () => ssSeek(v.currentTime + +b.dataset.step));
  $$("[data-go]").forEach(b => b.onclick = () => ssSeek(b.dataset.go === "in" ? d.start : d.end));
  $("#ssIn").onclick = () => ssSetIn(v.currentTime);
  $("#ssOut").onclick = () => ssSetOut(v.currentTime);
  $("#ssKey").onclick = ssAddKey;
  $("#ssDelKey").onclick = () => { if (SS.sel > 0) { d.keys.splice(SS.sel, 1); SS.sel = null; } };
  const zoomBy = dz => ssFraming(k => { k.zoom = Math.min(3, Math.max(1, Math.round((k.zoom + dz) * 20) / 20)); });
  $("#ssZoomIn").onclick = () => zoomBy(0.1); $("#ssZoomOut").onclick = () => zoomBy(-0.1);
  $("#ssTlIn").onclick = () => ssZoomAt(1.6, v.currentTime); $("#ssTlOut").onclick = () => ssZoomAt(1 / 1.6, v.currentTime);
  $("#ssTlSel").onclick = () => ssFit((d.end - d.start) * 1.3, (d.start + d.end) / 2);
  $("#ssTlAll").onclick = () => ssFit(SS.meta.duration, SS.meta.duration / 2);
  $("#ssScroll").oninput = e => { const span = ssViewW() / SS.pps; SS.t0 = (SS.meta.duration - span) * e.target.value / 1000; ssDraw(); };
  // monitors: drag the frame, scroll to zoom (on either monitor)
  const frame = $("#ssFrame");
  frame.onpointerdown = e => {
    e.preventDefault(); frame.setPointerCapture(e.pointerId);
    const scale = Math.min($("#ssSrc").clientWidth / v.videoWidth, $("#ssSrc").clientHeight / v.videoHeight);
    let x0 = e.clientX, y0 = e.clientY;
    frame.onpointermove = m => {
      const dx = (m.clientX - x0) / scale / v.videoWidth, dy = (m.clientY - y0) / scale / v.videoHeight; x0 = m.clientX; y0 = m.clientY;
      ssFraming(k => { k.x = Math.min(1, Math.max(0, k.x + dx)); k.y = Math.min(1, Math.max(0, k.y + dy)); });
    };
    frame.onpointerup = () => { frame.onpointermove = null; };
  };
  [$("#ssSrc"), $("#ssProgBox")].forEach(el => el.addEventListener("wheel", e => { e.preventDefault(); zoomBy(e.deltaY < 0 ? 0.05 : -0.05); }, { passive: false }));
  // timeline: handles, diamonds, playhead, scroll to zoom
  tl.addEventListener("wheel", e => {
    e.preventDefault();
    if (Math.abs(e.deltaX) > Math.abs(e.deltaY) || e.shiftKey) {
      const span = ssViewW() / SS.pps; SS.t0 = Math.max(0, Math.min(SS.meta.duration - span, SS.t0 + (e.deltaX || e.deltaY) / SS.pps)); ssScrollSync(); ssDraw();
    } else ssZoomAt(e.deltaY < 0 ? 1.25 : 0.8, ssT(ssAt(e).x));
  }, { passive: false });
  tl.onpointerdown = e => {
    tl.focus(); tl.setPointerCapture(e.pointerId);
    const { x, y } = ssAt(e), R = SS_ROWS, yZ = R.ruler + R.video + R.audio;
    const near = t => Math.abs(ssX(t) - x) <= 8;
    let mode;
    const key = y >= yZ ? d.keys.findIndex((k, i) => i > 0 && near(d.start + k.t)) : -1;
    if (key > 0) { mode = "key"; SS.sel = key; ssSeek(d.start + d.keys[key].t); }
    else if (near(d.start) && y >= R.ruler - 8) mode = "in";
    else if (near(d.end) && y >= R.ruler - 8) mode = "out";
    else if (y < R.ruler && x > ssX(d.start) && x < ssX(d.end) && y >= R.ruler - 8) mode = "move";
    else { mode = "head"; SS.sel = null; ssSeek(ssT(x)); }
    const t0 = ssT(x), s0 = d.start, e0 = d.end;
    tl.onpointermove = m => {
      const t = Math.max(0, Math.min(SS.meta.duration, ssT(ssAt(m).x)));
      if (mode === "head") ssSeek(t);
      else if (mode === "in") { ssSetIn(t); ssSeek(d.start); }
      else if (mode === "out") { ssSetOut(t); ssSeek(d.end); }
      else if (mode === "move") { const len = e0 - s0, s = Math.max(0, Math.min(SS.meta.duration - len, s0 + t - t0)); d.start = s; d.end = s + len; ssSeek(s); }
      else if (mode === "key") {
        const k = d.keys[SS.sel], rel = Math.max(0.1, Math.min(d.end - d.start - 0.1, t - d.start));
        if (!d.keys.some((o, i) => i !== SS.sel && Math.abs(o.t - rel) < 0.15)) { k.t = Math.round(rel * 10) / 10; d.keys.sort((a, b) => a.t - b.t); SS.sel = d.keys.indexOf(k); ssSeek(d.start + k.t); }
      }
    };
    tl.onpointerup = () => { tl.onpointermove = null; };
  };
  tl.ondblclick = e => { const p = ssAt(e); if (p.y >= SS_ROWS.ruler + SS_ROWS.video + SS_ROWS.audio) { ssSeek(ssT(p.x)); setTimeout(ssAddKey, 60); } };
  tl.addEventListener("pointermove", e => {
    if (tl.onpointermove) return;                       // dragging
    const p = ssAt(e), near = t => Math.abs(ssX(t) - p.x) <= 8;
    tl.style.cursor = near(d.start) || near(d.end) ? "ew-resize" : p.y < SS_ROWS.ruler && p.x > ssX(d.start) && p.x < ssX(d.end) ? "grab" : "default";
  });
  document.addEventListener("keydown", ssKeys, true);
  new ResizeObserver(() => ssDraw()).observe(tl);
  $("#ssMake").onclick = async () => {
    if (d.end - d.start < 1) return toast("The short needs at least a second between In and Out.", true);
    const body = { start: d.start, end: d.end, aspect: d.aspect, keys: d.keys, end_card: d.endCard,
      languages: d.langs.length ? d.langs : [j.direction] };
    const task = await act(() => api(`/api/jobs/${enc(j.id)}/shorts`, { method: "POST", json: body }));
    if (!task) return;
    closeShortStudio();
    toast("Making the short. It appears under Shorts on this page when it is ready.");
    if (state.job && state.job.id === j.id) { state.job.task = task; renderProgress(); schedulePoll(); }
  };
}
function ssKeys(e) {
  if (!SS || e.target.closest("input, textarea, select")) return;
  const v = $("#ssVid"), { d } = SS, k = e.key;
  const handled = () => { e.preventDefault(); e.stopPropagation(); };
  if (k === "Escape") { handled(); closeShortStudio(); }
  else if (k === " ") { handled(); SS.playSel = false; v.paused ? v.play() : v.pause(); }
  else if (k === "i" || k === "I") { handled(); ssSetIn(v.currentTime); }
  else if (k === "o" || k === "O") { handled(); ssSetOut(v.currentTime); }
  else if (k === "k" || k === "K") { handled(); ssAddKey(); }
  else if (k === "ArrowLeft" || k === "ArrowRight") { handled(); ssSeek(v.currentTime + (k === "ArrowLeft" ? -1 : 1) * (e.shiftKey ? 5 : 0.04)); }
  else if (k === "Home") { handled(); ssSeek(d.start); }
  else if (k === "End") { handled(); ssSeek(d.end); }
  else if (k === "+" || k === "=") { handled(); ssZoomAt(1.6, v.currentTime); }
  else if (k === "-" || k === "_") { handled(); ssZoomAt(1 / 1.6, v.currentTime); }
  else if ((k === "Delete" || k === "Backspace") && SS.sel > 0) { handled(); d.keys.splice(SS.sel, 1); SS.sel = null; }
}
