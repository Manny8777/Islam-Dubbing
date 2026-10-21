/* Islamic Talk Dubbing: single-page front end. No build step, no external libraries. */
"use strict";

const $ = (sel, el = document) => el.querySelector(sel);
const $$ = (sel, el = document) => [...el.querySelectorAll(sel)];
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmtT = t => { t = Math.max(0, +t || 0); const m = Math.floor(t / 60), s = t - m * 60; return `${m}:${s.toFixed(1).padStart(4, "0")}`; };
const fmtDur = t => { t = Math.round(+t || 0); return t >= 60 ? `${Math.floor(t / 60)}m ${t % 60}s` : `${t}s`; };
const ago = stamp => {
  if (!stamp) return "";
  const m = stamp.match(/(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})/); if (!m) return stamp;
  const d = new Date(+m[1], m[2] - 1, +m[3], +m[4], +m[5], +m[6]); const s = (Date.now() - d) / 1000;
  if (s < 60) return "just now"; if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`; return d.toLocaleDateString();
};

const state = { jobs: [], job: null, jobId: null, tab: null, filter: "attention", focus: null, settings: null,
  voices: [], models: [], presets: [], health: null, drawerTab: "presets", playingUntil: null, playingId: null, dirty: {} };

// ------------------------------------------------------------------ api
async function api(path, opts = {}) {
  const o = { ...opts };
  if (o.json !== undefined) { o.body = JSON.stringify(o.json); o.headers = { "Content-Type": "application/json" }; delete o.json; }
  const r = await fetch(path, o);
  const data = await r.json().catch(() => ({}));
  if (!r.ok) {
    const d = data.detail, e = new Error((d && typeof d === "object" ? d.message : d) || `${r.status} ${r.statusText}`);
    e.status = r.status; e.detail = d; throw e;
  }
  return data;
}
function toast(msg, err = false) {
  const t = document.createElement("div"); t.className = "toast" + (err ? " err" : ""); t.textContent = msg;
  $("#toasts").appendChild(t); t.onclick = () => t.remove(); setTimeout(() => t.remove(), err ? 20000 : 3500);
}
async function act(fn, busyEl) {
  if (busyEl) busyEl.classList.add("busy-overlay");
  try { return await fn(); } catch (e) { toast(e.message, true); } finally { if (busyEl) busyEl.classList.remove("busy-overlay"); }
}

// ------------------------------------------------------------------ header pills
async function loadHealth() {
  try { state.health = await api("/api/health"); } catch { state.health = null; }
  const h = state.health || {}, sp = h.speech, g = sp?.gpu || {};
  $("#pills").innerHTML = `
    <span class="pill"><i class="dot ${sp ? "ok" : "bad"}"></i>Speech engine ${sp ? "online" : "offline"}</span>
    <span class="pill"><i class="dot ${h.llm ? "ok" : "bad"}"></i>Translator ${h.llm ? h.llm.models + " models" : "offline"}</span>
    ${g.name ? `<span class="pill"><i class="dot ${h.busy ? "busy" : "ok"}"></i>${esc(g.name.replace("NVIDIA GeForce ", ""))} · ${(g.vram_free_mb / 1024).toFixed(1)} GB free</span>` : ""}`;
}

// ------------------------------------------------------------------ sidebar
async function loadJobs() {
  try { state.jobs = (await api("/api/jobs")).jobs; } catch { return; }
  renderJobs();
}
function stageChip(j) {
  const t = j.task;
  if (t && (t.state === "running" || t.state === "queued")) return `<span class="chip run"><span class="spin"></span>${t.state === "queued" ? "queued" : t.kind === "prepare" ? "preparing" : "dubbing"}</span>`;
  if (t && t.state === "error") return `<span class="chip crit">error</span>`;
  if (j.stage === "cancelled") return `<span class="chip">cancelled</span>`;
  const s = j.stage;
  if (s === "done") return `<span class="chip ok">✓ dubbed</span>`;
  if (s === "ready") return `<span class="chip run">ready · press Start all</span>`;
  if (s === "review" || s === "translated" || s === "synthesized") return j.crit ? `<span class="chip crit">${j.crit} to check</span>` : `<span class="chip warn">ready to review</span>`;
  return `<span class="chip">${esc(s || "new")}</span>`;
}
function taskFrac(t) {
  if (!t || !t.stages?.length) return 0;
  const per = 1 / t.stages.length;
  return t.stages.reduce((a, s) => a + (s.status === "done" ? per : s.status === "running" ? per * (s.frac || 0.3) : 0), 0);
}
function renderJobs() {
  const q = $("#search").value.trim().toLowerCase();
  const list = state.jobs.filter(j => !q || (j.name || j.id).toLowerCase().includes(q));
  $("#jobs").innerHTML = (list.length ? `<h4>History · ${list.length}</h4>` : `<p class="muted" style="padding:10px">No dubs yet.</p>`) +
    list.map(j => {
      const run = j.task && (j.task.state === "running" || j.task.state === "queued");
      return `<div class="jobitem ${j.id === state.jobId ? "active" : ""}" data-id="${esc(j.id)}">
        ${j.thumb ? `<img src="${esc(j.thumb)}" loading="lazy" alt="">` : `<div class="noimg"></div>`}
        <div style="min-width:0">
          <div class="t" title="${esc(j.name)}">${esc(j.name || j.id)}</div>
          <div class="m">${ago(j.created)}${j.duration ? " · " + fmtDur(j.duration) : ""}${j.lines ? " · " + j.lines + " lines" : ""}</div>
          <div style="margin-top:4px">${stageChip(j)}</div>
          ${run ? `<div class="mini-bar"><i style="width:${Math.round(taskFrac(j.task) * 100)}%"></i></div>` : ""}
        </div></div>`;
    }).join("");
  $$(".jobitem").forEach(el => el.onclick = () => openJob(el.dataset.id));
}

// ------------------------------------------------------------------ upload
function pickFile() { $("#fileInput").click(); }
$("#fileInput").onchange = e => { uploadMany([...e.target.files]); e.target.value = ""; };
function wireDrop(el) {
  el.onclick = pickFile;
  el.ondragover = e => { e.preventDefault(); el.classList.add("over"); };
  el.ondragleave = () => el.classList.remove("over");
  el.ondrop = e => { e.preventDefault(); el.classList.remove("over"); uploadMany([...e.dataTransfer.files]); };
}
async function uploadMany(files) {
  // Several videos at once: each becomes a job; the GPU queue processes them one after another.
  let first = null;
  for (const f of files.filter(f => /video|\.(mp4|mov|mkv|webm|avi)$/i.test(f.type + f.name))) {
    const j = await upload(f, false); first = first || j;
  }
  if (first) { await loadJobs(); openJob(first.id); }
}
// Which way new videos are dubbed (the "New dub" picker). Remembered in this browser.
const DIR_KEY = "newDubDirection";
function newDir() { try { return localStorage.getItem(DIR_KEY) || "ar-en"; } catch { return "ar-en"; } }
function setNewDir(d) { try { localStorage.setItem(DIR_KEY, d); } catch {} $$(".dirpick").forEach(x => x.value = d); }
// Labels and text direction for the open video: the line's "ar" field is the source, "en" the dub, either way.
function LANG(j = state.job) {
  return (j?.direction === "en-ar") ? { src: "English", tgt: "Arabic", sd: "ltr", td: "rtl" }
    : { src: "Arabic", tgt: "English", sd: "rtl", td: "ltr" };
}
function wireUrlForm(form) {
  form.onsubmit = async e => {
    e.preventDefault();
    const inp = $("input", form), url = inp.value.trim();
    if (!url) return inp.focus();
    const btn = $("button", form); btn.disabled = true;
    let j = null;
    try { j = await api("/api/jobs/url", { method: "POST", json: { url, direction: newDir() } }); }
    catch (err) {
      if (err.status === 409 && err.detail?.job) {           // already in the app: open it instead of dubbing twice
        inp.value = ""; btn.disabled = false;
        toast("This video is already in the app, opening it."); await loadJobs(); openJob(err.detail.job); return;
      }
      toast(err.message, true);
    }
    btn.disabled = false;
    if (j) { inp.value = ""; toast("Link added. It downloads now and waits: check the settings on the right, then press Start all."); await loadJobs(); openJob(j.id); }
  };
}
async function upload(file, open = true) {
  toast(`Uploading ${file.name}…`);
  const fd = new FormData(); fd.append("file", file); fd.append("direction", newDir());
  const j = await act(() => api("/api/jobs", { method: "POST", body: fd }));
  if (!j) return null;
  toast(`${file.name} added. Check the settings on the right, then press Start all.`);
  if (open) { await loadJobs(); openJob(j.id); }
  return j;
}

// ------------------------------------------------------------------ routing
function route() {
  const id = decodeURIComponent(location.hash.replace(/^#\/?/, ""));
  if (id === "setup") showSetup(); else if (id) openJob(id, false); else showWelcome();
}

// ------------------------------------------------------------------ setup wizard
let setupTimer = null, setupSeq = 0;
async function showSetup(quiet = false) {
  const seq = ++setupSeq;
  state.jobId = null; state.job = null; renderJobs();
  clearTimeout(setupTimer);
  if (!quiet || !$(".setup")) $("#main").innerHTML = `<div class="welcome"><h1>Setup</h1><p class="lead"><span class="spin"></span> Checking this PC…</p></div>`;
  let sys, pull = null;
  try { [sys, pull] = await Promise.all([api("/api/system"), api("/api/jobs/_setup/task").catch(() => null)]); }
  catch (e) {
    if (seq !== setupSeq) return;
    $("#main").innerHTML = `<div class="welcome"><h1>Setup</h1><p class="lead">Couldn't run the check: ${esc(e.message)}</p><button class="btn" id="recheck">↻ Try again</button></div>`;
    $("#recheck").onclick = () => showSetup(); return;
  }
  if (seq !== setupSeq || location.hash !== "#/setup") return;   // a newer check (or another page) took over
  state.system = sys; updateSetupPill();
  const g = sys.gpu, rec = sys.recommended, llm = sys.llm, sp = sys.speech, ol = sys.ollama;
  const row = (ok, title, detail, action = "") => `<div class="srow ${ok === true ? "ok" : ok === false ? "bad" : "mid"}">
    <span class="sicon">${ok === true ? "✓" : ok === false ? "✕" : "!"}</span>
    <div class="stext"><b>${title}</b><div class="muted">${detail}</div></div><div class="sact">${action}</div></div>`;
  const pulling = pull && ["running", "queued"].includes(pull.state);
  const pullStage = pulling ? pull.stages.find(s => s.status === "running") : null;
  let llmAction = "";
  if (llm.ok && !llm.has_configured && rec.llm_model) llmAction = `<button class="btn primary sm" id="useRec">Use ${esc(rec.llm_model)}</button>`;
  else if (!llm.ok && ol.running) llmAction = rec.download ? `<button class="btn primary sm" data-pull="${esc(rec.download.name)}">Download ${esc(rec.download.label)} (${rec.download.size_gb} GB)</button>` : "";
  else if (!llm.ok) llmAction = `<a class="btn sm" href="https://ollama.com/download" target="_blank" rel="noopener">Get Ollama</a>`;
  $("#main").innerHTML = `<div class="welcome" style="max-width:900px">
    <h1>Setup</h1><p class="lead">Everything this app needs, checked on this PC. ${sys.ready ? "You're ready to dub." : "Fix the red rows and you're ready."}</p>
    <div class="card setup">
      ${row(g ? true : null, "Graphics card", g ? `${esc(g.name)} · ${g.vram_gb} GB (${g.free_gb} GB free now) · recommended setup: <b>${esc(rec.tier)}</b>` :
      "No NVIDIA GPU found. Everything still works on the CPU, just much slower.")}
      ${row(sys.ffmpeg.ok && sys.ffmpeg.libass, "ffmpeg (video and subtitles)", sys.ffmpeg.ok ? (sys.ffmpeg.libass ? "Installed, with subtitle support." :
      "Installed, but without libass: burned-in subtitles won't work. Install a full build.") : "Not found.",
      sys.ffmpeg.ok && sys.ffmpeg.libass ? "" : `<code class="cmd">winget install Gyan.FFmpeg</code>`)}
      ${row(sp.ok, "Speech engine (Whisper + voices)", sp.ok ? `Running · Whisper ${esc(sp.asr_model || "")} · voices: ${esc((sp.engines || []).join(", "))}` :
      sys.bundled_speech.installed ? "Installed but not running." : "Not installed. Run <b>install.bat</b> once (it sets up Whisper and the voices), or enter your own server in Settings → Services.",
      sp.ok ? "" : sys.bundled_speech.installed ? `<button class="btn primary sm" id="startSpeech">Start it</button>` : `<button class="btn sm" data-open="services">Settings</button>`)}
      ${row(llm.ok && llm.has_configured, "Translation model", llm.ok ?
      (llm.has_configured ? `Using <b>${esc(llm.configured)}</b>${rec.second_model ? "" : ""} · ${llm.models.length} model(s) on the server` :
        `The server is running, but <b>${esc(llm.configured)}</b> isn't on it. ${rec.llm_model ? `Recommended for your card: <b>${esc(rec.llm_model)}</b>.` : ""}`) :
      ol.running ? `Ollama is running${ol.models.length ? ` with ${ol.models.length} model(s)` : ""}. Download a translation model for your card, or pick one of yours in Settings.` :
        "No translation server found. The easiest option is <b>Ollama</b> (free, one installer); the app then downloads the right model for your card.",
      pulling ? `<div class="pullbar"><div class="bar"><i style="width:${Math.round((pullStage?.frac || 0) * 100)}%"></i></div><span class="muted">${esc(pullStage?.label || "Queued")} · ${Math.round((pullStage?.frac || 0) * 100)}%</span></div>` : llmAction)}
      ${!llm.ok && ol.running && !pulling ? `<div class="pulllist"><span class="muted">Or pick another size:</span>${(sys.ollama_models || [])
      .filter(m => m.name !== rec.download?.name).map(m => `<button class="btn sm" data-pull="${esc(m.name)}">${esc(m.label)} · ${m.size_gb} GB</button>`).join("")}</div>` : ""}
      ${row(sys.ytdlp, "Video links (YouTube, X, TikTok…)", sys.ytdlp ? "yt-dlp is installed." : "yt-dlp not found; you can still drop video files.", sys.ytdlp ? "" : `<code class="cmd">pip install yt-dlp</code>`)}
      ${row(sys.disk_free_gb > 15 ? true : sys.disk_free_gb > 5 ? null : false, "Disk space", `${sys.disk_free_gb} GB free where the app lives. Models need about 10–20 GB.`)}
    </div>
    <div style="display:flex;gap:10px;margin-top:18px">
      <button class="btn lg primary" id="goDub" ${sys.ready ? "" : "disabled"}>${sys.ready ? "Start dubbing →" : "Waiting for the red rows"}</button>
      <button class="btn lg" id="recheck">↻ Check again</button>
    </div></div>`;
  $("#goDub").onclick = () => { history.pushState(null, "", "#"); showWelcome(); };
  $("#recheck").onclick = showSetup;
  const ss = $("#startSpeech"); if (ss) ss.onclick = async () => {
    ss.disabled = true; ss.innerHTML = '<span class="spin"></span> starting (first time can take a minute)…';
    await act(() => api("/api/setup/start-speech", { method: "POST" })); showSetup();
  };
  const ur = $("#useRec"); if (ur) ur.onclick = async () => { await act(() => api("/api/setup/apply-recommended", { method: "POST" })); state.settings = await api("/api/settings"); toast("Translation model set."); showSetup(); };
  $$("[data-pull]").forEach(b => b.onclick = async () => { await act(() => api("/api/setup/ollama-pull", { method: "POST", json: { name: b.dataset.pull } })); showSetup(); });
  $$("[data-open]").forEach(b => b.onclick = () => openSettings(b.dataset.open));
  if (pulling) setupTimer = setTimeout(() => { if (location.hash === "#/setup") showSetup(true); }, 1500);
}
function updateSetupPill() {
  const b = $("#setupBtn"); if (!b || !state.system) return;
  b.innerHTML = `<i class="dot ${state.system.ready ? "ok" : "bad"}"></i>Setup`;
}
window.onhashchange = route;

function showWelcome() {
  state.jobId = null; state.job = null; renderJobs();
  $("#main").innerHTML = `<div class="welcome">
    <h1>Dub an Islamic talk: Arabic ⇄ English</h1>
    <p class="lead">Runs on your own GPU. Drop a video or paste a link and it comes back dubbed; every line is checked and flagged so you can fix and re-run anything.</p>
    <div class="bigdrop" id="bigDrop"><div class="ic">⬆</div><b>Drop videos here</b><div class="muted">or click to choose · mp4, mov, mkv, webm</div></div>
    <form class="urlform" id="bigUrl"><input placeholder="…or paste a link: YouTube, X, TikTok, Instagram, Facebook" autocomplete="off"><button class="btn primary">Add link</button></form>
    <div style="margin-top:10px"><label class="muted">Dub direction&nbsp;</label><select class="dirpick">
      <option value="ar-en">Arabic → English</option><option value="en-ar">English → Arabic</option></select></div>
    <div class="steps4">
      <div><b>1 · Transcribe</b><span>Whisper listens twice and flags words the two passes heard differently.</span></div>
      <div><b>2 · Translate</b><span>Your local model translates with the glossary; a second model gives a second opinion.</span></div>
      <div><b>3 · Dub</b><span>Voices, subtitles and the mix, using the settings in the Experiment panel.</span></div>
      <div><b>4 · Review &amp; re-run</b><span>Red lines first. Fix, switch models or voices, regenerate and compare runs.</span></div>
    </div></div>`;
  wireDrop($("#bigDrop")); wireUrlForm($("#bigUrl"));
  wireDirPicks();
}
function wireDirPicks() { $$(".dirpick").forEach(x => { x.value = newDir(); x.onchange = e => setNewDir(e.target.value); }); }

// ------------------------------------------------------------------ job view
let pollTimer = null;
async function openJob(id, push = true) {
  if (push && location.hash !== "#/" + id) { history.pushState(null, "", "#/" + encodeURIComponent(id)); }
  if (state.jobId !== id) { state.focus = null; state.tab = null; state.filter = "attention"; state.pfilter = null; }
  state.jobId = id;
  renderJobs();
  try { state.job = await api(`/api/jobs/${encodeURIComponent(id)}`); } catch (e) { toast(e.message, true); return showWelcome(); }
  if (!state.tab || state.tab === "review") state.tab = defaultTab(state.job);
  renderJob();
  schedulePoll();
}
function playFinished() {
  // A finished dub plays straight away so it can be checked by ear. Browsers can refuse sound without a
  // recent click: then it plays muted and says so.
  if (state.tab !== "output") { state.tab = "output"; renderJob(); }
  const v = $("#outVid"); if (!v) return;
  v.currentTime = 0; v.muted = false;
  v.play().catch(() => { v.muted = true; v.play().catch(() => {}); toast("Dub finished. Playing muted: click the video to turn the sound on."); });
}
function schedulePoll() {
  clearTimeout(pollTimer);
  const t = state.job?.task;
  if (t && (t.state === "running" || t.state === "queued")) pollTimer = setTimeout(pollTask, 1000);
}
async function pollTask() {
  if (!state.jobId) return;
  const id = state.jobId;
  let t; try { t = await api(`/api/jobs/${encodeURIComponent(id)}/task`); } catch { return schedulePoll(); }
  if (id !== state.jobId) return;
  const wasRunning = state.job.task && (state.job.task.state === "running" || state.job.task.state === "queued");
  state.job.task = t;
  if (wasRunning && ["done", "error", "cancelled"].includes(t.state)) {
    // Only a run that made the video goes to Output (and plays it); a single step stays on the tab you're on.
    const madeVideo = t.stages.some(s => s.key === "render");
    toast(t.state === "done" ? (madeVideo ? "Dub finished." : "Step finished: check it, then run the next step.") :
      t.state === "cancelled" ? "Cancelled." : "Something went wrong; see the log.", t.state === "error");
    await openJob(id, false); loadJobs();
    if (t.state === "done" && madeVideo) playFinished();
    return;
  }
  renderProgress();
  const j = state.jobs.find(x => x.id === id); if (j) { j.task = t; renderJobs(); }
  schedulePoll();
}

function renderJob() {
  const j = state.job; if (!j) return;
  const running = j.task && (j.task.state === "running" || j.task.state === "queued");
  const canDub = j.units.length && !running;
  const nAtt = j.units.filter(u => u.severity !== "ok").length;
  $("#main").innerHTML = `<div class="jobwrap"><div class="job">
    <div class="jobhead">
      <div style="min-width:0">
        <h2>${esc(j.name || j.id)}</h2>
        <div class="meta"><span><select id="jobDir" title="Which way this video is dubbed. Changing it applies from the next run; run all steps from Transcribe." ${running ? "disabled" : ""}>
            <option value="ar-en" ${j.direction !== "en-ar" ? "selected" : ""}>Arabic → English</option>
            <option value="en-ar" ${j.direction === "en-ar" ? "selected" : ""}>English → Arabic</option></select></span>
          <span>${fmtDur(j.duration)}</span><span>${j.units.length} lines</span>
          ${j.translation_model ? `<span>Translated with ${esc(j.translation_model)}</span>` : ""}
          <span>${ago(j.created)}</span></div>
      </div>
      <div class="actions">
        ${!running && !j.units.length ? `<button class="btn primary lg" id="startBtn" ${j.source || j.source_url ? "" : "disabled"}>▶ Start all</button>` : ""}
        <details class="more"><summary class="btn" title="More">⋯</summary><div class="menu">
          <button id="delBtn" class="danger" ${running ? "disabled" : ""}>Delete this dub<span>Removes the video, every run, lines and outputs.</span></button>
        </div></details>
      </div>
    </div>
    <div id="progress"></div>
    ${!j.units.length && !running ? `<div class="card ready">
      ${j.source ? `<video src="${esc(j.source)}" controls preload="metadata" playsinline></video>` : ""}
      <div><h3>${j.source ? "Ready to start" : "Waiting for the video"}</h3>
        <p class="muted">${j.source ? "Run the 4 steps one at a time (Transcribe, Proofread, Translate, Dub) and check each before the next, or all in one go."
          : "The link hasn't been downloaded yet. Press Start all to download and dub it."}</p>
        ${j.caption_box ? `<p class="muted">Found captions burned into this video; they'll be covered by the new subtitles.</p>` : ""}
        <button class="btn primary lg" id="startBtn2">▶ Start all</button></div></div>` : ""}
    ${j.units.length ? `${stepTabsHtml(j)}<div id="tabBody"></div>` : ""}
  </div><aside class="runpanel" id="runpanel"></aside></div>`;
  renderProgress();
  renderRunPanel();
  $$(".steptabs button").forEach(b => b.onclick = () => { state.tab = b.dataset.tab; renderJob(); });
  const redo = async ask => {
    if (ask && !confirm("Transcribe and translate this video again with the current settings? Your edits to the lines will be replaced.")) return;
    await act(() => api(`/api/jobs/${enc(j.id)}/prepare`, { method: "POST" })); openJob(j.id, false); loadJobs();
  };
  const jd = $("#jobDir"); if (jd) jd.onchange = async e => {
    const r = await act(() => api(`/api/jobs/${enc(j.id)}/direction`, { method: "PUT", json: { direction: e.target.value } }));
    if (r) { toast(j.units.length ? "Direction changed. Run all steps again (from Transcribe) to dub it this way." : "Direction changed."); openJob(j.id, false); }
  };
  const sb = $("#startBtn"); if (sb) sb.onclick = () => startRun("full");
  const sb2 = $("#startBtn2"); if (sb2) sb2.onclick = () => startRun("full");
  $("#delBtn").onclick = async () => {
    if (!confirm(`Delete "${j.name}" and all its files?`)) return;
    if (await act(() => api(`/api/jobs/${enc(j.id)}`, { method: "DELETE" }))) { history.pushState(null, "", "#"); showWelcome(); loadJobs(); }
  };
  if (j.units.length) (state.tab === "output" ? renderOutput : renderStep)();
}
const enc = encodeURIComponent;

function renderProgress() {
  const el = $("#progress"); if (!el) return;
  const t = state.job?.task;
  if (!t || t.state === "idle" || (t.state === "done" && Date.now() / 1000 - t.ended > 20)) { el.innerHTML = ""; return; }
  const frac = taskFrac(t), runningStage = t.stages.find(s => s.status === "running");
  const elapsed = Math.max(0, (t.ended || t.now) - (t.started || t.now));
  const indet = runningStage && !runningStage.frac;
  const title = t.state === "queued" ? "Waiting for the GPU…" : t.state === "error" ? "Stopped with an error" :
    t.state === "cancelled" ? "Cancelled" :
    t.state === "done" ? (t.kind === "prepare" ? "Ready to review" : "Finished") :
      (runningStage ? runningStage.label + "…" : "Working…");
  el.innerHTML = `<div class="card progress">
    <div class="row">${t.state === "running" ? `<span class="spin"></span>` : t.state === "error" ? "⚠" : t.state === "done" ? "✓" : "⏳"}
      <h3>${esc(title)}</h3><span class="muted" style="margin-left:auto">${t.state === "queued" ? "" : fmtDur(elapsed)}</span>
      ${["running", "queued"].includes(t.state) ? `<button class="btn sm danger" id="cancelBtn" title="Stops after the current step">Cancel</button>` : ""}</div>
    <div class="bar ${t.state === "running" && indet ? "" : ""}"><i style="width:${Math.round((t.state === "done" ? 1 : frac) * 100)}%"></i></div>
    <div class="stagelist">${t.stages.map(s => `<div class="stage ${s.status}">
      <span class="si">${s.status === "done" ? "✓" : s.status === "running" ? '<span class="spin"></span>' : s.status === "error" ? "✕" : "○"}</span>
      ${esc(s.label)}${s.status === "running" && s.frac ? ` <span class="faint">${Math.round(s.frac * 100)}%</span>` : ""}
      ${s.status === "done" && s.started && s.ended ? ` <span class="faint">${fmtDur(s.ended - s.started)}</span>` : ""}</div>`).join("")}</div>
    ${t.error ? `<p style="color:var(--crit);margin:12px 0 0">${esc(t.error)}</p>` : ""}
    <details class="log" ${t.state === "error" || state.logOpen ? "open" : ""}><summary>Log (${t.log.length} lines)</summary><pre>${esc(t.log.join("\n"))}</pre></details>
  </div>`;
  // The panel is redrawn every second while a job runs: keep the log open (and where it was scrolled) across redraws.
  const det = $("details.log", el); if (det) det.ontoggle = () => { state.logOpen = det.open; };
  const pre = $("pre", el); if (pre) {
    pre.scrollTop = state.logPinned === false ? state.logScroll : pre.scrollHeight;
    pre.onscroll = () => { state.logScroll = pre.scrollTop; state.logPinned = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 8; };
  }
  const cb = $("#cancelBtn", el); if (cb) cb.onclick = async () => {
    cb.disabled = true; cb.textContent = "Cancelling…";
    const r = await act(() => api(`/api/jobs/${enc(state.jobId)}/cancel`, { method: "POST" }));
    if (r) { state.job.task = r; toast(r.state === "cancelled" ? "Cancelled." : "Will stop after the current step."); }
  };
}

async function startDub() { return startRun("voice"); }

// ------------------------------------------------------------------ experiment runs (right panel)
const EXPRESSIVE = ["higgs", "indextts", "chatterbox", "breeze"];
const STEP_KEYS = ["transcribe", "proofread", "translate", "voice"];
const ENGINE_LABELS = { higgs: "Higgs Audio 3 · most natural (default)", indextts: "IndexTTS 2.5 · follows original", chatterbox: "Chatterbox · expressive", breeze: "Breeze TTS 2 · directed" };
const RUN_KINDS = [
  ["transcribe", "🎙 Re-transcribe", "New transcript and speakers only; nothing is sent to Gemini"],
  ["full", "↻ Redo everything", "New transcript, speakers, translation and voices"],
  ["translate", "↻ Re-translate + voice", "Keeps the Arabic; new English and voices"],
  ["voice", "▶ Re-voice", "Keeps all text; new voices and mix"],
  ["render", "⟳ Re-render", "Keeps the voices; new subtitles and audio mix"],
];
async function loadRunOptions(force) {
  if (!state.runOpts || force) { try { state.runOpts = await api("/api/run-options"); } catch (e) { toast(e.message, true); } }
  return state.runOpts;
}
function runCfg() {
  // One set of choices for every video: the last ones saved anywhere (an older video opens with today's settings,
  // ready to re-run). Changing them on any video changes them for all, and they're saved as the new default.
  const j = state.job;
  if (!state.runOpts) return { ...(j.panel_config || {}) };   // defaults not loaded yet: don't cache a half-empty panel
  if (!state.panelCfg || !state.panelCfg.voices) {
    const active = j.runs?.find(r => r.id === j.active_run);
    const base = state.runOpts?.defaults || {};
    const saved = state.runOpts?.last_panel || j.panel_config || active?.config || {};
    state.panelCfg = JSON.parse(JSON.stringify({ ...base, ...saved }));
  }
  return state.panelCfg;
}
let panelSaveTimer = null;
function savePanel() {
  const id = state.jobId, cfg = state.panelCfg; if (!id || !cfg) return;
  clearTimeout(panelSaveTimer);
  panelSaveTimer = setTimeout(() => {
    api(`/api/jobs/${enc(id)}/panel`, { method: "PUT", json: { config: cfg } })
      .then(() => { if (state.job?.id === id) state.job.panel_config = JSON.parse(JSON.stringify(cfg));
        if (state.runOpts) state.runOpts.last_panel = JSON.parse(JSON.stringify(cfg)); })
      .catch(e => toast("Couldn't save the panel: " + e.message, true));
  }, 400);
}
async function startRun(kind, through, extra) {
  await flushEdits();
  await loadRunOptions();
  const cfg = extra ? { ...runCfg(), ...extra } : runCfg();     // extra: for this run only, not saved
  const t = await act(() => api(`/api/jobs/${enc(state.jobId)}/runs`, { method: "POST", json: { kind, config: cfg, through: through || null } }));
  if (t) { state.job.task = t; state.logOpen = false; await openJob(state.jobId, false); schedulePoll(); loadJobs(); }
}
const opt = (v, l, cur) => `<option value="${esc(v)}" ${String(v) === String(cur) ? "selected" : ""}>${esc(l)}</option>`;
async function renderRunPanel() {
  const el = $("#runpanel"); if (!el || !state.job) return;
  const o = await loadRunOptions(); if (!o || !state.job || !$("#runpanel")) return;
  const j = state.job, c = runCfg();
  const running = j.task && ["running", "queued"].includes(j.task.state);
  const llms = [...new Set([...(o.llm || []), c.llm_model].filter(Boolean))];
  for (const v of Object.values(c.voices || {})) {     // older panels used SILMA / Kokoro: same move as the server
    if (!EXPRESSIVE.includes(v.engine)) { if (v.engine === "silma") v.voice = "clone"; v.engine = "higgs"; v.emotion ??= 0.7; }
  }
  const speakers = Object.keys(c.voices || {});
  const mainModels = llms.filter(m => m === c.llm_model || /^(gemini-(pro|flash)-latest|claude-(sonnet|opus|haiku)-5-5)$/.test(m) || (!m.startsWith("gemini") && /aya|gemma|llama|qwen|command-r|swift/i.test(m)));
  const shownModels = state.allModels ? llms : mainModels;
  // a video not started yet shows every step's options, to confirm before Start all
  const step = !j.units.length ? "all" : STEP_KEYS.includes(state.tab) ? state.tab : "output";
  const si = STEP_KEYS.indexOf(step);
  const runBtn = (k, label, hint, primary, through) => `<button class="btn ${primary ? "primary" : ""}" data-run="${k}" ${through ? `data-through="${through}"` : ""} ${running || (!j.units.length && !["full", "transcribe"].includes(k)) ? "disabled" : ""} title="${esc(hint)}">${label}<span>${esc(hint)}</span></button>`;
  const modelSel = (key, cur, extra = "") => `<select data-c="${key}">${extra}${(state.allModels ? llms : mainModels).concat(cur && !mainModels.includes(cur) && !state.allModels ? [cur] : []).map(m => opt(m, m, cur)).join("")}</select>`;
  const allBox = `<label class="ck" title="Also list coding models and every Gemini version"><input type="checkbox" id="allModels" ${state.allModels ? "checked" : ""}>Show all models</label>`;
  const voiceRows = speakers.map(sp => {
      const v = c.voices[sp]; return `<div class="rp-voice" data-sp="${esc(sp)}"><b>${esc(sp)}</b>
        <select class="v-eng">${(o.tts_engines || EXPRESSIVE).map(e => opt(e, (ENGINE_LABELS[e] || e).split(" · ")[0], v.engine)).join("")}</select>
        <select class="v-voice" title="Whose voice it uses">${opt("clone", "Speaker's own voice", v.voice)}${opt("anchor", "Own voice, native English", v.voice)}${opt("clone_neutral", "Own voice, converted after", v.voice)}${o.voices.map(x => opt(x.id, x.label, v.voice)).join("")}</select>
        <input class="v-speed" type="number" min="0.7" max="1.4" step="0.05" value="${v.speed ?? 1}" title="Speed">
        <button class="btn sm ghost v-play" title="Hear this voice">▶</button></div>`; }).join("");
  const voiceDetails = speakers.map(sp => { const v = c.voices[sp]; return `${v.voice === "clone_neutral" || v.voice === "anchor" ? `<div class="rp-row rp-base" data-sp="${esc(sp)}"><label title="Whose clear English pronunciation is used; the speaker's own timbre is put on top">${esc(sp)} base voice<select class="v-base">${o.voices.map(x => opt(x.id, x.label, v.base_voice || "bm_lewis")).join("")}</select></label>
          ${v.voice === "anchor" ? `<label class="ck" title="Also convert each finished line to the speaker's clean voice: closer to the speaker, slightly less natural"><input class="v-finalvc" type="checkbox" ${v.final_vc ? "checked" : ""}>Closer to the speaker</label>` : ""}</div>` : ""}
        ${EXPRESSIVE.includes(v.engine) && v.engine !== "higgs" ? `<div class="rp-row rp-emo" data-sp="${esc(sp)}">${v.engine !== "breeze" ? `<label title="${v.engine === "indextts" ? "How strongly the dub copies the delivery of the original Arabic line" : "0 calm · 0.5 natural · 1 very dramatic"}">${esc(sp)} emotion<input class="v-emo" type="number" min="0" max="1" step="0.1" value="${v.emotion ?? 0.6}"></label>` : ""}
          ${v.engine === "indextts" ? `<label class="ck" title="Each English line copies the urgency or softness of the sheikh's original line"><input class="v-emo-orig" type="checkbox" ${v.emotion_from_original !== false ? "checked" : ""}>Follow the original's delivery</label>` : ""}
          ${v.engine === "higgs" && v.voice === "clone" ? `<label class="ck" title="Higgs has no emotion setting: it copies the delivery of its voice sample. On: each line's sample ends with that line's own Arabic, so the English follows the energy and pace of that moment (the default)."><input class="v-follow-line" type="checkbox" ${v.follow_line !== false ? "checked" : ""}>Follow each line's emotion</label>` : ""}
          ${v.engine === "breeze" ? `<label class="ck" title="Each line is directed by how the speaker actually delivered it, as MOSS-Audio heard it in the original"><input class="v-tags" type="checkbox" ${(v.follow_tone ?? v.use_tags) !== false ? "checked" : ""}>Follow the heard tone</label>` : ""}
          ${v.engine === "chatterbox" ? `<label title="How much of the voice sample's accent carries into the English. 0 = neutral English, 1 = keep it. Empty = automatic.">Accent<input class="v-accent" type="number" min="0" max="1" step="0.1" placeholder="auto" value="${v.accent ?? ""}"></label>` : ""}</div>` : ""}`; }).join("");
  const sections = {
    transcribe: `<div class="rp-sec"><h4>Speech recogniser</h4>
      <label><select data-c="whisper_model">${o.whisper.map(w => typeof w === "string" ? opt(w, w, c.whisper_model) : opt(w.id, w.label, c.whisper_model)).join("")}</select></label>
      ${(c.whisper_model || "").includes(":") ? `<div class="hint" style="color:var(--muted)">Has no word timings, so a speech detector (Silero VAD) cuts the audio at pauses; the 2nd pass is skipped.</div>` : ""}
      ${o.whisper_switchable ? "" : `<div class="hint">Your speech engine has only this model. Point the app at its built-in engine to switch.</div>`}
      <div class="rp-row"><label>Beam<input type="number" min="1" max="10" data-c="beam_size" value="${c.beam_size}"></label>
        <label class="ck" title="Whisper only: run the same model again, stricter, and flag words the two passes heard differently"><input type="checkbox" data-c="asr_second_pass" ${c.asr_second_pass ? "checked" : ""}>2nd pass</label></div>
      <div class="rp-row"><label class="ck" title="Demucs turns music and room noise down before transcribing and voice cloning"><input type="checkbox" data-c="clean_audio" ${c.clean_audio !== false ? "checked" : ""}>Clean audio first</label>
        <label title="How far the background is turned down. -18 is gentle; -60 removes it">Background dB<input type="number" min="-60" max="-6" step="3" data-c="clean_background_db" value="${c.clean_background_db ?? -18}"></label></div>
      <div class="rp-row"><label class="ck" title="Tells speakers apart by their voice (S1, S2, S3…), each dubbed in their own voice. Untick: every line is S1 (one speaker)."><input type="checkbox" data-c="guess_speakers" ${c.guess_speakers ? "checked" : ""}>Detect speakers</label>
        <label title="A silence at least this long counts as a pause">Pause (ms)<input type="number" min="150" max="1000" step="50" data-c="pause_ms" value="${c.pause_ms ?? 300}"></label></div></div>`,
    proofread: `<div class="rp-sec"><h4>Proofreading model</h4>
      <label>${modelSel("proof_model", c.proof_model, opt("", `Same as translator (${c.llm_model})`, c.proof_model || ""))}</label>${allBox}</div>
      <div class="rp-sec"><h4>What it does</h4>
      <label class="ck" title="Group the pieces between pauses into whole sentences (one line per sentence)"><input type="checkbox" data-c="smart_blocks" ${c.smart_blocks !== false ? "checked" : ""}>Group pauses into sentences</label>
      <label class="ck" title="Correct only words that were clearly misheard"><input type="checkbox" data-c="proofread_arabic" ${c.proofread_arabic !== false ? "checked" : ""}>Correct misheard words</label>
      <label class="ck" title="Add diacritics to the Arabic"><input type="checkbox" data-c="tashkeel" ${c.tashkeel !== false ? "checked" : ""}>Add tashkeel</label>
      <div class="faint" style="font-size:11.5px">Its prompt is in Settings → Translation.</div></div>`,
    translate: `<div class="rp-sec"><h4>Translator</h4>
      <label>${modelSel("llm_model", c.llm_model)}</label>${allBox}
      <label title="Blank = each model's own default (recommended). Gemini always uses Google's default.">Temperature<input type="number" min="0" max="2" step="0.05" data-c="temperature" placeholder="model default" value="${c.temperature ?? ""}"></label>
      <label class="ck" title="Tasbeeh, tahleel, duas and recited verses are not translated in the voice: the speaker's own Arabic plays there, and the subtitles show the meaning"><input type="checkbox" data-c="keep_dhikr" ${c.keep_dhikr !== false ? "checked" : ""}>Keep dhikr in the speaker's Arabic</label>
      <label class="ck" title="MOSS-Audio listens to each line of the original and writes how it was delivered. Breeze voices follow it."><input type="checkbox" data-c="tone_from_audio" ${c.tone_from_audio !== false ? "checked" : ""}>Hear the tone from the audio</label>
      <div class="faint" style="font-size:11.5px">Its prompt is in Settings → Translation.</div></div>`,
    voice: `${j.direction === "en-ar" ? `<div class="rp-sec"><h4>Arabic voice</h4>
      <label title="English → Arabic: which engine speaks the Arabic, copying the speaker's own voice. Only these two speak Arabic.">Engine<select data-c="ar_voice_engine">
        ${[["chatterbox", "Chatterbox Multilingual"], ["higgs", "Higgs 3"]].map(([v, l]) => `<option value="${v}" ${(c.ar_voice_engine || "chatterbox") === v ? "selected" : ""}>${l}</option>`).join("")}</select></label>
      <div class="faint" style="font-size:11.5px">Every speaker is voiced in Arabic in their own voice. Run the Dub step again to compare engines; earlier runs stay in the history.</div></div>`
      : `<div class="rp-sec"><h4>Voices</h4>${voiceRows}${voiceDetails}</div>`}
      <div class="rp-sec"><h4>Recitation and dhikr</h4>
      <label class="ck" title="On: Quran recitation, duas and dhikr play in the speaker's own Arabic voice, cut from the original. Off: everything is dubbed in English (the recitation is read as its English meaning). The same setting as on the Translate step; takes effect when you run the Dub step."><input type="checkbox" data-c="keep_dhikr" ${c.keep_dhikr !== false ? "checked" : ""}>Recitation in the speaker's own voice</label>
      <div class="faint" style="font-size:11.5px">Untick to dub everything in English, all the way through.</div></div>
      <div class="rp-sec"><h4>Fitting the timing</h4>
      <div class="rp-row"><label title="A line too long for its time is voiced again with the engine speaking faster, up to this much">Natural speed-up<input type="number" min="1" max="1.6" step="0.05" data-c="max_natural_speed" value="${c.max_natural_speed ?? 1.3}"></label>
        <label title="What is still too long is sped up on the track (pitch kept), up to this much">Max speed-up<input type="number" min="1" max="1.5" step="0.05" data-c="max_speedup" value="${c.max_speedup}"></label></div>
      <div class="rp-row"><label class="ck" title="Cut pauses inside each English line to no longer than the speaker's own"><input type="checkbox" data-c="squeeze_pauses" ${c.squeeze_pauses ? "checked" : ""}>Shorten long pauses</label>
        <label class="ck" title="Voice a too-long line again, faster (up to Natural speed-up)"><input type="checkbox" data-c="fast_retake" ${c.fast_retake ? "checked" : ""}>Faster re-take</label></div></div>
      <div class="rp-sec"><h4>Audio</h4>
      <label>Original audio under the dub <output>${c.original_audio_db} dB</output><input type="range" min="-60" max="0" data-c="original_audio_db" value="${c.original_audio_db}"></label>
      <div class="rp-row"><label class="ck" title="Music and room sound go back under the dub"><input type="checkbox" data-c="keep_background" ${c.keep_background !== false ? "checked" : ""}>Put the background back</label>
        <label title="0 = as loud as in the original">Background dB<input type="number" min="-30" max="6" step="1" data-c="background_db" value="${c.background_db ?? 0}"></label></div></div>`,
  };
  const names = { transcribe: "Transcribe", proofread: "Proofread", translate: "Translate", voice: "Dub" };
  const go = step === "all" ? `<div class="rp-go">${runBtn("full", "▶ Start all", "Transcribe, proofread, translate and dub with the choices above, in one go", true)}
      ${runBtn("transcribe", "▶ Step 1 only", "Transcribe, then stop so you can check it")}</div>`
    : step === "output" ? `<div class="rp-go">${runBtn("full", "▶ Re-run", "The whole thing again with the choices above: transcribe, proofread, translate, dub and the video. Earlier runs stay in the history.", true)}
      ${runBtn("voice", "▶ Rerun no Recitation", "Dubs the recitation and dhikr in English too, for this video only (your settings stay as they are). Lines already voiced are reused, so only the recitation is voiced; then the finished video.")}
      ${runBtn("render", "⟳ Re-render", "Keeps the voices; new subtitles and audio mix (options on the left)")}</div>`
    : `<div class="rp-go">${!j.units.length ? runBtn("full", "▶ Run all 4 steps", "Transcribe, proofread, translate and dub in one go", true) : ""}
      ${runBtn(step, `▶ Run step ${si + 1}: ${names[step]}`, step === "voice" ? "Voices, mix and the finished video" : "Then stop so you can check it", !!j.units.length || step === "transcribe")}
      ${step !== "voice" && j.units.length ? runBtn(step, `⏩ Step ${si + 1} and the rest`, "Runs every step after it too, through the finished video", false, "voice") : ""}</div>`;
  el.innerHTML = `<div class="rp-head"><h3>${step === "all" ? "Before you start" : step === "output" ? "Output" : `Step ${si + 1} · ${names[step]}`}</h3><span class="muted">${step === "all" ? "Every step's settings for this video. Check them, then press Start all." : step === "output" ? "The finished video and downloads." : "Settings for this step only."}</span></div>
    ${step === "output" || step === "all" ? STEP_KEYS.map((k, i) => `<div class="rp-stepgrp"><div class="rp-steph">Step ${i + 1} · ${names[k]}</div>${sections[k] || ""}</div>`).join("") : sections[step] || ""}
    ${go}
    <details class="rp-hist" ${state.rpHist ? "open" : ""}><summary>History <span class="faint">${j.runs?.length || 0} run(s)</span></summary>
      ${j.runs?.length > 1 ? `<button class="btn sm" id="cmpBtn" title="Tick two runs, then compare them side by side">⇆ Compare ticked</button>` : ""}
      ${(j.runs || []).map(r => runCardHtml(r, j)).join("") || `<p class="muted">No runs yet.</p>`}</details>`;
  const am = $("#allModels", el); if (am) am.onchange = () => { state.allModels = am.checked; renderRunPanel(); };
  const hd = $(".rp-hist", el); if (hd) hd.ontoggle = () => { state.rpHist = hd.open; };
  // form -> state
  $$("[data-c]", el).forEach(inp => {
    const k = inp.dataset.c;
    inp.addEventListener(inp.type === "range" ? "input" : "change", () => {
      c[k] = inp.type === "checkbox" ? inp.checked : k === "temperature" && inp.value === "" ? null : inp.type === "number" || inp.type === "range" ? +inp.value : inp.value;
      const out = inp.parentElement.querySelector("output"); if (out) out.textContent = inp.value + " dB";
      $$(`[data-c="${k}"]`, el).forEach(o => { if (o !== inp) { if (o.type === "checkbox") o.checked = inp.checked; else o.value = inp.value; } });   // the same choice shown twice
      savePanel();
    });
  });
  $$(".rp-voice", el).forEach(row => {
    const sp = row.dataset.sp, v = c.voices[sp];
    $(".v-eng", row).onchange = e => {
      v.engine = e.target.value;
      savePanel(); renderRunPanel();
    };
    $(".v-voice", row).onchange = e => { v.voice = e.target.value; savePanel(); renderRunPanel(); };
    $(".v-speed", row).onchange = e => { v.speed = +e.target.value || 1; savePanel(); };
    $(".v-play", row).onclick = async e => {
      if (["clone", "clone_neutral", "anchor"].includes(v.voice)) return toast("Own-voice clones: use 🗣 Preview voice on a line in the review.");
      const b = e.currentTarget; b.innerHTML = '<span class="spin"></span>';
      const r = await act(() => api("/api/voices/preview", { method: "POST", json: { voice: v.voice, speed: v.speed } }));
      b.textContent = "▶"; if (r) { audio.src = r.url; audio.play(); }
    };
  });
  $$(".rp-base", el).forEach(row => {
    const v = c.voices[row.dataset.sp];
    $(".v-base", row).onchange = e => { v.base_voice = e.target.value; savePanel(); };
    const fv = $(".v-finalvc", row); if (fv) fv.onchange = e => { v.final_vc = e.target.checked; savePanel(); };
  });
  $$(".rp-emo", el).forEach(row => {
    const v = c.voices[row.dataset.sp];
    const em = $(".v-emo", row); if (em) em.onchange = e => { v.emotion = Math.max(0, Math.min(1, +e.target.value)); savePanel(); };
    const fo = $(".v-emo-orig", row); if (fo) fo.onchange = e => { v.emotion_from_original = e.target.checked; savePanel(); };
    const fl = $(".v-follow-line", row); if (fl) fl.onchange = e => { v.follow_line = e.target.checked; savePanel(); };
    const tg = $(".v-tags", row); if (tg) tg.onchange = e => { v.follow_tone = e.target.checked; delete v.use_tags; savePanel(); };
    const ac = $(".v-accent", row); if (ac) ac.onchange = e => {
      if (e.target.value === "") delete v.accent; else v.accent = Math.max(0, Math.min(1, +e.target.value));
      savePanel();
    };
  });
  $$("[data-run]", el).forEach(b => b.onclick = () => step === "output" && b.dataset.run === "voice"
    ? startRun("voice", null, { keep_dhikr: false }) : startRun(b.dataset.run, b.dataset.through));
  $$(".rc", el).forEach(card => {
    const rid = +card.dataset.rid, r = j.runs.find(x => x.id === rid);
    const play = $(".rc-play", card); if (play) play.onclick = () => {
      const box = $(".rc-video", card);
      box.innerHTML = box.innerHTML ? "" : `<video src="${esc(r.outputs.find(x => x.name.endsWith(".mp4"))?.url)}" controls autoplay playsinline></video>`;
    };
    const use = $(".rc-use", card); if (use) use.onclick = async () => {
      const nj = await act(() => api(`/api/jobs/${enc(j.id)}/runs/${rid}/activate`, { method: "POST" }));
      if (nj) { state.job = nj; toast(`Now on run #${rid}: its lines and video. Your settings stay as they are.`); renderJob(); }
    };
    const star = $(".rc-star", card); if (star) star.onclick = async () => {
      const nj = await act(() => api(`/api/jobs/${enc(j.id)}/runs/${rid}`, { method: "PATCH", json: { star: !r.star } }));
      if (nj) { state.job = nj; renderRunPanel(); }
    };
    const del = $(".rc-del", card); if (del) del.onclick = async () => {
      if (!confirm(`Delete run #${rid} and its video? Other runs stay.`)) return;
      const nj = await act(() => api(`/api/jobs/${enc(j.id)}/runs/${rid}`, { method: "DELETE" }));
      if (nj) { state.job = nj; renderRunPanel(); }
    };
    const cfgBtn = $(".rc-load", card); if (cfgBtn) cfgBtn.onclick = () => {
      state.panelCfg = JSON.parse(JSON.stringify(r.config)); savePanel(); toast(`Loaded run #${rid}'s settings into the panel.`); renderRunPanel();
    };
  });
  const cmp = $("#cmpBtn"); if (cmp) cmp.onclick = () => {
    const ids = $$(".rc-tick:checked", el).map(x => +x.closest(".rc").dataset.rid);
    if (ids.length !== 2) return toast("Tick exactly two runs to compare.");
    compareRuns(ids.map(id => j.runs.find(r => r.id === id)));
  };
}
function runCardHtml(r, j) {
  const c = r.config || {}, vid = r.outputs?.find(x => x.name.endsWith(".mp4"));
  const v = Object.entries(c.voices || {}).map(([k, x]) => `${k} ${x.engine}:${x.voice === "clone" ? "own voice" : x.voice === "clone_neutral" ? "own voice, converted" : x.voice === "anchor" ? `own voice, native${x.final_vc ? " +vc" : ""}` : (x.voice || "")}`).join(", ");
  const st = r.status === "done" ? "" : `<span class="chip ${r.status === "error" ? "crit" : r.status === "running" || r.status === "queued" ? "run" : ""}">${esc(r.status)}</span>`;
  return `<div class="rc ${r.id === j.active_run ? "active" : ""}" data-rid="${r.id}">
    <div class="rc-top"><input type="checkbox" class="rc-tick" title="Tick to compare">
      <b>#${r.id}</b><span class="rc-kind">${esc(r.kind_label)}</span>${st}
      <span class="sp"></span><button class="btn sm ghost rc-star" title="Mark as a favourite">${r.star ? "★" : "☆"}</button></div>
    <div class="rc-cfg"><span>🎙 ${esc(c.whisper_model)}${c.asr_second_pass ? " ×2" : ""}</span><span>🌐 ${esc(c.llm_model)}</span>
      <span>🗣 ${esc(v)}</span><span>🔈 ${c.original_audio_db} dB</span></div>
    <div class="rc-meta faint">${ago(r.created)}${r.lines ? ` · ${r.lines} lines` : ""}${r.note ? ` · ${esc(r.note)}` : ""}</div>
    <div class="rc-act">${vid ? `<button class="btn sm rc-play">▶ Play</button>` : ""}
      ${r.id === j.active_run ? `<span class="chip ok">in use</span>` : r.status === "done" ? `<button class="btn sm rc-use" title="Switch the review and output to this run">Use this run</button>` : ""}
      <button class="btn sm ghost rc-load" title="Copy this run's settings into the panel above">Load settings</button>
      <span class="sp"></span><button class="btn sm ghost rc-del" title="Delete this run">✕</button></div>
    <div class="rc-video"></div></div>`;
}
function compareRuns([a, b]) {
  const va = a.outputs.find(x => x.name.endsWith(".mp4")), vb = b.outputs.find(x => x.name.endsWith(".mp4"));
  if (!va || !vb) return toast("Both runs need a finished video.");
  $("#drawerRoot").innerHTML = `<div class="scrim" id="scrim"></div><div class="cmp">
    <header><h3>Compare runs #${a.id} and #${b.id}</h3><span class="sp"></span>
      <button class="btn" id="cmpPlay">▶ Play both</button><button class="btn" id="cmpSwap" title="Hear one at a time">🔈 Sound: #${a.id}</button>
      <button class="btn ghost" id="cmpClose">✕</button></header>
    <div class="cmp-body">${[a, b].map((r, i) => `<div><div class="cmp-label"><b>#${r.id}</b> ${esc(r.kind_label)} · ${esc(r.label)}</div>
      <video id="cv${i}" src="${esc((i ? vb : va).url)}" controls playsinline ${i ? "muted" : ""}></video></div>`).join("")}</div></div>`;
  const v0 = $("#cv0"), v1 = $("#cv1");
  $("#scrim").onclick = $("#cmpClose").onclick = () => { $("#drawerRoot").innerHTML = ""; };
  $("#cmpPlay").onclick = () => { v1.currentTime = v0.currentTime; v0.play(); v1.play(); };
  $("#cmpSwap").onclick = e => { const toB = !v0.muted; v0.muted = toB; v1.muted = !toB; e.target.textContent = `🔈 Sound: #${toB ? b.id : a.id}`; };
  v0.onseeked = () => { if (Math.abs(v1.currentTime - v0.currentTime) > 0.3) v1.currentTime = v0.currentTime; };
  v0.onpause = () => v1.pause();
}

// ------------------------------------------------------------------ steps (1 transcribe · 2 proofread · 3 translate · 4 dub)
const STEP_NAMES = { transcribe: "Transcribe", proofread: "Proofread", translate: "Translate", voice: "Dub" };
const shortModel = m => String(m || "").replace(/^(cohere|nemo|seamless|audar|voxtral):.*$/, (x, k) => ({ cohere: "Cohere", nemo: "EgypTalk", seamless: "Seamless", audar: "Audar", voxtral: "Voxtral" })[k]).split("/").pop();
function stepInfo(j) {
  const s = j.steps || {};
  // jobs from before the steps existed: infer what was done
  const done = { transcribe: !!s.transcribe || j.units.length > 0, proofread: !!s.proofread,
    translate: !!s.translate || j.units.some(u => (u.en || "").trim()), voice: !!s.voice || j.outputs.some(o => o.name.endsWith(".mp4")) };
  const fallback = { transcribe: j.asr_model, translate: j.translation_model };
  const out = {}; let newest = "";
  for (const k of STEP_KEYS) {
    const at = s[k]?.at || "";
    out[k] = { done: done[k], model: s[k]?.model || fallback[k] || "", stale: !!(done[k] && at && newest && at < newest) };
    if (at > newest) newest = at;
  }
  return out;
}
function defaultTab(j) {
  if (!j.units.length) return "transcribe";
  const info = stepInfo(j);
  if (info.voice.done && !info.voice.stale) return "output";
  return [...STEP_KEYS].reverse().find(k => info[k].done) || "transcribe";
}
function stepTabsHtml(j) {
  const info = stepInfo(j);
  return `<div class="steptabs">${STEP_KEYS.map((k, i) => { const x = info[k];
    return `<button data-tab="${k}" class="${state.tab === k ? "on" : ""} ${x.stale ? "stale" : x.done ? "done" : ""}" title="${esc(x.model)}">
      <span class="n">${x.done && !x.stale ? "✓" : i + 1}</span><b>${STEP_NAMES[k]}</b>
      <small>${x.stale ? "out of date: an earlier step changed" : x.done ? esc(shortModel(x.model) || "done") : "not run yet"}</small></button>`; }).join("")}
    <button data-tab="output" class="${state.tab === "output" ? "on" : ""} ${j.outputs.length ? "done" : ""}"><span class="n">▶</span><b>Output</b>
      <small>${j.outputs.length ? "video ready" : "not dubbed yet"}</small></button></div>`;
}

// Word-level before/after: a word that changed is marked strongly, a word whose only change is tashkeel lightly.
const stripDia = t => t.replace(/[ً-ْٰـ]/g, "");
function diffWords(before, after) {
  const a = (before || "").split(/\s+/).filter(Boolean), b = (after || "").split(/\s+/).filter(Boolean);
  const ka = a.map(stripDia), kb = b.map(stripDia);
  const n = a.length, m = b.length, L = Array.from({ length: n + 1 }, () => new Array(m + 1).fill(0));
  for (let i = n - 1; i >= 0; i--) for (let k = m - 1; k >= 0; k--) L[i][k] = ka[i] === kb[k] ? L[i + 1][k + 1] + 1 : Math.max(L[i + 1][k], L[i][k + 1]);
  const ob = [], oa = []; let i = 0, k = 0;
  while (i < n || k < m) {
    if (i < n && k < m && ka[i] === kb[k]) {
      const dia = a[i] !== b[k];
      ob.push(esc(a[i])); oa.push(dia ? `<span class="d-dia">${esc(b[k])}</span>` : esc(b[k])); i++; k++;
    } else if (k < m && (i >= n || L[i][k + 1] >= L[i + 1][k])) { oa.push(`<ins class="d-add">${esc(b[k])}</ins>`); k++; }
    else { ob.push(`<del class="d-del">${esc(a[i])}</del>`); i++; }
  }
  return [ob.join(" "), oa.join(" ")];
}
function proofStats(u) {
  const [before, after] = diffWords(u.ar_in, u.ar), dia = /[ً-ْ]/;
  return { words: (after.match(/class="d-add"/g) || []).length, removed: (before.match(/class="d-del"/g) || []).length,
    tashkeel: dia.test(u.ar || "") && !dia.test(u.ar_in || ""),
    skipped: (u.proof_note || "").startsWith("The model didn't") };
}
function proofChip(u) {
  const st = proofStats(u), parts = [];
  if (st.skipped) return `<span class="chip crit" title="${esc(u.proof_note)}">model skipped this line</span>`;
  if (st.words || st.removed) parts.push(`${Math.max(st.words, st.removed)} word${Math.max(st.words, st.removed) > 1 ? "s" : ""} changed`);
  if (st.tashkeel) parts.push("tashkeel added");
  return `<span class="chip ${st.words || st.removed ? "warn" : st.tashkeel ? "ok" : ""}">${parts.join(" · ") || "no change"}</span>`;
}
const proofChanged = u => stripDia(u.ar_in || "").replace(/\s+/g, " ").trim() !== stripDia(u.ar || "").replace(/\s+/g, " ").trim();

const VOICE_MATCH_MIN = 0.68;       // as in dubber/pipeline.py
function stepLineHtml(u, step, speakers) {
  const head = `<div class="lhead"><span class="num">#${u.id}</span>
      <button class="btn sm" data-op="play" title="Play the original (Space)">▶ ${fmtT(u.start)}–${fmtT(u.end)}</button>
      <select data-k="speaker" title="Speaker">${speakers.map(s => `<option ${s === u.speaker ? "selected" : ""}>${esc(s)}</option>`).join("")}</select>
      <span class="sp"></span><span class="saved">saved ✓</span>
      ${step === "proofread" && stepInfo(state.job).proofread.done ? proofChip(u) : ""}
      ${step === "voice" ? `${u.tts ? `<button class="btn sm" data-op="playdub" title="Play the dubbed line">🔊 Dub</button>` : ""}<button class="btn sm ghost" data-op="preview" title="Voice this line now with the panel's voice">🗣 Preview</button>` : ""}</div>`;
  let body = "", tools = "";
  if (step === "transcribe") {
    body = `<div class="lbody one"><div><label>Heard · ${LANG().src}</label><div class="artext" dir="${LANG().sd}">${esc(u.ar_asr)}</div></div></div>
      ${(u.asr_diff || []).length ? `<div class="alt"><span class="lbl" title="Words the 2nd pass heard differently">2nd pass</span><span style="flex:1">${u.asr_diff.map(d => esc(typeof d === "string" ? d : JSON.stringify(d))).join(" · ")}</span></div>` : ""}
      ${(u.ar_alts || []).map((a, i) => `<div class="alt"><span class="lbl" title="${esc(a.model)}">${esc(asrName(a.model))}</span><bdi class="arq" dir="rtl" style="flex:1">${esc(a.text || "(heard nothing)")}</bdi>${a.text && a.text !== u.ar ? `<button class="btn sm ghost" data-op="use-ar" data-i="${i}" title="Use this transcript for the line">Use</button>` : `<span class="faint">in use</span>`}</div>`).join("")}`;
    tools = `<select class="asr-pick" title="Recogniser for this line">${asrChoices().map(w => `<option value="${esc(w.id)}" ${w.id === runCfg().whisper_model ? "selected" : ""}>${esc(asrName(w.id))}</option>`).join("")}</select>
      <button class="btn sm ghost" data-op="retranscribe" title="Transcribe only this line again with the chosen recogniser, to compare">🎙 Re-transcribe this line</button>
      ${u.splittable ? `<button class="btn sm ghost" data-op="split">✂ Split</button>` : ""}<button class="btn sm ghost" data-op="merge">⤓ Merge with next</button>`;
  } else if (step === "proofread") {
    const [b, a] = diffWords(u.ar_in, u.ar);
    body = `<div class="lbody"><div><label>Before · transcript</label><div class="artext" dir="rtl">${b}</div></div>
      <div><label>After · proofread</label><div class="artext" dir="rtl">${a}</div>
        <details class="edit"><summary>✎ Edit</summary><textarea class="ar" dir="rtl" data-k="ar" rows="2">${esc(u.ar)}</textarea></details></div></div>
      ${u.proof_note ? `<div class="alt"><span class="lbl">Model's note</span><span style="flex:1" dir="auto">${esc(u.proof_note)}</span></div>` : ""}`;
    tools = `${u.splittable ? `<button class="btn sm ghost" data-op="split">✂ Split</button>` : ""}<button class="btn sm ghost" data-op="merge">⤓ Merge with next</button>`;
  } else {
    body = `<div class="lbody"><div><label>Before · what the voice reads</label><div class="entext">${esc(u.say || u.en || "")}</div></div>
      <div><label>After · voiced</label><div class="entext">${u.tts ? `<button class="btn sm" data-op="playdub">🔊 Play the dubbed line</button>
          <button class="btn sm ghost" data-op="revoice" title="Voice only this line again (new take, checked against the speaker's voice). Re-render afterwards to put it in the video.">↻ Re-voice this line</button>
          ${u.sim != null ? `<div class="${u.sim < VOICE_MATCH_MIN ? "" : "faint"}" style="margin-top:6px${u.sim < VOICE_MATCH_MIN ? ";color:var(--warn,#e0a040)" : ""}" title="How much the take sounds like the speaker (0-1). Good clones score about 0.8-0.9.">Voice match ${(+u.sim).toFixed(2)}${u.sim < VOICE_MATCH_MIN ? " · may not sound like the speaker" : ""}</div>` : ""}` : `<span class="faint">Not voiced yet: run step 4.</span>`}
        ${u.speedup && u.speedup > 1.01 ? `<div class="faint" style="margin-top:6px">Sped up ×${(+u.speedup).toFixed(2)} to fit</div>` : ""}
        ${u.place != null && u.place - u.start > 0.3 ? `<div class="faint">Starts ${(u.place - u.start).toFixed(1)}s late</div>` : ""}</div></div></div>`;
  }
  return `<div class="line ${step === "proofread" && proofChanged(u) ? "warn" : "ok"}" data-id="${u.id}">${head}${body}
    ${tools ? `<details class="lfoot"><summary>⋯ Line tools</summary><div class="ltools">${tools}</div></details>` : ""}</div>`;
}

function stepUnits(step) {
  const us = state.job.units;
  if (step === "proofread" && state.pfilter === "changed") { const v = us.filter(proofChanged); return v.length ? v : us; }
  return us;
}
function renderStep() {
  const step = state.tab, j = state.job;
  if (step === "translate") return renderReview();
  const info = stepInfo(j)[step];
  const speakers = [...new Set([...Object.keys(state.settings?.voices || { S1: 1, S2: 1 }), ...j.units.map(u => u.speaker)])].sort();
  const nch = j.units.filter(proofChanged).length;
  if (step === "proofread" && !state.pfilter) state.pfilter = nch ? "changed" : "all";
  const ps = step === "proofread" ? j.units.map(proofStats) : [];
  const totals = ps.length ? `${ps.filter(x => x.words || x.removed).length} lines with changed words · tashkeel on ${ps.filter(x => x.tashkeel).length} · ${ps.filter(x => x.skipped).length} skipped by the model` : "";
  const intro = { transcribe: "What the speech recogniser heard. ▶ plays the original.",
    proofread: (info.done ? `<b>${esc(shortModel(info.model))}</b>: ${totals}. ` : "") + "Green: word changed. Struck: word removed. Blue: tashkeel only.",
    voice: "The text each voice read, and the voiced line." }[step];
  $("#tabBody").innerHTML = `<div class="review">
    <div class="player"><video id="vid" src="${esc(j.source)}" controls preload="metadata" playsinline></video>
      <div class="card now" id="nowCard"><span class="muted">Click ▶ on a line to hear it, or press <kbd>Space</kbd>. <kbd>J</kbd>/<kbd>K</kbd> move between lines.</span></div></div>
    <div>${!info.done ? `<div class="card notice">Step ${STEP_KEYS.indexOf(step) + 1} hasn't run on this video yet. Choose its settings on the right and press <b>▶ Run step ${STEP_KEYS.indexOf(step) + 1}</b>.</div>` :
      info.stale ? `<div class="card notice">This step is out of date: an earlier step ran again after it. Run it again to update it.</div>` : ""}
      <div class="toolbar"><span class="muted" style="font-size:12.5px">${intro}</span><span class="sp"></span>
        ${step === "proofread" ? `<div class="seg"><button data-pf="changed" class="${state.pfilter === "changed" ? "on" : ""}">Changed (${nch})</button><button data-pf="all" class="${state.pfilter === "all" ? "on" : ""}">All (${j.units.length})</button></div>` : ""}</div>
      <div class="lines" id="lines">${stepUnits(step).map(u => stepLineHtml(u, step, speakers)).join("")}</div></div></div>`;
  $$("[data-pf]").forEach(b => b.onclick = () => { state.pfilter = b.dataset.pf; renderStep(); });
  wireLines(); wireVideo();
  if (state.focus) $(`.line[data-id="${state.focus}"]`)?.classList.add("focus");
}

// ------------------------------------------------------------------ review (step 3: translate)
function visibleUnits() {
  const us = state.job.units;
  if (state.filter === "attention") { const v = us.filter(u => u.severity !== "ok"); return v.length ? v : us; }
  if (state.filter === "crit") return us.filter(u => u.severity === "crit");
  return us;
}
function renderReview() {
  const j = state.job;
  const nc = j.units.filter(u => u.severity === "crit").length, nw = j.units.filter(u => u.severity === "warn").length;
  const nAtt = nc + nw;
  const speakers = [...new Set([...Object.keys(state.settings?.voices || { S1: 1, S2: 1 }), ...j.units.map(u => u.speaker)])].sort();
  if (state.filter === "attention" && !nAtt) state.filter = "all";
  $("#tabBody").innerHTML = `<div class="review">
    <div class="player">
      <video id="vid" src="${esc(j.source)}" controls preload="metadata" playsinline></video>
      <div class="card now" id="nowCard"><span class="muted">Click ▶ on a line to hear it, or press <kbd>Space</kbd>. <kbd>J</kbd>/<kbd>K</kbd> move between lines.</span></div>
      <div class="legend"><span class="chip crit">${nc} serious</span><span class="chip warn">${nw} minor</span><span class="chip ok">${j.units.length - nAtt} clean</span></div>
    </div>
    <div>
      <div class="toolbar">
        <div class="seg">
          <button data-f="attention" class="${state.filter === "attention" ? "on" : ""}">Needs attention (${nAtt})</button>
          <button data-f="crit" class="${state.filter === "crit" ? "on" : ""}">Serious (${nc})</button>
          <button data-f="all" class="${state.filter === "all" ? "on" : ""}">All (${j.units.length})</button>
        </div>
        <span class="sp"></span>
        ${j.units.some(u => u.suggest.length) ? `<button class="btn sm" id="acceptAll" title="Apply every Arabic suggestion and re-translate those lines">✓ Accept all Arabic fixes</button>` : ""}
        ${j.units.some(u => u.warnings.some(w => w.startsWith("English long"))) ? `<button class="btn sm" id="shortenAll">✂ Shorten all long lines</button>` : ""}
      </div>
      <div class="lines" id="lines">${visibleUnits().map(u => lineHtml(u, speakers)).join("")}</div>
    </div></div>`;
  $$(".seg button").forEach(b => b.onclick = () => { state.filter = b.dataset.f; renderReview(); });
  const aa = $("#acceptAll"); if (aa) aa.onclick = () => lineOp("accept", j.units.filter(u => u.suggest.length).map(u => u.id), aa);
  const sa = $("#shortenAll"); if (sa) sa.onclick = () => lineOp("shorten", [], sa);
  wireLines(); wireVideo();
  if (state.focus) { const el = $(`.line[data-id="${state.focus}"]`); if (el) el.classList.add("focus"); }
}

function warnHtml(u, w) {
  const crit = /NEGATION|إياك|negation but the Arabic|second model has|Whisper passes differ|term «|Possible mishearing/.test(w);
  // Arabic fragments get their own isolated, right-to-left box so mixed text doesn't scramble.
  let text = esc(w).replace(/«([^»]*)»/g, '<bdi class="arq" dir="rtl">$1</bdi>');
  const m = w.match(/^Possible mishearing \(listen\): «([^»]*)» → «([^»]*)»/);
  if (m) text = `Possibly misheard: <bdi class="arq del" dir="rtl">${esc(m[1])}</bdi> <span class="faint">probably</span> <bdi class="arq" dir="rtl">${esc(m[2])}</bdi>`;
  let fix = "";
  if (w.startsWith("Possible mishearing")) fix = `<button class="btn sm" data-op="accept">Use suggested Arabic</button>`;
  else if (w.startsWith("English long")) fix = `<button class="btn sm" data-op="shorten">Shorten</button>`;
  else if (w.startsWith("term «") || w.includes("negation") || w.includes("NEGATION") || w.includes("إياك")) fix = `<button class="btn sm" data-op="retranslate">Re-translate</button>`;
  else if (w.startsWith("second model")) fix = u.en_alt ? `<button class="btn sm" data-op="use-alt">Use 2nd model's</button>` : "";
  return `<div class="w ${crit ? "crit" : ""}"><span class="wi">${crit ? "●" : "▲"}</span><span class="wt">${text}</span>${fix}</div>`;
}
function asrChoices() {
  if (!state.runOpts && !asrChoices.loading) {      // recogniser list arrives with the run options: redraw once
    asrChoices.loading = true;
    loadRunOptions().then(() => { if (STEP_KEYS.includes(state.tab) && state.job) renderStep(); });
  }
  const w = state.runOpts?.whisper || [];
  return w.length ? w : [{ id: runCfg().whisper_model || "large-v3" }];
}
function asrName(id) {
  const names = { cohere: "Cohere", nemo: "EgypTalk", seamless: "Seamless", audar: "Audar", voxtral: "Voxtral" };
  if (!id) return "first transcript";
  return id.includes(":") ? names[id.split(":")[0]] || id.split("/").pop() : id.startsWith("first") ? id : "Whisper " + id;
}
function lineHtml(u, speakers) {
  return `<div class="line ${u.severity}" data-id="${u.id}">
    <div class="lhead">
      <span class="num">#${u.id}</span>
      <button class="btn sm" data-op="play" title="Play the original (Space)">▶ ${fmtT(u.start)}–${fmtT(u.end)}</button>
      <select data-k="speaker" title="Speaker">${speakers.map(s => `<option ${s === u.speaker ? "selected" : ""}>${esc(s)}</option>`).join("")}</select>
      <span class="sp"></span><span class="saved">saved ✓</span>
      ${u.tts ? `<button class="btn sm ghost" data-op="playdub" title="Play the dubbed voice">🔊 dub</button>` : ""}
      <button class="btn sm ghost" data-op="preview" title="Generate and play the English voice">🗣 Preview voice</button>
    </div>
    <div class="lbody">
      <div><label>Before · ${LANG().src}</label><textarea class="${LANG().sd === "rtl" ? "ar" : ""}" dir="${LANG().sd}" data-k="ar" rows="2">${esc(u.ar)}</textarea></div>
      <div><label>After · ${LANG().tgt}</label><textarea dir="${LANG().td}" data-k="en" rows="2">${esc(u.en)}</textarea></div>
    </div>
    ${u.en_alt && u.en_alt !== u.en ? `<div class="alt"><span class="lbl">2nd model</span><span style="flex:1">${esc(u.en_alt)}</span><button class="btn sm ghost" data-op="use-alt">Use this</button></div>` : ""}
    ${u.say ? `<div class="alt"><span class="lbl" title="What the voice reads, with Arabic words respelled so they are pronounced right. The subtitles keep the normal spelling. Editing the English replaces this.">Spoken as</span><span style="flex:1">${esc(u.say)}</span></div>` : ""}
    ${u.tone ? `<div class="alt"><span class="lbl" title="How the speaker delivered this line, heard from the original audio by MOSS-Audio. Breeze voices follow it.">Heard</span><span style="flex:1">${esc(u.tone)}</span></div>` : ""}
    ${(u.ar_alts || []).map((a, i) => `<div class="alt"><span class="lbl" title="${esc(a.model)}">${esc(asrName(a.model))}</span><bdi class="arq" dir="rtl" style="flex:1">${esc(a.text || "(heard nothing)")}</bdi>${a.text && a.text !== u.ar ? `<button class="btn sm ghost" data-op="use-ar" data-i="${i}" title="Put this transcript in the Arabic (then Re-translate)">Use</button>` : `<span class="faint">in use</span>`}</div>`).join("")}
    ${u.ar_auto ? `<div class="alt auto"><span class="lbl">AI fixed Arabic</span><span style="flex:1">was <bdi class="arq" dir="rtl">${esc(u.ar_auto.from)}</bdi>${u.ar_auto.why ? ` <span class="faint">· ${esc(u.ar_auto.why)}</span>` : ""}</span><button class="btn sm ghost" data-op="undo-ar" title="Put the transcribed Arabic back">Undo</button></div>` : ""}
    ${u.en_auto ? `<div class="alt auto"><span class="lbl">AI ${u.en_auto.choice === "B" ? "took 2nd model" : u.en_auto.choice === "new" ? "rewrote" : "kept main"}</span><span style="flex:1">${u.en_auto.choice !== "A" ? `was: ${esc(u.en_auto.from)}` : ""}${u.en_auto.why ? ` <span class="faint">· ${esc(u.en_auto.why)}</span>` : ""}</span>${u.en_auto.choice !== "A" ? `<button class="btn sm ghost" data-op="undo-en" title="Put the main model's translation back">Undo</button>` : ""}</div>` : ""}
    ${u.en_before_shorten ? `<div class="alt"><span class="lbl">Before shorten</span><span style="flex:1">${esc(u.en_before_shorten)}</span><button class="btn sm ghost" data-op="undo-shorten">Undo</button></div>` : ""}
    ${u.warnings.length ? `<div class="warns">${u.warnings.map(w => warnHtml(u, w)).join("")}</div>` : ""}
    <details class="lfoot"><summary title="Line tools: re-transcribe, re-translate, split, merge">⋯ Line tools</summary><div class="ltools">
      <select class="asr-pick" title="Recogniser for this line">${asrChoices().map(w => `<option value="${esc(w.id)}" ${w.id === runCfg().whisper_model ? "selected" : ""}>${esc(asrName(w.id))}</option>`).join("")}</select>
      <button class="btn sm ghost" data-op="retranscribe" title="Transcribe only this line again with the chosen recogniser, to compare">🎙 Re-transcribe</button>
      <button class="btn sm ghost" data-op="retranslate">↻ Re-translate</button>
      ${u.splittable ? `<button class="btn sm ghost" data-op="split" title="Split at a pause, e.g. when two people speak">✂ Split</button>` : ""}
      <button class="btn sm ghost" data-op="merge">⤓ Merge with next</button>
    </div></details></div>`;
}

function autosize(t) { t.style.height = "auto"; t.style.height = (t.scrollHeight + 2) + "px"; }
function wireLines() {
  $$(".line").forEach(el => {
    const id = +el.dataset.id;
    el.addEventListener("focusin", () => setFocus(id, false));
    $$("textarea", el).forEach(t => { requestAnimationFrame(() => autosize(t)); t.addEventListener("input", () => autosize(t)); });
    $$("textarea, select[data-k]", el).forEach(inp => {
      const save = () => queueEdit(id, inp.dataset.k, inp.value, el);
      inp.addEventListener(inp.tagName === "SELECT" ? "change" : "input", () => {
        clearTimeout(inp._t); inp._t = setTimeout(save, inp.tagName === "SELECT" ? 0 : 900);
      });
      inp.addEventListener("blur", () => { if (inp._t) { clearTimeout(inp._t); save(); } });
    });
    $$("[data-op]", el).forEach(b => b.onclick = e => { e.stopPropagation(); lineAction(b.dataset.op, id, b, el); });
  });
}

function queueEdit(id, k, v, el) {
  state.dirty[id] = { ...(state.dirty[id] || {}), id, [k]: v };
  return flushEdits(el);
}
let flushing = null;
async function flushEdits(el) {
  const rows = Object.values(state.dirty); if (!rows.length) return;
  state.dirty = {};
  const j = await act(() => api(`/api/jobs/${enc(state.jobId)}/lines`, { method: "PUT", json: rows }));
  if (!j) return;
  state.job = j;
  for (const r of rows) refreshLine(r.id, el);
  refreshCounts();
}
function refreshLine(id) {
  const u = state.job.units.find(x => x.id === id); const el = $(`.line[data-id="${id}"]`); if (!u || !el) return;
  el.className = `line ${state.tab === "translate" ? u.severity : state.tab === "proofread" && proofChanged(u) ? "warn" : "ok"}${state.focus === id ? " focus" : ""}`;
  const old = $(".warns", el); const html = u.warnings.length ? `<div class="warns">${u.warnings.map(w => warnHtml(u, w)).join("")}</div>` : "";
  if (old) old.outerHTML = html || ""; else if (html && state.tab === "translate") $(".lfoot", el)?.insertAdjacentHTML("beforebegin", html);
  $$(".warns [data-op]", el).forEach(b => b.onclick = e => { e.stopPropagation(); lineAction(b.dataset.op, id, b, el); });
  const sv = $(".saved", el); sv.classList.add("show"); setTimeout(() => sv.classList.remove("show"), 1400);
}
function refreshCounts() {
  const j = state.job; const nc = j.units.filter(u => u.severity === "crit").length, nw = j.units.filter(u => u.severity === "warn").length;
  const lg = $(".legend"); if (lg) lg.innerHTML = `<span class="chip crit">${nc} serious</span><span class="chip warn">${nw} minor</span><span class="chip ok">${j.units.length - nc - nw} clean</span>`;
  const tb = $('.tabs button[data-tab="review"] .count'); if (tb) tb.textContent = nc + nw ? `${nc + nw} to check` : "all clear";
}

async function lineOp(op, ids, btn) {
  await flushEdits();
  const card = btn?.closest(".line") || $("#lines");
  const label = btn?.textContent; if (btn) { btn.disabled = true; btn.innerHTML = `<span class="spin"></span> working…`; }
  const j = await act(() => api(`/api/jobs/${enc(state.jobId)}/lines/${op}`, { method: "POST", json: op === "split" || op === "merge" ? { id: ids[0] } : { ids } }), card);
  if (btn) { btn.disabled = false; btn.textContent = label; }
  if (j) { state.job = j; renderReview(); loadJobs(); }
}

const audio = $("#lineAudio");
async function lineAction(op, id, btn, el) {
  setFocus(id, false);
  const u = state.job.units.find(x => x.id === id);
  if (op === "play") return playLine(u);
  if (op === "playdub") { audio.src = u.tts; audio.play(); return; }
  if (op === "revoice") {
    await flushEdits();
    const label = btn.textContent; btn.disabled = true; btn.innerHTML = `<span class="spin"></span> voicing…`;
    const r = await act(() => api(`/api/jobs/${enc(state.jobId)}/lines/${id}/revoice`, { method: "POST" }));
    btn.disabled = false; btn.textContent = label;
    if (r) {
      audio.src = r.tts + "?v=" + Date.now(); audio.play();
      toast(`New take for line ${id}` + (r.sim != null ? ` (voice match ${(+r.sim).toFixed(2)})` : "") + ". Re-render to put it in the video.");
      openJob(state.jobId, false);
    }
    return;
  }
  if (op === "preview") {
    await flushEdits();
    const label = btn.textContent; btn.disabled = true; btn.innerHTML = `<span class="spin"></span> generating…`;
    const r = await act(() => api(`/api/jobs/${enc(state.jobId)}/lines/preview`, { method: "POST", json: { id } }));
    btn.disabled = false; btn.textContent = label;
    if (r) { audio.src = r.url; audio.play(); }
    return;
  }
  if (op === "undo-ar" || op === "undo-en") {
    await flushEdits();
    const j = await act(() => api(`/api/jobs/${enc(state.jobId)}/lines/undo-auto`, { method: "POST", json: { ids: [id], which: op.slice(5) } }), el);
    if (j) { state.job = j; renderReview(); }
    return;
  }
  if (op === "retranscribe") {
    await flushEdits();
    const model = $(".asr-pick", el).value;
    const label = btn.textContent; btn.disabled = true; btn.innerHTML = `<span class="spin"></span> listening…`;
    const j = await act(() => api(`/api/jobs/${enc(state.jobId)}/lines/retranscribe`, { method: "POST", json: { id, model } }));
    btn.disabled = false; btn.textContent = label;
    if (j) { state.job = j; renderReview(); }
    return;
  }
  if (op === "use-ar") {
    await flushEdits();
    const j = await act(() => api(`/api/jobs/${enc(state.jobId)}/lines/use-ar`, { method: "POST", json: { id, i: +btn.dataset.i } }), el);
    if (j) { state.job = j; renderReview(); toast("Arabic replaced. Press ↻ Re-translate on this line for new English."); }
    return;
  }
  if (op === "merge" && !confirm(`Merge line ${id} with line ${id + 1}?`)) return;
  return lineOp(op, [id], btn);
}

// ------------------------------------------------------------------ video sync
function wireVideo() {
  const v = $("#vid"); if (!v) return;
  v.ontimeupdate = () => {
    if (state.playingUntil != null && v.currentTime >= state.playingUntil) { v.pause(); state.playingUntil = null; markPlaying(null); }
    const u = state.job.units.find(x => v.currentTime >= x.start && v.currentTime < x.end + 0.2);
    showNow(u);
  };
  v.onpause = () => { if (state.playingUntil == null) markPlaying(null); };
}
function playLine(u) {
  const v = $("#vid"); if (!v || !u) return;
  audio.pause();
  v.currentTime = Math.max(0, u.start - 0.15); state.playingUntil = u.end + 0.25; v.play(); markPlaying(u.id);
}
function markPlaying(id) { $$(".line.playing").forEach(e => e.classList.remove("playing")); if (id) $(`.line[data-id="${id}"]`)?.classList.add("playing"); }
let lastNow = null;
function showNow(u) {
  if (!u || u.id === lastNow) return; lastNow = u.id;
  const c = $("#nowCard"); if (!c) return;
  c.innerHTML = `<div class="faint" style="font-size:12px">Line ${u.id} · ${esc(u.speaker)}</div><div class="ar">${esc(u.ar)}</div><div>${esc(u.en)}</div>`;
}
function setFocus(id, scroll = true) {
  state.focus = id; $$(".line.focus").forEach(e => e.classList.remove("focus"));
  const el = $(`.line[data-id="${id}"]`); if (el) { el.classList.add("focus"); if (scroll) el.scrollIntoView({ block: "center", behavior: "smooth" }); }
}
document.addEventListener("keydown", e => {
  if (!state.job || !STEP_KEYS.includes(state.tab) || $(".drawer")) return;
  if (/INPUT|TEXTAREA|SELECT/.test(document.activeElement?.tagName)) { if (e.key === "Escape") document.activeElement.blur(); return; }
  const ids = (state.tab === "translate" ? visibleUnits() : stepUnits(state.tab)).map(u => u.id); if (!ids.length) return;
  const i = ids.indexOf(state.focus);
  if (e.key === "j" || e.key === "ArrowDown") { e.preventDefault(); setFocus(ids[Math.min(ids.length - 1, i + 1)]); }
  else if (e.key === "k" || e.key === "ArrowUp") { e.preventDefault(); setFocus(ids[Math.max(0, i - 1)]); }
  else if (e.key === " ") { e.preventDefault(); const v = $("#vid"); if (v && !v.paused) { v.pause(); state.playingUntil = null; } else playLine(state.job.units.find(u => u.id === (state.focus ?? ids[0]))); }
  else if (e.key === "Enter" && state.focus) { e.preventDefault(); $(`.line[data-id="${state.focus}"] textarea[data-k="en"]`)?.focus(); }
});

// ------------------------------------------------------------------ output
// Post text in deendub.com's format (app/sharing.mjs buildShareCaption): the dubbed speech as one paragraph, a blank
// line, then the credit and the tags for the target and source languages.
function shareCaption(j) {
  const speech = (j.units || []).map(u => (u.en || "").replace(/\{\{[^{}|]+\|([^{}]*)\}\}/g, "$1").trim()).filter(Boolean).join(" ").replace(/\s+/g, " ").trim();
  if (!speech) return "";
  return `${speech}\n\n${SHARE_CREDIT}`;
}
const SHARE_CREDIT = "Dubbed using deendub.com\n#deendub #english #arabic";   // both languages either way
const shareDescription = d => `${(d || "").trim()}\n\n${SHARE_CREDIT}`;
let publishPollTimer;
const publishingStates = new Set(["queued", "validating", "uploading", "publishing"]);
function bindDeenDubPublisher(j, vid) {
  clearTimeout(publishPollTimer);
  const box = $("#o_publishbox"), button = $("#o_publish");
  if (!box || !button || !vid) return;
  const current = () => state.jobId === j.id && document.contains(box);
  const status = $("#o_publishstatus"), progress = $("#o_publishprogress"), link = $("#o_publishlink");
  let submitting = false, busy = false;
  function paint(result) {
    if (!current()) return;
    busy = publishingStates.has(result.state);
    button.disabled = submitting || busy;
    button.textContent = busy ? "Publishing…" : result.state === "error" ? "Retry publishing" : "Publish to DeenDub";
    box.dataset.state = result.state;
    progress.hidden = !busy;
    progress.value = Math.max(0, Math.min(1, Number(result.progress) || 0));
    const matched = !result.path || result.path === vid.path;
    status.textContent = matched
      ? result.error || result.message || "Publish the finished video, title and description to your public library."
      : "Publish this output to your public library.";
    let destination;
    try {
      const parsed = new URL(result.url);
      if (parsed.origin === "https://deendub.com") destination = parsed.href;
    } catch { /* No published video yet. */ }
    link.hidden = !destination || !matched;
    if (destination) link.href = destination;
    // Keep the clicked metadata after navigating away or reloading during an upload.
    if (matched && (busy || result.state === "published") && !submitting) {
      if (result.title && document.activeElement !== $("#o_title")) $("#o_title").value = result.title;
      if (typeof result.description === "string" && document.activeElement !== $("#o_desc")) $("#o_desc").value = result.description;
    }
    $("#o_title").readOnly = busy;
    $("#o_desc").readOnly = busy;
    if ($("#o_rewrite")) $("#o_rewrite").disabled = busy;
    if (busy) publishPollTimer = setTimeout(poll, 1200);
  }
  async function poll() {
    if (!current()) return;
    try { paint(await api(`/api/jobs/${enc(j.id)}/publish-deendub`)); }
    catch (e) {
      if (!current()) return;
      status.textContent = `Cannot check publishing: ${e.message}`;
      button.disabled = false;
      button.textContent = "Check / retry publishing";
      // An interrupted local connection doesn't imply the remote publish failed.
      if (busy) publishPollTimer = setTimeout(poll, 4000);
    }
  }
  button.onclick = async () => {
    if (submitting || busy) { poll(); return; }
    const title = $("#o_title").value.trim(), description = $("#o_desc").value.trim();
    if (!title) { toast("Add a title before publishing.", true); $("#o_title").focus(); return; }
    submitting = true; button.disabled = true; button.textContent = "Preparing…";
    clearTimeout(publishPollTimer);
    try {
      const result = await api(`/api/jobs/${enc(j.id)}/publish-deendub`, {
        method: "POST", json: { path: vid.path, title, description }
      });
      submitting = false; paint(result);
    } catch (e) {
      submitting = false;
      paint({ state: "error", error: e.message });
    }
  };
  poll();
}
function renderOutput() {
  const j = state.job, s = state.settings || {};
  const vid = j.outputs.find(o => o.name.endsWith(".mp4"));
  const pc = runCfg();       // the same settings as the Experiment panel: one place, not two
  $("#tabBody").innerHTML = `<div class="outgrid">
    <div>${vid ? `<video id="outVid" src="${esc(vid.url)}?v=${Date.now()}" controls playsinline></video>
        <div style="display:flex;gap:8px;margin-top:10px"><button class="btn sm" id="cmpOrig">Compare with original</button></div>`
      : `<div class="card panel"><h3>Not dubbed yet</h3><p class="muted">Review the lines, then press <b>Approve and dub</b>.</p></div>`}</div>
    <div style="display:grid;gap:16px">
      ${j.outputs.length ? `<div class="card panel files"><h3>Downloads</h3>${j.outputs.map(o => `<a class="file" href="${esc(o.url)}" download>
        <span>${o.name.endsWith(".mp4") ? "🎬" : "📝"}</span><span style="flex:1">${esc(o.name)}</span><span class="faint">download</span></a>`).join("")}</div>` : ""}
      ${vid || shareCaption(j) ? `<div class="card panel"><h3>Share on social media</h3><div class="form">
        ${vid?.full_path ? `<div class="field"><label>Video file</label><div style="display:flex;gap:8px">
          <input type="text" id="o_path" value="${esc(vid.full_path)}" readonly spellcheck="false" onfocus="this.select()">
          <button class="btn primary sm" data-copy="o_path" title="Copy the full path, to paste into an upload window">Copy</button>
          <button class="btn sm" id="o_reveal" title="Open the folder with the video selected">Open folder</button></div></div>` : ""}
        <div class="field"><label>Title</label><div style="display:flex;gap:8px">
          <input type="text" id="o_title" maxlength="140" value="${esc(j.share?.title || "")}" placeholder="${j.share ? "" : "Writing with Sonnet…"}">
          <button class="btn primary sm" data-copy="o_title">Copy</button></div></div>
        <div class="field"><label>Description</label>
          <textarea id="o_desc" maxlength="10000" rows="6" spellcheck="false" placeholder="Writing with Sonnet…">${esc(j.share ? shareDescription(j.share.description) : "")}</textarea>
          <div style="display:flex;justify-content:flex-end;margin-top:6px"><button class="btn primary sm" data-copy="o_desc">Copy</button></div></div>
        <details><summary class="faint" style="cursor:pointer">Full transcript</summary>
          <div class="field" style="margin-top:8px"><textarea id="o_share" rows="7" spellcheck="false">${esc(shareCaption(j))}</textarea>
          <div style="display:flex;justify-content:flex-end;margin-top:6px"><button class="btn sm" data-copy="o_share">Copy transcript</button></div></div></details>
        <div style="display:flex;gap:8px;align-items:center"><span class="hint" style="flex:1" id="o_sharenote">${j.share ? `Written by ${esc(j.share.model || "Claude")} from the English lines. Edit before copying if you like.` : ""}</span>
          <button class="btn sm" id="o_rewrite">Write again</button></div>
        ${vid ? `<section class="publish-deendub" id="o_publishbox" aria-label="Publish to DeenDub">
          <div class="publish-deendub-actions"><button class="btn primary" id="o_publish" type="button">
            Publish to DeenDub</button><a id="o_publishlink" class="btn" target="_blank" rel="noopener" hidden>View on DeenDub ↗</a></div>
          <progress id="o_publishprogress" max="1" value="0" aria-label="Publishing progress" hidden></progress>
          <p class="hint" id="o_publishstatus" role="status" aria-live="polite">Publish the finished video, title and description to your public library.</p>
        </section>` : ""}</div></div>` : ""}
      <div class="card panel"><h3>Output options</h3><div class="form">
        <label class="check"><input type="checkbox" id="o_burn" ${pc.burn_subtitles ? "checked" : ""}><div><b>Burn subtitles into the video</b><span>Off: subtitles are separate tracks viewers can switch on.</span></div></label>
        <div class="field"><label>Subtitle style</label><select id="o_style">
          ${[["deendub", "deendub.com (dark box per line)"], ["classic", "Classic"]].map(([v, l]) => `<option value="${v}" ${(pc.subtitle_style || "deendub") === v ? "selected" : ""}>${l}</option>`).join("")}</select></div>
        <div class="field"><label>Caption size</label><div class="range"><input type="range" id="o_capsize" min="30" max="200" step="5" value="${Math.round((pc.caption_scale ?? 1) * 100)}"><output id="o_capsizev">${Math.round((pc.caption_scale ?? 1) * 100)}%</output></div>
          <div class="hint">100% is deendub.com's size. Bigger captions wrap sooner, so each one shows fewer words.</div></div>
        <label class="check"><input type="checkbox" id="o_logo" ${pc.deendub_logo !== false ? "checked" : ""}><div><b>deendub.com logo</b><span>Bottom-right, as on the site.</span></div></label>
        <div class="field"><label>Subtitle languages</label><select id="o_langs">
          ${[["both", `${LANG().src} + ${LANG().tgt}`], ["en", `${LANG().tgt} only (the dub)`], ["ar", `${LANG().src} only (the original)`], ["none", "None"]].map(([v, l]) => `<option value="${v}" ${pc.subtitle_languages === v ? "selected" : ""}>${l}</option>`).join("")}</select></div>
        <div class="field"><label>Original audio under the dub</label><div class="range"><input type="range" id="o_bg" min="-60" max="0" step="1" value="${pc.original_audio_db}"><output id="o_bgv">${pc.original_audio_db} dB</output></div>
          <div class="hint">The original Arabic voice under the dub. -60 = left out (just the dub and the background).</div></div>
        <label class="check"><input type="checkbox" id="o_fillgaps" ${pc.fill_gaps !== false ? "checked" : ""}><div><b>Original audio between lines</b><span>Where nobody is dubbed, the original plays as it was: an athan, a nasheed, a sound effect.</span></div></label>
        <label class="check"><input type="checkbox" id="o_keepbg" ${pc.keep_background !== false ? "checked" : ""}><div><b>Put the background back</b><span>Music and room sound separated from the voice, under the dub at their own level.</span></div></label>
        <div class="field"><label>Background level</label><div class="range"><input type="range" id="o_bgl" min="-30" max="6" step="1" value="${pc.background_db ?? 0}"><output id="o_bglv">${pc.background_db ?? 0} dB</output></div>
          <div class="hint">0 is as loud as in the original.</div></div>
        <label class="check"><input type="checkbox" id="o_cover" ${j.cover ? "checked" : ""}><div><b>Cover captions already burned into this video</b>
          <span>Paints the subtitle area black, hiding the original captions under it.</span></div></label>
      </div></div>
      <div class="card panel"><h3>Subtitle position</h3><div class="form">
        <div class="cap-stage" id="capStage"><video id="capVid" src="${esc(j.source)}" muted playsinline controls preload="metadata"></video>
          <div class="cap-box" id="capBox"><div class="cap-ar" dir="rtl"></div><div class="cap-en"></div></div></div>
        <div class="hint">Drag the sliders: the box on the video is where the subtitles go (Arabic at its top, English at its bottom). Play the video to see real lines.</div>
        ${[["x", "Left"], ["y", "Top"], ["w", "Width"], ["h", "Height"]].map(([k, l], i) => `<div class="field cap-sl"><label>${l}</label><div class="range"><input type="range" class="o_box" data-i="${i}" min="0" max="2000" step="1" value="${(j.caption_box || [0, 0, 0, 0])[i]}"><output id="capv${i}"></output></div></div>`).join("")}
        <div style="display:flex;gap:8px;flex-wrap:wrap"><button class="btn sm" id="o_reset" title="Put the box back to your default position">Reset to default</button>
          <button class="btn sm" id="o_savedef" title="Use this position as the default for every video">Save as default</button>
          <button class="btn sm" id="o_detect" title="Find captions burned into the video and put the box over them">Detect captions</button></div>
        <div style="display:flex;gap:8px"><span class="sp" style="flex:1"></span>
          <button class="btn primary" id="o_render" ${vid ? "" : "disabled"}>Apply and re-render</button></div>
        <div class="hint">Re-render keeps the voices and only redoes subtitles, the caption cover and the mix (about 10 s).</div>
      </div></div>
    </div></div>`;
  $$("[data-copy]").forEach(b => b.onclick = async () => {
    const box = $("#" + b.dataset.copy); if (!box.value.trim()) return;
    try { await navigator.clipboard.writeText(box.value); }
    catch { box.select(); document.execCommand("copy"); }
    toast({ o_path: "Video path", o_title: "Title", o_desc: "Description", o_share: "Transcript" }[b.dataset.copy] + " copied");
  });
  const rv = $("#o_reveal"); if (rv) rv.onclick = () => act(() => api(`/api/jobs/${enc(j.id)}/reveal`, { method: "POST", json: { path: vid.path } }));
  bindDeenDubPublisher(j, vid);
  const writeShare = async () => {
    const btn = $("#o_rewrite"); if (!btn) return;
    btn.disabled = true; btn.textContent = "Writing…"; $("#o_sharenote").textContent = "Sonnet is writing the title and description…";
    try {
      const r = await api(`/api/jobs/${enc(j.id)}/share-text`, { method: "POST" });
      j.share = r;
      if ($("#o_title")) { $("#o_title").value = r.title; $("#o_desc").value = shareDescription(r.description);
        $("#o_sharenote").textContent = `Written by ${r.model} from the English lines. Edit before copying if you like.`; }
    } catch (e) { if ($("#o_sharenote")) $("#o_sharenote").textContent = String(e.message || e); }
    if ($("#o_rewrite")) { $("#o_rewrite").disabled = false; $("#o_rewrite").textContent = "Write again"; }
  };
  if ($("#o_rewrite")) { $("#o_rewrite").onclick = writeShare; if (!j.share && vid) writeShare(); }
  $("#o_bg").oninput = e => $("#o_bgv").textContent = e.target.value + " dB";
  $("#o_bgl").oninput = e => $("#o_bglv").textContent = e.target.value + " dB";
  const cmp = $("#cmpOrig"); if (cmp) cmp.onclick = () => {
    const v = $("#outVid"); const showing = v.dataset.orig === "1";
    const t = v.currentTime; v.src = showing ? vid.url : j.source; v.dataset.orig = showing ? "" : "1";
    v.currentTime = t; v.play(); cmp.textContent = showing ? "Compare with original" : "Back to the dub";
  };
  // ---- subtitle position: sliders with a live box on the original video
  const capVid = $("#capVid"), capBox = $("#capBox"), sliders = $$(".o_box");
  const defFrac = () => (state.settings?.caption_frac || [0.0033, 0.8593, 0.9918, 0.1389]);
  const capDims = () => [capVid.videoWidth || 0, capVid.videoHeight || 0];
  const setBox = b => sliders.forEach((sl, i) => { sl.value = Math.round(b[i]); });
  const placeCap = () => {
    const st = $("#capStage"); if (!st || !capVid.isConnected) return;      // left the Output tab
    const [vw, vh] = capDims(); if (!vw) return;
    const cw = st.clientWidth, ch = st.clientHeight;
    const k = Math.min(cw / vw, ch / vh), ox = (cw - vw * k) / 2, oy = (ch - vh * k) / 2;
    const [x, y, w, h] = sliders.map(sl => +sl.value);
    Object.assign(capBox.style, { left: `${ox + x * k}px`, top: `${oy + y * k}px`, width: `${w * k}px`, height: `${h * k}px` });
    capBox.classList.toggle("covered", $("#o_cover").checked);
    const fs = n => `${Math.max(8, n * vh / 1024 * k)}px`;
    const cs = (+$("#o_capsize").value || 100) / 100;
    $(".cap-ar", capBox).style.fontSize = fs((s.ar_font_size || 31) * cs); $(".cap-en", capBox).style.fontSize = fs((s.en_font_size || 29) * cs);
    const langs = $("#o_langs").value;
    $(".cap-ar", capBox).hidden = !["both", "ar"].includes(langs); $(".cap-en", capBox).hidden = !["both", "en"].includes(langs);
    sliders.forEach((sl, i) => { $(`#capv${i}`).textContent = sl.value + " px"; });
  };
  const showLine = () => {
    const t = capVid.currentTime, u = j.units.find(x => t >= x.start && t <= x.end + 0.3) || j.units[0];
    $(".cap-ar", capBox).textContent = u?.ar || ""; $(".cap-en", capBox).textContent = u?.en || "";
  };
  capVid.onloadedmetadata = () => {
    const [vw, vh] = capDims();
    sliders.forEach((sl, i) => { sl.max = i % 2 ? vh : vw; });
    if (!j.caption_box) { const f = defFrac(); setBox([f[0] * vw, f[1] * vh, f[2] * vw, f[3] * vh]); }
    showLine(); placeCap();
  };
  capVid.ontimeupdate = showLine;
  sliders.forEach(sl => sl.oninput = placeCap);
  $("#o_cover").onchange = placeCap; $("#o_langs").onchange = placeCap;
  $("#o_capsize").oninput = e => { $("#o_capsizev").textContent = e.target.value + "%"; placeCap(); };
  window.onresize = placeCap;       // one handler, replaced on each render (addEventListener piled them up)
  $("#o_reset").onclick = () => { const [vw, vh] = capDims(), f = defFrac(); setBox([f[0] * vw, f[1] * vh, f[2] * vw, f[3] * vh]); placeCap(); toast("Back to the default position. Apply and re-render to use it."); };
  $("#o_savedef").onclick = async () => {
    const [vw, vh] = capDims(); if (!vw) return;
    const b = sliders.map(sl => +sl.value), frac = [b[0] / vw, b[1] / vh, b[2] / vw, b[3] / vh].map(v => Math.round(v * 10000) / 10000);
    const r = await act(() => api("/api/settings", { method: "PUT", json: { caption_frac: frac } }));
    if (r) { state.settings = r; toast("Saved as the default position for every video."); }
  };
  $("#o_detect").onclick = async () => {
    const r = await act(() => api(`/api/jobs/${enc(j.id)}/detect-box`, { method: "POST" }));
    if (r) { toast(r.caption_box ? "Caption box found." : "No caption box found."); openJob(j.id, false); }
  };
  $("#o_render").onclick = async () => {
    Object.assign(pc, { burn_subtitles: $("#o_burn").checked, subtitle_languages: $("#o_langs").value,
      original_audio_db: +$("#o_bg").value, keep_background: $("#o_keepbg").checked, background_db: +$("#o_bgl").value,
      subtitle_style: $("#o_style").value, deendub_logo: $("#o_logo").checked, caption_scale: +$("#o_capsize").value / 100,
      fill_gaps: $("#o_fillgaps").checked });
    savePanel();
    await act(() => api(`/api/jobs/${enc(j.id)}`, { method: "PATCH", json: { cover: $("#o_cover").checked, caption_box: $$(".o_box").map(i => +i.value), remember: true } }));
    await startRun("render");
  };
}

// ------------------------------------------------------------------ settings drawer
const DRAWER_TABS = [["presets", "Presets"], ["services", "Services"], ["transcription", "Transcription"],
  ["translation", "Translation"], ["voices", "Voices"], ["output", "Output defaults"]];

async function openSettings(tab) {
  state.drawerTab = tab || state.drawerTab;
  const [s, m, v, p] = await Promise.all([api("/api/settings"), api("/api/models"), api("/api/voices"), api("/api/presets")]).catch(e => { toast(e.message, true); return []; });
  if (!s) return;
  state.settings = s; state.models = m.models || []; state.voices = v.kokoro || []; state.presets = p.presets || [];
  state.draft = JSON.parse(JSON.stringify(s));
  renderDrawer();
}
function closeSettings() { $("#drawerRoot").innerHTML = ""; }

function fCheck(k, title, hint) { return `<label class="check"><input type="checkbox" data-s="${k}" ${state.draft[k] ? "checked" : ""}><div><b>${title}</b>${hint ? `<span>${hint}</span>` : ""}</div></label>`; }
function fText(k, title, hint, type = "text") { return `<div class="field"><label>${title}</label><input type="${type}" data-s="${k}" value="${esc(state.draft[k])}">${hint ? `<div class="hint">${hint}</div>` : ""}</div>`; }
function fRange(k, title, min, max, step, unit = "", hint = "") {
  return `<div class="field"><label>${title}</label><div class="range"><input type="range" data-s="${k}" min="${min}" max="${max}" step="${step}" value="${state.draft[k]}"><output>${state.draft[k]}${unit}</output></div>${hint ? `<div class="hint">${hint}</div>` : ""}</div>`;
}
function fPrompt(k, title, hint) {
  const def = (state.draft.default_prompts || {})[k] || "";
  return `<div class="field"><label>${title} <button class="btn sm" type="button" data-reset-prompt="${k}" title="Put the built-in prompt back">Reset</button></label><textarea class="prompt" rows="14" data-s="${k}" spellcheck="false">${esc(state.draft[k] || def)}</textarea><div class="hint">${hint}</div></div>`;
}
function fModel(k, title, hint, allowOff) {
  const cur = state.draft[k] || "";
  const opts = [...(allowOff ? [["", "Off"]] : []), ...state.models.map(m => [m, m])];
  if (cur && !state.models.includes(cur)) opts.push([cur, cur + " (not on server)"]);
  return `<div class="field"><label>${title}</label><select data-s="${k}">${opts.map(([v, l]) => `<option value="${esc(v)}" ${v === cur ? "selected" : ""}>${esc(l)}</option>`).join("")}</select>${hint ? `<div class="hint">${hint}</div>` : ""}</div>`;
}

function drawerBody() {
  const d = state.draft;
  switch (state.drawerTab) {
    case "presets": return `<h4>Presets</h4><p class="sub">One click sets the models and checks for your GPU. You can fine-tune afterwards.</p>
      <div class="presets">${state.presets.map(p => `<button class="preset" data-preset="${p.id}"><b>${esc(p.label)}</b><span>${esc(p.desc)}</span></button>`).join("")}</div>`;
    case "services": return `<h4>Services</h4><p class="sub">Where the speech worker and the translation server run.</p><div class="form">
      ${fText("speech_url", "Speech worker URL", "Whisper transcription and the TTS voices (/asr, /tts).")}
      ${fText("llm_url", "Translation server", "Any OpenAI-compatible /v1 endpoint: llama-swap, llama.cpp, Ollama, LM Studio.")}
      ${fText("llm_api_key", "API key", "Leave blank for local servers.", "password")}
      ${fText("google_api_key", "Google API key (Gemini)", "Optional. Adds Gemini models to the translation model lists; get a key at aistudio.google.com. Blank uses the GEMINI_API_KEY environment variable if set.", "password")}
      ${fText("anthropic_api_key", "Anthropic API key (Claude)", "Optional. Adds Claude Sonnet 5.5, Opus 5.5 and Haiku 5.5 to the translation and proofread model lists; get a key at console.anthropic.com. Blank uses the ANTHROPIC_API_KEY environment variable if set.", "password")}
      ${fCheck("free_vram_between_stages", "Free GPU memory between stages", "Off (recommended on 16 GB): the recogniser and Higgs stay loaded between steps and videos, and a local translator still frees the GPU before it runs. On: everything unloads after each step (for 12 GB cards).")}
      <div><button class="btn sm" id="testSvc">Test connection</button> <span id="svcOut" class="muted"></span></div></div>`;
    case "transcription": return `<h4>Transcription</h4><p class="sub">How the Arabic is heard and split into lines.</p><div class="form">
      ${fRange("beam_size", "Whisper beam size", 1, 10, 1, "", "Higher is slower and slightly more accurate. 5 is a good default.")}
      ${fCheck("clean_audio", "Clean the audio first", "Demucs turns music and noise down before Whisper and voice cloning, and separates the background for the mix. Off: the original audio is used everywhere.")}
      ${fRange("clean_background_db", "Background level after cleaning", -60, -6, 3, " dB", "-18 is gentle. Lower removes more but can make the voice sound watery.")}
      ${fCheck("vad_filter", "Skip silence", "Ignore silent stretches before transcribing.")}
      ${fCheck("asr_second_pass", "Second Whisper pass", "Transcribe twice and flag words the passes disagree on (+~1 min per 2 min of video).")}
      ${fCheck("guess_speakers", "Detect speakers", "Tell speakers apart by their voice (S1, S2, S3…) so each is dubbed in their own voice.")}
      ${fText("initial_prompt", "Whisper hint text", "Optional names or terms Whisper should expect.")}
      ${fRange("max_line_seconds", "Longest line", 4, 20, 0.5, " s")}
      ${fRange("pause_ms", "Shortest pause", 150, 1000, 50, " ms", "A silence this long is a pause: marked with '.' in the Arabic and a place where a block may end.")}
      ${fCheck("smart_blocks", "Sentence blocks", "The translation model decides which pauses end a sentence and groups the pieces into one-sentence blocks.")}
      ${fRange("min_pause_split", "Pause that starts a new line (without sentence blocks)", 0.2, 2, 0.1, " s")}</div>`;
    case "translation": return `<h4>Translation</h4><p class="sub">Models come from your translation server.</p><div class="form">
      ${fModel("llm_model", "Translation model", "Groups the pauses into sentences and translates. Gemini is best; a local 27B model needs ~15 GB.")}
      <div class="field"><label>Temperature (local models)</label><input type="number" min="0" max="2" step="0.05" data-s="temperature" placeholder="model default" value="${d.temperature ?? ""}"><div class="hint">Blank = each model's own default. Not sent to Gemini, which uses Google's default.</div></div>
      <div class="field"><label>Extra instructions</label><textarea data-s="style_notes">${esc(d.style_notes)}</textarea></div>
      ${fPrompt("proof_prompt", "Proofread prompt (step 2)", "Sent with every proofreading. The app adds what to do from the step's ticks (group into sentences, correct misheard words, add tashkeel) and asks for its reply format.")}
      ${fPrompt("translation_prompt", "Translation prompt (step 3)", "Sent with every translation. The app adds the task after it (group the pauses into sentences, or translate your edited lines) and asks for its reply format, so you only write the guidance.")}</div>`;
    case "glossary": {
      let g = []; try { g = JSON.parse(d.glossary).terms || []; } catch { }
      return `<h4>Glossary</h4><p class="sub">Fixed English for Arabic terms. Used in every translation and checked on every line.</p>
      <table class="grid" id="gl"><tr><th style="width:30%">Arabic</th><th style="width:34%">English (comma-separated options)</th><th>Note for the translator</th><th></th></tr>
      ${g.map(t => `<tr><td><input class="ar" dir="rtl" value="${esc(t.ar)}"></td><td><input value="${esc((t.en || []).join(", "))}"></td><td><input value="${esc(t.note || "")}"></td><td><button class="btn sm ghost del">✕</button></td></tr>`).join("")}
      </table><button class="btn sm" id="glAdd" style="margin-top:8px">＋ Add term</button>`;
    }
    case "voices": {
      const sp = Object.entries(d.voices || {});
      return `<h4>Voices</h4><p class="sub">One voice per speaker label used in the review (S1 = scholar, S2 = questioner).
        <b>IndexTTS</b> follows the original's delivery; <b>Chatterbox</b> is expressive. Each copies a stock voice (clear English) or the speaker's own voice from the video.</p>
      <table class="grid" id="vt"><tr><th>Speaker</th><th>Engine</th><th style="width:38%">Voice</th><th>Speed</th><th></th></tr>
      ${sp.map(([k, v]) => `<tr data-sp="${esc(k)}"><td><input value="${esc(k)}" class="vk"></td>
        <td><select class="ve">${EXPRESSIVE.map(e => `<option value="${e}" ${v.engine === e ? "selected" : ""}>${ENGINE_LABELS[e]}</option>`).join("")}</select></td>
        <td><select class="vv"><option value="anchor" ${v.voice === "anchor" ? "selected" : ""}>This speaker's voice, native English (best)</option><option value="clone_neutral" ${v.voice === "clone_neutral" ? "selected" : ""}>This speaker's voice, converted after</option><option value="clone" ${v.voice === "clone" ? "selected" : ""}>This speaker's own voice (with accent)</option>${state.voices.map(o => `<option value="${o.id}" ${o.id === v.voice ? "selected" : ""}>${esc(o.label)}</option>`).join("")}</select></td>
        <td><input type="number" class="vs" min="0.7" max="1.4" step="0.05" value="${v.speed ?? 1}"></td>
        <td style="white-space:nowrap"><button class="btn sm vp">▶</button> <button class="btn sm ghost del">✕</button></td></tr>`).join("")}
      </table><button class="btn sm" id="vAdd" style="margin-top:8px">＋ Add speaker</button>
      <div class="form" style="margin-top:18px">${fRange("max_speedup", "Max speed-up to fit a line", 1, 1.5, 0.05, "×")}
      ${fRange("tts_max_tries", "Retries when a line drops words (max 3)", 1, 3, 1)}</div>`;
    }
    case "output": return `<h4>Output defaults</h4><p class="sub">Applied to every new dub. Each job can override them on its Output tab.</p><div class="form">
      ${fCheck("auto_dub", "Start new videos automatically", "On: an upload or link starts dubbing at once with the Experiment panel's last settings. Off: it waits so you can set the panel first, then press Start.")}
      ${fCheck("burn_subtitles", "Burn subtitles into the video", "Off: switchable subtitle tracks instead.")}
      <div class="field"><label>Subtitle languages</label><select data-s="subtitle_languages">${[["both", "Arabic + English"], ["en", "English only"], ["ar", "Arabic only"], ["none", "None"]].map(([v, l]) => `<option value="${v}" ${d.subtitle_languages === v ? "selected" : ""}>${l}</option>`).join("")}</select></div>
      ${fRange("original_audio_db", "Original audio under the dub", -60, 0, 1, " dB")}
      ${fRange("en_font_size", "English font size", 16, 48, 1)}${fRange("ar_font_size", "Arabic font size", 16, 48, 1)}
      ${fRange("subtitle_chunk_chars", "Characters per subtitle", 40, 140, 5)}
      ${fRange("video_crf", "Video quality (CRF, lower = better, bigger)", 14, 30, 1)}</div>`;
  }
}

function renderDrawer() {
  $("#drawerRoot").innerHTML = `<div class="scrim" id="scrim"></div><div class="drawer">
    <header><h3>Settings</h3><span class="sp" style="flex:1"></span><button class="btn ghost" id="dClose">✕</button></header>
    <nav>${DRAWER_TABS.map(([k, l]) => `<button data-dt="${k}" class="${state.drawerTab === k ? "on" : ""}">${l}</button>`).join("")}</nav>
    <div class="body">${drawerBody()}</div>
    <footer><span class="muted" id="dMsg">Changes apply to the next run.</span><span class="sp"></span>
      <button class="btn" id="dCancel">Cancel</button><button class="btn primary" id="dSave">Save</button></footer></div>`;
  $("#scrim").onclick = closeSettings; $("#dClose").onclick = closeSettings; $("#dCancel").onclick = closeSettings;
  $$("[data-dt]").forEach(b => b.onclick = () => { collectDrawer(); state.drawerTab = b.dataset.dt; renderDrawer(); });
  $$("[data-reset-prompt]").forEach(b => b.onclick = () => { const k = b.dataset.resetPrompt; const ta = $(`textarea[data-s="${k}"]`); if (ta) ta.value = (state.draft.default_prompts || {})[k] || ""; });
  $$("[data-s]").forEach(inp => {
    const out = inp.parentElement.querySelector("output");
    inp.addEventListener("input", () => { if (out) out.textContent = inp.value + (out.textContent.replace(/^[-\d.]+/, "")); });
  });
  $$("[data-preset]").forEach(b => b.onclick = () => {
    const p = state.presets.find(x => x.id === b.dataset.preset); Object.assign(state.draft, p.values);
    toast(`Preset "${p.label}" applied. Press Save to keep it.`); state.drawerTab = "translation"; renderDrawer();
  });
  const ts = $("#testSvc"); if (ts) ts.onclick = async () => {
    collectDrawer(); await saveSettings(false); await loadHealth();
    const h = state.health || {};
    $("#svcOut").textContent = `${h.speech ? "Speech worker ✓" : "Speech worker ✕"} · ${h.llm ? `Translator ✓ (${h.llm.models} models)` : "Translator ✕"}`;
  };
  const ga = $("#glAdd"); if (ga) ga.onclick = () => { collectDrawer(); const g = JSON.parse(state.draft.glossary); g.terms.push({ ar: "", en: [], note: "" }); state.draft.glossary = JSON.stringify(g, null, 1); renderDrawer(); };
  const va = $("#vAdd"); if (va) va.onclick = () => { collectDrawer(); const n = Object.keys(state.draft.voices).length + 1; state.draft.voices["S" + n] = { engine: "higgs", voice: "clone", speed: 1, emotion: 0.7 }; renderDrawer(); };
  $$("#gl .del, #vt .del").forEach(b => b.onclick = () => { b.closest("tr").remove(); });
  $$("#vt .vp").forEach(b => b.onclick = async () => {
    const tr = b.closest("tr"); if (tr.querySelector(".vv").value.startsWith("clone")) return toast("Own-voice clones can be previewed per line in the review.");
    b.innerHTML = '<span class="spin"></span>';
    const r = await act(() => api("/api/voices/preview", { method: "POST", json: { voice: tr.querySelector(".vv").value, speed: +tr.querySelector(".vs").value } }));
    b.textContent = "▶"; if (r) { audio.src = r.url; audio.play(); }
  });
  $("#dSave").onclick = async () => { collectDrawer(); if (await saveSettings(true)) closeSettings(); };
}

function collectDrawer() {
  const d = state.draft;
  $$("[data-s]").forEach(inp => {
    const k = inp.dataset.s;
    d[k] = inp.type === "checkbox" ? inp.checked : k === "temperature" && inp.value === "" ? "" : inp.type === "range" || inp.type === "number" ? +inp.value : inp.value;
  });
  if ($("#gl")) {
    const terms = $$("#gl tr").slice(1).map(tr => { const i = $$("input", tr); return { ar: i[0].value.trim(), en: i[1].value.split(",").map(x => x.trim()).filter(Boolean), note: i[2].value.trim() }; }).filter(t => t.ar && t.en.length);
    let g = {}; try { g = JSON.parse(d.glossary); } catch { }
    g.terms = terms; d.glossary = JSON.stringify(g, null, 1);
  }
  if ($("#vt")) {
    const v = {};
    $$("#vt tr").slice(1).forEach(tr => { const k = tr.querySelector(".vk").value.trim(); if (k) v[k] = { engine: tr.querySelector(".ve").value, voice: tr.querySelector(".vv").value, speed: +tr.querySelector(".vs").value || 1 }; });
    d.voices = v;
  }
}
async function saveSettings(notify) {
  const r = await act(() => api("/api/settings", { method: "PUT", json: state.draft }));
  if (r) { state.settings = r; state.draft = JSON.parse(JSON.stringify(r)); if (notify) toast("Settings saved."); if (state.job) renderJob(); }
  return r;
}

// ------------------------------------------------------------------ boot
window.addEventListener("unhandledrejection", e => toast("Something went wrong: " + (e.reason?.message || e.reason), true));
window.addEventListener("error", e => toast("Something went wrong: " + e.message, true));
$("#settingsBtn").onclick = () => openSettings();
$("#themeBtn").onclick = () => {
  const cur = document.documentElement.dataset.theme || (matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark");
  document.documentElement.dataset.theme = cur === "light" ? "dark" : "light";
  try { localStorage.setItem("theme", document.documentElement.dataset.theme); } catch { }
};
try { const th = localStorage.getItem("theme"); if (th) document.documentElement.dataset.theme = th; } catch { }
$("#search").oninput = renderJobs;
wireDrop($("#sideDrop")); wireUrlForm($("#sideUrl")); wireDirPicks();
// Paste a link anywhere (outside a text box) to start a dub from it.
document.addEventListener("paste", e => {
  if (/INPUT|TEXTAREA/.test(document.activeElement?.tagName)) return;
  const text = (e.clipboardData?.getData("text") || "").trim();
  if (/^https?:\/\/\S+$/.test(text)) { const f = $("#sideUrl"); $("input", f).value = text; f.requestSubmit(); }
});
window.addEventListener("beforeunload", () => { if (Object.keys(state.dirty).length) flushEdits(); });

(async () => {
  try { state.settings = await api("/api/settings"); } catch { }
  loadHealth();             // status pills fill in when ready; do not hold up the page
  await loadJobs();
  $("#setupBtn").onclick = () => { history.pushState(null, "", "#/setup"); showSetup(); };
  api("/api/system").then(s => { state.system = s; updateSetupPill();
    // First run (nothing dubbed yet and something missing): open the setup checklist straight away.
    if (!s.ready && !state.jobs.length && !location.hash.replace(/^#\/?/, "")) { history.replaceState(null, "", "#/setup"); showSetup(); }
  }).catch(() => { });
  route();
  setInterval(loadHealth, 15000);
  setInterval(() => { if (state.jobs.some(j => j.task && ["running", "queued"].includes(j.task.state))) loadJobs(); }, 3000);
})();
