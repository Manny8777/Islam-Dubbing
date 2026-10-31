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
let historyOpen = false;
function setHistoryOpen(open) {
  historyOpen = !!open;
  const side = $("#historySidebar"), button = $("#historyBtn");
  side.classList.toggle("history-open", historyOpen);
  $("#historyBackdrop").hidden = !historyOpen;
  button.setAttribute("aria-expanded", String(historyOpen));
  $("#main").inert = historyOpen;
  $("header.top").inert = historyOpen;
  if (historyOpen) {
    side.setAttribute("role", "dialog"); side.setAttribute("aria-modal", "true");
    $("#search").focus();
  } else {
    side.removeAttribute("role"); side.removeAttribute("aria-modal");
    button.focus();
  }
}
function historyKeydown(e) {
  if (!historyOpen) return;
  if (e.key === "Escape") { e.preventDefault(); setHistoryOpen(false); return; }
  if (e.key !== "Tab") return;
  const focusable = $$("button:not(:disabled), input:not(:disabled), select:not(:disabled), a[href], [tabindex='0']", $("#historySidebar"));
  const first = focusable[0], last = focusable.at(-1);
  if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last?.focus(); }
  else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first?.focus(); }
}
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
  if (s === "ready") return `<span class="chip run">ready to start</span>`;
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
      return `<div class="jobitem ${j.id === state.jobId ? "active" : ""}" data-id="${esc(j.id)}" role="button" tabindex="0">
        ${j.thumb ? `<img src="${esc(j.thumb)}" loading="lazy" alt="">` : `<div class="noimg"></div>`}
        <div style="min-width:0">
          <div class="t" title="${esc(j.name)}">${esc(j.name || j.id)}</div>
          <div class="m">${ago(j.created)}${j.duration ? " · " + fmtDur(j.duration) : ""}</div>
          <div class="job-languages">${(j.languages || [j.direction || "ar-en"]).map(d => `<span title="${esc(DIRS[d]?.join(" → ") || d)}">${esc(DIRS[d]?.[1] || d)}</span>`).join(" · ")}</div>
          <div class="job-status">${stageChip(j)}</div>
          ${run ? `<div class="mini-bar"><i style="width:${Math.round(taskFrac(j.task) * 100)}%"></i></div>` : ""}
        </div></div>`;
    }).join("");
  $$(".jobitem").forEach(el => {
    el.onclick = () => { if (historyOpen) setHistoryOpen(false); openJob(el.dataset.id); };
    el.onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); el.click(); } };
  });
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
function newDir() { try { return localStorage.getItem(DIR_KEY) === "en-ar" ? "en-ar" : "ar-en"; } catch { return "ar-en"; } }
function setNewDir(d) { try { localStorage.setItem(DIR_KEY, d); } catch {} $$(".dirpick").forEach(x => x.value = d); }
// Dub directions: source -> target. A video is one project with a track per target language.
const DIRS = { "ar-en": ["Arabic", "English"], "ar-fr": ["Arabic", "French"], "ar-es": ["Arabic", "Spanish"],
  "ar-ur": ["Arabic", "Urdu"], "ar-pt": ["Arabic", "Portuguese"], "ar-de": ["Arabic", "German"],
  "ar-zh": ["Arabic", "Chinese"], "ar-bs": ["Arabic", "Bosnian"], "en-ar": ["English", "Arabic"] };
const SHORT = { English: "EN", French: "FR", Arabic: "AR", Spanish: "ES", Urdu: "UR", Portuguese: "PT", German: "DE", Chinese: "ZH", Bosnian: "BS" };
// Labels and text direction for the open video: the line's "ar" field is the source, "en" the dub, either way.
function LANG(j = state.job) {
  const [src, tgt] = DIRS[j?.direction] || DIRS["ar-en"];
  return { src, tgt, sd: src === "Arabic" ? "rtl" : "ltr", td: ["Arabic", "Urdu"].includes(tgt) ? "rtl" : "ltr" };
}
function wireUrlForm(form) {
  form.onsubmit = async e => {
    e.preventDefault();
    const inp = $("input", form), url = inp.value.trim(), part = $("input.part", form);
    if (!url) return inp.focus();
    const btn = $("button", form); btn.disabled = true;
    let j = null;
    try { j = await api("/api/jobs/url", { method: "POST", json: { url, part: part?.value.trim(), direction: newDir() } }); if (part) part.value = ""; }
    catch (err) {
      if (err.status === 409 && err.detail?.job) {           // already in the app: open it instead of dubbing twice
        inp.value = ""; btn.disabled = false;
        toast("This video is already in the app, opening it."); await loadJobs(); openJob(err.detail.job); return;
      }
      toast(err.message, true);
    }
    btn.disabled = false;
    if (j) { inp.value = ""; toast("Link added. Check the source and language, then start dubbing."); await loadJobs(); openJob(j.id); }
  };
}
async function upload(file, open = true) {
  toast(`Uploading ${file.name}…`);
  const fd = new FormData(); fd.append("file", file); fd.append("direction", newDir());
  const j = await act(() => api("/api/jobs", { method: "POST", body: fd }));
  if (!j) return null;
  toast(`${file.name} added. Check the source and language, then start dubbing.`);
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
    <span class="eyebrow">Your local dubbing studio</span><h1>One video. More languages.</h1>
    <p class="lead">Create a dub, review the words and voice, then publish to DeenDub.</p>
    <div class="bigdrop" id="bigDrop"><div class="ic">⬆</div><b>Drop videos here</b><div class="muted">or click to choose · mp4, mov, mkv, webm</div></div>
    <form class="urlform" id="bigUrl"><input placeholder="…or paste a link: YouTube, X, TikTok, Instagram, Facebook" autocomplete="off"><button class="btn primary">Add link</button>
      <input class="part" placeholder="Only part of it? e.g. 32:10-38:55 (optional)" autocomplete="off"></form>
    <div class="welcome-language"><label for="welcomeDir">Source language</label><select class="dirpick" id="welcomeDir">
      <option value="ar-en">Arabic source</option><option value="en-ar">English source</option></select><span class="muted">Choose the output languages and shared settings after adding your video.</span></div>
    <div class="steps4">
      <div><b>1 · Source</b><span>Upload a video or paste its link.</span></div>
      <div><b>2 · Language</b><span>Choose who you want to reach.</span></div>
      <div><b>3 · Review</b><span>Check the translation and listen.</span></div>
      <div><b>4 · Output</b><span>Publish or download the finished video.</span></div>
    </div></div>`;
  wireDrop($("#bigDrop")); wireUrlForm($("#bigUrl"));
  wireDirPicks();
}
function wireDirPicks() { $$(".dirpick").forEach(x => { x.value = newDir(); x.onchange = e => setNewDir(e.target.value); }); }

// ------------------------------------------------------------------ job view
let pollTimer = null;
async function openJob(id, push = true) {
  if (!(await flushShareEdits())) return;
  if (!(await flushDubSelection())) return;
  if (push && historyOpen) setHistoryOpen(false);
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
    const madeVideo = t.stages.some(s => s.key === "render" || s.key.endsWith(":render"));
    toast(t.state === "done" ? (madeVideo ? "Dub finished." : "Step finished: check it, then run the next step.") :
      t.state === "cancelled" ? "Cancelled." : "Something went wrong; see the log.", t.state === "error");
    if (t.state === "done" && t.kind === "languages" && !madeVideo) {
      const keys = t.stages.map(s => s.key.split(":").pop());
      state.tab = keys.includes("translate") ? "translate" : keys.includes("proofread") ? "proofread" : "transcribe";
    }
    await openJob(id, false); loadJobs();
    if (t.state === "done" && madeVideo) playFinished();
    return;
  }
  renderProgress();
  const j = state.jobs.find(x => x.id === id); if (j) { j.task = t; renderJobs(); }
  schedulePoll();
}

function langTabsHtml(j, running, output = false) {
  const have = j.languages || [j.direction];
  return `<div class="langtabs" aria-label="Dub languages">
    ${have.map(d => { const track = (j.publish_languages || []).find(t => t.direction === d), unavailable = output && track && !track.ready;
      return `<button class="langtab ${d === j.direction ? "on" : ""}" data-dir="${d}" ${output ? 'data-view="output"' : ""} aria-pressed="${d === j.direction}" ${running || unavailable ? "disabled" : ""}>${DIRS[d]?.[1] || d}${unavailable ? '<small>Not finished</small>' : ""}</button>`; }).join("")}</div>`;
}
const dubSelections = new Map();
function selectedDubLanguages(j = state.job) {
  const src = (j.direction || "ar-en").split("-")[0], allowed = Object.keys(DIRS).filter(d => d.startsWith(src + "-"));
  if (!dubSelections.has(j.id)) dubSelections.set(j.id, Array.isArray(j.selected_languages) ? [...j.selected_languages] : [j.direction || "ar-en"]);
  return dubSelections.get(j.id).filter(d => allowed.includes(d));
}
function selectedEngineProblem(j = state.job, langs = selectedDubLanguages(j)) {
  const voices = runCfg().voices || {};
  const allowed = sharedVoiceEngines(langs);
  const invalid = Object.entries(voices).filter(([, v]) => !allowed.includes(v.engine || "higgs"));
  if (!invalid.length) return "";
  return `${invalid.map(([speaker, v]) => `${speaker}: ${ENGINE_LABELS[v.engine]?.split(" · ")[0] || v.engine}`).join(", ")} cannot voice every selected language. Choose ${allowed.length === 1 ? "Higgs 3 for Urdu" : "Higgs 3 or Chatterbox for these languages"} in the shared settings.`;
}
function sharedVoiceEngines(langs) {
  return langs.includes("ar-ur") ? ["higgs"] : langs.some(d => d !== "ar-en") ? ["higgs", "chatterbox"] : EXPRESSIVE;
}
// Output has its own draft: adding a language must never reuse a re-run or creation selection.
const addedLanguageDrafts = new Map();
function addedLanguageDraft(j = state.job) {
  if (!addedLanguageDrafts.has(j.id)) addedLanguageDrafts.set(j.id, { languages: [], open: false, pending: false, error: "" });
  return addedLanguageDrafts.get(j.id);
}
function outputLanguageChoices(j = state.job) {
  const current = j.direction || "ar-en", source = current.split("-")[0], existing = j.languages || [current];
  return Object.entries(DIRS).filter(([direction]) => direction.startsWith(source + "-")).map(([direction, [, label]]) => {
    const track = (j.publish_languages || []).find(t => t.direction === direction);
    const ready = track ? !!track.ready : direction === current ? j.outputs.some(o => o.name.endsWith(".mp4")) : null;
    // Older metadata may not describe another existing track. Keep it safe until its status is known.
    const available = ready !== true && (ready === false || !existing.includes(direction));
    return { direction, label, ready, available, existing: existing.includes(direction) };
  });
}
function selectedAddedLanguages(j = state.job) {
  const available = outputLanguageChoices(j).filter(t => t.available).map(t => t.direction);
  return addedLanguageDraft(j).languages.filter(d => available.includes(d));
}
function outputLanguagePickerHtml(j, running) {
  const draft = addedLanguageDraft(j), choices = outputLanguageChoices(j), selected = selectedAddedLanguages(j);
  return `<div class="output-language-toolbar">${langTabsHtml(j, running, true)}
    <button class="btn add-language-toggle" id="addOutputLanguages" aria-expanded="${draft.open}" aria-controls="outputLanguagePicker" ${running || draft.pending || !choices.some(t => t.available) ? "disabled" : ""}>＋ Add languages</button></div>
    <div class="output-language-picker" id="outputLanguagePicker" ${draft.open ? "" : "hidden"}>
      <fieldset id="addedLanguageFields" ${running || draft.pending ? "disabled" : ""}><legend>Add a dubbed version</legend>
        <p class="muted">Uses this video's original ${LANG(j).src} source and the shared settings on the right. Finished languages stay unchanged.</p>
        <div class="added-language-options">${choices.map(track => `<label class="dub-language-choice ${track.available ? "" : "unavailable"}">
          <input type="checkbox" class="added-language" value="${track.direction}" ${selected.includes(track.direction) ? "checked" : ""} ${track.available ? "" : "disabled"}>
          <span><b>${track.label}</b><small>${track.ready ? "Already ready" : !track.available ? "Existing track" : track.existing ? "Finish this language" : "New language"}</small></span></label>`).join("")}</div>
        <p class="selection-issue" id="addedLanguageIssue" role="status" hidden></p>
        <p class="selection-issue" id="addedLanguageError" role="alert" ${draft.error ? "" : "hidden"}>${esc(draft.error)}</p>
        <div class="selection-actions"><button class="btn primary" id="createAddedLanguages" ${running || draft.pending || !selected.length ? "disabled" : ""}>${draft.pending ? "Starting selected languages…" : "Create selected languages"}</button>
          <button class="btn" id="closeAddedLanguages" ${draft.pending ? "disabled" : ""}>Cancel</button></div>
        <p class="muted added-language-summary" id="addedLanguageSummary">Choose the languages to add. Nothing starts until you click Create.</p>
      </fieldset></div>`;
}
function refreshAddedLanguages() {
  const button = $("#createAddedLanguages"); if (!button || state.tab !== "output" || !state.job) return;
  const draft = addedLanguageDraft(), selected = selectedAddedLanguages();
  const running = state.job.task && ["running", "queued"].includes(state.job.task.state);
  const issue = selected.length ? selectedEngineProblem(state.job, selected) : "";
  button.disabled = !!running || draft.pending || !selected.length || !!issue;
  button.textContent = draft.pending ? "Starting selected languages…" : "Create selected languages";
  $("#addedLanguageFields").disabled = !!running || draft.pending;
  $("#addOutputLanguages").disabled = !!running || draft.pending || !outputLanguageChoices().some(t => t.available);
  $("#closeAddedLanguages").disabled = draft.pending;
  $("#addedLanguageIssue").hidden = !issue; $("#addedLanguageIssue").textContent = issue;
  $("#addedLanguageError").hidden = !draft.error; $("#addedLanguageError").textContent = draft.error;
  $("#addedLanguageSummary").textContent = selected.length ? `${selected.map(d => DIRS[d][1]).join(", ")} · same shared settings. Existing finished videos stay unchanged.` : "Choose the languages to add. Nothing starts until you click Create.";
}
function bindAddedLanguages(j) {
  const draft = addedLanguageDraft(j), toggle = $("#addOutputLanguages"), picker = $("#outputLanguagePicker");
  const show = open => { draft.open = open; picker.hidden = !open; toggle.setAttribute("aria-expanded", String(open)); };
  toggle.onclick = () => { show(!draft.open); refreshAddedLanguages(); if (draft.open) $(".added-language:not(:disabled)", picker)?.focus(); };
  $("#closeAddedLanguages").onclick = () => { show(false); toggle.focus(); };
  $$(".added-language", picker).forEach(input => input.onchange = () => {
    draft.languages = $$(".added-language:checked", picker).map(box => box.value); draft.error = ""; refreshAddedLanguages();
  });
  $("#createAddedLanguages").onclick = createAddedLanguages;
  refreshAddedLanguages();
}
async function createAddedLanguages() {
  const j = state.job, button = $("#createAddedLanguages"); if (!j || button?.disabled) return;
  const draft = addedLanguageDraft(j); if (draft.pending) return;
  draft.pending = true; draft.error = ""; refreshAddedLanguages();
  try {
    await flushEdits();
    if (!(await flushShareEdits(j)) || !(await flushDubSelection(j))) return;
    await loadRunOptions();
    if (state.jobId !== j.id) return;
    const languages = [...selectedAddedLanguages(state.job)], issue = selectedEngineProblem(state.job, languages);
    if (!languages.length || issue) { draft.error = issue; return; }
    clearTimeout(panelSaveTimer);
    const config = JSON.parse(JSON.stringify(runCfg()));
    const task = await api(`/api/jobs/${enc(j.id)}/dub-languages`, { method: "POST", json: { languages, config } });
    draft.languages = []; draft.open = false;
    if (state.jobId !== j.id) return;
    state.job.task = task; state.logOpen = false; await openJob(j.id, false); schedulePoll(); loadJobs();
  } catch (error) {
    draft.error = "Could not start these languages: " + error.message;
  } finally {
    draft.pending = false;
    if (state.jobId === j.id) refreshAddedLanguages();
  }
}
const rerunSelections = new Map();
function selectedRerunLanguages(j = state.job) {
  const existing = j.languages || [j.direction];
  let selection = rerunSelections.get(j.id);
  if (!selection || !selection.touched) {
    selection = { languages: [j.direction], touched: false };
    rerunSelections.set(j.id, selection);
  }
  return selection.languages.filter(d => existing.includes(d));
}
function rerunLanguagesHtml(j, running) {
  const selected = selectedRerunLanguages(j);
  return `<fieldset class="rerun-languages" id="rerunLanguageChoices" ${running ? "disabled" : ""}><legend>Re-run languages</legend>
    <div>${(j.languages || [j.direction]).map(d => `<label><input type="checkbox" class="rerun-language" value="${esc(d)}" ${selected.includes(d) ? "checked" : ""}><span>${esc(DIRS[d]?.[1] || d)}</span></label>`).join("")}</div>
    <p class="muted" id="rerunSelectionSummary">Only the checked languages will be regenerated.</p>
    <p class="selection-issue" id="rerunSelectionIssue" role="status" hidden></p></fieldset>`;
}
function refreshRerunSelection() {
  const section = $("#rerunLanguageChoices"); if (!section || state.tab !== "output" || !state.job) return;
  const selected = selectedRerunLanguages(), running = state.job.task && ["running", "queued"].includes(state.job.task.state);
  const problem = selected.length ? selectedEngineProblem(state.job, selected) : "";
  $("#rerunSelectionSummary").textContent = selected.length ? `Selected: ${selected.map(d => DIRS[d]?.[1] || d).join(", ")}. Other language videos stay unchanged.` : "Select at least one language to re-run.";
  const issue = $("#rerunSelectionIssue"); issue.hidden = !problem; issue.textContent = problem;
  $$(".rerun-options [data-run], .rerun-options #rerunRange").forEach(button => { button.disabled = !!running || !selected.length; });
  const allowed = sharedVoiceEngines(selected);
  $$(".v-eng option", $("#runpanel")).forEach(option => {
    option.disabled = !allowed.includes(option.value);
    option.textContent = (ENGINE_LABELS[option.value] || option.value).split(" · ")[0] + (option.disabled ? " · unavailable for selection" : "");
  });
}
function languageSelectionHtml(j, running) {
  const src = (j.direction || "ar-en").split("-")[0], selected = selectedDubLanguages(j);
  return `<section class="card dub-selection"><div class="selection-head"><div><span class="eyebrow">One shared preset</span><h3>Languages to create</h3></div><span class="muted">${LANG(j).src} source</span></div>
    <p class="muted">Set the general options on the right, then select your languages. Nothing starts until you click Create.</p>
    <div class="dub-language-options">${Object.entries(DIRS).filter(([d]) => d.startsWith(src + "-")).map(([d, [, label]]) => { const ready = (j.publish_languages || []).find(t => t.direction === d)?.ready;
      return `<label class="dub-language-choice"><input type="checkbox" class="dub-language" value="${d}" ${selected.includes(d) ? "checked" : ""} ${running ? "disabled" : ""}><span><b>${label}</b><small>${ready ? "Video exists · creates a new version" : "Create a new dub"}</small></span></label>`; }).join("")}</div>
    <p id="dubSelectionIssue" class="selection-issue" role="status" hidden></p><div class="selection-actions"><button class="btn primary lg" id="createSelectedDubs" ${running || !selected.length ? "disabled" : ""}>Create selected dubs</button><span class="muted" id="dubSelectionSummary">${selected.length} selected · same settings for every language</span></div></section>`;
}
function refreshDubSelection() {
  const button = $("#createSelectedDubs"); if (!button || !state.job) return;
  const selected = selectedDubLanguages(), problem = selectedEngineProblem();
  const running = state.job.task && ["running", "queued"].includes(state.job.task.state);
  button.disabled = !!running || !selected.length || !!problem;
  const issue = $("#dubSelectionIssue"); issue.hidden = !problem; issue.textContent = problem;
  $("#dubSelectionSummary").textContent = `${selected.length} selected · same settings for every language`;
}
const dubSelectionSaves = new Map();
function saveDubSelection(j) {
  const draft = dubSelectionSaves.get(j.id) || { version: 0, savedVersion: 0, pending: null };
  draft.version++; dubSelectionSaves.set(j.id, draft); clearTimeout(draft.timer);
  draft.timer = setTimeout(() => flushDubSelection(j), 300);
}
async function flushDubSelection(j = state.job) {
  if (!j) return true;
  const draft = dubSelectionSaves.get(j.id); if (!draft) return true;
  clearTimeout(draft.timer); if (draft.pending) return draft.pending;
  if (draft.savedVersion >= draft.version) return true;
  draft.pending = (async () => {
    try {
      while (draft.savedVersion < draft.version) {
        const version = draft.version, languages = [...selectedDubLanguages(j)];
        await api(`/api/jobs/${enc(j.id)}/languages`, { method: "PUT", json: { languages }, keepalive: true });
        j.selected_languages = languages; draft.savedVersion = version;
      }
      return true;
    } catch (error) { toast("Could not save selected languages: " + error.message, true); return false; }
  })().finally(() => { draft.pending = null; });
  return draft.pending;
}
async function createSelectedDubs() {
  const j = state.job, button = $("#createSelectedDubs"); if (!j || button?.disabled) return;
  await flushEdits();
  if (!(await flushShareEdits(j)) || !(await flushDubSelection(j))) return;
  await loadRunOptions();
  const languages = [...selectedDubLanguages(j)], issue = selectedEngineProblem(j);
  if (!languages.length || issue) { refreshDubSelection(); if (issue) toast(issue, true); return; }
  button.disabled = true; button.textContent = "Starting selected dubs…";
  clearTimeout(panelSaveTimer);
  const config = JSON.parse(JSON.stringify(runCfg()));
  const task = await act(() => api(`/api/jobs/${enc(j.id)}/dub-languages`, { method: "POST", json: { languages, config } }));
  if (state.jobId !== j.id) return;
  if (task) { state.job.task = task; state.logOpen = false; await openJob(j.id, false); schedulePoll(); loadJobs(); }
  else { button.textContent = "Create selected dubs"; refreshDubSelection(); }
}
function workflowHtml(j) {
  const active = ["source", "language", "output"].includes(state.tab) ? state.tab : "review";
  const steps = [["source", "Source", !!j.source], ["language", "Language", !!j.direction],
    ["review", "Review", !!j.units.length], ["output", "Output", j.outputs.some(o => o.name.endsWith(".mp4"))]];
  return `<nav class="workflow" aria-label="Dubbing workflow">${steps.map(([key, label, done], i) =>
    `<button type="button" data-workflow="${key}" class="${active === key ? "on" : ""} ${done ? "done" : ""}" ${active === key ? 'aria-current="step"' : ""} ${["review", "output"].includes(key) && !j.units.length ? "disabled" : ""}><span>${done && active !== key ? "✓" : i + 1}</span>${label}</button>`).join("")}</nav>`;
}
function renderSource() {
  const j = state.job, running = j.task && ["running", "queued"].includes(j.task.state);
  $("#tabBody").innerHTML = `<section class="card source-workspace">
    <div>${j.source ? `<video src="${esc(j.source)}" controls preload="metadata" playsinline></video>` : `<div class="source-wait"><span class="spin"></span><p>Source preview appears after the video downloads.</p></div>`}</div>
    <div><span class="eyebrow">Original video</span><h3>${j.source ? "Your source is ready" : "Video link added"}</h3>
      <p class="muted">This source is shared by every language in the project. Choose the general options on the right and the languages below.</p>
      <div class="source-facts"><span>${LANG(j).src} → <b>${LANG(j).tgt}</b></span>${j.duration ? `<span>${fmtDur(j.duration)}</span>` : ""}</div>
      ${j.source_url ? `<p class="source-link"><a href="${esc(j.source_url)}" target="_blank" rel="noopener noreferrer">Open source link ↗</a></p>` : ""}
      ${j.units.length ? `<button class="btn primary" data-workflow="review">Review this dub →</button>` : ""}
      ${j.caption_box ? `<p class="hint muted">Existing captions detected. Subtitle cover can be adjusted in Output.</p>` : ""}
      ${transcriptSourceHtml(j, running)}
    </div></section>${languageSelectionHtml(j, running)}`;
  $$("input[name=tsrc]").forEach(r => r.onchange = async () => {
    const d = await act(() => api(`/api/jobs/${enc(j.id)}`, { method: "PATCH", json: { transcript_source: r.value } }));
    if (d) { j.transcript_source = d.transcript_source; if (j.units.length) toast("Used the next time this video is transcribed (re-run from Transcribe)."); }
  });
  const dc = $("#detectCaps"); if (dc) dc.onclick = async () => {
    dc.disabled = true; dc.textContent = "Checking…";
    const d = await act(() => api(`/api/jobs/${enc(j.id)}/captions`, { method: "POST" }));
    if (d && state.jobId === j.id) { state.job.caption_tracks = d.caption_tracks; renderSource(); }
    else { dc.disabled = false; dc.textContent = "Check the video's captions"; }
  };
}
// Where the transcript comes from: the local recogniser, or the video's own captions (uploaded by the creator, or
// the platform's automatic ones), as found when the video was downloaded.
function transcriptSourceHtml(j, running) {
  if (!j.source_url) return "";
  const t = j.caption_tracks, cur = j.transcript_source || "model";
  if (!t) return `<div class="transcript-src"><b>Transcript</b>
    <p class="hint muted">${running && !j.source ? "The video's captions are checked once it downloads." : "This video hasn't been checked for captions yet."}</p>
    ${running && !j.source ? "" : `<button class="btn sm" id="detectCaps">Check the video's captions</button>`}</div>`;
  const opt = (v, title, desc, ok = true) => `<label class="check ${ok ? "" : "muted"}"><input type="radio" name="tsrc" value="${v}" ${cur === v && ok ? "checked" : ""} ${ok && !running ? "" : "disabled"}>
    <div><b>${title}</b><span>${desc}</span></div></label>`;
  const found = [t.creator && "the creator's", t.auto && "auto-generated"].filter(Boolean);
  return `<div class="transcript-src"><b>Transcript</b>
    <p class="hint muted">${found.length ? `This video has ${found.join(" and ")} captions.` : "This video has no captions in its language."}</p>
    ${opt("model", `Local models (${esc(asrName(runCfg().whisper_model))})`, "Transcribe the audio here, with the recogniser chosen in Settings.")}
    ${opt("creator", "Creator's captions", t.creator ? "Captions the uploader added. Usually the most accurate." : "None on this video.", !!t.creator)}
    ${opt("auto", "Auto-generated captions", t.auto ? "The platform's own speech recognition, with word timings." : "None on this video.", !!t.auto)}
  </div>`;
}
function renderLanguages() {
  const j = state.job, running = j.task && ["running", "queued"].includes(j.task.state);
  $("#tabBody").innerHTML = `<section class="card language-workspace"><span class="eyebrow">One source, separate dubs</span>
    <h3>Your language tracks</h3><p class="muted">Open an existing track to review it. Select new dubs below when you are ready to create them.</p>
    ${j.units.length ? langTabsHtml(j, running) : ""}
    ${(j.publish_languages || []).length ? `<div class="language-readiness">${j.publish_languages.map(track => `<div><b>${esc(track.label || DIRS[track.direction]?.[1] || track.language)}</b><span class="chip ${track.ready ? "ok" : ""}">${track.ready ? "Video ready" : "Not finished"}</span></div>`).join("")}</div>` : ""}
    <div class="language-current"><b>${LANG(j).tgt}</b><span>${j.outputs.some(o => o.name.endsWith(".mp4")) ? "Video ready to review and publish" : j.units.some(u => (u.en || "").trim()) ? "Translation ready to review" : "Ready to create"}</span>
      ${j.units.length ? `<button class="btn" data-workflow="${j.outputs.some(o => o.name.endsWith(".mp4")) ? "output" : "review"}">Open ${LANG(j).tgt} →</button>` : ""}</div>
    </section>${languageSelectionHtml(j, running)}`;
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
        <div class="meta"><span>${LANG(j).src} → <b>${LANG(j).tgt}</b></span><span>${fmtDur(j.duration)}</span>${stageChip(j)}
          <button class="text-button" data-workflow="language">Manage languages</button></div>
      </div>
      <div class="actions">
        <button class="btn mobile-settings" id="showProjectOptions">Settings &amp; re-run</button>
        <details class="more"><summary class="btn" title="More">⋯</summary><div class="menu">
          <button id="delBtn" class="danger" ${running ? "disabled" : ""}>Delete this dub<span>Removes the video, every run, lines and outputs.</span></button>
        </div></details>
      </div>
    </div>
    ${workflowHtml(j)}
    <div id="progress"></div>
    ${STEP_KEYS.includes(state.tab) && j.units.length ? stepTabsHtml(j) : ""}
    <div id="tabBody"></div>
  </div><aside class="runpanel" id="runpanel" tabindex="-1" aria-label="Shared dubbing settings"></aside></div>`;
  renderProgress();
  if (state.tab === "source" || !j.units.length && state.tab !== "language") renderSource();
  else if (state.tab === "language") renderLanguages();
  else (state.tab === "output" ? renderOutput : renderStep)();
  renderRunPanel();
  $("#showProjectOptions").onclick = () => { $("#runpanel").scrollIntoView({ behavior: "smooth", block: "start" }); $("#runpanel").focus({ preventScroll: true }); };
  $$("[data-workflow]").forEach(b => b.onclick = async () => {
    await flushEdits();
    if (!(await flushShareEdits())) return;
    state.tab = b.dataset.workflow === "review" ? (j.units.some(u => (u.en || "").trim()) ? "translate" : "transcribe") : b.dataset.workflow;
    renderJob();
  });
  $$(".steptabs button").forEach(b => b.onclick = async () => { await flushEdits(); if (!(await flushShareEdits())) return; state.tab = b.dataset.tab; renderJob(); });
  const redo = async ask => {
    if (ask && !confirm("Transcribe and translate this video again with the current settings? Your edits to the lines will be replaced.")) return;
    await act(() => api(`/api/jobs/${enc(j.id)}/prepare`, { method: "POST" })); openJob(j.id, false); loadJobs();
  };
  const openLang = async (d, view) => {
    await flushEdits();
    if (!(await flushShareEdits())) return;
    const r = await act(() => api(`/api/jobs/${enc(j.id)}/direction`, { method: "PUT", json: { direction: d } }));
    if (!r) return;
    if (view === "output") state.tab = "output";
    await openJob(j.id, false); loadJobs();
  };
  $$(".langtab").forEach(b => b.onclick = () => b.dataset.dir !== j.direction && openLang(b.dataset.dir, b.dataset.view));
  $$(".dub-language").forEach(input => input.onchange = () => { dubSelections.set(j.id, $$(".dub-language:checked").map(el => el.value)); saveDubSelection(j); refreshDubSelection(); renderRunPanel(); });
  const create = $("#createSelectedDubs"); if (create) create.onclick = createSelectedDubs;
  refreshDubSelection();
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
const EXPRESSIVE = ["higgs", "indextts", "chatterbox", "breeze", "omnivoice", "fish"];
const STEP_KEYS = ["transcribe", "proofread", "translate", "voice"];
const ENGINE_LABELS = { higgs: "Higgs Audio 3 · most natural (default)", indextts: "IndexTTS 2.5 · follows original", chatterbox: "Chatterbox · expressive", breeze: "Breeze TTS 2 · directed", omnivoice: "OmniVoice · VoiceStudio's engine", fish: "Fish Audio · paid API, directed" };
const RUN_KINDS = [
  ["transcribe", "🎙 Re-transcribe", "New transcript and speakers only; nothing is sent to Gemini"],
  ["full", "↻ Redo everything", "New transcript, speakers, translation and voices"],
  ["translate", "↻ Re-translate + voice", "Keeps the Arabic; new English and voices"],
  ["voice", "▶ Re-voice", "Keeps all text; new voices and mix"],
  ["render", "⟳ Re-render", "Keeps the voices; new subtitles and audio mix"],
];
async function loadRunOptions(force) {
  if (!state.runOpts || force) { try { state.runOpts = await api("/api/run-options"); } catch (e) { toast(e.message, true); } }
  if (!state.runPresets || force) { try { state.runPresets = (await api("/api/presets")).presets || []; } catch { state.runPresets = []; } }
  return state.runOpts;
}
function runCfg() {
  // One project preset shared by every language. Opening a language or old run must not replace it.
  const j = state.job;
  if (state.panelCfgJob !== j.id || !state.panelCfg) {
    const base = state.runOpts?.defaults || {};
    const saved = j.panel_config || state.runOpts?.last_panel || {};
    state.panelCfg = JSON.parse(JSON.stringify({ ...base, ...saved }));
    state.panelCfgJob = j.id;
  }
  // Keep the object identity used by Output controls while defaults load asynchronously.
  for (const [key, value] of Object.entries(state.runOpts?.defaults || {})) if (!(key in state.panelCfg)) state.panelCfg[key] = JSON.parse(JSON.stringify(value));
  for (const key of ["ar", "fr", "es", "ur", "pt", "de", "zh", "bs"]) delete state.panelCfg[`${key}_voice_engine`];
  for (const voice of Object.values(state.panelCfg.voices || {})) delete voice.lang;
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
  const jobId = state.jobId, rerun = state.tab === "output" && !!$("#rerunLanguageChoices");
  const languages = rerun ? [...selectedRerunLanguages()] : null;
  if (rerun && !languages.length) { refreshRerunSelection(); return; }
  await flushEdits();
  if (!(await flushShareEdits()) || !(await flushDubSelection())) return;
  await loadRunOptions();
  clearTimeout(panelSaveTimer);
  const cfg = extra ? { ...runCfg(), ...extra } : runCfg();     // extra: for this run only, not saved
  if (state.jobId !== jobId) return;
  const json = { kind, config: cfg, through: through || null };
  if (rerun) json.languages = languages;
  const t = await act(() => api(`/api/jobs/${enc(jobId)}/${rerun ? "rerun-languages" : "runs"}`, { method: "POST", json }));
  if (state.jobId !== jobId) return;
  if (t) { state.job.task = t; state.logOpen = false; await openJob(state.jobId, false); schedulePoll(); loadJobs(); }
}
const opt = (v, l, cur) => `<option value="${esc(v)}" ${String(v) === String(cur) ? "selected" : ""}>${esc(l)}</option>`;
async function renderRunPanel() {
  const el = $("#runpanel"); if (!el || !state.job) return;
  const o = await loadRunOptions(); if (!o || !state.job || !$("#runpanel")) return;
  const j = state.job, c = runCfg();
  syncOutputControls(c);
  refreshDubSelection();
  const running = j.task && ["running", "queued"].includes(j.task.state);
  const llms = [...new Set([...(o.llm || []), c.llm_model].filter(Boolean))];
  const allowedEngines = sharedVoiceEngines(state.tab === "output" ? selectedRerunLanguages(j) : selectedDubLanguages(j));
  const speakers = Object.keys(c.voices || {}).slice(0, 1);    // one voice setting for every detected speaker
  const mainModels = llms.filter(m => m === c.llm_model || /^(gemini-(pro|flash)-latest|claude-(sonnet|opus|haiku)-5-5)$/.test(m) || (!m.startsWith("gemini") && /aya|gemma|llama|qwen|command-r|swift/i.test(m)));
  const shownModels = state.allModels ? llms : mainModels;
  // Defaults handle the whole run; reveal only the current stage's controls on demand.
  const step = !j.units.length ? "all" : state.tab === "source" ? "transcribe" : state.tab === "language" ? "translate" : STEP_KEYS.includes(state.tab) ? state.tab : "output";
  const si = STEP_KEYS.indexOf(step);
  const runBtn = (k, label, hint, primary, through) => `<button class="btn ${primary ? "primary" : ""}" data-run="${k}" ${through ? `data-through="${through}"` : ""} ${running || (!j.units.length && !["full", "transcribe"].includes(k)) ? "disabled" : ""} title="${esc(hint)}">${label}<span>${esc(hint)}</span></button>`;
  const modelSel = (key, cur, extra = "") => `<select data-c="${key}">${extra}${(state.allModels ? llms : mainModels).concat(cur && !mainModels.includes(cur) && !state.allModels ? [cur] : []).map(m => opt(m, m, cur)).join("")}</select>`;
  const allBox = `<label class="ck" title="Also list coding models and every Gemini version"><input type="checkbox" class="allModels" ${state.allModels ? "checked" : ""}>Show all models</label>`;
  const voiceRows = speakers.map(sp => {
      const v = c.voices[sp]; return `<div class="rp-voice" data-sp="${esc(sp)}"><b title="S1, S2, S3… as detected: each in their own voice">All speakers</b>
        <select class="v-eng" aria-label="Voice engine for every speaker">${[...new Set([...(o.tts_engines || EXPRESSIVE), v.engine].filter(Boolean))].map(e => `<option value="${esc(e)}" ${e === v.engine ? "selected" : ""} ${allowedEngines.includes(e) ? "" : "disabled"}>${esc((ENGINE_LABELS[e] || e).split(" · ")[0])}${allowedEngines.includes(e) ? "" : " · unavailable for selection"}</option>`).join("")}</select>
        <select class="v-voice" title="Whose voice it uses">${opt("clone", "Speaker's own voice", v.voice)}${opt("anchor", "Speaker voice, neutral accent", v.voice)}${opt("clone_neutral", "Speaker voice, converted after", v.voice)}${o.voices.map(x => opt(x.id, x.label, v.voice)).join("")}</select>
        <input class="v-speed" type="number" min="0.7" max="1.4" step="0.05" value="${v.speed ?? 1}" title="Speed">
        <button class="btn sm ghost v-play" title="Hear this voice">▶</button></div>`; }).join("");
  const voiceDetails = speakers.map(sp => { const v = c.voices[sp]; return `${v.voice === "clone_neutral" || v.voice === "anchor" ? `<div class="rp-row rp-base" data-sp="${esc(sp)}"><label title="Whose clear English pronunciation is used; the speaker's own timbre is put on top">Base voice<select class="v-base">${o.voices.map(x => opt(x.id, x.label, v.base_voice || "bm_lewis")).join("")}</select></label>
          ${v.voice === "anchor" ? `<label class="ck" title="Also convert each finished line to the speaker's clean voice: closer to the speaker, slightly less natural"><input class="v-finalvc" type="checkbox" ${v.final_vc ? "checked" : ""}>Closer to the speaker</label>` : ""}</div>` : ""}
        ${EXPRESSIVE.includes(v.engine) ? `<div class="rp-row rp-emo" data-sp="${esc(sp)}">${!["higgs", "breeze", "omnivoice", "fish"].includes(v.engine) ? `<label title="${v.engine === "indextts" ? "How strongly the dub copies the delivery of the original Arabic line" : "0 calm · 0.5 natural · 1 very dramatic"}">Emotion<input class="v-emo" type="number" min="0" max="1" step="0.1" value="${v.emotion ?? 0.6}"></label>` : ""}
          ${v.engine === "indextts" ? `<label class="ck" title="Each English line copies the urgency or softness of the sheikh's original line"><input class="v-emo-orig" type="checkbox" ${v.emotion_from_original !== false ? "checked" : ""}>Follow the original's delivery</label>` : ""}
          ${v.voice === "clone" ? `<label class="ck" title="On (the default): each line is cloned from that line's own Arabic audio and its Arabic words, so the English carries that moment's crying, shouting, calm or joy. Off: every line uses the speaker's usual voice sample."><input class="v-follow-line" type="checkbox" ${v.follow_line !== false ? "checked" : ""}>Follow each line's emotion</label>` : ""}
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
        <label title="Nemotron: NVIDIA Nemotron 3 Diarization hears who speaks when, even quick back-and-forth. Voice fingerprints: the older detector (short voice windows grouped by likeness).">By<select data-c="speaker_detector">${opt("nemotron", "Nemotron 3", c.speaker_detector || "nemotron")}${opt("voice", "Voice fingerprints", c.speaker_detector || "nemotron")}</select></label>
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
      <label class="ck" title="MOSS-Audio listens to each line of the original and writes how it was delivered. Breeze voices follow it."><input type="checkbox" data-c="tone_from_audio" ${c.tone_from_audio !== false ? "checked" : ""}>Hear the tone from the audio</label>
      <div class="faint" style="font-size:11.5px">Its prompt is in Settings → Translation.</div></div>`,
    voice: `<div class="rp-sec"><h4>Speaker voices</h4>${voiceRows}${voiceDetails}
      <label class="ck"><input type="checkbox" data-c="clean_reference" ${c.clean_reference ? "checked" : ""}>Clean the speaker's voice sample</label>
      <div class="faint" style="font-size:11.5px">One setting for every speaker the detection finds (S1, S2, S3…), each cloned from their own voice, in every selected language. Urdu requires Higgs 3.</div></div>
      <div class="rp-sec"><h4>Recitation and dhikr</h4>
      <label class="ck" title="On: Quran recitation, duas and dhikr play in the speaker's own Arabic voice, cut from the original. Off: recitation is dubbed into each selected target language. The subtitles show the meaning either way."><input type="checkbox" data-c="keep_dhikr" ${c.keep_dhikr !== false ? "checked" : ""}>Recitation in the speaker's own voice</label>
      <div class="faint" style="font-size:11.5px">Untick to dub everything into the selected target languages.</div></div>
      <div class="rp-sec"><h4>Fitting the timing</h4>
      <div class="rp-row"><label title="A line too long for its time is voiced again with the engine speaking faster, up to this much">Natural speed-up<input type="number" min="1" max="1.6" step="0.05" data-c="max_natural_speed" value="${c.max_natural_speed ?? 1.3}"></label>
        <label title="What is still too long is sped up on the track (pitch kept), up to this much">Max speed-up<input type="number" min="1" max="1.5" step="0.05" data-c="max_speedup" value="${c.max_speedup}"></label></div>
      <div class="rp-row"><label class="ck" title="Cut pauses inside each dubbed line to no longer than the speaker's own"><input type="checkbox" data-c="squeeze_pauses" ${c.squeeze_pauses ? "checked" : ""}>Shorten long pauses</label>
        <label class="ck" title="Voice a too-long line again, faster (up to Natural speed-up)"><input type="checkbox" data-c="fast_retake" ${c.fast_retake ? "checked" : ""}>Faster re-take</label></div>
      <label class="ck" title="Each take is checked before it's used: right language, no words left out, no whine or whisper, sounds like the speaker. A take that fails is voiced again (up to 3 times). Off: the first take is used as it comes (faster, cheaper on paid voices, but nothing catches a bad take)."><input type="checkbox" data-c="check_takes" ${c.check_takes !== false ? "checked" : ""}>Check each take</label>
      <div class="rp-row"><label class="ck" title="On: the video slows down around the English, so lines keep their natural length. Off: when a run translates, a line too long or too short for the speaker's time is rewritten by the translator and voiced again. Re-voice never rewrites text."><input type="checkbox" data-c="video_flex" ${c.video_flex ? "checked" : ""}>Stretch video to fit</label><label>Maximum stretch<input type="number" min="1" max="3" step="0.05" data-c="max_video_stretch" value="${c.max_video_stretch ?? 1.5}"></label></div>
</div>
      <div class="rp-sec"><h4>Audio</h4>
      <label>Original audio under the dub <output>${c.original_audio_db} dB</output><input type="range" min="-60" max="0" data-c="original_audio_db" value="${c.original_audio_db}"></label>
      <div class="rp-row"><label class="ck" title="Music and room sound go back under the dub"><input type="checkbox" data-c="keep_background" ${c.keep_background !== false ? "checked" : ""}>Put the background back</label>
        <label title="0 = as loud as in the original">Background dB<input type="number" min="-30" max="6" step="1" data-c="background_db" value="${c.background_db ?? 0}"></label></div>
      <label class="ck"><input type="checkbox" data-c="fill_gaps" ${c.fill_gaps !== false ? "checked" : ""}>Keep original audio between lines</label></div>`,
    output: `<div class="rp-sec"><h4>Video and subtitles</h4>
      <label class="ck"><input type="checkbox" data-c="burn_subtitles" ${c.burn_subtitles ? "checked" : ""}>Burn subtitles into video</label>
      <label>Subtitle languages<select data-c="subtitle_languages">${[["both", "Source + dubbed language"], ["en", "Dubbed language only"], ["ar", "Source language only"], ["none", "None"]].map(([value, label]) => opt(value, label, c.subtitle_languages)).join("")}</select></label>
      <label>Subtitle style<select data-c="subtitle_style">${[["deendub", "DeenDub"], ["classic", "Classic"]].map(([value, label]) => opt(value, label, c.subtitle_style || "deendub")).join("")}</select></label>
      <label>Caption size<input type="number" min="0.3" max="2" step="0.05" data-c="caption_scale" value="${c.caption_scale ?? 1}"></label>
      <label class="ck"><input type="checkbox" data-c="deendub_logo" ${c.deendub_logo !== false ? "checked" : ""}>DeenDub watermark</label></div>`,
  };
  const names = { transcribe: "Transcribe", proofread: "Proofread", translate: "Translate", voice: "Dub" };
  const actionNames = { transcribe: "Transcribe source", proofread: "Proofread source",
    translate: `Translate to ${LANG(j).tgt}`, voice: `Create ${LANG(j).tgt} video` };
  const go = step === "all" ? `<div class="rp-go">${runBtn("full", `▶ Create ${LANG(j).tgt} dub`, "Transcribe, translate and create the video", true)}
      ${runBtn("transcribe", "Transcribe first", "Stop at the transcript so you can check it")}</div>`
    : step === "output" ? `<div class="rp-go">${runBtn("full", "Re-run selected", "Create new versions of the checked languages", true)}
      ${runBtn("voice", "Re-voice selected", "Keep the text and create new voices")}
      ${runBtn("render", "Re-render selected", "Keep voices and update subtitles and mix")}
      <button class="btn" data-run="voice" data-keep-dhikr="false" ${running ? "disabled" : ""}>Re-run selected, no recitation<span>Dub recitation and dhikr too in the checked languages</span></button></div>
      <div class="rp-range"><div class="rp-row"><label>From<select id="rerunFrom">${STEP_KEYS.map(k => opt(k, names[k], "translate")).join("")}</select></label><label>Through<select id="rerunThrough">${STEP_KEYS.map(k => opt(k, names[k], "voice")).join("")}</select></label></div><button class="btn" id="rerunRange" ${running ? "disabled" : ""}>Run stages for selected languages</button></div>`
    : state.tab === "language" ? `<div class="rp-go">${runBtn("translate", `Create ${LANG(j).tgt} video`, "Translate, voice and render this language", true, "voice")}
      ${runBtn("translate", `Translate to ${LANG(j).tgt}`, "Stop at the translation so you can review it")}</div>`
    : `<div class="rp-go">${runBtn(step, actionNames[step], step === "voice" ? "Voices, mix and the finished video" : "Then stop so you can check it", true)}
      ${step !== "voice" && j.units.length ? (j.steps || {})[step]
        // this stage has run and been reviewed: keep its text (and the edits made to it) and go on from the next stage
        ? runBtn(STEP_KEYS[STEP_KEYS.indexOf(step) + 1], "Continue to finished video", "Keep this stage as it is, with your edits, and create the dubbed video", false, "voice")
        : runBtn(step, "Continue to finished video", "Complete this stage and create the dubbed video", false, "voice") : ""}</div>`;
  const settings = ["transcribe", "proofread", "translate", "voice", "output"].map(k => `<section class="general-settings-group"><h3>${({ transcribe: "Source audio", proofread: "Proofreading", translate: "Translation", voice: "Voice & timing", output: "Finished video" })[k]}</h3>${sections[k]}</section>`).join("");
  el.innerHTML = `<div class="rp-head"><h3>General settings</h3><p class="muted">One project preset for every selected language. Changes save automatically.</p></div>
    <div class="rp-sec preset-picker"><label>Apply a preset<select id="projectPreset" ${running ? "disabled" : ""}><option value="">Current project choices</option>${(state.runPresets || []).map(p => opt(p.id, p.label, "")).join("")}</select></label></div>
    ${STEP_KEYS.includes(state.tab) ? go : ""}
    ${step === "output" ? `<section class="general-settings-group rerun-options">${rerunLanguagesHtml(j, running)}${go}</section>` : ""}
    <fieldset class="shared-settings" ${running ? "disabled" : ""}>${settings}</fieldset>
    <details class="rp-hist" ${state.rpHist ? "open" : ""}><summary>History <span class="faint">${j.runs?.length || 0} run(s)</span></summary>
      ${j.runs?.length > 1 ? `<button class="btn sm" id="cmpBtn" title="Tick two runs, then compare them side by side">⇆ Compare ticked</button>` : ""}
      ${(j.runs || []).filter(r => (r.direction || (j.direction.startsWith("en") ? "en-ar" : "ar-en")) === j.direction).map(r => runCardHtml(r, j)).join("") || `<p class="muted">No runs yet in ${LANG(j).tgt}.</p>`}</details>`;
  $$(".allModels", el).forEach(am => am.onchange = () => { state.allModels = am.checked; renderRunPanel(); });
  $$(".rerun-language", el).forEach(input => input.onchange = () => {
    rerunSelections.set(j.id, { languages: $$(".rerun-language:checked", el).map(box => box.value), touched: true });
    refreshRerunSelection();
  });
  refreshRerunSelection();
  refreshAddedLanguages();
  const preset = $("#projectPreset", el); if (preset) preset.onchange = () => {
    const p = state.runPresets.find(item => item.id === preset.value); if (!p) return;
    for (const [key, value] of Object.entries(p.values || {})) if (key in c) c[key] = value;
    savePanel(); refreshDubSelection(); syncOutputControls(c); renderRunPanel(); toast(`Applied ${p.label} to this project's shared settings.`);
  };
  const hd = $(".rp-hist", el); if (hd) hd.ontoggle = () => { state.rpHist = hd.open; };
  // form -> state
  $$("[data-c]", el).forEach(inp => {
    const k = inp.dataset.c;
    inp.addEventListener(inp.type === "range" ? "input" : "change", () => {
      c[k] = inp.type === "checkbox" ? inp.checked : k === "temperature" && inp.value === "" ? null : inp.type === "number" || inp.type === "range" ? +inp.value : inp.value;
      const out = inp.parentElement.querySelector("output"); if (out) out.textContent = inp.value + " dB";
      $$(`[data-c="${k}"]`, el).forEach(o => { if (o !== inp) { if (o.type === "checkbox") o.checked = inp.checked; else o.value = inp.value; } });   // the same choice shown twice
      savePanel();
      refreshDubSelection();
      refreshRerunSelection();
      refreshAddedLanguages();
      syncOutputControls(c);
    });
  });
  $$(".rp-voice", el).forEach(row => {
    const sp = row.dataset.sp, v = c.voices[sp];
    $(".v-eng", row).onchange = e => {
      v.engine = e.target.value;
      savePanel(); refreshDubSelection(); renderRunPanel();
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
  $$("[data-run]", el).forEach(b => b.onclick = () => b.dataset.keepDhikr === "false"
    ? startRun("voice", null, { keep_dhikr: false }) : startRun(b.dataset.run, b.dataset.through));
  const range = $("#rerunRange", el); if (range) range.onclick = () => {
    const from = $("#rerunFrom").value, through = $("#rerunThrough").value;
    if (STEP_KEYS.indexOf(through) < STEP_KEYS.indexOf(from)) return toast("Choose an end stage at or after the starting stage.", true);
    startRun(from, through);
  };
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
    <div class="rc-meta faint">${ago(r.created)}${r.lines ? ` · ${r.lines} lines` : ""}${r.timings?.total_s ? ` · took ${dur(r.timings.total_s)}` : ""}${r.note ? ` · ${esc(r.note)}` : ""}</div>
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
const shortModel = m => String(m || "").startsWith("captions:") ? asrName(m) : String(m || "").replace(/^(cohere|nemo|seamless|audar|voxtral):.*$/, (x, k) => ({ cohere: "Cohere", nemo: "EgypTalk", seamless: "Seamless", audar: "Audar", voxtral: "Voxtral" })[k]).split("/").pop();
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
  if (!j.units.length) return "source";
  const info = stepInfo(j);
  if (info.voice.done && !info.voice.stale) return "output";
  return [...STEP_KEYS].reverse().find(k => info[k].done) || "transcribe";
}
function stepTabsHtml(j) {
  const info = stepInfo(j);
  return `<div class="steptabs">${STEP_KEYS.map((k, i) => { const x = info[k];
    return `<button data-tab="${k}" class="${state.tab === k ? "on" : ""} ${x.stale ? "stale" : x.done ? "done" : ""}" title="${esc(x.model)}">
      <span class="n">${x.done && !x.stale ? "✓" : "•"}</span><b>${STEP_NAMES[k]}</b>
      <small>${x.stale ? "out of date: an earlier step changed" : x.done ? esc(shortModel(x.model) || "done") : "not run yet"}</small></button>`; }).join("")}
    </div>`;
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
    body = `<div class="lbody"><div><label>Before · transcript</label><div class="artext" dir="${LANG().sd}">${b}</div></div>
      <div><label>After · proofread</label><div class="artext" dir="${LANG().sd}">${a}</div>
        <details class="edit"><summary>✎ Edit</summary><textarea class="${LANG().sd === "rtl" ? "ar" : ""}" dir="${LANG().sd}" data-k="ar" rows="2">${esc(u.ar)}</textarea></details></div></div>
      ${u.proof_note ? `<div class="alt"><span class="lbl">Model's note</span><span style="flex:1" dir="auto">${esc(u.proof_note)}</span></div>` : ""}`;
    tools = `${u.splittable ? `<button class="btn sm ghost" data-op="split">✂ Split</button>` : ""}<button class="btn sm ghost" data-op="merge">⤓ Merge with next</button>`;
  } else {
    const origBtn = `<button class="btn sm ghost" data-op="original" title="Play the original audio for this line instead of a dubbed voice (a sung poem, a clip, a nasheed), in every language. Re-dub to apply.">${u.use_original ? "🔊 Playing the original · use a voice" : "▶ Play the original here"}</button>`;
    body = `<div class="lbody"><div><label>Before · what the voice reads</label><div class="entext" dir="${LANG().td}">${esc(u.say || u.en || "")}</div></div>
      <div><label>After · voiced</label><div class="entext">${origBtn}${u.tts ? `<button class="btn sm" data-op="playdub">🔊 Play the dubbed line</button>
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
    <div>${!info.done ? `<div class="card notice">${{ transcribe: "The source has not been transcribed", proofread: "The source transcript has not been proofread", voice: `The ${LANG(j).tgt} voice has not been created` }[step] || "This stage has not run"} yet. Use the action above to continue.</div>` :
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
        ${j.units.some(u => u.warnings.some(w => /^(English|French|Spanish|Urdu|Portuguese|German|Chinese|Bosnian|Arabic) long/.test(w))) ? `<button class="btn sm" id="shortenAll">✂ Shorten all long lines</button>` : ""}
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
  else if (/^(English|French|Spanish|Urdu|Portuguese|German|Chinese|Bosnian|Arabic) long/.test(w)) fix = `<button class="btn sm" data-op="shorten">Shorten</button>`;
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
  if (id.startsWith("captions:")) return id === "captions:creator" ? "Creator's captions" : "Auto-generated captions";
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
      <button class="btn sm ghost" data-op="preview" title="Generate and play the ${LANG().tgt} voice">🗣 Preview voice</button>
    </div>
    <div class="lbody">
      <div><label>Before · ${LANG().src}</label><textarea class="${LANG().sd === "rtl" ? "ar" : ""}" dir="${LANG().sd}" data-k="ar" rows="2">${esc(u.ar)}</textarea></div>
      <div><label>After · ${LANG().tgt}</label><textarea class="${LANG().td === "rtl" ? "ar" : ""}" dir="${LANG().td}" data-k="en" rows="2">${esc(u.en)}</textarea></div>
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
  if (op === "original") {
    const j = await act(() => api(`/api/jobs/${enc(state.jobId)}/lines/${id}/original`, { method: "POST", json: { on: !u.use_original } }));
    if (j) { state.job = j; renderReview(); toast(u.use_original ? `Line ${id} goes back to a dubbed voice.` : `Line ${id} plays the original audio, in every language. Re-dub to apply.`); }
    return;
  }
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
  if (historyOpen) return;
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
  return `${speech}\n\n${shareCredit(j)}`;
}
const shareCredit = (j = state.job) => `Dubbed using deendub.com\n#deendub #${LANG(j).tgt.toLowerCase()} #${LANG(j).src.toLowerCase()}`;
const withoutShareCredit = (d, j) => { const text = (d || "").trim(), credit = shareCredit(j); return text.endsWith(credit) ? text.slice(0, -credit.length).trimEnd() : text; };
const shareDescription = (d, j = state.job) => `${withoutShareCredit(d, j)}\n\n${shareCredit(j)}`;
const shareDrafts = new Map();
const shareKey = j => `${j.id}:${j.direction}`;
function queueShareEdit(j) {
  const key = shareKey(j), draft = shareDrafts.get(key) || { job: j, version: 0, savedVersion: 0, pending: null };
  draft.title = $("#o_title").value.trim(); draft.description = withoutShareCredit($("#o_desc").value, j);
  draft.version++; j.share = { ...(j.share || {}), title: draft.title, description: draft.description };
  shareDrafts.set(key, draft); clearTimeout(draft.timer);
  if ($("#o_sharenote")) $("#o_sharenote").textContent = "Saving changes…";
  draft.timer = setTimeout(() => flushShareEdits(j), 500);
}
async function flushShareEdits(j = state.job) {
  if (!j) return true;
  const draft = shareDrafts.get(shareKey(j)); if (!draft) return true;
  clearTimeout(draft.timer);
  if (draft.pending) return draft.pending;
  if (draft.savedVersion >= draft.version) return true;
  draft.pending = (async () => {
    try {
      while (draft.savedVersion < draft.version) {
        const version = draft.version, payload = { direction: j.direction, title: draft.title, description: draft.description };
        await api(`/api/jobs/${enc(j.id)}/share-text`, { method: "PUT", json: payload, keepalive: true });
        draft.savedVersion = version;
      }
      if (state.job === j && $("#o_sharenote")) $("#o_sharenote").textContent = "Saved for this language.";
      return true;
    } catch (error) {
      if (state.job === j && $("#o_sharenote")) $("#o_sharenote").textContent = "Changes not saved. Try editing again before switching languages.";
      toast("Could not save publishing details: " + error.message, true); return false;
    }
  })().finally(() => { draft.pending = null; });
  return draft.pending;
}
let publishPollTimer;
const publishingStates = new Set(["queued", "validating", "uploading", "publishing"]);
function bindDeenDubPublisher(j, vid) {
  clearTimeout(publishPollTimer);
  const box = $("#o_publishbox"), button = $("#o_publish");
  if (!box || !button || !vid) return;
  const current = () => state.jobId === j.id && document.contains(box);
  const status = $("#o_publishstatus"), progress = $("#o_publishprogress"), link = $("#o_publishlink");
  const languageBox = $("#o_publishlanguages");
  let submitting = false, busy = false, latest = {}, choicesTouched = false, choiceKey = "";
  let available = j.publish_languages?.length ? j.publish_languages : [{ direction: j.direction, label: LANG(j).tgt, ready: true, path: vid.path }];
  const chosen = () => $$("input:checked", languageBox).map(input => input.value);
  const publicLink = value => {
    try { const url = new URL(value); return url.origin === "https://deendub.com" ? url.href : null; } catch { return null; }
  };
  function updateButton() {
    const selected = chosen();
    button.disabled = submitting || busy || !selected.length;
    button.textContent = busy ? "Publishing…" : latest.state === "error" ? "Retry selected languages" : selected.length > 1 ? `Publish ${selected.length} ready languages` : `Publish ${available.find(t => t.direction === selected[0])?.label || "to DeenDub"}`;
  }
  function paintLanguages(result = {}) {
    if (result.available_languages?.length) available = result.available_languages;
    const key = JSON.stringify(available.map(t => [t.direction, t.ready, t.path]));
    if (key !== choiceKey) {
      const selected = new Set(chosen());
      languageBox.innerHTML = available.map(t => `<label class="publish-language"><input type="checkbox" value="${esc(t.direction)}" ${t.ready && (!choicesTouched || selected.has(t.direction)) ? "checked" : ""} ${t.ready ? "" : "disabled"}><span><b>${esc(t.label || DIRS[t.direction]?.[1] || t.language)}</b><small data-language-status="${esc(t.direction)}">${t.ready ? "Ready to publish" : "No finished video yet"}</small></span><a data-language-link="${esc(t.direction)}" target="_blank" rel="noopener" hidden>View ↗</a></label>`).join("");
      choiceKey = key;
      $$("input", languageBox).forEach(input => input.onchange = () => { choicesTouched = true; updateButton(); });
    }
    for (const track of available) {
      const input = $$("input", languageBox).find(node => node.value === track.direction);
      if (input) input.disabled = busy || submitting || !track.ready;
      const resultTrack = (result.languages || []).find(item => item.direction === track.direction);
      const label = $$("[data-language-status]", languageBox).find(node => node.dataset.languageStatus === track.direction);
      if (label) label.textContent = resultTrack ? resultTrack.error || resultTrack.message || ({ published: "Published", error: "Needs retry", queued: "Waiting", uploading: "Uploading…", publishing: "Publishing…" }[resultTrack.state] || resultTrack.state) : track.ready ? "Ready to publish" : "No finished video yet";
      const anchor = $$("[data-language-link]", languageBox).find(node => node.dataset.languageLink === track.direction);
      const destination = publicLink(resultTrack?.url);
      if (anchor) { anchor.hidden = !destination; if (destination) anchor.href = destination; }
    }
    updateButton();
  }
  function paint(result) {
    if (!current()) return;
    latest = result;
    busy = publishingStates.has(result.state);
    paintLanguages(result);
    box.dataset.state = result.state;
    progress.hidden = !busy;
    progress.value = Math.max(0, Math.min(1, Number(result.progress) || 0));
    const matched = !result.path || result.path === vid.path;
    status.textContent = matched
      ? result.error || result.message || "Publish the finished video, title and description to your public library."
      : "Publish this output to your public library.";
    const failed = (result.languages || []).filter(track => track.state === "error");
    if (failed.length && !busy) status.textContent = `${(result.languages || []).filter(track => track.state === "published").length} published · ${failed.length} need retry. ${failed[0].error || failed[0].message || "Check the language status below."}`;
    const destination = publicLink(result.url);
    link.hidden = !destination || !matched;
    if (destination) link.href = destination;
    // Keep the clicked metadata after navigating away or reloading during an upload.
    if (matched && busy && !submitting) {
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
    try {
      const r = await api(`/api/jobs/${enc(j.id)}/publish-deendub`);
      if (r.configured === false) { box.hidden = true; return; }   // no DeenDub admin key on this PC: nothing to publish to
      paint(r);
    }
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
    if (!(await flushShareEdits(j)) || !current()) return;
    const title = $("#o_title").value.trim(), description = $("#o_desc").value.trim(), languages = chosen();
    if (!languages.length) return;
    if (languages.includes(j.direction) && !title) { toast("Add a title before publishing.", true); $("#o_title").focus(); return; }
    submitting = true; button.disabled = true; button.textContent = "Preparing…";
    paintLanguages(latest);
    $("#o_title").readOnly = true; $("#o_desc").readOnly = true;
    clearTimeout(publishPollTimer);
    try {
      const result = await api(`/api/jobs/${enc(j.id)}/publish-deendub`, {
        method: "POST", json: { path: vid.path, title, description, languages }
      });
      submitting = false; paint(result);
    } catch (e) {
      submitting = false;
      paint({ state: "error", error: e.message });
    }
  };
  paintLanguages();
  poll();
}
const outputControls = {
  burn_subtitles: "o_burn", subtitle_languages: "o_langs", subtitle_style: "o_style", caption_scale: "o_capsize",
  deendub_logo: "o_logo", original_audio_db: "o_bg", fill_gaps: "o_fillgaps", keep_background: "o_keepbg", background_db: "o_bgl", bed_nasheed: "o_bed", bed_db: "o_beddb", end_card: "o_endcard", pop_filter: "o_popfilter", enhance_voice: "o_enhance"
};
function syncOutputControls(config) {
  for (const [key, id] of Object.entries(outputControls)) {
    const input = $("#" + id); if (!input || document.activeElement === input) continue;
    if (input.type === "checkbox") input.checked = !!config[key];
    else input.value = key === "caption_scale" ? Math.round((config[key] ?? 1) * 100) : config[key];
  }
  if ($("#o_capsizev")) $("#o_capsizev").textContent = `${Math.round((config.caption_scale ?? 1) * 100)}%`;
  if ($("#o_bgv")) $("#o_bgv").textContent = `${config.original_audio_db} dB`;
  if ($("#o_bglv")) $("#o_bglv").textContent = `${config.background_db ?? 0} dB`;
  $("#o_langs")?.onchange?.();
}
const dur = s => s >= 3600 ? `${Math.floor(s / 3600)}h ${Math.round(s % 3600 / 60)}m` : s >= 60 ? `${Math.floor(s / 60)}m ${Math.floor(s % 60)}s` : `${Math.round(s)}s`;
// How long each step of a run took (saved on the run when it finishes; runs from before have none)
function timingsHtml(r) {
  const t = r?.timings;
  if (!t?.steps?.length) return "";
  return `<details class="card panel timings" open><summary><b>How long it took</b> <span class="faint">· ${dur(t.total_s)} in all · run #${r.id}</span></summary>
    <table>${t.steps.map(x => `<tr><td>${esc(x.label)}</td><td class="num">${dur(x.seconds)}</td></tr>`).join("")}
    <tr class="total"><td>Total</td><td class="num">${dur(t.total_s)}</td></tr></table></details>`;
}
function renderOutput() {
  const j = state.job, s = state.settings || {};
  const draft = shareDrafts.get(shareKey(j));
  if (draft) j.share = { ...(j.share || {}), title: draft.title, description: draft.description };
  const vid = j.outputs.find(o => o.name.endsWith(".mp4"));
  const pc = runCfg();       // the same settings as the Experiment panel: one place, not two
  const running = j.task && ["running", "queued"].includes(j.task.state);
  $("#tabBody").innerHTML = `<section class="output-language-switch"><div><span class="eyebrow">Play a finished version</span><h3>Output language</h3></div>${outputLanguagePickerHtml(j, running)}</section><div class="outgrid">
    <div>${j.short_of ? shortOfHtml(j) : ""}${vid ? `<video id="outVid" src="${esc(vid.url)}?v=${Date.now()}" controls playsinline></video>
        <div style="display:flex;gap:8px;margin-top:10px"><button class="btn sm" id="cmpOrig">Compare with original</button></div>
        ${timingsHtml((j.runs || []).find(r => r.id === j.active_run))}
        ${j.short_of ? "" : shortMakerHtml(j)}`
      : `<div class="card panel"><h3>No finished video yet</h3><p class="muted">Open Review, then Dub to create the video.</p></div>`}</div>
    <div class="output-sidebar">
      ${vid || shareCaption(j) ? `<div class="card panel publish-panel"><span class="eyebrow">${LANG(j).tgt} output</span><h3>Ready to share</h3><div class="form">
        ${vid?.full_path ? `<div class="field"><label>Video file</label><input type="text" id="o_path" value="${esc(vid.full_path)}" readonly spellcheck="false" onfocus="this.select()"><div class="file-actions"><button class="btn sm" data-copy="o_path">Copy path</button><button class="btn sm" id="o_reveal">Open folder</button></div></div>` : ""}
        <div class="field"><label>Title · ${LANG(j).tgt}</label><div style="display:flex;gap:8px">
          <input type="text" id="o_title" maxlength="140" dir="auto" value="${esc(j.share?.title || "")}" placeholder="${j.share ? "" : "Writing a title…"}">
          <button class="btn primary sm" data-copy="o_title">Copy</button></div></div>
        <div class="field"><label>Description · ${LANG(j).tgt}</label>
          <textarea id="o_desc" maxlength="10000" rows="4" dir="auto" spellcheck="false" placeholder="Writing a description…">${esc(j.share ? shareDescription(j.share.description) : "")}</textarea>
          <div style="display:flex;justify-content:flex-end;margin-top:6px"><button class="btn primary sm" data-copy="o_desc">Copy</button></div></div>
        <details><summary class="faint" style="cursor:pointer">Full transcript</summary>
          <div class="field" style="margin-top:8px"><textarea id="o_share" rows="7" dir="${LANG(j).td}" spellcheck="false">${esc(shareCaption(j))}</textarea>
          <div style="display:flex;justify-content:flex-end;margin-top:6px"><button class="btn sm" data-copy="o_share">Copy transcript</button></div></div></details>
        <div style="display:flex;gap:8px;align-items:center"><span class="hint" style="flex:1" id="o_sharenote">${j.share ? `Based on the ${LANG(j).tgt} translation. Edit before publishing.` : ""}</span>
          <button class="btn sm" id="o_rewrite">Write again</button></div>
        ${vid ? `<section class="publish-deendub" id="o_publishbox" aria-label="Publish to DeenDub">
          <div class="publish-languages" id="o_publishlanguages"></div>
          <p class="hint">Choose the finished languages to publish. Publishing again updates the same library video. Other languages use their own saved titles and descriptions.</p>
          <div class="publish-deendub-actions"><button class="btn primary" id="o_publish" type="button">
            Publish to DeenDub</button><a id="o_publishlink" class="btn" target="_blank" rel="noopener" hidden>View on DeenDub ↗</a></div>
          <progress id="o_publishprogress" max="1" value="0" aria-label="Publishing progress" hidden></progress>
          <p class="hint" id="o_publishstatus" role="status" aria-live="polite">Publish the finished video, title and description to your public library.</p>
        </section>` : ""}</div></div>` : ""}
      <details class="card studio-disclosure" id="outputOptions"><summary>Video appearance &amp; audio<span>Subtitles, logo, timing and mix</span></summary><div class="disclosure-body"><div class="form">
        <label class="check"><input type="checkbox" id="o_burn" ${pc.burn_subtitles ? "checked" : ""}><div><b>Burn subtitles into the video</b><span>Off: subtitles are separate tracks viewers can switch on.</span></div></label>
        <div class="field"><label>Subtitle style</label><select id="o_style">
          ${[["deendub", "deendub.com (dark box per line)"], ["classic", "Classic"]].map(([v, l]) => `<option value="${v}" ${(pc.subtitle_style || "deendub") === v ? "selected" : ""}>${l}</option>`).join("")}</select></div>
        <div class="field"><label>Caption size</label><div class="range"><input type="range" id="o_capsize" min="30" max="200" step="5" value="${Math.round((pc.caption_scale ?? 1) * 100)}"><output id="o_capsizev">${Math.round((pc.caption_scale ?? 1) * 100)}%</output></div>
          <div class="hint">100% is deendub.com's size. Bigger captions wrap sooner, so each one shows fewer words.</div></div>
        <label class="check"><input type="checkbox" id="o_logo" ${pc.deendub_logo !== false ? "checked" : ""}><div><b>deendub.com logo</b><span>Bottom-right, as on the site.</span></div></label>
        <div class="field"><label>Subtitle languages</label><select id="o_langs">
          ${[["both", `${LANG().src} + ${LANG().tgt}`], ["en", `${LANG().tgt} only (the dub)`], ["ar", `${LANG().src} only (the original)`], ["none", "None"]].map(([v, l]) => `<option value="${v}" ${pc.subtitle_languages === v ? "selected" : ""}>${l}</option>`).join("")}</select></div>
        <div class="field"><label>Original audio under the dub</label><div class="range"><input type="range" id="o_bg" min="-60" max="0" step="1" value="${pc.original_audio_db}"><output id="o_bgv">${pc.original_audio_db} dB</output></div>
          <div class="hint">The original ${LANG(j).src} voice under the dub. -60 = left out (just the dub and the background).</div></div>
        <label class="check"><input type="checkbox" id="o_fillgaps" ${pc.fill_gaps !== false ? "checked" : ""}><div><b>Original audio between lines</b><span>Where nobody is dubbed, the original plays as it was: an athan, a nasheed, a sound effect.</span></div></label>
        <label class="check"><input type="checkbox" id="o_keepbg" ${pc.keep_background !== false ? "checked" : ""}><div><b>Put the background back</b><span>Music and room sound separated from the voice, under the dub at their own level.</span></div></label>
        <div class="field"><label>Background level</label><div class="range"><input type="range" id="o_bgl" min="-30" max="6" step="1" value="${pc.background_db ?? 0}"><output id="o_bglv">${pc.background_db ?? 0} dB</output></div>
          <div class="hint">0 is as loud as in the original.</div></div>
        <div class="field"><label>Background nasheed</label><div style="display:flex;gap:8px;align-items:center"><select id="o_bed" style="flex:1"><option value="">None</option>
          ${(state.runOpts?.nasheeds || []).map(n => `<option value="${esc(n)}" ${pc.bed_nasheed === n ? "selected" : ""}>${esc(n.replace(/\.[^.]+$/, "").replace(/[-_]+/g, " "))}</option>`).join("")}</select>
          <button type="button" class="btn sm ghost" id="o_bedplay" title="Listen to the chosen nasheed">▶ Play</button></div>
          <audio id="o_bedaudio" preload="none"></audio>
          <div class="range"><input type="range" id="o_beddb" min="-45" max="0" step="1" value="${pc.bed_db ?? -14}"><output id="o_beddbv">${pc.bed_db ?? -14} dB</output></div>
          <div class="hint">Looped under the whole dub, fading in and out. The level is how far below the voice it sits: -14 dB is a soft bed for a wordless track, -8 dB clearly present, 0 dB as loud as the voice; a nasheed with sung words needs -25 to -40 dB to stay behind the dub. Re-render to hear it.</div></div>
        <label class="check"><input type="checkbox" id="o_enhance" ${pc.enhance_voice !== false ? "checked" : ""}><div><b>Clean the dubbed voice</b><span>Removes the echo, hiss and clicks the cloned voice copies from the original recording (Resemble Enhance, about 1-2 s per line the first time). Re-render to hear it.</span></div></label>
        <label class="check"><input type="checkbox" id="o_popfilter" ${pc.pop_filter ? "checked" : ""}><div><b>Pop filter on the dubbed voice</b><span>Softens the low "p" and "b" thumps and rumble, like a pop screen on the mic. Only the bursts are turned down; the voice keeps its body. Re-render to hear it.</span></div></label>
        <label class="check"><input type="checkbox" id="o_endcard" ${pc.end_card ? "checked" : ""}><div><b>deendub end card</b><span>10 s after the dub: Like, Follow, Repost and "the one who guides to good is like the one who does it" in eight languages. Vertical or 16:9 to match the video.</span></div></label>
        <label class="check"><input type="checkbox" id="o_cover" ${j.cover ? "checked" : ""}><div><b>Cover captions already burned into this video</b>
          <span>Paints the subtitle area black, hiding the original captions under it.</span></div></label>
      </div><h3 class="subsection-title">Subtitle position</h3><div class="form">
        <div class="cap-stage" id="capStage"><video id="capVid" src="${esc(j.source)}" muted playsinline controls preload="metadata"></video>
          <div class="cap-box" id="capBox"><div class="cap-ar" dir="${LANG(j).sd}"></div><div class="cap-en" dir="${LANG(j).td}"></div></div></div>
        <div class="hint">Adjust the subtitle area. ${LANG(j).src} appears at the top, ${LANG(j).tgt} at the bottom.</div>
        ${[["x", "Left"], ["y", "Top"], ["w", "Width"], ["h", "Height"]].map(([k, l], i) => `<div class="field cap-sl"><label>${l}</label><div class="range"><input type="range" class="o_box" data-i="${i}" min="0" max="2000" step="1" value="${(j.caption_box || [0, 0, 0, 0])[i]}"><output id="capv${i}"></output></div></div>`).join("")}
        <div style="display:flex;gap:8px;flex-wrap:wrap"><button class="btn sm" id="o_reset" title="Put the box back to your default position">Reset to default</button>
          <button class="btn sm" id="o_savedef" title="Use this position as the default for every video">Save as default</button>
          <button class="btn sm" id="o_detect" title="Find captions burned into the video and put the box over them">Detect captions</button></div>
        <div style="display:flex;gap:8px"><span class="sp" style="flex:1"></span>
          <button class="btn primary" id="o_render" ${vid ? "" : "disabled"}>Apply and re-render</button></div>
        <div class="hint">Re-render keeps the voices and only redoes subtitles, the caption cover and the mix (about 10 s).</div>
      </div></div></details>
    </div></div>${vid ? `<section class="card tl-card" id="timeline"></section>` : ""}`;
  if (vid) mountTimeline(j); else tlClose();
  bindAddedLanguages(j);
  $$("[data-copy]").forEach(b => b.onclick = async () => {
    const box = $("#" + b.dataset.copy); if (!box.value.trim()) return;
    try { await navigator.clipboard.writeText(box.value); }
    catch { box.select(); document.execCommand("copy"); }
    toast({ o_path: "Video path", o_title: "Title", o_desc: "Description", o_share: "Transcript" }[b.dataset.copy] + " copied");
  });
  const rv = $("#o_reveal"); if (rv) rv.onclick = () => act(() => api(`/api/jobs/${enc(j.id)}/reveal`, { method: "POST", json: { path: vid.path } }));
  bindDeenDubPublisher(j, vid);
  for (const id of ["#o_title", "#o_desc"]) { const input = $(id); if (input) input.addEventListener("input", () => queueShareEdit(j)); }
  const writeShare = async () => {
    const btn = $("#o_rewrite"); if (!btn) return;
    const stillHere = () => state.job === j && document.contains(btn);
    if (!(await flushShareEdits(j)) || !stillHere()) return;
    btn.disabled = true; btn.textContent = "Writing…"; $("#o_sharenote").textContent = "Sonnet is writing the title and description…";
    $("#o_title").readOnly = true; $("#o_desc").readOnly = true;
    try {
      const r = await api(`/api/jobs/${enc(j.id)}/share-text`, { method: "POST" });
      j.share = r;
      shareDrafts.delete(shareKey(j));
      if (!stillHere()) return;
      if ($("#o_title")) { $("#o_title").value = r.title; $("#o_desc").value = shareDescription(r.description);
        $("#o_sharenote").textContent = `Based on the ${LANG(j).tgt} translation. Edit before publishing.`; }
    } catch (e) { if (stillHere() && $("#o_sharenote")) $("#o_sharenote").textContent = String(e.message || e); }
    if (stillHere()) { const publishing = publishingStates.has($("#o_publishbox")?.dataset.state); btn.disabled = publishing; btn.textContent = "Write again";
      $("#o_title").readOnly = publishing; $("#o_desc").readOnly = publishing; }
  };
  if ($("#o_rewrite")) { $("#o_rewrite").onclick = writeShare; if (!j.share && vid) writeShare(); }
  $("#o_bg").oninput = e => $("#o_bgv").textContent = e.target.value + " dB";
  $("#o_bgl").oninput = e => $("#o_bglv").textContent = e.target.value + " dB";
  if ($("#o_beddb")) $("#o_beddb").addEventListener("input", e => { $("#o_beddbv").textContent = e.target.value + " dB"; });
  // preview the chosen nasheed; picking another one while it plays switches to it
  const bedAudio = $("#o_bedaudio"), bedPlay = $("#o_bedplay");
  if (bedAudio && bedPlay) {
    const label = () => { bedPlay.textContent = bedAudio.paused ? "▶ Play" : "■ Stop"; };
    const start = () => {
      const n = $("#o_bed").value;
      if (!n) { bedAudio.pause(); return label(); }
      bedAudio.src = "/api/nasheeds/" + encodeURIComponent(n); bedAudio.play();
    };
    bedPlay.onclick = () => bedAudio.paused ? start() : bedAudio.pause();
    $("#o_bed").addEventListener("change", () => { if (!bedAudio.paused) start(); });
    ["play", "pause", "ended"].forEach(ev => bedAudio.addEventListener(ev, label));
  }
  // the Output tab can be drawn before the options list has loaded: fill the nasheed choices once it has
  loadRunOptions().then(o => {
    const sel = $("#o_bed"); if (!sel || !o) return;
    const cur = runCfg().bed_nasheed || "";
    sel.innerHTML = `<option value="">None</option>` + (o.nasheeds || []).map(n =>
      `<option value="${esc(n)}" ${cur === n ? "selected" : ""}>${esc(n.replace(/\.[^.]+$/, "").replace(/[-_]+/g, " "))}</option>`).join("");
  });
  if (vid && !j.short_of) wireShortMaker(j);
  const cmp = $("#cmpOrig"); if (cmp) cmp.onclick = () => {
    const v = $("#outVid"); const showing = v.dataset.orig === "1";
    const t = v.currentTime; v.src = showing ? vid.url : j.source; v.dataset.orig = showing ? "" : "1";
    v.currentTime = t; v.play(); cmp.textContent = showing ? "Compare with original" : "Back to the dub";
  };
  // ---- subtitle position: sliders with a live box on the original video
  const capVid = $("#capVid"), capBox = $("#capBox"), sliders = $$(".o_box");
  const defFrac = () => {      // centred across the frame, as render.default_box does
    const f = state.settings?.caption_frac || [0.0033, 0.8593, 0.9918, 0.1389], w = Math.min(f[2], 1);
    return [(1 - w) / 2, f[1], w, f[3]];
  };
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
  $("#outputOptions").addEventListener("toggle", () => { if ($("#outputOptions").open) placeCap(); });
  sliders.forEach(sl => sl.oninput = placeCap);
  $("#o_cover").onchange = placeCap; $("#o_langs").onchange = placeCap;
  $("#o_capsize").oninput = e => { $("#o_capsizev").textContent = e.target.value + "%"; placeCap(); };
  for (const [key, id] of Object.entries(outputControls)) {
    const input = $("#" + id); if (!input) continue;
    input.addEventListener(input.type === "range" ? "input" : "change", () => {
      pc[key] = input.type === "checkbox" ? input.checked : key === "caption_scale" ? +input.value / 100 : ["original_audio_db", "background_db", "bed_db"].includes(key) ? +input.value : input.value;
      for (const mirror of $$(`[data-c="${key}"]`, $("#runpanel"))) { if (mirror.type === "checkbox") mirror.checked = pc[key]; else mirror.value = pc[key]; }
      savePanel();
    });
  }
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
      fill_gaps: $("#o_fillgaps").checked, bed_nasheed: $("#o_bed").value, bed_db: +$("#o_beddb").value, end_card: $("#o_endcard").checked, pop_filter: $("#o_popfilter").checked, enhance_voice: $("#o_enhance").checked });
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
function fSelect(k, title, opts, hint) {
  const cur = state.draft[k] ?? "";
  return `<div class="field"><label>${title}</label><select data-s="${k}">${opts.map(([v, l]) => `<option value="${esc(v)}" ${v === cur ? "selected" : ""}>${esc(l)}</option>`).join("")}</select>${hint ? `<div class="hint">${hint}</div>` : ""}</div>`;
}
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
      ${fText("fish_api_key", "Fish Audio API key", "Optional. Adds Fish Audio (paid, runs on Fish's servers) as a voice engine and a speech recogniser; get a key at fish.audio. Blank uses FISH_API_KEY or fish_audio= in the app's .env file.", "password")}
      ${fSelect("fish_model", "Fish Audio voice model", [["drama-3", "drama-3 · directed delivery ($50 / M characters)"], ["s2.1-pro", "s2.1-pro · plainer delivery ($15 / M characters)"]], "Used when a speaker's voice engine is Fish Audio.")}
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
      <p class="muted">New videos wait for your choices. Select languages and use Create selected dubs to begin.</p>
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
$("#historyBtn").onclick = () => setHistoryOpen(!historyOpen);
$("#closeHistory").onclick = $("#historyBackdrop").onclick = () => setHistoryOpen(false);
document.addEventListener("keydown", historyKeydown);
window.matchMedia("(max-width: 1100px)").addEventListener("change", e => { if (!e.matches && historyOpen) setHistoryOpen(false); });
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
window.addEventListener("beforeunload", () => { if (Object.keys(state.dirty).length) flushEdits(); flushShareEdits(); flushDubSelection(); });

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

