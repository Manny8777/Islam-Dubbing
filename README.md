# Islamic Talk Dubbing Studio

Dub Arabic lectures and short clips into English, French, Spanish, Urdu or Brazilian Portuguese on your own gaming GPU. English → Arabic is also available. Local voice engines have no per-minute API fees. Optional cloud models and publishing send only the content needed for those features.

Add a video, choose the shared general settings in the right sidebar, tick the target languages, and click **Create selected dubs**. Uploading or selecting a language never starts generation automatically. Every selected language uses the same preset; each keeps its own translation, voice files, render history, title and description. Source transcription and proofreading run once for a new project; existing projects reuse their source transcript unless you explicitly re-run those stages.

On **Output**, switch the preview with the language tabs. Under **Re-run languages** in the sidebar, tick only the versions you want to change, then use **Re-voice selected**, **Re-render selected**, **Re-run selected**, or a custom stage range. For example, selecting French alone leaves the English rendition unchanged. Earlier finished runs remain in History.

To extend an older project, open **History**, choose the video, then select **Output → Add languages**. Tick the missing languages and click **Create selected languages**. Existing finished versions are marked **Already ready** and cannot be selected in this picker. Older single-language projects reuse their original video and source transcript; language tracks are added in the same project when needed. No bulk migration, file moving, or duplicate upload is required. **History** is also available as a button on smaller screens.

Choose one compatible speaker engine for all checked languages. Higgs Audio 3 supports every offered language; Chatterbox is an alternative for French, Spanish and Portuguese but does not support Urdu. An incompatible selection is rejected before generation, without silently changing your preset. Urdu uses right-to-left captions and the installed Mehr Nastaliq font. Translation and pronunciation still need human review before publishing.

## Publish to DeenDub

On a finished video's **Output** screen, edit its title and description, choose the ready languages, then click **Publish ready languages**. Each language uses its own saved title, description and preferred finished MP4. The open language uses the fields currently shown. The studio uploads the finished MP4s unchanged, includes the original video and sound, adds thumbnails and translated captions, and shows **View on DeenDub** links. No new dubbing job runs.

Published versions of the exact same original source are linked for DeenDub's audio, download and share language pickers. Matching uses the raw original file's SHA-256 and source language, not a social URL or the finished MP4 hash. Each rendition retains its own timing map. Existing publications can be linked by publishing them again; they keep their IDs. Files that have not finished rendering cannot be selected.

Publishing uses the server's `DEENDUB_ADMIN_TOKEN` environment variable or a private `.deendub-publish.json` containing `admin_token`. Keep that file private; it and `.deendub-publish-state/` are excluded from Git and are not served to the browser. This computer is configured to publish to `https://deendub.com`.

Leave the server running during upload. You can leave the page and return to see progress; after a server interruption, click **Retry publishing**. Publishing again updates the same library video for that project and language, including a newly rendered MP4. The existing video stays playable until its replacement, thumbnail, captions and timing are ready; its public link stays the same. Other language versions remain unchanged. Identical video bytes skip the video upload, fill in a missing original and save edited title/description. Finished videos must be H.264/AAC MP4, up to 300 MiB; originals support up to 1 GiB and are converted locally only when needed for phone playback. Saved stretch/hold timing maps keep language switching at the corresponding moment; older versions without a reliable map restart when their durations differ. Publishing is available only through the studio's localhost address on this computer.

```
video ─► Whisper ×2 ─► speaker turns ─► Arabic proofreading ─► translate (+2nd opinion) ─► YOU REVIEW ─► TTS ─► ffmpeg
```

**Why the review step is mandatory.** In testing, three Whisper variants and several LLMs each dropped or inverted a negation
that flipped the speaker's central claim, and no single automated stage caught it. So the app never voices anything you
haven't approved. Instead it does everything it can to point you at the lines that need your ears.

## What the app checks for you

Every line in the review table gets automatic warnings. Red rows need a careful look, amber rows are minor.

| Check | Catches |
|---|---|
| Negation count, Arabic vs English | a dropped «لا / ما / لم / لن / ليس», or English "not" where the Arabic has none (often a Whisper mishearing) |
| «إياك أن…» | "beware **that** you demand…" (reads as an instruction) instead of "beware **of** demanding…" |
| Glossary | fixed renderings, e.g. «مطلق الكمالية» = "a measure of perfection", «والله» = "by Allah" (never "Allah does…") |
| Second Whisper pass | words the two passes heard differently (listen to those) |
| Arabic proofreading | words the translation model thinks were misheard, with a suggested correction you can accept |
| Second translation model | lines where two models disagree about negation or meaning |
| Timing | English too long for its time slot, with an LLM "shorten" that the glossary check then re-verifies |

On the test clip these caught the one mishearing that inverted the talk («للكمالية» for «لا الكمالية»), the questioner's
misheard greeting, the misspelled «الوجوف», and an LLM's "beware that you demand".

## Install (three steps, no Python knowledge needed)

1. **Download** this repository (Code → Download ZIP) and unzip it.
2. **Double-click `install.bat`** (Linux/macOS: `./install.sh`). It installs everything into this folder: uv, Python,
   the app, the speech engine (Whisper + Kokoro voices, GPU build of PyTorch), ffmpeg, and downloads the speech models
   (about 3.5 GB). Run it again any time; it skips what's already done.
3. **Install [Ollama](https://ollama.com/download)** for translation, then **double-click `run.bat`**. The app opens in
   your browser at its **Setup** page, which checks your PC and downloads the right translation model for your
   graphics card with one click.

Or install it from **[Pinokio](https://pinokio.co)** (one-click AI app installer): the repository includes
`pinokio.js`, `install.js` and `start.js`.

![Setup](docs/setup.jpg)

Already run your own Whisper or LLM servers? Point the app at them in Settings → Services: the speech engine API is
documented in `services/speech/server.py`, and translation works with any OpenAI-compatible endpoint (llama.cpp
server, llama-swap, LM Studio, vLLM). To use the app from your phone or another PC, start it with `DUB_HOST=0.0.0.0`.

**Hardware:** an NVIDIA GPU is strongly recommended. 12 GB runs a 14B translator; 16 GB+ runs a 27B translator with a
second-opinion model. Everything also runs on the CPU, slowly.

## Using it

![Review](docs/review.jpg)

1. **New dub**: drop one or more videos on the sidebar or the start page. Choose each project's options and languages,
   then start the selected dubs. They run sequentially with progress for each stage and language. If the
   video already has captions burned into a black box, the app finds it and covers it with the new subtitles.
2. **Review**: the *Needs attention* filter shows red and amber lines first. For each line you can:
   - ▶ play that moment of the original video (or press <kbd>Space</kbd>; <kbd>J</kbd>/<kbd>K</kbd> move between lines)
   - edit the Arabic, the English or the speaker (S1 scholar, S2 questioner…); edits save as you type
   - fix a warning with its own button: *Use suggested Arabic*, *Shorten*, *Re-translate*, *Use 2nd model's*
   - preview the English voice, split the line (two speakers in one line) or merge it with the next

   Use the sidebar stage controls to continue after reviewing.
3. **Output**: watch the dub (and flip to the original to compare), download the video and subtitles, and change subtitle,
   caption-cover or volume options. *Re-render* applies them in seconds without re-generating voices.

The **History** sidebar keeps every job (in `workspace/<name>/`) with its status. **Settings** has one-click presets
(16 GB, 12 GB, fast draft), model choices from your server, a glossary table and voice previews. Settings are saved to
`settings.json`.

| Settings area | Options |
|---|---|
| Transcription | beam size, silence skipping, second pass, speaker detection, proofreading, hint text, line length |
| Translation | model + second-opinion model (listed from your server), temperature, extra instructions, editable glossary |
| Voices | per speaker: `kokoro` stock voices (clear British `b*` / American `a*` English) or `silma` (clone the speaker from the video; keeps their voice and accent) |
| Output | burn subtitles on/off, languages (both / en / ar / none), cover burned-in captions (auto-detected), original-audio level, font sizes |

GPU memory: with *Free GPU memory between stages* on, Whisper, the translator and TTS take turns on the GPU, so peak use is
the largest single model.

## Models and licences

| Stage | Default | Licence |
|---|---|---|
| ASR | faster-whisper `large-v3`, int8 | MIT |
| Translation | Qwen-based 27B (IQ3_S GGUF, ~15 GB) or Qwen3.5-9B Q8 (~11 GB) | Apache-2.0 base; check your fine-tune's card |
| TTS | Kokoro-82M | Apache-2.0 |
| TTS (voice clone) | SILMA TTS | check the model card |
| Media | ffmpeg | LGPL/GPL, depends on the build |
| Web app | FastAPI + Uvicorn, plain HTML/JS (no build step) | MIT / BSD |

## Test results (clip 1, 2:19 talk)

- Translation on a scored test set (meaning checks weighted 5× style): Swift 27B 100, Qwopus 27B 100, Qwen3.5-9B 99,
  Spark 4B 92, LFM 2.6B 88. The small models inverted the core rule or turned «والله» into "Allah does not live…".
- Gemini (a paid model, used only as an outside judge) heard the same Arabic as Whisper on the critical span. Without a
  glossary, its own translation inverted the key term pair. That is why the glossary ships with the app.
- With no human edits at all, Gemini rated the app's dub 6/10 for fidelity and found no meaning-inverting errors. The
  remaining issues were the misheard greeting and word choices, and the review table flags all of them.

## Tests

```bash
python tests/test_checks.py               # offline: warning logic, grouping, subtitle chunks
python tests/api_test.py some_clip.mp4    # with the server running: upload, every line edit, dub, re-render
python cli.py prepare video.mp4           # same pipeline without the UI; then: python cli.py dub <job>
```
