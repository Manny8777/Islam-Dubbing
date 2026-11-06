# Contributing

Thank you for helping. This studio exists to make Islamic knowledge understandable in more languages, carefully.
Contributions of every size are welcome: a bug report, a better model result, a translation glossary entry, a fix.

## Ground rules

- **Accuracy over speed.** A change that makes dubbing faster but lets a meaning error through is not an improvement.
  Never weaken the review flags (negation checks, glossary, second pass) without showing on real clips that nothing
  slips through.
- **Generic fixes only.** The studio dubs hundreds of different videos. A threshold tuned to one clip usually breaks
  ten others: test fixes on several videos and say which ones in the pull request.
- **Respect.** The content is religious speech. Keep sample clips, issues and discussions respectful, and never
  publish someone's lecture without the right to do so.
- **No secrets.** Never commit `settings.json`, API keys, Hugging Face tokens or `.deendub-publish.json`. Run `python tools\make_release.py` before pushing: it scans for them.
- Code is under the PolyForm Noncommercial License 1.0.0 (see LICENSE). By contributing you agree your contribution is
  shared under the same terms.

## Getting set up

Follow `SETUP_FOR_AI_AGENT.md` (or run `install.bat`), then:

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests     # must pass before a pull request
.venv\Scripts\python.exe setup\doctor.py                     # what's installed where
```

Project map:

| Folder | What it is |
|---|---|
| `server.py`, `web/` | the FastAPI app and its plain HTML/JS interface (no build step) |
| `dubber/pipeline.py` | every step: transcribe, speakers, proofread, translate, voice, fit timing |
| `dubber/render.py`, `deendub_style.py` | mixing and the final video (ffmpeg, NVENC) |
| `dubber/checks.py`, `glossary.json` | the review flags and fixed renderings |
| `services/speech/` | speech engine (Cohere, Nemotron, Whisper) in its own environment |
| `services/tts_sidecar.py`, `enhance_voice.py`, `clean_audio.py` | engines that run in their own environments |
| `setup/` | hardware detection, profiles, installer, doctor |
| `bench/` | the side-by-side model test |
| `tests/` | unit tests (no GPU needed) |

## Testing a new model

The defaults were chosen with `bench/`: the same three videos (a Quran passage, Egyptian dialect, history with hadith)
proofread and translated by each model through the app's own steps, then compared line by line with a reference.

```powershell
.venv\Scripts\python.exe bench\proof_bench.py <job id> bench\results\proof <model> [<model> ...]
.venv\Scripts\python.exe bench\mt_bench.py    <job id> bench\results\mt    <model> [<model> ...]
python bench\compare_page.py bench\results\compare.html --jobs <job ids> --models <models>
```

Open an issue with the **Model report** template: the model, its size and VRAM, speed, and the meaning errors you
found (the page makes them easy to spot). Wording that differs but means the same is not an error.

## Pull requests

1. One topic per pull request, with a short description of the problem and how you checked the fix.
2. Tests pass (`unittest discover`). Add a test when you fix a bug that a test can catch.
3. Match the surrounding code: plain names, short comments that say why, no new dependencies without a reason.
4. Screenshots for interface changes.

Interface labels support English and Arabic through `web/i18n.js`. Add both versions when introducing labels or
status messages. Keep user-authored text marked with `data-user-content`, and never translate input values or
model identifiers. Arabic layouts flow right-to-left while video controls and time-based editors stay left-to-right.
Run `node --test tests/ui_checkpoints.test.cjs tests/ui_i18n.test.cjs` for frontend decision and language checks
(Node.js only; no extra packages), and check both languages in the browser.

## Other platforms

The installer is Windows + NVIDIA first. Linux and macOS ports are very welcome: start with the `cloud` profile
(online text and voices), then the engines one at a time (audio.cpp and llama.cpp both have Linux builds).
