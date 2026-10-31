# Plan: publishing the studio for others to run

Goal: anyone can `git clone` the repo (or use GitHub's Download ZIP), hand `SETUP_FOR_AI_AGENT.md` to their local AI agent (or follow it by hand), and
end up with a working studio: fully local where their hardware allows, online APIs where it doesn't. People improve it
together on GitHub.

Decisions (2026-10-31)
- Licence: non-commercial (PolyForm Noncommercial 1.0.0) for the app's code. Model licences apply separately and are
  shown at download time.
- Windows + NVIDIA first. Linux / macOS (API profile) later, from contributors.
- DeenDub: the public app can **submit** a finished video to deendub.com; it lands in a pending queue and goes public
  only after the admin approves it. No admin token ever ships; each submitter uses their own DeenDub account key.
  Needs a matching change on the deendub.com side (submit endpoint + review queue).

## Phase 1: portable

1. No machine paths: every engine under `engines/`, every model under `models/` inside the app (both configurable).
   `settings.example.json` ships; `settings.json` (keys) stays private.
2. Lean core install = today's working setup: Cohere ASR + Nemotron 3 Diarization (+ Whisper word timings), Gemma 4
   26B-A4B IQ4_XS, Higgs 3 (audio.cpp), Chatterbox (voice match), Resemble Enhance, Demucs, ffmpeg. IndexTTS, Breeze,
   OmniVoice, MOSS, Audar, SILMA and Kokoro become optional extras.
3. The app starts llama.cpp's server itself (as it already does audio.cpp for Higgs): no Ollama, llama-swap or gateway.
4. Hardware detection chooses a profile:

| Machine | Profile |
|---|---|
| NVIDIA 16 GB+ VRAM | all local, Gemma fully on the card |
| NVIDIA 8-12 GB + 32 GB RAM | all local, Gemma with its experts in RAM (`--cpu-moe`) |
| NVIDIA 8 GB + < 24 GB RAM | local transcription and voices; Claude or Gemini for proofread + translate |
| < 8 GB, no NVIDIA, or Mac | APIs: Claude / Gemini for text, Fish Audio for voices and transcription |

5. One re-runnable installer: `setup/install.py --profile <name>` (own venv per engine, pinned versions, model
   downloads with progress, guided Hugging Face login for gated models such as Cohere).
6. `setup/doctor.py`: what is installed, missing, and where each step will run. The app's Setup page shows the same.

## Phase 2: instructions an AI agent can follow

- `SETUP_FOR_AI_AGENT.md`: exact commands in order (detect -> pick profile -> install -> doctor -> start), where each API
  key comes from (Anthropic console, Google AI Studio, Fish Audio, Hugging Face) and where it goes, and rules: never
  print or commit keys; ask the person before paid APIs or big downloads; stop and report when the doctor fails.
- `README.md` for people: what it does, measured minimum specs, the human-review rule, licences.

## Phase 3: getting the code

- `git clone https://github.com/Manny8777/Islam-Dubbing` (or GitHub's Code -> Download ZIP). No custom release
  zip: it duplicated GitHub's own. Releases are optional version notes.
- `tools/make_release.py` scans the tree for keys and private files before every public push (CI runs it too).

## Phase 4: GitHub participation

- LICENSE, CONTRIBUTING.md, issue templates (bug report with doctor output; model report with bake-off result).
- The model bake-off (proof + translate on the same 3 videos, side-by-side page) moves into `bench/`.
- Tests run on every pull request (the 6 failing tests are fixed first).

## Phase 5: test before announcing

- Clean Windows PC on the 8 GB profile; API-only profile with no GPU; this PC from a fresh clone.

## Measured requirements (this PC, 2026-10-31)

| | VRAM | Notes |
|---|---|---|
| Cohere Transcribe | ~5 GB | on the card |
| Nemotron 3 Diarization | ~0.4-1 GB | 130 min in 8.6 s |
| Gemma 4 26B IQ4_XS | ~14.5 GB on the card, or ~3.4 GB + ~10.5 GB RAM in 8 GB mode | 8 GB mode ~1.4x slower on text steps |
| Higgs 3 Q8 | ~6-7 GB | |
| Whole local setup | 8 GB VRAM + 32 GB RAM minimum; 16 GB VRAM comfortable | |
