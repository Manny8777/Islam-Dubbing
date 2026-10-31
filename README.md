# Islamic Talk Dubbing Studio

Dub Arabic Islamic talks, lectures and short clips into English (and French, Spanish, Urdu, Brazilian Portuguese,
German, Chinese, Bosnian) **on your own PC**, in the speaker's own voice. Where your hardware can't run a step, it can
use an online API instead.

```
video ─► transcribe (Cohere) ─► who speaks (Nemotron) ─► proofread Arabic ─► translate ─► YOU REVIEW ─► voices (Higgs 3, each speaker's own voice) ─► video
```

- **Human review is part of the design.** Machine transcription and translation of Quran, hadith and scholarly speech
  make mistakes that can flip meaning (a dropped «لا», a misheard word). The app flags risky lines (negation counts,
  glossary terms, a second transcription pass, timing) so a person checks them before anything is shared.
- Quran recitation and dhikr can play in the speaker's own Arabic voice instead of being dubbed.
- Every run keeps a history: compare settings and models, and see how long each step took.

## Install

Get the code:

```powershell
git clone https://github.com/Manny8777/Islam-Dubbing
```

(No git? Use **Code → Download ZIP** at the top of this page and unzip it.)

**Easiest: let your AI agent set it up.** Open the folder in your coding agent (Claude Code, Codex, Cursor…) and say:
*"Set this up for me following SETUP_FOR_AI_AGENT.md."* It checks your hardware, picks a profile, guides you through
any API keys and installs everything.

**By hand:** double-click `install.bat` (it detects your hardware and asks before downloading), then `run.bat`.
Check the setup any time with `.venv\Scripts\python.exe setup\doctor.py`. Update later with `git pull`, then
`install.bat` again.

## What your PC needs

| Profile | Hardware | Runs locally | Online (your own API keys) |
|---|---|---|---|
| `local16` | NVIDIA 16 GB+ video memory, 24 GB+ RAM | everything | nothing |
| `local8` | NVIDIA 8-12 GB, **32 GB RAM** | everything (translator partly in RAM, ~1.4x slower on text) | nothing |
| `hybrid` | NVIDIA 8 GB+, under 32 GB RAM | transcription, speakers, voices | proofreading + translation (Claude or Gemini) |
| `cloud` | no NVIDIA card / under 8 GB / Mac | speaker detection | text (Claude or Gemini), voices + transcription (Fish Audio) |

Windows 10/11 with an NVIDIA driver 570 or newer. Disk: ~60 GB for the local profiles. Measured on an RTX 4080 SUPER:

| Step | Model | Video memory |
|---|---|---|
| Transcribe | Cohere Transcribe Arabic | ~5 GB |
| Who speaks | NVIDIA Nemotron 3 Diarization | <1 GB (a 130-minute talk in 9 s) |
| Word timings (2+ speakers) | Whisper large-v3 | ~2 GB |
| Proofread + translate | Gemma 4 26B-A4B (IQ4_XS) | ~14.5 GB, or ~3.4 GB + ~10.5 GB RAM in 8 GB mode |
| Voices | Higgs Audio 3 (4B, Q8) | ~6-7 GB |
| Voice clean-up, background | Resemble Enhance, Demucs | ~2 GB each |

The steps take turns on the card, so the largest single model decides what you need.

## Using it

1. Paste a link or drop a video on the start page, choose languages, press **Create selected dubs**.
2. Review: each step has its own tab (Transcribe, Proofread, Translate, Dub). Red and amber lines need your ears.
   Fix a line, re-run one step, or re-voice a single line.
3. Output: watch, compare with the original, adjust subtitles and audio levels, re-render in seconds. The
   **How long it took** box shows every step's time.

Settings (top right) hold the models, voices and API keys. `settings.example.json` lists every option with its default.

## Models and licences

The studio's own code is under the [PolyForm Noncommercial License 1.0.0](LICENSE): free to use, change and share,
**not for commercial use**. The models are downloaded from their publishers during setup, each under its own terms:

| Model | Publisher | Licence |
|---|---|---|
| Cohere Transcribe Arabic | Cohere Labs | Apache-2.0 (gated: accept the terms on Hugging Face) |
| Nemotron 3 Diarization | NVIDIA | OpenMDW-1.1 |
| Whisper large-v3 (faster-whisper) | OpenAI / SYSTRAN | MIT |
| Gemma 4 26B-A4B | Google (GGUF by unsloth) | Apache-2.0 |
| Higgs Audio 3 (4B) | Boson AI (GGUF by audio.cpp) | Boson AI's own licence: read it before use |
| Chatterbox | Resemble AI | MIT |
| Resemble Enhance | Resemble AI | MIT |
| Demucs | Meta | MIT |
| audio.cpp | ShugoAI | Apache-2.0 |
| llama.cpp, llama-swap | open source | MIT |

Background nasheeds and end cards are not included; add your own audio to `assets/nasheeds/`.

## Contributing

Ideas, bug reports, better models and fixes are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md). The `bench/` folder
has the side-by-side model test used to choose the defaults; new model results are especially useful.

## Tests

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests
```
