# Islamic Talk Dubbing Studio

Dub Arabic Islamic talks, lectures and short clips into Bangla, English, French, German, Hindi, Indonesian,
Italian, Japanese, Korean, Malay, Norwegian (Bokmål), Persian, Brazilian Portuguese, Russian, Spanish, Swahili,
Thai, Turkish and Urdu, plus Chinese and Bosnian, **on your own PC**, in the speaker's own voice. Higgs 3 is the
default for the targets on its published language list.
Run transcription and speaker detection locally, with a choice of local voices or Boson's hosted Higgs 3.
Proofreading and translation can use Claude or Gemini API keys, Gemini or ChatGPT subscriptions, or a local language model.

The [5 November 2026 update](CHANGELOG.md#2026-11-05) adds optional Gemini and ChatGPT subscription connections,
with account-specific model choices in Settings → Services.

The [4 November 2026 update](CHANGELOG.md#2026-11-04) adds Boson cloud voicing, more languages, paired WAV input,
concurrent processing, and fixes for missing transcription, accumulated timing delay and locked output files.

Cloud proofreading and translation send independent line chunks concurrently, with up to four requests in flight.
The same limit applies to independent wording checks, sentence-grouping chunks and timing rewrites. Replies are
validated against each chunk's line IDs and applied in source order; proofreading finishes before translation
starts. Local language models and subscription connections keep serial requests. The default cloud chunk is 30 lines.

```mermaid
flowchart TD
    A[Video or vocal WAV] --> B[Cohere transcription]
    A --> C[Whisper large-v3 transcription when 2nd pass is enabled]
    A --> D[Nemotron speaker detection when enabled]
    B --> E[Existing Sonnet proofreading request compares both transcriptions]
    C --> E
    D --> E
    E --> F[Translate into selected languages]
    F --> G[Review the text]
    G --> H[Local Higgs 3 or Boson Cloud Higgs 3]
    H --> I[Fit dubbed speech to the source timeline]
    I --> J[Add background only when requested or supplied as a WAV]
    J --> K[Dubbed video or audio, plus SRT]
```

The diagram shows the tested Cohere, Whisper and Sonnet workflow. Each model remains selectable. Sonnet compares
the labelled **Cohere transcription** and **Whisper transcription** inside the existing proofreading request;
neither recognizer wins automatically, and there is no additional AI settlement step.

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
Check the setup any time with `.venv\Scripts\python.exe setup\doctor.py`. To update, ask your AI agent to *"update the studio following
SETUP_FOR_AI_AGENT.md"*: it keeps the changes you made yourself and only brings in what's new.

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
| Dubbed voice clean-up | Resemble Enhance | ~2 GB |
| Background separation | UVR MDX-Net Inst HQ 4, same model as deendub.com | CPU; no GPU memory |

Local text and voice models can take turns on the card. Parallel speech analysis needs room for its speech models
together; smaller-memory profiles free models between stages.

On a 16 GB GPU with cloud voicing and **Detect speakers** enabled, Cohere, Whisper word timing and Nemotron speaker
detection analyse the source together, before proofreading starts. With that option off, Nemotron does not run.
The speech worker keeps those models resident between requests, and Cohere
uses batches of up to four existing VAD cuts. Smaller GPUs, older workers and presets that free GPU memory between
stages retain the sequential path. Analysis timing details are saved in `work/analysis_timings.json`.
Choosing local Higgs releases Cohere and Nemotron before loading the voice model, while retaining Whisper.
With Cohere and **2nd pass** enabled, Whisper large-v3 supplies an independent transcription, including when
**Detect speakers** is off. The existing proofreading request labels both transcriptions and asks Sonnet to settle
their differences without preferring either recognizer. Text present in only one remains provisional until that
same proofreading request settles it; preparing those spans makes no extra recognition or AI settlement calls.
Addon recognizers also honour the normal VAD setting.

Retained Arabic words, Islamic terms and names use Arabic script with full harakat in both the translated text
and the text sent to the voice model. This applies to every target language, including discussions of individual
words such as لَوْ, لَوْلَا and لَمَّا. Surrounding narration stays in the target language. Translation, review and
timing rewrites share the same rule; no extra model request or word-replacement dictionary is added. Ordinary
Arabic word examples do not become protected recitation. Existing approved edits are retained; retranslate a
line to apply the new rule to an older translation.

Timing fitting splits recitation and joins sentences once, before generating voices. Later wording corrections
keep those source spans fixed; saved alternatives are matched by speaker, source text and times rather than the
display line number. Cloud shortening and lengthening requests overlap using isolated copies of the same context.
Boson extra timing takes run across the remaining lines together, up to 64 requests, with the existing checks and
best-take selection. A line stops requesting candidates once it fits, and unchanged wording ends a rewrite loop.
Touching phrases do not get artificial gaps. Fitting budgets account for delay from earlier lines and only allow
overruns where the source has silence; original recitation stays unaltered. Narration padding stays outside
recitation cuts, and split narration retains the proofread source wording. Dhikr matching recognises attached
Arabic prefixes so repeated formulas keep their own positions. No extra tail padding is added to the dub.

## Gemini and ChatGPT subscriptions

Open **Settings → Services → Use your AI subscription** on the computer running the studio.
In Simple mode, use **Settings → Connect subscriptions**.

- **Gemini:** install the sign-in component when prompted. The Windows installer downloads Google's supported
  Antigravity CLI and verifies its release checksum. Choose **Sign in with Google**, complete sign-in in
  Antigravity and the browser, then exit its terminal with `/exit`.
  Press **Check Gemini connection**; this sends a small connection-check request.
- **ChatGPT:** choose **Continue with ChatGPT** and authorize plan usage in the browser. This uses OpenAI's
  official Sign in with ChatGPT preview. Available models are loaded from the connected account; access depends
  on the account and preview availability. You can add and switch accounts separately.
- Select the available **Subscription model**, then press **Use for proofreading and translation**. This updates
  the current idle project and the defaults for future projects. It does not start a run. Existing project presets
  otherwise retain their saved models.

Gemini lists the actual Gemini models returned by Antigravity for the connected account. Selecting one uses its
exact model ID; an unavailable model fails rather than silently switching. The legacy **Auto** choice remains
available for older saved presets. Subscription availability is separate from Gemini API-key model availability.

The existing transcription comparison, prompts and dubbing workflow still apply. Subscription requests run one
at a time per provider and use that provider's account limits. A quota or connection error stops the request;
the studio never switches to a paid API key. API-key connections remain separate and retain concurrent batches.

Google authentication stays in Antigravity's shared, provider-managed session on this computer. Disconnecting
Gemini here stops studio use; `/logout` in Antigravity signs out the shared Google session. The studio never reads
or copies its tokens. Text requests explicitly select an available Gemini model and deny file, command, web and
MCP tools through session-only settings. ChatGPT credentials stay in the user's local application data, encrypted
with Windows DPAPI, outside the project and its settings. Gemini's assisted sign-in window currently supports Windows.

The old Gemini CLI no longer serves personal accounts, including Google AI Pro/Ultra.
Provider references: [Google's retirement notice](https://docs.cloud.google.com/gemini/docs/codeassist/overview),
[Antigravity authentication](https://antigravity.google/docs/install?tab=cli),
[Antigravity headless mode](https://antigravity.google/docs/cli/headless/), and
[Sign in with ChatGPT](https://developers.openai.com/siwc/token-sharing-open-source/sign-in).

## Boson Cloud Higgs 3

1. Open **Settings → Services** and save your own **Boson API key (Cloud Higgs 3)**.
2. Select **Boson (Cloud Higgs 3)** in the speaker's audio model choices after saving the key.
3. Run the selected languages normally. Voice requests use each speaker's reference audio and transcription,
   with up to **64 requests in flight across the studio**. Transcription, speaker detection and rendering stay local.

Boson is a paid service. The service's account limits can be lower than the studio's concurrency setting. Completed
audio is cached immediately so an interrupted batch can resume; account, credit and rate-limit errors are reported
in the run log. The Boson key stays in local settings and is not returned by the settings API. **Remove saved Boson
key** disconnects it. Local Higgs remains available without Boson.

## Using it

On the first visit after starting the app, read the usage pledge, check its acknowledgement, and choose
**Agree and continue** / **أوافق وأتابع**. Acceptance is remembered in that browser across refreshes, pages and tabs
until the app restarts. Choose English or Arabic inside the pledge before accepting; it follows your saved interface
language. The pledge includes the usage rules and the linked Arabic hadith source.

For already separated audio, use **New project → WAV dubbing**. Select the **Vocal WAV** and **Background WAV**
as two separate files, then choose **Add WAV project**. Only the vocal is transcribed and dubbed; the supplied
background is mixed in afterward at its original timing and level. No automatic background separation or video
rendering runs. Output includes the mixed WAV, dubbed-vocal WAV, MP3, and SRT files, also grouped by language in
the project's `final` folder. This paired upload uses streamed file reads, rather than the background-library size limit.

Video backgrounds use **UVR MDX-Net Inst HQ 4**, with the same model and separation parameters as deendub.com.
It runs only when **Put the background back** is enabled; timeline previews do not trigger separation.
It runs on four CPU threads in its own environment, preserves stereo, reports progress every 20 seconds, and
checkpoints two-minute parts so an interrupted separation can resume. Old Bandit/Demucs background caches are
replaced when background is next requested; saved finished outputs are preserved. Optional source/reference voice cleaning
still uses Demucs. WAV projects always use the supplied background file.

Install this component with `uv run --python 3.11 setup/install.py --only mdx --yes` (included in setup profiles).
Existing installations can set `mdx_python` and `mdx_model_dir` in `settings.json` to their MDX environment and
model folder. The model is `UVR-MDX-NET-Inst_HQ_4.onnx`; no cloud account or separation API key is needed.

To add your own background audio to a video project, open **Output → Background nasheed → Add track** (in Simple or Advanced mode).
Choose an MP3, WAV, M4A, OGG or FLAC file up to 100 MB, preview it, then choose **Apply background track**.
Tracks stay in your local library for future projects; choose **None** and apply to remove the background track.

To share a finished video on DeenDub, sign in at [your DeenDub account](https://deendub.com/#/account?studio=1),
open **Connect your local studio**, and create a connection key. Paste it once into the studio's
**Output → Connect to DeenDub** panel. Choose **Submit for admin review**. Your video stays private until an admin
approves it; rejected submissions stay private. The connection can only submit your own videos, never approve
content or spend dubbing credits. Disconnect it from your DeenDub account at any time.

1. Paste a link or drop a video on the start page, choose languages, press **Create selected dubs**.
2. Review: each step has its own tab (Transcribe, Proofread, Translate, Dub). Red and amber lines need your ears.
   Fix a line, re-run one step, or re-voice a single line.
3. Output: watch, compare with the original, adjust subtitles and audio levels, re-render in seconds. The
   **How long it took** box shows every step's time.

The studio opens in **Simple** mode: choose languages, create a dub, review the words, and download or publish.
Basic recitation and subtitle choices are available without tuning models or numbers. Switch to **Advanced** in the
header for model selection, voice engines, timing, audio levels, re-run tools, and the output timeline. Your browser
remembers the mode; switching keeps your project settings and edits.

Use the globe button in the header to switch the interface between **English** and **العربية**. Arabic uses a
right-to-left layout. Your browser remembers the choice and initially follows an Arabic browser language when
no choice has been saved. Switching updates interface labels without reloading or changing video languages,
transcripts, translations, model identifiers, or form values. Technical logs remain in their original language.

Use **History** in the header and **Hide options / Show options** on a project to give the video and review more
space. Desktop panel preferences are remembered; on small screens History opens as a drawer. Review checkpoints
show when a transcript, translation, or video is ready, with a next action and any flagged-line count. They do
not mark text as human-reviewed or publish anything automatically.

Settings (top right) offers a setup checklist in Simple mode and the full models, voices and API keys in Advanced.
`settings.example.json` lists every option with its default.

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

Quran recitations are found by matching the transcript against the Quran text of the
[Tanzil Project](https://tanzil.net) (Simple Clean, `dubber/quran-simple-clean.txt`, CC BY 3.0, included verbatim
with its copyright notice). Quran kept in the speaker's voice is captioned with its verses in the dub language's
translation, all from Tanzil and included verbatim with their headers: Saheeh International (`quran-en-sahih.txt`),
Hamidullah (French), Cortés (Spanish), El-Hayek (Portuguese), Bubenheim & Elyas (German), Jalandhry (Urdu), Ma Jian
(Chinese) and Korkut (Bosnian); the additional targets use the editions recorded in `dubber/quran.py` and each
download's original header. All 19 requested languages have a complete 6,236-verse text from the
[Tanzil translations collection](https://tanzil.net/trans/). An Arabic dub shows Tanzil's Simple Quran text
(`quran-simple.txt`, CC BY 3.0). A missing translation never falls back to English.
Tanzil offers its translations for non-commercial use; other use needs permission from the translator or publisher.

## Contributing

Ideas, bug reports, better models and fixes are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md). The `bench/` folder
has the side-by-side model test used to choose the defaults; new model results are especially useful.

## Tests

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests
```

Frontend checks use Node.js with no additional packages:

```powershell
node --test tests/ui_audio.test.cjs tests/ui_boson.test.cjs tests/ui_checkpoints.test.cjs tests/ui_i18n.test.cjs tests/ui_languages.test.cjs
```

Before publishing code, run `python tools/make_release.py --check` to check the files Git would include.
