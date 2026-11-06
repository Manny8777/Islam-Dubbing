# Changelog

## 2026-11-05

### Gemini and ChatGPT subscriptions

- Added optional **Gemini subscription** and **ChatGPT subscription** connections in Settings → Services.
  Google sign-in uses the supported Antigravity CLI; ChatGPT uses its official sign-in preview with account-specific
  model discovery. Both feed the existing proofreading and translation prompts, use serial requests, and never
  fall back to a paid API key. Explicit selection updates an idle project and future defaults.
- Subscription credentials stay outside project settings. ChatGPT sessions are encrypted with Windows DPAPI;
  Antigravity owns the shared Google session. Disconnect stops studio use without deleting shared credentials.
  Fixed the unsupported-client failure from the retired Gemini CLI for personal accounts.
- Gemini subscription pickers now show the account's actual available Gemini models, route the exact selected
  model, and refresh stale model lists after connecting. Existing Auto presets remain supported.
- Added setup instructions, account connection controls and tests for authentication, identity validation,
  credential rotation, exact model selection and stale model-list recovery.
- 315 Python tests and 25 frontend tests passed locally. Live Gemini connection checks and an explicitly selected
  Gemini model request passed through Antigravity. Other users must authorize their own accounts and plan access.

## 2026-11-04

This update improves the local studio's transcription coverage, timing and throughput, and adds Boson's hosted
Higgs 3 as an optional voice engine. Local inference remains available.

### Transcription and proofreading

- **Cohere + Whisper + Sonnet:** with **2nd pass** enabled, Whisper large-v3 supplies an independent transcription.
  The existing Sonnet proofreading request receives both labelled transcriptions, their source times and speaker
  context. Sonnet settles differences without automatically preferring either recognizer. There is no new AI step.
- Text found by only one recognizer remains provisional until that same proofreading request reviews it. Long
  omissions and brief replies can reach the proofreader instead of being dropped by a ten-second recovery limit.
  Preparing these spans does not make extra recognition calls.
- Addon recognizers honour **Skip silence**, including requests that explicitly bypass the speech detector.
- Nemotron speaker detection runs only when **Detect speakers** is enabled. It supplies speaker context for
  proofreading and translation; Whisper comparison remains available when speaker detection is off.
- Confident overlapping turns retain separate speaker evidence. Proofreading can use the independent transcripts
  and available source captions to resolve difficult words, names and Islamic terms.

### Voices and speed

- Added **Boson (Cloud Higgs 3)**, selectable after saving a Boson key in Settings → Services. It uses the speaker's
  reference audio and transcription, with a studio-wide cap of 64 simultaneous requests.
- Successful cloud takes are cached immediately. Resume keeps completed audio; quota, authentication and
  rate-limit failures have clear errors. Reference preparation and audio postprocessing remain coordinated.
- Independent cloud proofreading, translation, sentence grouping and timing requests run in up to four concurrent
  batches. Replies are validated by line ID and applied in source order. Local language models remain serial.
- Cohere batches up to four VAD cuts. On supported GPUs, Cohere, Whisper and Nemotron analyse audio concurrently
  and stay resident between jobs. Smaller GPUs and older workers retain the sequential path.
- Extra Boson timing takes run across remaining lines together and stop requesting candidates once a line fits.
  Unchanged wording also stops repeated rewrite requests.

### Timing and output reliability

- Fixed accumulated delay from artificial gaps between touching phrases. Fitting budgets account for lateness
  already carried from earlier lines and distinguish real pauses from continuous speech.
- Original recitation remains at its original speed. Narration padding stays outside recitation boundaries,
  repeated dhikr recognises attached Arabic prefixes, and narration fragments retain the proofread source words.
- Timing rewrites keep source spans fixed. Saved wording and takes are matched by speaker, source text and times,
  preventing a renumbered line from receiving another line's wording.
- Removed unnecessary end padding when the dub already fits the source duration.
- Immutable render folders and shared-delete preview reads prevent Windows playback locks from blocking a rerun
  with `WinError 32`. Earlier outputs remain in run history.

### Languages and input

- Added Bangla, Hindi, Indonesian, Italian, Japanese, Korean, Malay, Norwegian, Persian, Russian, Swahili, Thai and
  Turkish. Together with English, French, German, Portuguese, Spanish and Urdu, these cover 19 requested targets;
  Chinese and Bosnian remain available as well.
- Expanded native-script prompts, language-specific fitting and complete bundled Quran translations. Missing
  target translations do not silently fall back to English. Original attribution headers are preserved.
- Added paired **Vocal WAV** and **Background WAV** input. The studio dubs the vocal, mixes it with the supplied
  background and exports mixed WAV, dubbed-vocal WAV, MP3 and SRT without requiring video or separation.
- All selected languages use the same project preset, with unsupported voice/language combinations rejected
  before generation.

### Background, interface and setup

- Video background separation uses **UVR MDX-Net Inst HQ 4**, matching deendub.com's model and parameters. It runs
  on CPU with resumable chunks and model-aware caching.
- Unticking **Put the background back** skips MDX. Timeline previews do not start separation. Paired WAV projects
  always use their supplied background.
- The installer, hardware profiles and setup doctor include the MDX component. The app retains Simple/Advanced
  modes, English/Arabic labels, review checkpoints and per-language output folders.

### Validation

- 289 Python tests and 20 frontend tests passed locally. GitHub Actions runs both suites and the publication scan.
- A 74.694-second regression case reduced maximum line-start delay from approximately 2.7 seconds to 0.062 seconds.
  The exported duration remained 74.694 seconds, original passages stayed at 1×, and generated speech respected the
  selected 1.5× limit. This is a measured example, not an accuracy or timing guarantee for every video.
- A real clip with a missing 3–37 second section was rerun through transcription and the existing Sonnet
  proofreading stage. Sonnet returned all 31 lines, including spans absent from the primary transcription.
- Measured speed depends on GPU memory, model residency, caches, language, clip length and cloud response time.
  Review religious transcription and translation before sharing.
