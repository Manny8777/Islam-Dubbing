# Setting up the Islamic Talk Dubbing Studio (instructions for an AI agent)

You are helping a person install this studio on their own Windows PC. Follow these steps in order. Run the commands
yourself; explain in plain words what each step does and how long it may take. The person is not expected to know
Python, CUDA or GPUs.

## Rules

- **Never print, log, paste or commit an API key or token.** When the person gives you one, write it only where the
  steps below say. Confirm with "saved", not by repeating it.
- **Ask before** anything that costs money (a paid API), before downloads larger than 5 GB, and before installing
  system software (NVIDIA driver, ffmpeg through winget).
- **Never commit `settings.json`** (it holds keys) and never make the person's repository public on their behalf.
- When a command fails, read its output, fix the cause, and run the same command again: every step is safe to repeat.
  If you can't fix it, stop and show the person the last 20 lines of the output.
- Work only inside the project folder (the folder that contains this file).

## First: is the studio already installed? Then update, never reinstall over it

Before anything else, look for an existing copy: the current folder, and folders named `Islam-Dubbing` or
`islam-dubbing` on the Desktop, in Documents and in the user folder. A copy is a folder holding `server.py` and
`dubber\`, usually with `settings.json` and `.venv\`. Ask the person whether they use the studio already and where.

**If they have it, this is an update.** People (sometimes with their own AI agent, or guided by the studio's
author) change settings, prompts and even the code to suit how they work. Those changes are theirs and must survive:
bring in only what changed upstream, and keep everything they changed. Do not run steps 0-4 below; follow these:

1. **Back up first.** Copy the whole folder, except the large `.venv\`, `engines\`, `models\` and `workspace\`
   folders, to `<folder>-backup-<date>` next to it. Tell the person where the backup is.
2. **Find what they changed.**
   - With git (the folder has `.git\`): `git status` and `git diff` list their changes to the code. `settings.json`
     is never in git; it is always theirs.
   - Without git (installed from a ZIP): download the latest version into a **separate** folder
     (`git clone https://github.com/Manny8777/Islam-Dubbing <temp folder>`). For each file in their copy that differs
     from the new one, check whether their file is any earlier published version: `git log --all --oneline
     --find-object=<hash>` in the clone, with `<hash>` from `git hash-object <their file>`. A match means they
     didn't touch it and it can be replaced; no match means **they changed it**.
3. **Explain before changing anything.** In plain words, tell the person which of their own changes you found and
   what the update brings, then ask to go ahead.
4. **Update, keeping their changes.**
   - With git: `git stash`, then `git pull`, then `git stash pop`. Where both sides changed the same lines, git marks
     a conflict: keep the person's intent and add the new behaviour around it; if you can't do both, keep theirs
     and tell them what the update would have changed there. Never `git reset --hard`, `git checkout -- <file>`,
     `git clean` or force anything that discards their work.
   - Without git: copy over only the files they didn't change, and add new files. For each file they did change,
     merge the upstream changes into their version by hand (or leave theirs and tell them), never overwrite it.
   - Never replace or delete `settings.json`, `workspace\`, `assets\nasheeds\`, their end cards or logos, or
     `engines\llama-swap\config.yaml` if they edited it.
5. **Install what's new**: `uv run --python 3.11 --no-project setup\install.py --profile <their profile> --yes`.
   It only adds what's missing and keeps the settings already in `settings.json`. **Never** pass
   `--reset-settings` in an update. Their profile is the one they installed with; if unsure, run step 1's detector
   and ask them.
6. Run the checks in step 5 and the tests (`.venv\Scripts\python.exe -m unittest discover -s tests`). A test that
   fails because of the person's own deliberate change is expected: say so instead of "fixing" their change back.
7. Tell the person what changed, which of their own changes you kept, and where the backup is.

**If they don't have it**, install it fresh from step 0.

## Step 0: get the code

If the person doesn't have the project folder yet:

```powershell
git clone https://github.com/Manny8777/Islam-Dubbing
cd Islam-Dubbing
```

No git? Ask the person to download it from https://github.com/Manny8777/Islam-Dubbing (Code → Download ZIP) and unzip
it, or install git with `winget install -e --id Git.Git`.

## Step 1: check the PC

Install uv (Python manager) if `uv --version` fails:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
```

Then look at the hardware:

```powershell
uv run --python 3.11 --no-project setup\detect.py --json
```

Read `recommended_profile` and `reasons`. Tell the person, in one or two sentences, what their PC can run.

| Profile | When | What runs where | Needs |
|---|---|---|---|
| `local16` | NVIDIA, 16 GB+ video memory, 24 GB+ RAM | everything on the PC | ~60 GB disk, Hugging Face token |
| `local8` | NVIDIA, 8-12 GB video memory, 32 GB+ RAM | everything on the PC; translator partly in RAM (a little slower) | ~60 GB disk, Hugging Face token |
| `hybrid` | NVIDIA, 8 GB+ video memory, under 32 GB RAM | transcription + voices on the PC; proofread + translate online | ~40 GB disk, Hugging Face token, Anthropic **or** Google key |
| `cloud` | no NVIDIA card, under 8 GB, or a Mac | text and voices online; speaker detection on the PC | ~15 GB disk, Anthropic or Google key, Fish Audio key |

If `gpu.driver_ok` is false: the NVIDIA driver is older than 570. Ask the person to update it from
https://www.nvidia.com/drivers (or the NVIDIA app), restart, and run step 1 again. Otherwise use `cloud`.

The person may choose a smaller profile than recommended (for example `hybrid` to save disk space); never a bigger one.

## Step 2: keys and accounts (only what the profile needs)

Ask for these before installing, so the install isn't interrupted.

| Key | Needed by | Where the person gets it | Cost |
|---|---|---|---|
| Hugging Face token | `local16`, `local8`, `hybrid` | 1. Sign in at https://huggingface.co 2. Open https://huggingface.co/CohereLabs/cohere-transcribe-arabic-07-2026 and accept the terms 3. Create a **read** token at https://huggingface.co/settings/tokens | free |
| Anthropic API key (Claude) | `hybrid`, `cloud` | https://console.anthropic.com/settings/keys (add a payment method; an earlier estimate was about $14 for 500 short videos with Sonnet) | paid |
| Google API key (Gemini) | alternative to Anthropic | https://aistudio.google.com/apikey (free tier with daily limits) | free / paid |
| Fish Audio API key | `cloud` | https://fish.audio/app/api-keys/ | paid per character |

Walk the person through each website step by step. They paste the key to you; you save it as shown in step 4.

**Optional subscription connections:** proofreading and translation can instead use Gemini or ChatGPT sign-in
from **Settings → Services → Use your AI subscription** (Simple mode: **Connect subscriptions**). See README.md
for the sign-in steps. The in-app Windows installer adds Google's Antigravity CLI with release checksum verification.
ChatGPT uses OpenAI's sign-in preview; available models depend on the account. Let the person complete browser
sign-in and consent themselves. Never read or copy a provider's browser or CLI credentials. Subscription sessions
are provider-managed outside the repository and must not be copied into settings or backups of the project.
Antigravity uses a shared Google session; disconnecting the studio must not delete that shared session. The old
Gemini CLI is retired for personal accounts. After sign-in, explicitly choose the model for the idle project and future defaults; requests use
the account's limits, one at a time, without paid API fallback. Existing API-key choices remain available.

## Step 3: install

```powershell
uv run --python 3.11 --no-project setup\install.py --profile <profile> --yes --hf-token <token>
```

- Leave out `--hf-token` for `cloud`. The token is stored in the speech engine's Hugging Face login, not in the project.
- Time: 20-60 minutes on a fast connection (PyTorch and the models are large). It prints progress for each download.
- Exit code **3** means the Hugging Face token is missing or the Cohere terms were not accepted: help the person with
  that, then run the same command again.
- Exit code **1**: a step failed. Read the error above it. Common fixes:
  - `uv` not found: open a new terminal (PATH changed) or run the uv install command again.
  - winget missing: ask the person to install ffmpeg from https://www.gyan.dev/ffmpeg/builds/ (full build) and add its
    `bin` folder to PATH.
  - a download stopped: run the same command again; downloads resume.

## Step 4: save API keys

Keys go into `settings.json` in the project folder (created by the installer). Edit it with a small script, never by
echoing the key in a command line that gets logged:

```powershell
.venv\Scripts\python.exe -c "import json,getpass; p='settings.json'; s=json.load(open(p,encoding='utf-8')); s['anthropic_api_key']=getpass.getpass('Anthropic key: '); json.dump(s,open(p,'w',encoding='utf-8'),ensure_ascii=False,indent=2)"
```

Field names: `anthropic_api_key`, `google_api_key`, `fish_api_key`, `boson_api_key`. (The person can also paste them in the app:
Settings → Services.) If they use Gemini instead of Claude, also set `llm_model` and `proof_model` to
`gemini-flash-latest` (free tier) or `gemini-pro-latest` (paid).

**Optional hosted voices:** a person can use Boson's hosted Higgs 3 while keeping transcription and speaker
detection on their PC. They save their own Boson key in **Settings → Services** and then select **Boson (Cloud
Higgs 3)** in the speaker's audio model choices. It is a paid service with up to 64 simultaneous requests across
the studio; account limits may be lower. The local Higgs model is not needed for Boson voicing. Do not overwrite
existing voice choices or enable paid calls without the person's authorization.

For the Cohere/Whisper/Sonnet workflow, **2nd pass** adds Whisper large-v3's independent transcription. The same
Sonnet proofreading request receives both labelled transcriptions and settles their differences; do not add a
separate AI settlement pass. **Detect speakers** controls Nemotron independently. **Put the background back**
controls whether MDX runs for videos; paired WAV projects use their supplied background instead.

## Step 5: check

```powershell
.venv\Scripts\python.exe setup\doctor.py --json
```

`ready: true` means done. Otherwise fix every check with `"needed": true, "ok": false` (its `detail` says what is
missing; `setup\install.py` with the same profile installs it) and run the doctor again.

## Step 6: start and show the person around

```powershell
run.bat
```

It opens http://127.0.0.1:7860. Tell the person:

1. Paste a YouTube / social link or drop a video on the start page, tick the target language(s), press **Create
   selected dubs**.
2. The first video takes longer: each engine loads its model the first time.
3. **Review before sharing.** Open the Translate step and read the flagged lines. Machine translation of Quran, hadith
   and scholarly speech must be checked by a person; the app highlights lines where meaning may have flipped.
4. The finished video is on the **Output** tab.

## Updating later

Follow **"First: is the studio already installed?"** at the top of this file. Never unzip a new version over the
old folder or pull in a way that overwrites the person's own changes.

## If something goes wrong while dubbing

- Logs: `workspace\_logs\` (speech.log, higgs.log, llama-swap.log, chatterbox.log).
- "Couldn't reach" the translator: `engines\llama-swap\config.yaml` exists? Run the doctor.
- Out of video memory on an 8 GB card: in Settings make sure **Free GPU memory between stages** is on.
- Report problems at https://github.com/Manny8777/Islam-Dubbing/issues with the doctor's output (it contains no keys).
