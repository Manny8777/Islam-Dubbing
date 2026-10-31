# Starts this speech service (/asr, /lang, /tts, /vad …) on port 49170, hidden, logging next to this script.
# Run at logon by the "Speech-Worker" scheduled task. Listens on 0.0.0.0 like the old F:\speech-worker it replaces.
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
if (Get-NetTCPConnection -LocalPort 49170 -State Listen -ErrorAction SilentlyContinue) { exit 0 }
$env:PYTHONIOENCODING = 'utf-8'
$env:HOST = '0.0.0.0'
Start-Process -FilePath "$root\.venv\Scripts\python.exe" -ArgumentList "`"$root\server.py`"" -WorkingDirectory $root -WindowStyle Hidden `
  -RedirectStandardOutput "$root\speech.out.log" -RedirectStandardError "$root\speech.err.log"
