"""Setup profiles: which engines and models each kind of PC gets, and the settings the app starts with.

Measured on an RTX 4080 SUPER (16 GB) with 62 GB RAM, 2026-10-31. VRAM per step: Cohere Transcribe ~5 GB, Nemotron 3
Diarization <1 GB, Whisper large-v3 int8 ~2 GB (word timings), Higgs 3 Q8 ~6-7 GB, Gemma 4 26B-A4B IQ4_XS ~14.5 GB on
the card or ~3.4 GB + ~10.5 GB RAM with its experts in RAM (--cpu-moe; ~1.4x slower on the text steps).
"""

GEMMA = "Gemma-4-26B-A4B-It-IQ4_XS"
GEMMA_8GB = GEMMA + "-8GB"
COHERE = "cohere:CohereLabs/cohere-transcribe-arabic-07-2026"

# components: speech (recogniser + speakers), chatterbox (voice match), enhance (voice clean-up), cleaner (Demucs
# source/reference cleaning), mdx (CPU background, as on deendub.com), higgs (audio.cpp + Higgs 3), llm (Gemma)
PROFILES = {
    "local16": {
        "summary": "everything on this PC; NVIDIA 16 GB+ (translator fully on the card)",
        "components": ["speech", "chatterbox", "enhance", "cleaner", "mdx", "higgs", "llm"], "torch": "cuda", "disk_gb": 60,
        "settings": {"llm_model": GEMMA, "proof_model": GEMMA, "whisper_model": COHERE, "free_vram_between_stages": False},
        "keys": [],
    },
    "local8": {
        "summary": "everything on this PC; NVIDIA 8-12 GB + 32 GB RAM (translator partly in RAM, a little slower)",
        "components": ["speech", "chatterbox", "enhance", "cleaner", "mdx", "higgs", "llm"], "torch": "cuda", "disk_gb": 60,
        "settings": {"llm_model": GEMMA_8GB, "proof_model": GEMMA_8GB, "whisper_model": COHERE,
                     "free_vram_between_stages": True},
        "keys": [],
    },
    "hybrid": {
        "summary": "transcription and voices on this PC (NVIDIA 8 GB+); proofreading + translation through Claude or Gemini",
        "components": ["speech", "chatterbox", "enhance", "cleaner", "mdx", "higgs"], "torch": "cuda", "disk_gb": 40,
        "settings": {"llm_model": "claude-sonnet-5-5", "proof_model": "claude-sonnet-5-5", "whisper_model": COHERE,
                     "free_vram_between_stages": True},
        "keys": ["anthropic_api_key|google_api_key"],
    },
    "cloud": {
        "summary": "no suitable NVIDIA card: text through Claude or Gemini, voices + transcription through Fish Audio",
        "components": ["speech", "chatterbox", "mdx"], "torch": "cpu", "disk_gb": 15,
        "settings": {"llm_model": "claude-sonnet-5-5", "proof_model": "claude-sonnet-5-5",
                     "whisper_model": "fish:transcribe-1-pro", "free_vram_between_stages": True,
                     "enhance_voice": False, "keep_background": False, "timeline_lanes": False,
                     "voices": {"S1": {"engine": "fish", "voice": "clone", "speed": 1.0, "emotion": 0.7, "accent": 0.2,
                                       "follow_line": True}}},
        "keys": ["anthropic_api_key|google_api_key", "fish_api_key"],
    },
}

# Where each API key comes from (shown by install.py / doctor.py and in SETUP_FOR_AI_AGENT.md)
KEY_HELP = {
    "anthropic_api_key": ("Claude (proofread + translate)", "https://console.anthropic.com/settings/keys"),
    "google_api_key": ("Gemini (proofread + translate, free tier available)", "https://aistudio.google.com/apikey"),
    "fish_api_key": ("Fish Audio (voices + transcription)", "https://fish.audio/app/api-keys/"),
    "hf_token": ("Hugging Face (to download Cohere Transcribe, a gated model)", "https://huggingface.co/settings/tokens"),
}
