"""Transcribe WAV clips with Audar-ASR-V1-Turbo in its own environment (its model code needs transformers 4.57.6,
while the speech engine runs a newer one).

stdin: {"repo": "...", "clips": ["a.wav", ...]}   stdout (last line): JSON list of texts, one per clip
"""
import json
import sys

import librosa
import torch
from transformers import AutoModelForCausalLM, AutoProcessor

SYSTEM = "فرّغ الكلام العربي التالي."          # "Transcribe the following Arabic speech."


def main():
    job = json.loads(sys.stdin.read())
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoProcessor.from_pretrained(job["repo"], trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(job["repo"], trust_remote_code=True,
                                                 dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
    conv = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": [{"type": "audio"}]}]
    prompt = proc.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
    out = []
    with torch.inference_mode():
        for path in job["clips"]:
            audio, _ = librosa.load(path, sr=16000, mono=True)
            inputs = proc(text=prompt, audio=audio, sampling_rate=16000, return_tensors="pt").to(model.device)
            inputs["input_features"] = inputs["input_features"].to(model.dtype)
            res = model.generate(**inputs, max_new_tokens=440, do_sample=False)
            ids = res.sequences if hasattr(res, "sequences") else res      # this model returns a result object
            if isinstance(ids, (tuple, list)):
                ids = ids[0]
            n = inputs["input_ids"].shape[1]
            new = ids[:, n:] if ids.shape[1] > n else ids                  # drop the prompt if it was echoed
            out.append(proc.batch_decode(new, skip_special_tokens=True)[0].strip())
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
