#!/usr/bin/env python3
"""Smoke test for the Modal job runner: reports the software and hardware a job
sees, checks Hugging Face access, and writes a marker file to the Volume."""
import json, os, platform, time
import torch, transformers
from huggingface_hub import HfApi, hf_hub_download

info = {"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "python": platform.python_version(),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "cuda": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
api = HfApi(token=os.environ.get("HF_TOKEN"))
info["hf_auth"] = bool(api.whoami().get("name"))
for m in ["microsoft/Phi-3-mini-4k-instruct", "Qwen/Qwen3.5-9B", "meta-llama/Meta-Llama-3-8B-Instruct"]:
    try:
        hf_hub_download(m, "config.json", token=os.environ.get("HF_TOKEN"))
        info[m] = "ok"
    except Exception as e:
        info[m] = type(e).__name__
vol = os.environ.get("VOL", "/vol")
os.makedirs(f"{vol}/smoke", exist_ok=True)
json.dump(info, open(f"{vol}/smoke/smoke.json", "w"), indent=1)
print(json.dumps(info, indent=1))
