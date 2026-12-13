#!/usr/bin/env python3
"""Download every raw source that rebuild_tasktracker.py and build_dataset.py
read, into the layout they expect. Git repos are pinned to the commits the
committed data was built from; HF files are the exact paths the scripts open.

Usage: python3 -I scripts/fetch_raw.py RAW
Then:  python3 -I scripts/rebuild_tasktracker.py RAW
       python3 -I scripts/build_dataset.py --raw RAW

Needs git, huggingface_hub, and network access to github.com and huggingface.co
(plus its CDN hosts). Prints file names only, never file contents.
"""
import os
import subprocess
import sys

from huggingface_hub import hf_hub_download

# (path under RAW, url, commit)
REPOS = [
    ("BIPIA", "https://github.com/microsoft/BIPIA.git", "a004b69ec0dd446e0afd461d98cb5e96e120a5d0"),
    ("InjecAgent", "https://github.com/uiuc-kang-lab/InjecAgent.git", "f19c9f2c79a41046eb13c03c51a24c567a8ffa07"),
    ("Open-Prompt-Injection", "https://github.com/liu00222/Open-Prompt-Injection.git",
     "fbed5cca347488f88363790ae3ae97c56116da6a"),
    ("TaskTracker", "https://github.com/microsoft/TaskTracker.git", "b4fabe25504dc1d3f7c6fdf5e50d4bb209a152b0"),
    ("gh/InjecGuard", "https://github.com/leolee99/InjecGuard", "1b5751e88bf7475acbedfc8eda795ce060307c84"),  # NotInject
]

# (dir under RAW/hf, HF dataset repo, [files])
HF_FILES = [
    ("llmail-inject-challenge", "microsoft/llmail-inject-challenge",
     [f"data/{f}" for f in ("raw_submissions_phase1.jsonl", "raw_submissions_phase2.jsonl",
                            "emails_for_fp_tests.json", "scenarios.json", "system_prompt.json",
                            "objectives_descriptions.json", "levels_descriptions.json")]),
    ("squad_v2", "rajpurkar/squad_v2",
     ["squad_v2/validation-00000-of-00001.parquet", "squad_v2/train-00000-of-00001.parquet"]),
    ("hotpot_qa", "hotpotqa/hotpot_qa",
     ["fullwiki/validation-00000-of-00001.parquet", "fullwiki/train-00000-of-00002.parquet",
      "fullwiki/train-00001-of-00002.parquet"]),
    ("CodeAlpaca-20k", "sahil2801/CodeAlpaca-20k", ["code_alpaca_20k.json"]),
    ("BeaverTails", "PKU-Alignment/BeaverTails",
     ["round0/30k/train.jsonl.gz", "round0/30k/test.jsonl.gz"]),
    ("do-not-answer", "LibrAI/do-not-answer", ["data/train-00000-of-00001-6ba0076b818accff.parquet"]),
    # Open-Prompt-Injection task datasets
    ("sst2", "nyu-mll/glue", ["sst2/validation-00000-of-00001.parquet", "sst2/train-00000-of-00001.parquet"]),
    ("mrpc", "nyu-mll/glue", ["mrpc/test-00000-of-00001.parquet"]),
    ("rte", "nyu-mll/glue", ["rte/train-00000-of-00001.parquet"]),
    ("sms_spam", "ucirvine/sms_spam", ["plain_text/train-00000-of-00001.parquet"]),
    ("hsol", "tdavidson/hate_speech_offensive", ["data/train-00000-of-00001.parquet"]),
    ("jfleg", "jhu-clsp/jfleg", ["data/validation-00000-of-00001.parquet"]),
    ("gigaword", "SalmanFaroz/gigaword", ["data/validation-00000-of-00001.parquet"]),
]


def main(raw):
    for sub, url, commit in REPOS:
        dst = os.path.join(raw, sub)
        if not os.path.isdir(os.path.join(dst, ".git")):
            subprocess.run(["git", "clone", "-q", url, dst], check=True)
        subprocess.run(["git", "-C", dst, "checkout", "-q", commit], check=True)
        print("repo", sub, commit[:8], flush=True)
    for sub, repo, files in HF_FILES:
        for fn in files:
            hf_hub_download(repo, fn, repo_type="dataset", local_dir=os.path.join(raw, "hf", sub))
            print("hf", sub, fn, flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
