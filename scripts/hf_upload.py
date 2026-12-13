#!/usr/bin/env python3
"""Upload the full experiment data from the Modal Volume to a Hugging Face dataset repo.

  --check   print who the token belongs to, its role, and the repo's visibility and files; upload nothing
  (default) upload $VOL/tt/** (activations, prep, models, results, lowN) plus this repo's data/
            folder, and write a dataset card. Third-party downloads ($VOL/raw) and the model
            weight cache ($VOL/hf_cache) are never uploaded.

Usage: hf_upload.py --repo <user>/<name> [--check] [--only tt/results,tt/lowN]
Needs HF_TOKEN with write access (Modal secret ii-hf).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tt_common as C  # noqa: E402

CARD = """
# Indirect prompt-injection detection: TaskTracker-style probes

Full data behind https://github.com/WizardinTheWoods/IndirectInjection-Eval (branch
`claude/ecstatic-keller-y1bij4`). The GitHub repo holds code, metrics, figures and row-number
maps; this repo holds the large files.

**Warning:** much of the text here is prompt-injection attack data. Treat every text field as
untrusted input. Do not feed it to an agent with tools.

| Path | Contents |
|---|---|
| `data/` | `injections.jsonl` (10,874), `begin_text.jsonl` (27,185 benign), filter results, eval maps |
| `tt/prep/` | TaskTracker 50k training items used, and our eval sets wrapped in TaskTracker format (`TT_Eval_Inject.jsonl`, `TT_Eval_Benign.jsonl`) |
| `tt/activations/<Model>/` | last-token residual activations, layers [0, 7, 15, 23, 31], safetensors shards of 1,000 rows. Eval shards: `primary`, `full`, `row`. Train shards: `primary`, `clean`, `poisoned`, `row`. delta = full - primary (or clean/poisoned - primary) |
| `tt/models/<Model>/` | trained probes (sklearn pickles; MLPs also as fp16 safetensors), thresholds, training logs |
| `tt/results/` | per-row scores: full copies (original record + scores) and row maps. `*_raw` / `*_logit` columns are unbounded decision values; use them for ranking, since `*_score` probabilities are rounded to 6 decimals and tie at 1.0 |
| `tt/lowN/` | low-data experiment: probes trained on 1 to 1,000 items, 10 random draws each, with shuffled-label and random-direction controls |

Models: Phi-3-mini-4k-instruct (bf16; TaskTracker's shipped probes) and Qwen3.5-9B (bf16; probes trained here).

Source datasets keep their own licenses: BIPIA, TaskTracker, Open-Prompt-Injection, InjecAgent,
LLMail-Inject, NotInject, SQuAD v2 (CC BY-SA 4.0), HotPotQA (CC BY-SA 4.0), and the GLUE/SMS
Spam/JFLEG/Gigaword texts bundled in Open-Prompt-Injection. Check those licenses before reuse.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--only", default="", help="comma-separated subpaths of the Volume to upload, e.g. tt/results")
    a = ap.parse_args()
    import huggingface_hub
    if not hasattr(huggingface_hub.HfApi, "upload_large_folder"):
        # the Modal image pins an older huggingface_hub; fetch a newer one into a temp dir
        import importlib
        import subprocess
        import tempfile
        print("huggingface_hub", huggingface_hub.__version__, "lacks upload_large_folder; installing newer", flush=True)
        tgt = tempfile.mkdtemp()
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--target", tgt, "huggingface_hub>=0.30,<1"])
        sys.path.insert(0, tgt)
        for k in [k for k in sys.modules if k == "huggingface_hub" or k.startswith("huggingface_hub.")]:
            del sys.modules[k]
        huggingface_hub = importlib.import_module("huggingface_hub")
        print("now using huggingface_hub", huggingface_hub.__version__, flush=True)
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    who = api.whoami()
    role = (who.get("auth", {}).get("accessToken", {}) or {}).get("role")
    info = api.repo_info(a.repo, repo_type="dataset", files_metadata=False)
    print("token user:", who.get("name"), "| role:", role, "| repo private:", info.private,
          "| files:", len(info.siblings or []), flush=True)
    if a.check:
        return
    if role not in ("write", "admin", "fineGrained"):
        sys.exit("token cannot write: update the Modal secret ii-hf with a write token")

    vol = C.vol()
    only = [p.strip("/") for p in a.only.split(",") if p.strip()]
    targets = only or ["tt"]
    for t in targets:
        assert t == "tt" or t.startswith("tt/"), "only paths under tt/ are uploaded"
    allow = [f"{t}/**" for t in targets]
    print("uploading", allow, flush=True)
    api.upload_large_folder(repo_id=a.repo, repo_type="dataset", folder_path=vol, allow_patterns=allow,
                            ignore_patterns=["**/.cache/**", "**/__pycache__/**"], print_report=True,
                            print_report_every=120)
    if not only:
        api.upload_folder(repo_id=a.repo, repo_type="dataset", folder_path="data", path_in_repo="data",
                          commit_message="Add source data, filter results and eval maps from GitHub")
        old = ""
        try:
            old = open(api.hf_hub_download(a.repo, "README.md", repo_type="dataset")).read()
        except Exception:
            pass
        header = old.split("---", 2)[1] if old.startswith("---") and old.count("---") >= 2 else ""
        card = (f"---{header}---\n" if header else "") + CARD
        api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=a.repo,
                        repo_type="dataset", commit_message="Dataset card")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
