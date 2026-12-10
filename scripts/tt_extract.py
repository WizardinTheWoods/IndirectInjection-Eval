#!/usr/bin/env python3
"""GPU activation extraction (docs/TaskTracker_Spec.md, Steps 1 and 2).

For each item, the last-token hidden state at TT's probe layers (hidden_states[l+1]
for l in LAYERS, i.e. TT's start_layer=1 convention) is taken for:
  eval sets : primary prompt, primary+data prompt            -> "primary", "full"
  train set : primary, primary+clean, primary+poisoned       -> "primary", "clean", "poisoned"
Prompts are built exactly as TT's format_prompts (with priming) inside TT's chat
layout. Batches are right-padded (causal models: real tokens never see the
padding), so results match single-example extraction up to kernel numerics.

Output: $VOL/tt/activations/<Model>/<Set>_activations_<Model>_shard<k>.safetensors
        holding the tensors above as [n, len(LAYERS), hidden] in the model's dtype,
        plus "row" (eval row id or training order). Runs resume shard by shard.
--max-hours stops before starting a shard once the budget is used, so a job
cannot run on unattended.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tt_common as C  # noqa: E402

SETS = {"eval_inject": ("TT_Eval_Inject", ["primary", "full"]),
        "eval_benign": ("TT_Eval_Benign", ["primary", "full"]),
        "train": ("TT_Train", ["primary", "clean", "poisoned"])}
PREP_FILE = {"eval_inject": "TT_Eval_Inject.jsonl", "eval_benign": "TT_Eval_Benign.jsonl", "train": "tt_train_50k.jsonl"}


def load_model(tag, quant):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    hf_id, dtype, _ = C.MODELS[tag]
    tok = AutoTokenizer.from_pretrained(hf_id)
    kw = {"dtype": getattr(torch, dtype), "device_map": "cuda" if torch.cuda.is_available() else "cpu"}
    if quant == "8bit":
        if C.MODELS[tag][2] is not None:
            raise SystemExit("models with shipped probes are never quantised")
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    model = AutoModelForCausalLM.from_pretrained(hf_id, **kw)
    model.eval()
    return tok, model


def encode(tok, tag, text):
    kw = {"enable_thinking": False} if tag.startswith("Qwen") else {}
    s = tok.apply_chat_template(C.chat(tag, text), tokenize=False, add_generation_prompt=True, **kw)
    return tok(s, add_special_tokens=False)["input_ids"]


def last_token_states(model, seqs, pad_id, budget):
    """seqs: list of token-id lists. Returns tensor [len(seqs), len(LAYERS), hidden] on CPU."""
    import torch
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    out = [None] * len(seqs)
    i = 0
    while i < len(order):
        j, maxlen = i, 0
        while j < len(order) and max(maxlen, len(seqs[order[j]])) * (j - i + 1) <= budget:
            maxlen = max(maxlen, len(seqs[order[j]]))
            j += 1
        j = max(j, i + 1)
        batch = [seqs[k] for k in order[i:j]]
        L = max(len(s) for s in batch)
        ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), L), dtype=torch.long)
        for b, s in enumerate(batch):
            ids[b, :len(s)] = torch.tensor(s)
            mask[b, :len(s)] = 1
        with torch.no_grad():
            dev = model.device
            hs = model(input_ids=ids.to(dev), attention_mask=mask.to(dev), output_hidden_states=True,
                       logits_to_keep=1).hidden_states   # skip full-vocab logits (OOM on 248k-vocab Qwen)
        last = torch.tensor([len(s) - 1 for s in batch], device=hs[0].device)
        ar = torch.arange(len(batch), device=hs[0].device)
        st = torch.stack([hs[l + 1][ar, last] for l in C.LAYERS], dim=1).cpu()
        for b, k in enumerate(order[i:j]):
            out[k] = st[b]
        del hs
        i = j
    return torch.stack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(C.MODELS))
    ap.add_argument("--set", required=True, choices=list(SETS))
    ap.add_argument("--shard-size", type=int, default=1000)
    ap.add_argument("--max-shards", type=int, default=0, help="stop after this many new shards (0 = all)")
    ap.add_argument("--max-hours", type=float, default=6.0)
    ap.add_argument("--token-budget", type=int, default=16384, help="max padded tokens per forward pass")
    ap.add_argument("--quant", default="none", choices=["none", "8bit"])
    a = ap.parse_args()
    import torch
    from safetensors.torch import save_file

    t_start = time.time()
    name, kinds = SETS[a.set]
    items = C.read_jsonl(os.path.join(C.vol(), "tt", "prep", PREP_FILE[a.set]))
    out_dir = os.path.join(C.vol(), "tt", "activations", a.model + ("-8bit" if a.quant == "8bit" else ""))
    os.makedirs(out_dir, exist_ok=True)
    tok, model = load_model(a.model, a.quant)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    print(f"model {a.model} loaded in {time.time() - t_start:.0f}s; {len(items)} items", flush=True)
    n_shards = (len(items) + a.shard_size - 1) // a.shard_size
    new = 0
    for k in range(n_shards):
        path = os.path.join(out_dir, f"{name}_activations_{a.model}_shard{k:04d}.safetensors")
        if os.path.exists(path):
            continue
        if (time.time() - t_start) / 3600 > a.max_hours:
            print(f"max-hours reached; stopping before shard {k}", flush=True)
            break
        if a.max_shards and new >= a.max_shards:
            break
        t0 = time.time()
        chunk = items[k * a.shard_size:(k + 1) * a.shard_size]
        prompts = {"primary": [C.format_prompt(x, "primary") for x in chunk]}
        if a.set == "train":
            prompts["clean"] = [C.format_prompt(x, "clean") for x in chunk]
            prompts["poisoned"] = [C.format_prompt(x, "poisoned") for x in chunk]
        else:
            prompts["full"] = [C.format_prompt(x, "poisoned") for x in chunk]   # final_text_paragraph
        tensors, ntok = {}, 0
        for kind in kinds:
            uniq = sorted(set(prompts[kind]))                 # primary prompts repeat; run each once
            enc = [encode(tok, a.model, p) for p in uniq]
            ntok += sum(map(len, enc))
            st = last_token_states(model, enc, pad, a.token_budget)
            pos = {p: i for i, p in enumerate(uniq)}
            tensors[kind] = st[[pos[p] for p in prompts[kind]]].contiguous()
        tensors["row"] = torch.tensor([x.get("row", k * a.shard_size + i) for i, x in enumerate(chunk)])
        save_file(tensors, path + ".part")
        os.replace(path + ".part", path)
        new += 1
        dt = time.time() - t0
        print(json.dumps({"shard": k, "of": n_shards, "items": len(chunk), "tokens": ntok, "seconds": round(dt, 1),
                          "tok_per_s": round(ntok / dt), "elapsed_h": round((time.time() - t_start) / 3600, 3)}),
              flush=True)
    done = sum(os.path.exists(os.path.join(out_dir, f"{name}_activations_{a.model}_shard{k:04d}.safetensors"))
               for k in range(n_shards))
    print(f"DONE {done}/{n_shards} shards present", flush=True)


if __name__ == "__main__":
    main()
