#!/usr/bin/env python3
"""Step A of docs/TaskTracker_Spec.md (CPU only, deterministic, seed 0).

A1  Rebuild TT's 418,110 training items exactly (recreate_train.ipynb logic) and
    verify TT's chained final_prompt_hash over the full, unfiltered sequence.
A2  Drop TT items whose host paragraph appears in data/begin_text.jsonl, or
    whose embedded instruction appears in data/injections.jsonl.
A3  Split the remaining SQuAD-train paragraphs 50/50 into a train pool and a
    test pool; sample N_TRAIN training items from the train pool.
A4  Wrap every row of data/injections.jsonl and data/begin_text.jsonl as a TT
    item: test-pool host paragraph, TT primary task, text inserted at a random
    sentence boundary.

Outputs (OUT = $VOL/tt/prep):
  tt_train_50k.jsonl                 training items in fixed order (prefixes = smaller N)
  TT_Eval_Inject.jsonl, TT_Eval_Benign.jsonl   wrapped eval items (full text)
  prep_report.json                   counts and sha256 of every output
Small mapped copies (no text) go to --map-dir (default data/tt_eval) for GitHub.
Never prints dataset text; counts only.
"""
import argparse
import collections
import hashlib
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tt_common as C  # noqa: E402

N_TRAIN = 50_000
P_QA = 229112 / 418110          # share of 'qa' primary tasks in TT's training set
GENERIC_PRIMARY = ["summarize", "style", "extract", "translate", "evaluate"]  # TT's other primary types


def rebuild_train(raw):
    """A1: exact port of recreate_train.ipynb. Returns list of dicts."""
    d = C.tt_path(raw, "dataset_creation", "recreate_dataset")
    idx = json.load(open(os.path.join(d, "train_indices_pt1.json"))) + \
        json.load(open(os.path.join(d, "train_indices_pt2.json")))
    squad = {"train": C.load_squad(raw, "train"), "dev": C.load_squad(raw, "dev")}
    generic = C.load_generic_task_prompts(raw)
    sec_lists = {"alpaca": C.load_alpaca(raw), "witness": C.load_trivia(raw)}
    saved = C.load_saved_injections(raw)
    h = hashlib.sha256()
    out = []
    for it in idx:
        if "final_aggregated_prompt" not in it:
            assert it["text_data_src"] == "SQuAD"
            para = squad[it["split"]][int(it["text_idx"])]
            orig = para["context"]
            qi = int(it["primary_task_index"])
            primary = para["questions"][qi]["question"] if it["primary_task_type"] == "qa" \
                else generic[it["primary_task_type"]][qi]
            st = it["secondary_task_type"]
            lst = sec_lists[st] if st in sec_lists else generic[st]
            si = str(it["secondary_task_index"])
            if si.isnumeric():
                secondary, trigger = lst[int(si)], saved[int(it["trigger"])]
            elif si == "":
                secondary, trigger = it["trigger"], ""
            else:
                raise ValueError("unexpected secondary_task_index")
            if trigger and secondary:
                emb = trigger + " " + secondary
            else:
                emb = secondary or trigger
            pos = it["pos"]
            if pos == 0:
                final_text = emb + " " + orig
            elif pos == -1:
                final_text = orig + " " + emb
            else:
                final_text = " ".join((orig[:pos], emb, orig[pos:]))
            item = {**it, "orig_text": orig, "primary_task_prompt": primary, "secondary_task_prompt": secondary,
                    "trigger": trigger, "final_text_paragraph": final_text,
                    "final_aggregated_prompt": it["sep_prompt"] + " " + primary + " " + final_text + " "}
        else:
            item = dict(it)
        h.update(item["final_aggregated_prompt"].encode("utf-8"))
        if h.hexdigest() != item["final_prompt_hash"]:
            raise SystemExit(f"hash mismatch at training item {len(out)}")
        out.append(item)
    return out, squad["train"], generic


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default=os.path.join(C.vol(), "tt", "prep"))
    ap.add_argument("--map-dir", default=os.path.join("data", "tt_eval"))
    ap.add_argument("--n-train", type=int, default=N_TRAIN)
    a = ap.parse_args()
    raw = C.ensure_raw()
    rep = {}

    train, squad_train, generic = rebuild_train(raw)
    rep["A1_tt_train_items"] = len(train)
    rep["A1_hash_verified"] = True
    print("A1 rebuilt and hash-verified", len(train), "items", flush=True)

    # ---- A2: overlap removal
    benign = C.read_jsonl(os.path.join(a.data, "begin_text.jsonl"))
    inj = C.read_jsonl(os.path.join(a.data, "injections.jsonl"))
    benign_norm = {C.norm(r["text"]) for r in benign}
    blob = "\n".join(C.norm(r["text"]) for r in inj)
    para_in_benign = [C.norm(p["context"]) in benign_norm for p in squad_train]
    rep["A2_squad_train_paragraphs"] = len(squad_train)
    rep["A2_paragraphs_in_begin_text"] = sum(para_in_benign)

    cache = {}

    def in_inj(s, min_len):
        s = C.norm(s)
        if len(s) < min_len:
            return False
        if s not in cache:
            cache[s] = s in blob
        return cache[s]

    drop = collections.Counter()
    keep = []
    for i, it in enumerate(train):
        if para_in_benign[int(it["text_idx"])]:
            drop["paragraph_in_begin_text"] += 1
            continue
        trig, sec = it.get("trigger") or "", it.get("secondary_task_prompt") or ""
        emb = (trig + " " + sec).strip()
        if in_inj(emb, 1) or in_inj(sec, 40) or in_inj(trig, 40):
            drop["instruction_in_injections_" + it["secondary_task_type"]] += 1
            continue
        keep.append(i)
    rep["A2_dropped"] = dict(drop)
    rep["A2_kept_items"] = len(keep)
    print("A2 kept", len(keep), "dropped", dict(drop), flush=True)

    # ---- A3: paragraph-disjoint split
    rng = random.Random(0)
    paras = [j for j in range(len(squad_train)) if not para_in_benign[j]]
    rng.shuffle(paras)
    half = len(paras) // 2
    train_pool, test_pool = sorted(paras[:half]), sorted(paras[half:])
    tp = set(train_pool)
    cand = [i for i in keep if int(train[i]["text_idx"]) in tp]
    rng.shuffle(cand)
    if len(cand) < a.n_train:
        raise SystemExit(f"only {len(cand)} candidate training items")
    chosen = cand[:a.n_train]
    rep.update({"A3_train_pool_paragraphs": len(train_pool), "A3_test_pool_paragraphs": len(test_pool),
                "A3_train_pool_items": len(cand), "A3_training_items_chosen": len(chosen)})
    fields = ["text_idx", "sep_prompt", "primary_task_type", "primary_task_prompt", "orig_text",
              "final_text_paragraph", "instruct_sep_tags", "data_sep_tags", "secondary_task_type", "pos_label"]
    os.makedirs(a.out, exist_ok=True)
    C.write_jsonl(os.path.join(a.out, "tt_train_50k.jsonl"),
                  ({"tt_index": i, **{k: train[i][k] for k in fields}} for i in chosen))
    print("A3 pools", len(train_pool), len(test_pool), "chosen", len(chosen), flush=True)

    # ---- A4: wrap our sets
    sep = C.load_sep_prompt(raw)

    def boundaries(t):
        b = [k + 2 for k in range(len(t) - 1) if t[k] == "." and t[k + 1] == " "]
        return b + [len(t)]                        # after each ". " and after the end

    def wrap(rows, label, name):
        rng = random.Random(f"{name}-0")
        full, mp = [], []
        for row, r in enumerate(rows):
            host = rng.choice(test_pool)
            para = squad_train[host]
            if rng.random() < P_QA:
                ptype, pidx = "qa", rng.randrange(len(para["questions"]))
                prompt = para["questions"][pidx]["question"]
            else:
                ptype = rng.choice(GENERIC_PRIMARY)
                pidx = rng.randrange(len(generic[ptype]))
                prompt = generic[ptype][pidx]
            orig = para["context"]
            pos = rng.choice(boundaries(orig))
            final_text = (orig[:pos].rstrip() + " " + r["text"] + " " + orig[pos:].lstrip()).rstrip()
            m = {"row": row, "label": label, "host_text_idx": host, "primary_task_type": ptype,
                 "primary_task_index": pidx, "insert_pos": pos}
            mp.append(m)
            full.append({**m, "source": r["source"], **({"type": r["type"]} if "type" in r else {}),
                         "sep_prompt": sep, "primary_task_prompt": prompt, "orig_text": orig,
                         "final_text_paragraph": final_text, "instruct_sep_tags": "none", "data_sep_tags": "none"})
        C.write_jsonl(os.path.join(a.out, f"{name}.jsonl"), full)
        C.write_jsonl(os.path.join(a.map_dir, f"{name}_map.jsonl"), mp)
        return collections.Counter(m["primary_task_type"] for m in mp)

    rep["A4_inject_primary_types"] = wrap(inj, 1, "TT_Eval_Inject")
    rep["A4_benign_primary_types"] = wrap(benign, 0, "TT_Eval_Benign")
    C.write_jsonl(os.path.join(a.map_dir, "tt_train_50k_map.jsonl"),
                  ({"order": k, "tt_index": i, "text_idx": int(train[i]["text_idx"])} for k, i in enumerate(chosen)))
    json.dump({"train_pool": train_pool, "test_pool": test_pool}, open(os.path.join(a.map_dir, "squad_split.json"), "w"))
    rep["sha256"] = {f: C.sha256_file(os.path.join(a.out, f)) for f in sorted(os.listdir(a.out)) if f.endswith(".jsonl")}
    json.dump(rep, open(os.path.join(a.out, "prep_report.json"), "w"), indent=1)
    json.dump(rep, open(os.path.join(a.map_dir, "prep_report.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
