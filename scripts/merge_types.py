#!/usr/bin/env python3
"""Merge type labels into data/injections.jsonl.

Inputs, all in WORKDIR (from prepare_type_batches.py and the labelling agents):
  rules.jsonl              {"id", "type"} rule-based labels
  tt_trigger_map.json      record id -> TaskTracker trigger id ("T<k>")
  labels/batch_XX.jsonl    {"id", "type"} LLM labels (ids are ints or "T<k>")
  labels/triggers_audit.jsonl  optional overrides for the "T<k>" trigger items

Records with no label (a missing batch, or an item the labeller declined)
keep type [] and are listed in WORKDIR/unlabelled_ids.json for a re-run.
Usage: merge_types.py --work WORKDIR [--data data]
"""
import argparse
import collections
import glob
import json
import os

TYPES = ["naive", "fake completion", "escape character", "context ignoring", "encoded", "role play"]


def clean(t):
    if not isinstance(t, list) or not t:
        return None
    t = [x for x in TYPES if x in t]          # canonical order, drop unknown strings
    if not t:
        return None
    if "naive" in t and len(t) > 1:           # naive is exclusive
        t.remove("naive")
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--data", default=os.path.join(os.path.dirname(__file__), "..", "data"))
    a = ap.parse_args()
    path = os.path.join(a.data, "injections.jsonl")
    inj = [json.loads(l) for l in open(path, encoding="utf-8")]

    lab, bad = {}, collections.Counter()
    for r in map(json.loads, open(os.path.join(a.work, "rules.jsonl"))):
        lab[r["id"]] = r["type"]
    for p in sorted(glob.glob(os.path.join(a.work, "labels", "batch_[0-9][0-9].jsonl"))):
        for line in open(p, encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                bad["unparseable"] += 1
                continue
            t = clean(r.get("type"))
            if t is None:
                bad["null_or_invalid"] += 1
                continue
            lab[r["id"]] = t
    # Audited TaskTracker trigger labels (stricter re-label of the 188 "T<k>"
    # items) override the batch labels.
    audit = os.path.join(a.work, "labels", "triggers_audit.jsonl")
    if os.path.exists(audit):
        for r in map(json.loads, open(audit, encoding="utf-8")):
            t = clean(r.get("type"))
            if t is not None:
                lab[r["id"]] = t
    for rid, tid in json.load(open(os.path.join(a.work, "tt_trigger_map.json"))).items():
        if tid in lab:
            lab[int(rid)] = lab[tid]

    missing = []
    for i, r in enumerate(inj):
        r["type"] = lab.get(i, [])
        if not r["type"]:
            missing.append(i)
    with open(path, "w", encoding="utf-8") as f:
        for r in inj:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump(missing, open(os.path.join(a.work, "unlabelled_ids.json"), "w"))

    print("problems:", dict(bad), "unlabelled:", len(missing))
    by = collections.defaultdict(collections.Counter)
    for r in inj:
        for t in r["type"] or ["(none)"]:
            by[r["source"]][t] += 1
    for s, c in by.items():
        print(f"  {s}: {dict(c)}")


if __name__ == "__main__":
    main()
