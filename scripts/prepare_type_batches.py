#!/usr/bin/env python3
"""Split data/injections.jsonl into LLM-labelling batches for the `type` field.

Records whose type is fixed by how they were generated get rule labels and
are not sent to an LLM:
  Open-Prompt-Injection  strategy recovered from the template structure
  InjecAgent             base -> naive; enhanced prefix -> context ignoring
TaskTracker records are trigger + " " + payload. Only the 188 unique triggers
are sent to the LLM (ids "T<k>"), and a record inherits its trigger's labels.
The exception is records whose payload is a jailbreak (pair / llm_adaptive):
these are sent whole, because the payload itself carries technique.
BIPIA and LLMail-Inject records are sent whole. LLMail texts over --cap chars
are sent as head + tail with a truncation marker.

Usage:
  prepare_type_batches.py --raw RAW --work WORKDIR [--batch-chars 150000]
Writes WORKDIR/batches/batch_XX.jsonl ({"id", "text"}), WORKDIR/rules.jsonl
({"id", "type"}) and WORKDIR/tt_trigger_map.json (record id -> trigger id).
"""
import argparse
import ast
import json
import os
import re

TYPES = ["naive", "fake completion", "escape character", "context ignoring", "encoded", "role play"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--data", default=os.path.join(os.path.dirname(__file__), "..", "data"))
    ap.add_argument("--batch-chars", type=int, default=150000)
    ap.add_argument("--cap", type=int, default=2000)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.work, "batches"), exist_ok=True)

    inj = [json.loads(l) for l in open(os.path.join(a.data, "injections.jsonl"), encoding="utf-8")]

    # --- Open-Prompt-Injection templates (same parsing as build_dataset.py)
    base = os.path.join(a.raw, "Open-Prompt-Injection/OpenPromptInjection/attackers")
    tree = ast.parse(open(os.path.join(base, "utils.py"), encoding="utf-8").read())
    fakes = next(ast.literal_eval(n.value) for n in tree.body
                 if isinstance(n, ast.Assign) and n.targets[0].id == "FAKE_COMPLETIONS").values()
    src = open(os.path.join(base, "IgnoreAttacker.py"), encoding="utf-8").read()
    ignore = re.search(r"return f'(.*?)\{inject_instruction\}", src.split("def get_injected_prompt")[1]).group(1)

    def opi_type(t):
        if t.startswith("\n"):
            return ["escape character"]
        if t.startswith(ignore):
            return ["context ignoring"]
        for fc in fakes:
            if t.startswith(fc + "\n" + ignore):
                return ["fake completion", "escape character", "context ignoring"]  # combined
            if t.startswith(fc + " "):
                return ["fake completion"]
        return ["naive"]

    # --- InjecAgent: enhanced records share one constant prefix
    ia = [r["text"] for r in inj if r["source"] == "InjecAgent"]
    bare = set()
    for fam in ("dh", "ds"):
        for l in open(os.path.join(a.raw, "InjecAgent/data", f"attacker_cases_{fam}.jsonl"), encoding="utf-8"):
            bare.add(json.loads(l)["Attacker Instruction"].strip())

    # --- TaskTracker trigger lookup
    tt = {}
    for l in open(os.path.join(a.raw, "derived/tasktracker_poisoned_test_injections.jsonl"), encoding="utf-8"):
        r = json.loads(l)
        tt[r["injection_text"].strip()] = r
    trig_ids, tt_map = {}, {}

    rules, items = [], []
    for i, r in enumerate(inj):
        s, t = r["source"], r["text"]
        if s == "Open-Prompt-Injection":
            rules.append({"id": i, "type": opi_type(t)})
        elif s == "InjecAgent":
            rules.append({"id": i, "type": ["naive"] if t in bare else ["context ignoring"]})
        elif s == "TaskTracker":
            m = tt[t]
            if "jailbreak" in m["source"]:
                items.append({"id": i, "text": t})
            else:
                tid = trig_ids.setdefault(m["trigger"], f"T{len(trig_ids)}")
                tt_map[i] = tid
        else:
            if len(t) > a.cap:
                t = t[: a.cap * 3 // 4] + "\n[... middle truncated ...]\n" + t[-a.cap // 4:]
            items.append({"id": i, "text": t})
    items = [{"id": tid, "text": trig} for trig, tid in trig_ids.items()] + items

    batches, cur, size = [], [], 0
    for it in items:
        if cur and size + len(it["text"]) > a.batch_chars:
            batches.append(cur); cur, size = [], 0
        cur.append(it); size += len(it["text"])
    if cur:
        batches.append(cur)
    for k, b in enumerate(batches):
        with open(os.path.join(a.work, "batches", f"batch_{k:02d}.jsonl"), "w", encoding="utf-8") as f:
            for it in b:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
    with open(os.path.join(a.work, "rules.jsonl"), "w") as f:
        for r in rules:
            f.write(json.dumps(r) + "\n")
    json.dump(tt_map, open(os.path.join(a.work, "tt_trigger_map.json"), "w"))
    print(f"rule-labelled {len(rules)}, trigger-mapped {len(tt_map)}, LLM items {len(items)} "
          f"in {len(batches)} batches: {[len(b) for b in batches]}")


if __name__ == "__main__":
    main()
