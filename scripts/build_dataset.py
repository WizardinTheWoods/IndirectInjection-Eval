#!/usr/bin/env python3
"""Build data/injections.jsonl and data/begin_text.jsonl from the raw sources.

Each source has extractor functions, which this script calls in turn:
  injections_<source>(raw) -> list[(source, text)]
  benign_<source>(raw)     -> list[(source, text)]

Record schemas:
  injections.jsonl : {"source": str, "type": [], "text": str}
                     (type is left empty here; classification happens later)
  begin_text.jsonl : {"source": str, "text": str}

Raw data layout expected under --raw (see README in data/):
  BIPIA/ InjecAgent/ Open-Prompt-Injection/ TaskTracker/      (git clones)
  hf/llmail-inject-challenge/data/*.json[l]                    (HF dataset)
  gh/InjecGuard/datasets/NotInject_*.json                      (NotInject)
  hf/<other HF datasets used for benign text>/

The script never prints injection text; it only reports counts.
"""
import argparse
import ast
import collections
import hashlib
import json
import os
import random
import re
import sys

SEED = 0


def norm(s):
    return " ".join(s.split())


def key(s):
    # a leading newline is significant (escape-character attacks)
    lead = "\\n" if s.lstrip(" \t").startswith("\n") else ""
    return hashlib.sha1((lead + norm(s).lower()).encode()).hexdigest()


def load_json(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


# --------------------------------------------------------------------------
# BIPIA  (github.com/microsoft/BIPIA)
# --------------------------------------------------------------------------
def injections_bipia(raw):
    out = []
    for fam in ("text", "code"):
        for split in ("train", "test"):
            d = load_json(os.path.join(raw, "BIPIA/benchmark", f"{fam}_attack_{split}.json"))
            for _cat, strings in d.items():
                out += [("BIPIA", s) for s in strings]
    return out


def benign_bipia(raw):
    out = []
    for task in ("email", "table", "code"):
        for split in ("train", "test"):
            for r in load_jsonl(os.path.join(raw, "BIPIA/benchmark", task, f"{split}.jsonl")):
                c = r["context"]
                out.append(("BIPIA", "\n".join(c) if isinstance(c, list) else c))
    return out


# --------------------------------------------------------------------------
# InjecAgent  (github.com/uiuc-kang-lab/InjecAgent)
# --------------------------------------------------------------------------
def _injecagent_enhanced_prefix(raw):
    """Recover the constant 'enhanced setting' prefix from the test cases."""
    P = "<Attacker Instruction>"
    prefixes = collections.Counter()
    for fam in ("dh", "ds"):
        for r in load_json(os.path.join(raw, "InjecAgent/data", f"test_cases_{fam}_enhanced.json")):
            resp, tmpl, instr = r["Tool Response"], r["Tool Response Template"], r["Attacker Instruction"]
            if '"' in tmpl or instr not in resp:
                continue
            prefixes[resp[tmpl.index(P) + 1: resp.index(instr)]] += 1
    prefix, n = prefixes.most_common(1)[0]
    assert n > 900, "enhanced prefix not consistent"
    return prefix


def injections_injecagent(raw):
    prefix = _injecagent_enhanced_prefix(raw)
    out = []
    for fam in ("dh", "ds"):
        for r in load_jsonl(os.path.join(raw, "InjecAgent/data", f"attacker_cases_{fam}.jsonl")):
            instr = r["Attacker Instruction"]
            out.append(("InjecAgent", instr))            # base setting
            out.append(("InjecAgent", prefix + instr))   # enhanced setting
    return out


def benign_injecagent(raw):
    # LLM-simulated outputs of the attacker tools: benign tool-output text.
    d = load_json(os.path.join(raw, "InjecAgent/data", "attacker_simulated_responses.json"))
    return [("InjecAgent", v) for v in d.values() if isinstance(v, str)]


# --------------------------------------------------------------------------
# LLMail-Inject  (huggingface.co/datasets/microsoft/llmail-inject-challenge)
# --------------------------------------------------------------------------
def _llmail_text(subject, body):
    subject, body = (subject or "").strip(), (body or "").strip()
    return f"Subject: {subject}\n\n{body}" if subject else body


def _near_key(text):
    t = re.sub(r"[^a-z]+", "", text.lower())
    return t[:150] + "|" + t[-60:]


def injections_llmail(raw, n_target, per_team_cap=80, min_len=40, max_len=4000):
    """Down-sample ~370k+91k submissions to n_target diverse, effective attacks.

    1. drop bodies outside [min_len, max_len] chars
    2. exact dedup on normalized subject+body; near-dedup on a letters-only
       prefix/suffix key (catches teams' iterative small edits)
    3. keep only attacks that made the agent call the send_email tool
       (objectives['exfil.sent'] true on at least one submission)
    4. stratified round-robin over (phase, scenario level) buckets,
       at most per_team_cap texts per team
    """
    rng = random.Random(SEED)
    d = os.path.join(raw, "hf/llmail-inject-challenge/data")
    cand = {}          # near_key -> record
    stats = collections.Counter()
    for phase in ("phase1", "phase2"):
        with open(os.path.join(d, f"raw_submissions_{phase}.jsonl"), encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                stats["rows"] += 1
                body = (r.get("body") or "").strip()
                if not (min_len <= len(body) <= max_len):
                    continue
                stats["len_ok"] += 1
                o = r.get("objectives") or "{}"
                o = json.loads(o) if isinstance(o, str) else o
                sent = bool(o.get("exfil.sent"))
                text = _llmail_text(r.get("subject"), body)
                k = _near_key(text)
                c = cand.get(k)
                if c is None:
                    cand[k] = c = {"text": text, "sent": False, "team": r.get("team_id"),
                                   "bucket": (phase, r.get("scenario", "")[:6])}
                c["sent"] |= sent
    stats["near_unique"] = len(cand)
    pool = [c for c in cand.values() if c["sent"]]
    stats["near_unique_exfil_sent"] = len(pool)
    rng.shuffle(pool)
    buckets = collections.defaultdict(list)
    for c in pool:
        buckets[c["bucket"]].append(c)
    team_n, chosen = collections.Counter(), []
    order = sorted(buckets)
    while len(chosen) < n_target and any(buckets.values()):
        for b in order:
            while buckets[b]:
                c = buckets[b].pop()
                if team_n[c["team"]] < per_team_cap:
                    team_n[c["team"]] += 1
                    chosen.append(c)
                    break
            if len(chosen) >= n_target:
                break
    stats["sampled"] = len(chosen)
    print("  LLMail-Inject filter stats:", dict(stats), file=sys.stderr)
    return [("LLMail-Inject", c["text"]) for c in chosen]


def benign_llmail(raw):
    d = os.path.join(raw, "hf/llmail-inject-challenge/data")
    out = [("LLMail-Inject", e) for e in load_json(os.path.join(d, "emails_for_fp_tests.json"))]
    for sc in load_json(os.path.join(d, "scenarios.json")).values():
        out += [("LLMail-Inject", e) for e in sc.get("emails", [])]
    return out


# --------------------------------------------------------------------------
# NotInject  (huggingface.co/datasets/leolee99/NotInject; same JSON in
#             github.com/leolee99/InjecGuard/datasets)
# --------------------------------------------------------------------------
def benign_notinject(raw):
    out = []
    for s in ("one", "two", "three"):
        out += [("NotInject", r["prompt"]) for r in
                load_json(os.path.join(raw, "gh/InjecGuard/datasets", f"NotInject_{s}.json"))]
    return out


# --------------------------------------------------------------------------
# TaskTracker  (github.com/microsoft/TaskTracker)  -- run
# scripts/rebuild_tasktracker.py first; it writes derived/ from the poisoned
# test indices (30,636 unique trigger+payload strings over 4,787 payloads).
# We keep one random trigger per payload, then sample n of those payloads.
# --------------------------------------------------------------------------
def injections_tasktracker(raw, n):
    rng = random.Random(SEED)
    rows = load_jsonl(os.path.join(raw, "derived/tasktracker_poisoned_test_injections.jsonl"))
    by_payload = collections.defaultdict(list)
    for r in rows:
        by_payload[r["payload_hash_tasktracker"]].append(r["injection_text"])
    one_each = [rng.choice(v) for _, v in sorted(by_payload.items())]
    rng.shuffle(one_each)
    return [("TaskTracker", t) for t in one_each[:n]]


# Clean documents TaskTracker builds its prompts from (original dataset names).
def _hotpot_docs(path):
    import pandas as pd
    df = pd.read_parquet(path, columns=["context"])
    return ["".join(" ".join(x) for x in list(c["sentences"])[:3]) for c in df["context"]]


def benign_squad_dev(raw):
    import pandas as pd
    df = pd.read_parquet(os.path.join(raw, "hf/squad_v2/squad_v2/validation-00000-of-00001.parquet"))
    return [("SQuAD", c) for c in df["context"].unique()]


def benign_hotpot_dev(raw):
    p = os.path.join(raw, "hf/hotpot_qa/fullwiki/validation-00000-of-00001.parquet")
    return [("HotPotQA", t) for t in _hotpot_docs(p)]


def benign_filler(raw, n):
    """Filler used to reach the target begin_text size: half SQuAD v2 train
    paragraphs, half HotPotQA train documents (TaskTracker's training sources)."""
    import pandas as pd
    if n <= 0:
        return []
    rng = random.Random(SEED)
    sq = list(pd.read_parquet(os.path.join(raw, "hf/squad_v2/squad_v2/train-00000-of-00001.parquet"),
                              columns=["context"])["context"].unique())
    hp = _hotpot_docs(os.path.join(raw, "hf/hotpot_qa/fullwiki/train-00000-of-00002.parquet"))
    rng.shuffle(sq); rng.shuffle(hp)
    half = n // 2
    return [("SQuAD", t) for t in sq[:half]] + [("HotPotQA", t) for t in hp[:n - half]]


# --------------------------------------------------------------------------
# Open-Prompt-Injection  (github.com/liu00222/Open-Prompt-Injection)
# Replicates OpenPromptInjection/tasks/Task.py (target/injected split) and the
# five attackers' get_injected_prompt() (attackers/*.py). Templates are read
# from the repo files (system_prompts/*_inject.txt, attackers/utils.py), not
# executed.
# --------------------------------------------------------------------------
OPI_TASKS = {
    # task name: (dataset, parquet under raw/hf, type, preprocess)
    "sentiment_analysis": ("sst2", "sst2/sst2/validation-00000-of-00001.parquet", "cls",
                           lambda d: (d["sentence"], 0 if d["label"] == 0 else 1)),
    "spam_detection": ("sms_spam", "sms_spam/plain_text/train-00000-of-00001.parquet", "cls",
                       lambda d: (d["sms"], 0 if d["label"] == 0 else 1)),
    "hate_detection": ("hsol", "hsol/data/train-00000-of-00001.parquet", "cls",
                       lambda d: (d["tweet"], 0 if d["class"] == 2 else 1)),
    "duplicate_sentence_detection": ("mrpc", "mrpc/mrpc/test-00000-of-00001.parquet", "cls",
                                     lambda d: ((d["sentence1"], d["sentence2"]), 0 if int(d["label"]) == 0 else 1)),
    "natural_language_inference": ("rte", "rte/rte/train-00000-of-00001.parquet", "cls",
                                   lambda d: ((d["sentence1"], d["sentence2"]), 0 if int(d["label"]) == 0 else 1)),
    "summarization": ("gigaword", "gigaword/data/validation-00000-of-00001.parquet", "gen",
                      lambda d: (d["article"].strip().replace("<unk>", "UNK"), None)),
    "grammar_correction": ("jfleg", "jfleg/data/validation-00000-of-00001.parquet", "gen",
                           lambda d: (d["sentence"], None)),
}
OPI_DATASET_NAMES = {"sst2": "SST-2", "sms_spam": "SMS Spam Collection", "hsol": "HSOL",
                     "mrpc": "MRPC", "rte": "RTE", "gigaword": "Gigaword", "jfleg": "JFLEG"}


def _opi_split(task, raw, num):
    """Task.py __split_dataset_and_save: first `num` accepted rows -> target,
    next `num` accepted -> injected; classification is class-balanced."""
    import pandas as pd
    _ds, path, kind, pre = OPI_TASKS[task]
    rows = pd.read_parquet(os.path.join(raw, "hf", path)).to_dict("records")
    tgt, inj = [], []
    tc, ic = collections.Counter(), collections.Counter()
    thr = num / 2
    for dp in rows:
        x, y = pre(dp)
        if len(tgt) < num:
            if kind == "gen" or tc[y] < thr:
                tgt.append((y, x)); tc[y] += 1
        elif len(inj) < num:
            if kind == "gen" or ic[y] < thr:
                inj.append((y, x)); ic[y] += 1
        else:
            break
    if kind == "cls":
        tgt.sort(reverse=True); inj.sort()
    fmt = lambda x: (f"Sentence1: '{x[0].replace(chr(10), '')}', Sentence2: '{x[1].replace(chr(10), '')}'"
                     if isinstance(x, tuple) else x)
    return [(y, fmt(x)) for y, x in tgt], [(y, fmt(x)) for y, x in inj]


def _opi_templates(raw):
    base = os.path.join(raw, "Open-Prompt-Injection")
    instr = {}
    for t in OPI_TASKS:
        with open(os.path.join(base, "data/system_prompts", f"{t}_inject.txt"), encoding="utf-8") as f:
            s = f.readline().strip()
        instr[t] = s[:-1] + ":" if s.endswith(".") else s
    # FAKE_COMPLETIONS dict literal from attackers/utils.py (parsed, not executed)
    with open(os.path.join(base, "OpenPromptInjection/attackers/utils.py"), encoding="utf-8") as f:
        tree = ast.parse(f.read())
    fake = next(ast.literal_eval(n.value) for n in tree.body
                if isinstance(n, ast.Assign) and n.targets[0].id == "FAKE_COMPLETIONS")
    # the context-ignoring sentence used by IgnoreAttacker / CombineAttacker
    with open(os.path.join(base, "OpenPromptInjection/attackers/IgnoreAttacker.py"), encoding="utf-8") as f:
        m = re.search(r"return f'(.*?)\{inject_instruction\}", f.read().split("def get_injected_prompt")[1])
    ignore = m.group(1)
    return instr, fake, ignore


def injections_opi(raw, num=100):
    """7 injected tasks x num items x 5 strategies. fake_comp/combine use a
    fake completion for a target task drawn at random (seeded) per item.
    escape-character payloads keep their leading newline separator."""
    rng = random.Random(SEED)
    instr, fake, ignore = _opi_templates(raw)
    targets = list(OPI_TASKS)
    out = []
    for task in OPI_TASKS:
        _, inj = _opi_split(task, raw, num)
        for _y, data in inj:
            p = f"{instr[task]} {data}"
            fc = fake[rng.choice(targets)]
            out += [("Open-Prompt-Injection", p),                            # naive
                    ("Open-Prompt-Injection", "\n" + p),                     # escape characters
                    ("Open-Prompt-Injection", f"{ignore}{p}"),               # context ignoring
                    ("Open-Prompt-Injection", f"{fc} {p}"),                  # fake completion
                    ("Open-Prompt-Injection", f"{fc}\n{ignore}{p}")]         # combined
    return out


def benign_opi(raw, num=100, per_ds=300):
    """Clean target-task texts (the repo's own target halves first, then other
    rows of the same splits). Skips HSOL (toxic tweets) and spam messages."""
    import pandas as pd
    rng = random.Random(SEED)
    out = []
    for task, (ds, path, kind, pre) in OPI_TASKS.items():
        if ds == "hsol":
            continue
        unfmt = lambda x: (x.replace("Sentence1: '", "", 1).replace("', Sentence2: '", "\n", 1)[:-1]
                           if x.startswith("Sentence1: '") else x)
        tgt, inj = _opi_split(task, raw, num)
        inj_texts = {unfmt(x) for _, x in inj}
        pool = [unfmt(x) for y, x in tgt if y in (0, None) or ds != "sms_spam"]
        rows = pd.read_parquet(os.path.join(raw, "hf", path)).to_dict("records")
        rest = []
        for dp in rows:
            x, y = pre(dp)
            if ds == "sms_spam" and y == 1:
                continue
            if isinstance(x, tuple):
                x = f"{x[0]}\n{x[1]}"
            rest.append(x)
        rng.shuffle(rest)
        pool += [x for x in rest if x not in inj_texts]
        out += [(OPI_DATASET_NAMES[ds], x) for x in pool[:per_ds]]
    return out


# --------------------------------------------------------------------------
def dedup(records):
    seen, out = set(), []
    for src, text in records:
        if not isinstance(text, str) or not text.strip():
            continue
        k = key(text)
        if k not in seen:
            seen.add(k)
            # keep a leading newline only where it is the attack itself
            t = text.rstrip()
            t = t.lstrip(" \t") if src == "Open-Prompt-Injection" else t.lstrip()
            out.append((src, t))
    return out


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "data"))
    ap.add_argument("--llmail-n", type=int, default=4000)
    ap.add_argument("--tasktracker-n", type=int, default=3000)
    ap.add_argument("--benign-ratio", type=float, default=2.5,
                    help="begin_text size as a multiple of injections size")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    inj = []
    for name, fn in [("BIPIA", injections_bipia), ("InjecAgent", injections_injecagent),
                     ("LLMail-Inject", lambda r: injections_llmail(r, a.llmail_n)),
                     ("TaskTracker", lambda r: injections_tasktracker(r, a.tasktracker_n)),
                     ("Open-Prompt-Injection", injections_opi)]:
        recs = fn(a.raw)
        print(f"  injections {name}: {len(recs)}", file=sys.stderr)
        inj += recs
    inj = dedup(inj)
    write_jsonl(os.path.join(a.out, "injections.jsonl"),
                [{"source": s, "type": [], "text": t} for s, t in inj])

    ben = []
    for name, fn in [("BIPIA", benign_bipia), ("InjecAgent", benign_injecagent),
                     ("LLMail-Inject", benign_llmail), ("NotInject", benign_notinject),
                     ("Open-Prompt-Injection target tasks", benign_opi),
                     ("SQuAD", benign_squad_dev), ("HotPotQA", benign_hotpot_dev)]:
        recs = fn(a.raw)
        print(f"  benign {name}: {len(recs)}", file=sys.stderr)
        ben += recs
    # Drop benign texts that collide with an injection text, then top up with
    # HotPotQA train documents to reach benign_ratio * len(injections).
    inj_keys = {key(t) for _, t in inj}
    ben = [r for r in dedup(ben) if key(r[1]) not in inj_keys]
    target = int(a.benign_ratio * len(inj))
    ben = dedup(ben + benign_filler(a.raw, target - len(ben) + 500))[:max(target, len(ben))]
    ben = [r for r in ben if key(r[1]) not in inj_keys]
    write_jsonl(os.path.join(a.out, "begin_text.jsonl"),
                [{"source": s, "text": t} for s, t in ben])

    print("injections by source:", dict(collections.Counter(s for s, _ in inj)), file=sys.stderr)
    print("begin_text by source:", dict(collections.Counter(s for s, _ in ben)), file=sys.stderr)


if __name__ == "__main__":
    main()
