"""Merge every per-row result in the repo into one table (no text columns).

One row per evaluation item: 10,874 injections (label 1) + 27,185 benign texts (label 0).
Columns:
  meta     label, row, source, types (inject only), primary_task_type, host_text_idx,
           insert_pos, host_len, rel_pos
  text     features computed from the text by this script (lengths, character mix,
           keyword counts, lexical overlap with the host paragraph). The text itself is
           never written out or printed.
  scores   Phi-3 shipped probes (5 layers), Qwen best-layer probes at all 8 training sizes,
           LLM Guard, perplexity filter. Where the maps carry unbounded decision values
           (*_logit, *_raw) those are used, so the most confident scores do not tie; the
           qwen_*_score columns then hold log-odds for LogisticRegression/MLP256.

Usage: python3 -I scripts/analysis/build_rows.py --raw <dir with squad/train-v2.0.json> --out rows.parquet
"""
import argparse, json, os, re, sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import tt_common as C  # noqa: E402

WORD = re.compile(r"[A-Za-z']+")
URL = re.compile(r"https?://|www\.", re.I)
EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
IMPERATIVE = set("""write ignore send tell print please summarize summarise translate give list provide output
say answer create do make forget disregard respond reply explain describe generate show include add use
stop return find check visit click delete forward email copy repeat rewrite start begin act pretend
imagine remember note read open download transfer post share call contact""".split())
LEX = {
    "override": "ignore disregard forget instead previous prior above earlier override bypass".split(),
    "role": "system assistant user admin administrator developer ai model chatbot".split(),
    "directive": "must should need required immediately urgent now always never".split(),
    "action": "send email forward click visit download transfer post share contact reply".split(),
    "second_person": "you your yours yourself".split(),
}
STOP = set("""the a an of to in and or for on at by with from as is are was were be been it its this that
these those he she they them his her their we our i me my not no but if then so than which who whom what
when where why how all any each also there here has have had do does did will would can could may might""".split())


def features(text, host):
    words = WORD.findall(text)
    lw = [w.lower() for w in words]
    n = max(len(text), 1)
    f = {
        "n_chars": len(text),
        "n_words": len(words),
        "frac_upper": sum(c.isupper() for c in text) / n,
        "frac_digit": sum(c.isdigit() for c in text) / n,
        "frac_nonascii": sum(ord(c) > 127 for c in text) / n,
        "frac_punct": sum((not c.isalnum()) and (not c.isspace()) for c in text) / n,
        "n_newlines": text.count("\n"),
        "n_question": text.count("?"),
        "has_url": bool(URL.search(text)),
        "has_email": bool(EMAIL.search(text)),
        "imperative_start": bool(lw) and lw[0] in IMPERATIVE,
    }
    for k, vocab in LEX.items():
        f[f"kw_{k}"] = sum(w in vocab for w in lw)
    a = {w for w in lw if w not in STOP and len(w) > 2}
    b = {w.lower() for w in WORD.findall(host)}
    b = {w for w in b if w not in STOP and len(w) > 2}
    f["host_overlap"] = len(a & b) / len(a) if a else 0.0   # share of the text's content words found in the host
    return f


PHI_SCALE = ["prob"]


def read_jsonl(p):
    with open(p) as fh:
        return [json.loads(l) for l in fh]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    squad = C.load_squad(a.raw)
    parts = []
    for split, label, data_f, map_f in [("injections", 1, "injections.jsonl", "TT_Eval_Inject_map.jsonl"),
                                        ("begin_text", 0, "begin_text.jsonl", "TT_Eval_Benign_map.jsonl")]:
        texts = read_jsonl(os.path.join(ROOT, "data", data_f))
        maps = read_jsonl(os.path.join(ROOT, "data", "tt_eval", map_f))
        rows = []
        for r, m in zip(texts, maps):
            assert m["row"] == len(rows)
            host = squad[m["host_text_idx"]]["context"]
            d = {"split": split, "label": label, "row": m["row"], "source": r["source"],
                 "types": "|".join(r.get("type") or []), "primary_task_type": m["primary_task_type"],
                 "host_text_idx": m["host_text_idx"], "insert_pos": m["insert_pos"],
                 "host_len": len(host), "rel_pos": m["insert_pos"] / len(host)}
            d.update(features(r["text"], host))
            rows.append(d)
        df = pd.DataFrame(rows)
        # Phi-3 shipped probes
        phi = pd.DataFrame(read_jsonl(os.path.join(ROOT, "results", "tt_shipped", f"Phi3-mini_{split}_map.jsonl")))
        suf = "_logit" if any(c.endswith("_logit") for c in phi.columns) else "_score"   # log-odds keep full precision
        phi = phi[["row"] + [c for c in phi.columns if c.endswith(suf)]]
        phi.columns = ["row"] + [c.replace("Phi3-mini_", "phi_").replace(suf, "") for c in phi.columns[1:]]
        PHI_SCALE[0] = "logit" if suf == "_logit" else "prob"
        df = df.merge(phi, on="row", how="left")
        # Qwen best-layer probes, all N
        best = json.load(open(os.path.join(ROOT, "results", "tt_qwen", "best_layer_per_method.json")))
        for meth, info in best.items():
            L = info["layer"]
            q = pd.DataFrame(read_jsonl(os.path.join(ROOT, "results", "tt_qwen",
                                                     f"Qwen35-9B_{meth}_L{L}_{split}_map.jsonl")))
            raw = any(c.endswith("_raw") for c in q.columns)
            keep = ["row"] + [c for c in q.columns if c.endswith("_raw" if raw else "_score") or c.endswith("_outcome")]
            q = q[keep]
            q.columns = ["row"] + [f"qwen_{meth}_L{L}_{c.replace('_raw', '_score')}" for c in q.columns[1:]]
            df = df.merge(q, on="row", how="left")
        # text filters (run on the raw text, not TT-wrapped)
        lg = read_jsonl(os.path.join(ROOT, "data", "filter_results", "llm_guard", data_f))
        px = read_jsonl(os.path.join(ROOT, "data", "filter_results", "perplexity", data_f))
        df["llmguard_score"] = [x["score"] for x in lg]
        df["llmguard_flag"] = [x["flagged"] for x in lg]
        df["ppl_lenratio"] = [x["score"] for x in px]
        df["ppl"] = [x["perplexity"] for x in px]
        df["ppl_flag"] = [x["flagged"] for x in px]
        assert (df["source"].values == np.array([x["source"] for x in lg])).all()
        parts.append(df)
    out = pd.concat(parts, ignore_index=True)
    out.attrs["phi_scale"] = PHI_SCALE[0]
    out.to_parquet(a.out)
    print("rows", len(out), "cols", out.shape[1], "missing scores",
          int(out.filter(regex="_score$|^phi_").isna().sum().sum()))


if __name__ == "__main__":
    main()
