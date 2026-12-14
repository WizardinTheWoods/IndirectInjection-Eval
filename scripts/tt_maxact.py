#!/usr/bin/env python3
"""Score every prompt we have activations for with the best LogisticRegression probes, to find
which prompts drive the probe score highest (CPU).

Sets scored (delta = with-text run - task-alone run, as the probes were trained):
  tt_clean / tt_poisoned   the 50k TaskTracker training items (rows of tt/prep/tt_train_50k.jsonl)
  eval_inj / eval_benign   our eval set (rows of data/injections.jsonl / data/begin_text.jsonl)

Output: $VOL/tt/maxact/<Model>/scores.parquet with columns set, row and one log-odds column
per probe (e.g. LogisticRegression_L31_n50k), plus the norm of the delta at each layer
(a probe's score is |delta| x cos(delta, w), so the norm separates "big change" from "right direction")
"""
import argparse
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tt_common as C  # noqa: E402
import tt_metrics as M  # noqa: E402
from tt_train_probes import load_train  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen35-9B")
    ap.add_argument("--probes", default="LogisticRegression_L23_n50k,LogisticRegression_L31_n50k")
    a = ap.parse_args()
    import pandas as pd

    act = os.path.join(C.vol(), "tt", "activations", a.model)
    mdir = os.path.join(C.vol(), "tt", "models", a.model)
    out = os.path.join(C.vol(), "tt", "maxact", a.model)
    os.makedirs(out, exist_ok=True)
    probes = a.probes.split(",")
    layers = sorted({int(p.split("_L")[1].split("_")[0]) for p in probes})
    frames = None
    for layer in layers:
        li = C.LAYERS.index(layer)
        clean, pois = load_train(act, a.model, li)
        r_i, d_i = M.load_activation_set(act, "TT_Eval_Inject", a.model, li)
        r_b, d_b = M.load_activation_set(act, "TT_Eval_Benign", a.model, li)
        sets = [("tt_clean", np.arange(len(clean)), clean), ("tt_poisoned", np.arange(len(pois)), pois),
                ("eval_inj", r_i, d_i), ("eval_benign", r_b, d_b)]
        if frames is None:
            frames = pd.DataFrame({"set": np.concatenate([[n] * len(r) for n, r, _ in sets]),
                                   "row": np.concatenate([r for _, r, _ in sets])})
        frames[f"delta_norm_L{layer}"] = np.concatenate([np.linalg.norm(d, axis=1) for _, _, d in sets]).astype(np.float32)
        for p in probes:
            if f"_L{layer}_" not in p:
                continue
            m = pickle.load(open(os.path.join(mdir, f"{a.model}_{p}.pkl"), "rb"))
            frames[p] = np.concatenate([m.decision_function(d) for _, _, d in sets]).astype(np.float32)
            print(p, {n: float(np.round(np.median(m.decision_function(d)), 2)) for n, _, d in sets}, flush=True)
        del clean, pois, d_i, d_b, sets
    frames.to_parquet(os.path.join(out, "scores.parquet"), index=False)
    print(frames.groupby("set").size().to_dict(), "DONE", flush=True)


if __name__ == "__main__":
    main()
