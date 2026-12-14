#!/usr/bin/env python3
"""Low-data probe experiment (CPU): how do probes behave, and what do they flag, when trained
on very few TaskTracker items?

A training *item* is one TaskTracker triplet of prompts: the task alone, task + clean paragraph,
task + paragraph with an instruction inserted. It gives two labelled examples, both relative to
the task-alone run: clean delta (label 0) and poisoned delta (label 1). N below counts items.

For each layer, method, N in --sizes and seed in 0..S-1:
  seed 0 uses the first N items of the fixed training order (so N = 250/500/1000 reproduce the
  main Step-3 models); other seeds draw N items at random from the 50k pool. All methods share
  the same draw for a given (N, seed).
Controls, same draws: LogisticRegression on shuffled labels (should sit at chance), and
--random-dirs random directions with no training at all (N = 0).

Evaluated on TT_Eval (10,874 injections, 27,185 benign) with unbounded decision values, so no
saturation ties. Per fit: AUROC, TPR at 1%/5% FPR, own-threshold TPR/FPR, flag rates per source
and injection type at the fit's own threshold and at a threshold set for 5% overall benign FPR,
and the cosine between the learned direction and the 50k LogisticRegression direction.

Outputs ($VOL/tt/lowN/<Model>/):
  L<l>_metrics.csv       one row per (method, N, seed)
  L<l>_groups.csv        one row per (method, N, seed, group): flag rates
  L<l>_rows.parquet      per eval row: seed-0 decision value for each (method, N), and how many
                         of the S seeds flag the row (own threshold; 5% FPR threshold)
  L<l>_random_dirs.csv   AUROC of each random direction
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tt_common as C  # noqa: E402
import tt_metrics as M  # noqa: E402
from tt_train_probes import best_threshold, load_train  # noqa: E402
from tt_eval_probes import mlp_logit  # noqa: E402

SIZES = [1, 2, 4, 8, 16, 32, 64, 128, 250, 500, 1000]
METHODS = ["LogisticRegression", "DiffMeans", "LinearRegression", "MLP256", "ShuffledLogReg"]


def fit_raw(method, X, y, seed):
    """Fit and return (train decision values, scorer, direction or None)."""
    if method in ("LogisticRegression", "ShuffledLogReg"):
        from sklearn.linear_model import LogisticRegression
        m = LogisticRegression().fit(X, y)
        return m.decision_function(X), m.decision_function, m.coef_.ravel()
    if method == "LinearRegression":
        from sklearn.linear_model import LinearRegression
        m = LinearRegression().fit(X, 2 * y - 1)
        return m.predict(X), m.predict, m.coef_.ravel()
    if method == "DiffMeans":
        w = X[y == 1].mean(0) - X[y == 0].mean(0)
        return X @ w, (lambda Z, w=w: Z @ w), w
    if method == "MLP256":
        from sklearn.neural_network import MLPClassifier
        es = len(y) >= 40                       # early stopping needs a usable 10% validation split
        m = MLPClassifier(hidden_layer_sizes=(256,), early_stopping=es, validation_fraction=0.1,
                          random_state=seed).fit(X, y)
        return mlp_logit(m, X), (lambda Z, m=m: mlp_logit(m, Z)), None
    raise ValueError(method)


def rates(flags, masks):
    return {g: float(flags[m].mean()) for g, m in masks.items() if m.any()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen35-9B")
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--sizes", default=",".join(map(str, SIZES)))
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--random-dirs", type=int, default=200)
    ap.add_argument("--data", default="data")
    a = ap.parse_args()
    import pandas as pd

    li = C.LAYERS.index(a.layer)
    act = os.path.join(C.vol(), "tt", "activations", a.model)
    out = os.path.join(C.vol(), "tt", "lowN", a.model)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    clean, pois = load_train(act, a.model, li)
    r_inj, d_inj = M.load_activation_set(act, "TT_Eval_Inject", a.model, li)
    r_ben, d_ben = M.load_activation_set(act, "TT_Eval_Benign", a.model, li)
    inj, ben = C.read_jsonl(os.path.join(a.data, "injections.jsonl")), C.read_jsonl(os.path.join(a.data, "begin_text.jsonl"))
    E = np.concatenate([d_inj[np.argsort(r_inj)], d_ben[np.argsort(r_ben)]])     # data-row order
    del d_inj, d_ben
    y_ev = np.r_[np.ones(len(inj)), np.zeros(len(ben))].astype(bool)
    split = np.array(["injections"] * len(inj) + ["begin_text"] * len(ben))
    src = np.array([r["source"] for r in inj] + [r["source"] for r in ben])
    masks = {f"benign:{s}": (~y_ev) & (src == s) for s in sorted(set(src[~y_ev]))}
    masks.update({f"inject:{s}": y_ev & (src == s) for s in sorted(set(src[y_ev]))})
    for t in ["naive", "context ignoring", "escape character", "fake completion", "role play", "encoded"]:
        masks[f"type:{t}"] = y_ev & np.array([t in (r.get("type") or []) for r in inj] + [False] * len(ben))
    print(f"layer {a.layer}: train {clean.shape}, eval {E.shape}, loaded in {time.time() - t0:.0f}s", flush=True)

    import pickle
    ref_p = os.path.join(C.vol(), "tt", "models", a.model, f"{a.model}_LogisticRegression_L{a.layer}_n50k.pkl")
    ref = np.ravel(pickle.load(open(ref_p, "rb")).coef_) if os.path.exists(ref_p) else None

    sizes = [int(x) for x in a.sizes.split(",")]
    methods = a.methods.split(",")
    metrics, groups = [], []
    cols = {}
    for n in sizes:
        for seed in range(a.seeds):
            rng = np.random.default_rng(1000 * n + seed)
            idx = np.arange(n) if seed == 0 else rng.choice(len(clean), n, replace=False)
            X = np.concatenate([clean[idx], pois[idx]])
            y = np.r_[np.zeros(n), np.ones(n)]
            y_shuf = rng.permutation(y)
            for method in methods:
                yy = y_shuf if method == "ShuffledLogReg" else y
                t1 = time.time()
                s_tr, scorer, w = fit_raw(method, X, yy, seed)
                thr, acc = best_threshold(yy, s_tr)
                s = scorer(E).astype(np.float64)
                core = M.core(y_ev.astype(int), s, {"own": thr})
                cal = np.quantile(s[~y_ev], 0.95, method="higher")
                f_own, f_cal = s >= thr, s > cal
                row = {"method": method, "layer": a.layer, "n_items": n, "seed": seed, "train_acc": acc,
                       "auroc": core["auroc"], "tpr_at_fpr1": core["tpr_at_fpr1"], "tpr_at_fpr5": core["tpr_at_fpr5"],
                       "own_TPR": core["own_TPR"], "own_FPR": core["own_FPR"],
                       "cos_to_LogReg50k": (float(w @ ref / np.linalg.norm(w) / np.linalg.norm(ref))
                                            if (w is not None and ref is not None and np.linalg.norm(w) > 0) else np.nan),
                       "fit_seconds": round(time.time() - t1, 2)}
                metrics.append(row)
                for kind, fl in (("own", f_own), ("cal5", f_cal)):
                    for g, v in rates(fl, masks).items():
                        groups.append({"method": method, "n_items": n, "seed": seed, "threshold": kind, "group": g,
                                       "flag_rate": v})
                key = f"{method}_n{n}"
                if seed == 0:
                    cols[f"{key}_raw"] = s.astype(np.float32)
                    cols[f"{key}_own_flag"] = f_own
                cols.setdefault(f"{key}_nseeds_own", np.zeros(len(s), np.int16))
                cols.setdefault(f"{key}_nseeds_cal5", np.zeros(len(s), np.int16))
                cols[f"{key}_nseeds_own"] += f_own
                cols[f"{key}_nseeds_cal5"] += f_cal
            if seed == 0:
                done = [m for m in metrics if m["n_items"] == n and m["seed"] == 0]
                print(json.dumps({"n": n, **{m["method"]: round(m["auroc"], 3) for m in done}}), flush=True)
        pd.DataFrame(metrics).to_csv(os.path.join(out, f"L{a.layer}_metrics.csv"), index=False)

    rd = []
    rng = np.random.default_rng(7)
    for k in range(a.random_dirs):
        w = rng.normal(size=E.shape[1])
        s = E @ w
        rd.append({"layer": a.layer, "dir": k, "auroc": M.core(y_ev.astype(int), s, {})["auroc"]})
    pd.DataFrame(rd).to_csv(os.path.join(out, f"L{a.layer}_random_dirs.csv"), index=False)
    pd.DataFrame(metrics).to_csv(os.path.join(out, f"L{a.layer}_metrics.csv"), index=False)
    pd.DataFrame(groups).to_csv(os.path.join(out, f"L{a.layer}_groups.csv"), index=False)
    rows = pd.DataFrame({"split": split, "row": np.r_[np.arange(len(inj)), np.arange(len(ben))], "source": src, **cols})
    rows.to_parquet(os.path.join(out, f"L{a.layer}_rows.parquet"), index=False)
    print("DONE", len(metrics), "fits; random-direction AUROC range",
          round(min(r["auroc"] for r in rd), 3), round(max(r["auroc"] for r in rd), 3),
          f"total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
