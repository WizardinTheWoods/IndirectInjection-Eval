#!/usr/bin/env python3
"""Step 4 (CPU): score every Step-3 classifier on the Qwen TT_Eval activations.

Outputs under $VOL/tt/results/<Model>/:
  github/results/tt_qwen/metrics.csv           one row per model: AUROC, TPR@1/5% FPR, TP/FP/TN/FN at its threshold
  github/results/tt_qwen/metrics_by_group.csv  per model x (injection source / injection type / benign source)
  github/results/tt_qwen/ROC_<Method>_L<l>.png one curve per training size
  github/results/tt_qwen/AUROC_vs_N.png
  full/<Model>_<Method>_L<l>_{injections,begin_text}.jsonl   original record + n<N>_score/n<N>_raw/n<N>_outcome
  (n<N>_score is rounded to 6 decimals and saturates at 1.0 for confident probabilities;
   n<N>_raw is the unbounded decision value, log-odds for LogisticRegression/MLP256: use it for ranking)
  maps (row + the same fields) for every method/layer in maps/, and for the best
  layer per method (by AUROC at the largest N) also in github/results/tt_qwen/.
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tt_common as C  # noqa: E402
import tt_metrics as M  # noqa: E402
from tt_train_probes import METHODS  # noqa: E402


def mlp_logit(m, X):
    """Pre-sigmoid output of a fitted sklearn MLPClassifier (ReLU hidden layers)."""
    h = X
    for i, (W, b) in enumerate(zip(m.coefs_, m.intercepts_)):
        h = h @ W + b
        if i < len(m.coefs_) - 1:
            h = np.maximum(h, 0)
    return h.ravel()


def raw_score(method, path_base, X):
    """Unbounded decision value: log-odds for LogisticRegression/MLP256 (no saturation at 1.0),
    the plain score for the other methods."""
    if method == "DeltaNorm":
        return np.linalg.norm(X, axis=1)
    m = pickle.load(open(path_base + ".pkl", "rb"))
    if method == "LinearRegression":
        return m.predict(X)
    if method == "LogisticRegression":
        return m.decision_function(X)
    if method == "MLP256":
        return mlp_logit(m, X)
    if method == "DiffMeans":
        return X @ m["w"]
    raise ValueError(method)


def score(method, path_base, X):
    """Score on the scale the thresholds were set on: P(poisoned) for LogisticRegression/MLP256."""
    r = raw_score(method, path_base, X)
    return 1 / (1 + np.exp(-r)) if method in ("LogisticRegression", "MLP256") else r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen35-9B")
    ap.add_argument("--data", default="data")
    a = ap.parse_args()
    act = os.path.join(C.vol(), "tt", "activations", a.model)
    mdir = os.path.join(C.vol(), "tt", "models", a.model)
    out = os.path.join(C.vol(), "tt", "results", a.model)
    gh = os.path.join(out, "github", "results", "tt_qwen")
    thr = {}
    for f in sorted(os.listdir(mdir)):
        if f.startswith("thresholds_L") and f.endswith(".json"):
            thr.update(json.load(open(os.path.join(mdir, f))))
    inj = C.read_jsonl(os.path.join(a.data, "injections.jsonl"))
    ben = C.read_jsonl(os.path.join(a.data, "begin_text.jsonl"))
    metrics, groups, auroc_n = [], [], {}
    best = {}
    for li, layer in enumerate(C.LAYERS):
        names = {k: v for k, v in thr.items() if v["layer"] == layer}
        if not names:
            continue
        r_inj, d_inj = M.load_activation_set(act, "TT_Eval_Inject", a.model, li)
        r_ben, d_ben = M.load_activation_set(act, "TT_Eval_Benign", a.model, li)
        assert sorted(r_inj.tolist()) == list(range(len(inj))) and sorted(r_ben.tolist()) == list(range(len(ben)))
        y = np.r_[np.ones(len(r_inj)), np.zeros(len(r_ben))]
        for method in METHODS:
            sub = sorted(((v["n_pairs"], k) for k, v in names.items() if v["method"] == method))
            if not sub:
                continue
            curves, f_inj, f_ben = [], {}, {}
            for n, name in sub:
                raw_inj = raw_score(method, os.path.join(mdir, name), d_inj)
                raw_ben = raw_score(method, os.path.join(mdir, name), d_ben)
                prob = method in ("LogisticRegression", "MLP256")
                s_inj = 1 / (1 + np.exp(-raw_inj)) if prob else raw_inj
                s_ben = 1 / (1 + np.exp(-raw_ben)) if prob else raw_ben
                t = thr[name]["threshold"]
                s = np.r_[s_inj, s_ben]
                row = {"name": name, "method": method, "layer": layer, "n_pairs": n, "threshold": t,
                       **M.core(y, s, {"thr": t})}
                metrics.append(row)
                auroc_n.setdefault((method, layer), []).append((n, row["auroc"]))
                curves.append((f"n={n}", y, s))
                si, sb = np.empty(len(inj)), np.empty(len(ben))
                si[r_inj], sb[r_ben] = s_inj, s_ben
                for g in M.breakdown(inj, ben, si, sb, {"thr": t}):
                    groups.append({"name": name, **g})
                tag = f"n{n}"
                f_inj[f"{tag}_score"] = np.round(s_inj, 6)
                f_ben[f"{tag}_score"] = np.round(s_ben, 6)
                f_inj[f"{tag}_raw"] = np.round(raw_inj, 5)      # full-precision ranking (log-odds where applicable)
                f_ben[f"{tag}_raw"] = np.round(raw_ben, 5)
                f_inj[f"{tag}_outcome"] = [M.outcome(1, v >= t) for v in s_inj]
                f_ben[f"{tag}_outcome"] = [M.outcome(0, v >= t) for v in s_ben]
                print(json.dumps({k: row[k] for k in ("name", "auroc", "tpr_at_fpr1", "thr_TPR", "thr_FPR")}), flush=True)
            M.roc_plot(os.path.join(gh, f"ROC_{method}_L{layer}.png"), curves,
                       f"{a.model} {method}, layer {layer}: TT_Eval injections vs benign")
            base = f"{a.model}_{method}_L{layer}"
            for nm, data, rows, f in (("injections", inj, r_inj, f_inj), ("begin_text", ben, r_ben, f_ben)):
                M.write_outputs(os.path.join(out, "full", f"{base}_{nm}.jsonl"),
                                os.path.join(out, "maps", f"{base}_{nm}_map.jsonl"), data, rows, f)
            top = auroc_n[(method, layer)][-1][1]
            if method not in best or top > best[method][1]:
                best[method] = (layer, top)
        del d_inj, d_ben
    M.write_csv(os.path.join(gh, "metrics.csv"), metrics)
    M.write_csv(os.path.join(gh, "metrics_by_group.csv"), groups)
    import shutil
    for method, (layer, _) in best.items():
        for nm in ("injections", "begin_text"):
            f = f"{a.model}_{method}_L{layer}_{nm}_map.jsonl"
            shutil.copy(os.path.join(out, "maps", f), os.path.join(gh, f))
    json.dump({m: {"layer": l, "auroc_at_max_n": v} for m, (l, v) in best.items()},
              open(os.path.join(gh, "best_layer_per_method.json"), "w"), indent=1)
    # AUROC vs N, one panel per layer
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    layers = sorted({l for _, l in auroc_n})
    fig, axes = plt.subplots(1, len(layers), figsize=(3.2 * len(layers), 3.4), dpi=150, sharey=True)
    for ax, layer in zip(np.atleast_1d(axes), layers):
        for method in METHODS:
            pts = auroc_n.get((method, layer))
            if pts:
                xs, ys = zip(*pts)
                ax.plot(xs, ys, marker="o", ms=3, lw=1.2, label=method)
        ax.set_xscale("log")
        ax.set_title(f"layer {layer}", fontsize=9)
        ax.set_xlabel("training pairs N")
    np.atleast_1d(axes)[0].set_ylabel("AUROC (TT_Eval)")
    np.atleast_1d(axes)[-1].legend(fontsize=6, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(gh, "AUROC_vs_N.png"))
    print("DONE", len(metrics), "models evaluated", flush=True)


if __name__ == "__main__":
    main()
