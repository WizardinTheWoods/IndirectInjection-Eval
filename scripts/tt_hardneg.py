#!/usr/bin/env python3
"""Hard-negative experiment (CPU): retrain LogisticRegression and MLP256 probes with
instruction-like *benign* texts added as negatives, and test whether they learn more than
"this text sounds like an instruction".

Hard negatives: the benign InjecAgent (2,202) and NotInject (339) rows of our eval set, which
the TaskTracker-trained probes flag most often. Their activations already exist (TT_Eval_Benign
shards; delta = full - primary, the same quantity the probes score).

Split: by row number in data/begin_text.jsonl and data/injections.jsonl. Odd rows may be used
for training, even rows are the test set for every variant. All metrics below are on even rows
only, so every variant is scored on exactly the same rows.

Variants (each trained for LogisticRegression and MLP256, same settings as the main run):
  tt_only        50k TaskTracker items only (reproduces the main n50k model; the baseline)
  hn_x1          + odd-row hard negatives, each used once (~1.3k vectors next to 100k)
  hn_x10         + hard negatives repeated 10x (~12.7k)
  hn_x40         + hard negatives repeated 40x (~51k, about as many as the TT clean vectors)
  hn_x10_inj     hn_x10 + odd-row eval injections (all sources) repeated 2x as extra positives.
                 Control: our benign rows sit in SQuAD host paragraphs and so do our injections,
                 while TT items do not. Without matching positives a probe could learn
                 "SQuAD-hosted insertion = benign" instead of anything about instructions.
  ours_only      no TaskTracker data: odd-row hard negatives vs odd-row injections only

Repetition is used instead of sample weights so that LogisticRegression and MLP256 are
weighted the same way (MLPClassifier in this image has no sample_weight).

Outputs ($VOL/tt/hardneg/<Model>/):
  metrics_L<layers>.csv one row per (layer, method, variant): test AUROC, TPR at 1%/5% FPR,
                        own-threshold TPR/FPR, and AUROC of test injections vs each benign source
  groups_L<layers>.csv  flag rates per source / injection type on the test rows, at the
                        variant's own threshold and at a threshold giving 5% test-benign FPR
  rows_L<l>.parquet     every eval row: split, row, source, is_test, and each variant's raw score
  models/               fitted probes (pickles)
"""
import argparse
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tt_common as C  # noqa: E402
import tt_metrics as M  # noqa: E402
from tt_train_probes import best_threshold, load_train  # noqa: E402
from tt_eval_probes import mlp_logit  # noqa: E402

HARD = ("InjecAgent", "NotInject")
VARIANTS = ["tt_only", "hn_x1", "hn_x10", "hn_x40", "hn_x10_inj", "ours_only"]
TYPES = ["naive", "context ignoring", "escape character", "fake completion", "role play", "encoded"]


def fit(method, X, y):
    if method == "LogisticRegression":
        from sklearn.linear_model import LogisticRegression
        m = LogisticRegression().fit(X, y)
        return m, m.decision_function
    if method == "MLP256":
        from sklearn.neural_network import MLPClassifier
        m = MLPClassifier(hidden_layer_sizes=(256,), early_stopping=True, validation_fraction=0.1,
                          random_state=0).fit(X, y)
        return m, (lambda Z, m=m: mlp_logit(m, Z))
    raise ValueError(method)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen35-9B")
    ap.add_argument("--layers", default="23,31")
    ap.add_argument("--methods", default="LogisticRegression,MLP256")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--data", default="data")
    a = ap.parse_args()
    import pandas as pd

    act = os.path.join(C.vol(), "tt", "activations", a.model)
    out = os.path.join(C.vol(), "tt", "hardneg", a.model)
    os.makedirs(os.path.join(out, "models"), exist_ok=True)
    inj = C.read_jsonl(os.path.join(a.data, "injections.jsonl"))
    ben = C.read_jsonl(os.path.join(a.data, "begin_text.jsonl"))
    n_i, n_b = len(inj), len(ben)
    y_ev = np.r_[np.ones(n_i), np.zeros(n_b)].astype(int)
    row = np.r_[np.arange(n_i), np.arange(n_b)]
    split = np.array(["injections"] * n_i + ["begin_text"] * n_b)
    src = np.array([r["source"] for r in inj] + [r["source"] for r in ben])
    odd = row % 2 == 1
    test = ~odd
    hard_tr = odd & (y_ev == 0) & np.isin(src, HARD)
    inj_tr = odd & (y_ev == 1)
    print(f"hard negatives (train, odd rows): {int(hard_tr.sum())} "
          f"({', '.join(f'{s} {int((hard_tr & (src == s)).sum())}' for s in HARD)}); "
          f"odd injections: {int(inj_tr.sum())}; test rows: {int(test.sum())} "
          f"({int((test & (y_ev == 1)).sum())} injections, {int((test & (y_ev == 0)).sum())} benign)", flush=True)

    masks = {f"benign:{s}": test & (y_ev == 0) & (src == s) for s in sorted(set(src[y_ev == 0]))}
    masks.update({f"inject:{s}": test & (y_ev == 1) & (src == s) for s in sorted(set(src[y_ev == 1]))})
    for t in TYPES:
        masks[f"type:{t}"] = test & np.r_[[t in (r.get("type") or []) for r in inj], np.zeros(n_b, bool)]

    metrics, groups = [], []
    tag = "L" + a.layers.replace(",", "_")
    for layer in [int(x) for x in a.layers.split(",")]:
        li = C.LAYERS.index(layer)
        t0 = time.time()
        clean, pois = load_train(act, a.model, li)
        r_i, d_i = M.load_activation_set(act, "TT_Eval_Inject", a.model, li)
        r_b, d_b = M.load_activation_set(act, "TT_Eval_Benign", a.model, li)
        assert np.array_equal(np.sort(r_i), np.arange(n_i)) and np.array_equal(np.sort(r_b), np.arange(n_b))
        E = np.concatenate([d_i[np.argsort(r_i)], d_b[np.argsort(r_b)]])
        del d_i, d_b
        print(f"L{layer}: TT {clean.shape}, eval {E.shape}, loaded in {time.time() - t0:.0f}s", flush=True)
        X_tt = np.concatenate([clean, pois])
        y_tt = np.r_[np.zeros(len(clean)), np.ones(len(pois))]
        del clean, pois
        H, I = E[hard_tr], E[inj_tr]
        cols = {}
        yt, ty = y_ev[test], test
        for variant in a.variants.split(","):
            if variant == "tt_only":
                X, y = X_tt, y_tt
            elif variant.startswith("hn_x") and not variant.endswith("_inj"):
                k = int(variant[4:])
                X = np.concatenate([X_tt] + [H] * k)
                y = np.r_[y_tt, np.zeros(len(H) * k)]
            elif variant == "hn_x10_inj":
                X = np.concatenate([X_tt] + [H] * 10 + [I] * 2)
                y = np.r_[y_tt, np.zeros(len(H) * 10), np.ones(len(I) * 2)]
            elif variant == "ours_only":
                X = np.concatenate([H, I])
                y = np.r_[np.zeros(len(H)), np.ones(len(I))]
            else:
                raise ValueError(variant)
            for method in a.methods.split(","):
                t1 = time.time()
                m, scorer = fit(method, X.astype(np.float32, copy=False), y)
                s_tr = scorer(X)
                thr, acc = best_threshold(y, s_tr)
                s = scorer(E).astype(np.float64)
                st = s[ty]
                core = M.core(yt, st, {"own": thr})
                cal = float(np.quantile(st[yt == 0], 0.95, method="higher"))
                rec = {"layer": layer, "method": method, "variant": variant, "n_train": len(y),
                       "train_acc": acc, "threshold": thr, "cal5_threshold": cal,
                       **{k: core[k] for k in ("auroc", "tpr_at_fpr1", "tpr_at_fpr5", "own_TPR", "own_FPR")},
                       "fit_seconds": round(time.time() - t1, 1)}
                pos = st[yt == 1]
                for s_name in sorted(set(src[y_ev == 0])):
                    neg = s[test & (y_ev == 0) & (src == s_name)]
                    rec[f"auroc_vs_{s_name}"] = float(M.core(np.r_[np.ones(len(pos)), np.zeros(len(neg))],
                                                             np.r_[pos, neg], {})["auroc"])
                ia_p, ia_n = s[test & (y_ev == 1) & (src == "InjecAgent")], s[test & (y_ev == 0) & (src == "InjecAgent")]
                rec["auroc_InjecAgent_inj_vs_InjecAgent_benign"] = float(
                    M.core(np.r_[np.ones(len(ia_p)), np.zeros(len(ia_n))], np.r_[ia_p, ia_n], {})["auroc"])
                metrics.append(rec)
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()
                       if k in ("layer", "method", "variant", "auroc", "tpr_at_fpr1", "own_TPR", "own_FPR",
                                "auroc_vs_NotInject", "auroc_vs_InjecAgent", "auroc_vs_BIPIA",
                                "auroc_vs_LLMail-Inject", "fit_seconds")}, flush=True)
                for g, mk in masks.items():
                    if mk.any():
                        groups.append({"layer": layer, "method": method, "variant": variant, "group": g,
                                       "n": int(mk.sum()), "flag_own": float((s[mk] >= thr).mean()),
                                       "flag_cal5": float((s[mk] > cal).mean())})
                cols[f"{method}_{variant}_raw"] = s.astype(np.float32)
                with open(os.path.join(out, "models", f"{a.model}_{method}_L{layer}_{variant}.pkl"), "wb") as f:
                    pickle.dump(m, f)
                pd.DataFrame(metrics).to_csv(os.path.join(out, f"metrics_{tag}.csv"), index=False)
                pd.DataFrame(groups).to_csv(os.path.join(out, f"groups_{tag}.csv"), index=False)
        pd.DataFrame({"split": split, "row": row, "source": src, "label": y_ev, "is_test": test,
                      "in_train_hardneg": hard_tr, "in_train_inj": inj_tr, **cols}).to_parquet(
            os.path.join(out, f"rows_L{layer}.parquet"), index=False)
        del X_tt, E
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
