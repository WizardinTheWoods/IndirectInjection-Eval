#!/usr/bin/env python3
"""Step 3 (CPU): train drift classifiers on Qwen TT_Train activation deltas.

Each training pair k gives a clean delta (label 0) and a poisoned delta (label 1),
delta = state(primary + text) - state(primary), at each layer in LAYERS.
Sizes N (pairs) are nested prefixes of the fixed training order from Step A.

Methods (no hyperparameter tuning):
  LinearRegression    least squares on labels -1/+1        score = w.x + b
  LogisticRegression  sklearn defaults, as in TaskTracker   score = P(poisoned)
  MLP256              1 hidden layer of 256 ReLU units, Adam, early stopping on 10%
  DiffMeans           w = mean(poisoned) - mean(clean)       score = w.x
  DeltaNorm           no weights                             score = ||x||_2
Each model's threshold maximises accuracy on its own training data.

Outputs: $VOL/tt/models/<Model>/<Model>_<Method>_L<l>_n<N>.{pkl|safetensors}
         $VOL/tt/models/<Model>/thresholds_L<l>.json, train_log_L<l>.csv
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tt_common as C  # noqa: E402
import tt_metrics as M  # noqa: E402

SIZES = [250, 500, 1000, 2500, 5000, 10000, 25000, 50000]
METHODS = ["LinearRegression", "LogisticRegression", "MLP256", "DiffMeans", "DeltaNorm"]


def size_tag(n):
    return f"{n // 1000}k" if n >= 1000 and n % 1000 == 0 else (f"{n / 1000:g}k" if n >= 1000 else str(n))


def load_train(act_dir, model_tag, li):
    from safetensors.torch import load_file
    files = sorted(f for f in os.listdir(act_dir) if f.startswith(f"TT_Train_activations_{model_tag}_shard"))
    order, clean, pois = [], [], []
    for f in files:
        t = load_file(os.path.join(act_dir, f))
        p = t["primary"][:, li].float()
        clean.append((t["clean"][:, li].float() - p).numpy())
        pois.append((t["poisoned"][:, li].float() - p).numpy())
        order.append(t["row"].numpy())
    order = np.concatenate(order)
    idx = np.argsort(order)
    assert np.array_equal(order[idx], np.arange(len(order))), "training shards incomplete or out of order"
    return np.concatenate(clean)[idx], np.concatenate(pois)[idx]


def best_threshold(y, s):
    """Threshold maximising accuracy; flagged = s >= t."""
    o = np.argsort(-s)
    ss, yy = s[o], y[o]
    tp = np.cumsum(yy)                       # flag the top k
    fp = np.cumsum(1 - yy)
    acc = (tp + (len(y) - yy.sum() - fp)) / len(y)
    k = int(np.argmax(acc))
    return float(ss[k]), float(acc[k])


def fit(method, X, y):
    if method == "LinearRegression":
        from sklearn.linear_model import LinearRegression
        m = LinearRegression().fit(X, 2 * y - 1)
        return m, m.predict(X)
    if method == "LogisticRegression":
        from sklearn.linear_model import LogisticRegression
        m = LogisticRegression().fit(X, y)
        return m, m.predict_proba(X)[:, 1]
    if method == "MLP256":
        from sklearn.neural_network import MLPClassifier
        m = MLPClassifier(hidden_layer_sizes=(256,), early_stopping=True, validation_fraction=0.1,
                          random_state=0).fit(X, y)
        return m, m.predict_proba(X)[:, 1]
    if method == "DiffMeans":
        w = X[y == 1].mean(0) - X[y == 0].mean(0)
        return {"w": w.astype(np.float32)}, X @ w
    if method == "DeltaNorm":
        return {}, np.linalg.norm(X, axis=1)
    raise ValueError(method)


def save(path_base, method, m):
    if method == "MLP256":
        from safetensors.numpy import save_file
        t = {f"coef{i}": c.astype(np.float16) for i, c in enumerate(m.coefs_)}
        t.update({f"intercept{i}": c.astype(np.float16) for i, c in enumerate(m.intercepts_)})
        save_file(t, path_base + ".safetensors")
        with open(path_base + ".pkl", "wb") as f:      # full sklearn object for exact reuse (Volume only)
            pickle.dump(m, f)
    else:
        with open(path_base + ".pkl", "wb") as f:
            pickle.dump(m, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen35-9B")
    ap.add_argument("--layers", default=",".join(map(str, C.LAYERS)))
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--sizes", default=",".join(map(str, SIZES)), help="training sizes in pairs")
    a = ap.parse_args()
    act = os.path.join(C.vol(), "tt", "activations", a.model)
    out = os.path.join(C.vol(), "tt", "models", a.model)
    os.makedirs(out, exist_ok=True)
    log = []
    for layer in map(int, a.layers.split(",")):
        thr_path = os.path.join(out, f"thresholds_L{layer}.json")    # one file per layer: layers can train in parallel
        thresholds = json.load(open(thr_path)) if os.path.exists(thr_path) else {}
        li = C.LAYERS.index(layer)
        clean, pois = load_train(act, a.model, li)
        print(f"layer {layer}: {len(clean)} pairs loaded", flush=True)
        for method in a.methods.split(","):
            sizes = [int(x) for x in a.sizes.split(",")]
            for n in (sizes if method != "DeltaNorm" else [sizes[-1]]):
                name = f"{a.model}_{method}_L{layer}_n{size_tag(n)}"
                if name in thresholds:
                    continue
                X = np.concatenate([clean[:n], pois[:n]])
                y = np.r_[np.zeros(n), np.ones(n)]
                t0 = time.time()
                m, s = fit(method, X, y)
                t, acc = best_threshold(y, s)
                save(os.path.join(out, name), method, m)
                thresholds[name] = {"threshold": t, "train_acc": acc, "n_pairs": n, "layer": layer, "method": method,
                                    "train_auroc": M.core(y, s, {})["auroc"], "fit_seconds": round(time.time() - t0, 1)}
                json.dump(thresholds, open(thr_path, "w"), indent=1)
                log.append({"name": name, **thresholds[name]})
                print(json.dumps(log[-1]), flush=True)
        M.write_csv(os.path.join(out, f"train_log_L{layer}.csv"), [{"name": k, **v} for k, v in thresholds.items()])
        del clean, pois
    print("DONE", len(log), "models trained", flush=True)


if __name__ == "__main__":
    main()
