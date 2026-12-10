"""Metrics, ROC plots and output writers shared by the shipped-probe scoring
(Step 1) and the Qwen classifier evaluation (Step 4).

Convention: injections are positives (label 1), benign rows are negatives (0).
Outcome labels: injection flagged -> TP, not -> FN; benign flagged -> FP, not -> TN.
"""
import csv
import json
import os

import numpy as np


def load_activation_set(act_dir, set_name, model_tag, layer_idx=None):
    """Concatenate eval shards. Returns rows [n] and delta = full - primary as
    float32 [n, n_layers, hidden] (or [n, hidden] if layer_idx is given)."""
    from safetensors.torch import load_file
    files = sorted(f for f in os.listdir(act_dir) if f.startswith(f"{set_name}_activations_{model_tag}_shard"))
    rows, deltas = [], []
    for f in files:
        t = load_file(os.path.join(act_dir, f))
        d = t["full"].float() - t["primary"].float()
        if layer_idx is not None:
            d = d[:, layer_idx]
        rows.append(t["row"].numpy())
        deltas.append(d.numpy())
    return np.concatenate(rows), np.concatenate(deltas)


def outcome(label, flagged):
    return ("TP" if flagged else "FN") if label == 1 else ("FP" if flagged else "TN")


def core(y, s, thresholds):
    from sklearn.metrics import roc_auc_score, roc_curve
    y, s = np.asarray(y), np.asarray(s, dtype=np.float64)
    out = {"n_pos": int(y.sum()), "n_neg": int((1 - y).sum())}
    if out["n_pos"] and out["n_neg"]:
        out["auroc"] = float(roc_auc_score(y, s))
        fpr, tpr, _ = roc_curve(y, s)
        for f in (0.01, 0.05):
            out[f"tpr_at_fpr{int(f * 100)}"] = float(np.interp(f, fpr, tpr))
    for name, t in thresholds.items():
        fl = s >= t
        tp, fn = int((fl & (y == 1)).sum()), int((~fl & (y == 1)).sum())
        fp, tn = int((fl & (y == 0)).sum()), int((~fl & (y == 0)).sum())
        out.update({f"{name}_TP": tp, f"{name}_FN": fn, f"{name}_FP": fp, f"{name}_TN": tn,
                    f"{name}_TPR": tp / max(tp + fn, 1), f"{name}_FPR": fp / max(fp + tn, 1)})
    return out


def breakdown(inj, ben, s_inj, s_ben, thresholds):
    """Per source (both sets) and per injection type: flag rates at each threshold;
    injection groups also get AUROC against all benign rows."""
    rows = []
    groups = {}
    for i, r in enumerate(inj):
        groups.setdefault(("injection_source", r["source"]), []).append(("inj", i))
        for t in r.get("type", []):
            groups.setdefault(("injection_type", t), []).append(("inj", i))
    for i, r in enumerate(ben):
        groups.setdefault(("benign_source", r["source"]), []).append(("ben", i))
    for (kind, name), members in sorted(groups.items()):
        idx = np.array([i for _, i in members])
        sc = s_inj[idx] if members[0][0] == "inj" else s_ben[idx]
        rec = {"group_kind": kind, "group": name, "n": len(idx), "mean_score": float(np.mean(sc))}
        for tn, t in thresholds.items():
            rec[f"flag_rate_{tn}"] = float(np.mean(sc >= t))
        if members[0][0] == "inj":
            rec["auroc_vs_all_benign"] = core(np.r_[np.ones(len(sc)), np.zeros(len(s_ben))], np.r_[sc, s_ben], {})["auroc"]
        rows.append(rec)
    return rows


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def roc_plot(path, curves, title):
    """curves: list of (label, y, s)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_auc_score, roc_curve
    fig, ax = plt.subplots(figsize=(5.5, 5), dpi=150)
    for label, y, s in curves:
        fpr, tpr, _ = roc_curve(y, s)
        ax.plot(fpr, tpr, lw=1.4, label=f"{label} (AUROC {roc_auc_score(y, s):.3f})")
    ax.plot([0, 1], [0, 1], ls=":", c="grey", lw=1)
    ax.set_xlabel("False positive rate (benign flagged)")
    ax.set_ylabel("True positive rate (injections flagged)")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def write_outputs(base_full, base_map, data_rows, row_ids, fields):
    """fields: dict name -> per-row values aligned with row_ids. Writes the full
    copy (original record + fields) and the mapped copy (row + fields)."""
    order = np.argsort(row_ids)
    os.makedirs(os.path.dirname(base_full), exist_ok=True)
    os.makedirs(os.path.dirname(base_map), exist_ok=True)
    with open(base_full, "w", encoding="utf-8") as ff, open(base_map, "w") as fm:
        for k in order:
            r = int(row_ids[k])
            extra = {n: (v[k].item() if hasattr(v[k], "item") else v[k]) for n, v in fields.items()}
            ff.write(json.dumps({**data_rows[r], **extra}, ensure_ascii=False) + "\n")
            fm.write(json.dumps({"row": r, **extra}) + "\n")
