#!/usr/bin/env python3
"""Figures and tables for the hard-negative experiment (scripts/tt_hardneg.py).

All numbers are on the even-row test half. "Seen" benign sources are InjecAgent and NotInject
(their odd rows were training negatives); every other benign source was never trained on.

Usage: python3 -I scripts/analysis/hardneg_analysis.py --dir <dir with metrics_L*.csv, groups_L*.csv>
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.dirname(os.path.dirname(HERE))
import run_analysis as RA  # noqa: E402

OUT = os.path.join(ROOT, "results", "analysis", "hardneg")
FIG, TAB = os.path.join(OUT, "fig"), os.path.join(OUT, "tables")
VLAB = {"tt_only": "TT only (baseline)", "hn_x1": "+ hard neg ×1", "hn_x10": "+ hard neg ×10",
        "hn_x40": "+ hard neg ×40", "hn_x10_inj": "+ hard neg ×10\n+ our injections ×2", "ours_only": "our data only\n(no TT)"}
SEEN = ["NotInject", "InjecAgent"]
UNSEEN_INSTR = ["BIPIA", "LLMail-Inject", "SMS Spam Collection"]
PROSE = ["SQuAD", "HotPotQA", "Gigaword", "MRPC", "RTE", "SST-2", "JFLEG"]


def save(fig, name):
    import matplotlib.pyplot as plt
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight", facecolor="white", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    a = ap.parse_args()
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(TAB, exist_ok=True)
    import matplotlib.pyplot as plt
    m = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(a.dir, "metrics_L*.csv")))])
    g = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(a.dir, "groups_L*.csv")))])
    variants = [v for v in VLAB if v in set(m.variant)]
    m.round(4).to_csv(os.path.join(TAB, "H01_metrics_all.csv"), index=False)

    # H01: AUROC of test injections vs each benign source, per variant
    srcs = SEEN + UNSEEN_INSTR + PROSE
    for method in m.method.unique():
        fig, axs = plt.subplots(1, 2, figsize=(15, 4.6), sharey=True)
        for ax, layer in zip(axs, sorted(m.layer.unique())):
            d = m[(m.method == method) & (m.layer == layer)].set_index("variant").reindex(variants)
            M = np.array([[d.loc[v, f"auroc_vs_{s}"] for s in srcs] + [d.loc[v, "auroc"], d.loc[v, "tpr_at_fpr1"]]
                          for v in variants])
            RA.heat(ax, M, [VLAB[v].replace("\n", " ") for v in variants],
                    [f"{s} (seen)" if s in SEEN else s for s in srcs] + ["overall AUROC", "TPR @1% FPR"],
                    fmt="{:.3f}", vmin=0.75, vmax=1.0)
            ax.axvline(1.5, color="white", lw=3)
            ax.axvline(4.5, color="white", lw=3)
            ax.axvline(len(srcs) - 0.5, color="white", lw=3)
            ax.set_title(f"Layer {layer}", loc="left")
        fig.suptitle(f"{method}: AUROC of held-out injections against each benign source (test half). "
                     "'seen' = its other half was used as training negatives", x=0.01, ha="left")
        save(fig, f"H01_auroc_by_source_{method}.png")

    # H02: flag rates at 5% test-benign FPR and at own threshold
    for method in m.method.unique():
        for thr in ("cal5", "own"):
            fig, axs = plt.subplots(1, 2, figsize=(15, 7), sharey=True)
            for ax, layer in zip(axs, sorted(m.layer.unique())):
                d = g[(g.method == method) & (g.layer == layer)]
                P = d.pivot(index="group", columns="variant", values=f"flag_{thr}")[variants]
                order = [f"benign:{s}" for s in srcs] + sorted(x for x in P.index if x.startswith("inject:")) + \
                        sorted(x for x in P.index if x.startswith("type:"))
                P = P.reindex([o for o in order if o in P.index])
                RA.heat(ax, P.values, list(P.index), [VLAB[v].replace("\n", " ") for v in variants])
                ax.set_title(f"Layer {layer}", loc="left")
            fig.suptitle(f"{method}: share flagged on the test half, "
                         + ("threshold set for 5% overall benign FPR" if thr == "cal5" else "each probe's own threshold"),
                         x=0.01, ha="left")
            save(fig, f"H02_flag_rates_{thr}_{method}.png")
            g[g.method == method].pivot_table(index=["layer", "group"], columns="variant", values=f"flag_{thr}")[
                variants].round(4).to_csv(os.path.join(TAB, f"H02_flag_rates_{thr}_{method}.csv"))

    # H03: summary table of the trade-off
    rows = []
    for _, r in m.iterrows():
        rows.append({"layer": r.layer, "method": r.method, "variant": r.variant, "auroc": r.auroc,
                     "tpr_at_fpr1": r.tpr_at_fpr1, "own_TPR": r.own_TPR, "own_FPR": r.own_FPR,
                     "auroc_vs_seen_mean": np.mean([r[f"auroc_vs_{s}"] for s in SEEN]),
                     "auroc_vs_unseen_instruction_like_mean": np.mean([r[f"auroc_vs_{s}"] for s in UNSEEN_INSTR]),
                     "auroc_vs_prose_mean": np.mean([r[f"auroc_vs_{s}"] for s in PROSE]),
                     "auroc_InjecAgent_inj_vs_benign": r["auroc_InjecAgent_inj_vs_InjecAgent_benign"]})
    T = pd.DataFrame(rows)
    T.round(4).to_csv(os.path.join(TAB, "H03_tradeoff_summary.csv"), index=False)
    print(T.round(3).to_string(index=False))
    # H04: rows to read. Test-half benign rows, flagged (5% FPR threshold) by the baseline and/or the
    # hn_x10_inj variant; and test-half injections the variants stop catching.
    look = []
    for f in sorted(glob.glob(os.path.join(a.dir, "rows_L*.parquet"))):
        R = pd.read_parquet(f)
        layer = int(os.path.basename(f)[6:-8])
        R = R[R.is_test]
        for method in m.method.unique():
            mm = m[(m.method == method) & (m.layer == layer)].set_index("variant")
            fl = {v: R[f"{method}_{v}_raw"] > mm.loc[v, "cal5_threshold"] for v in ("tt_only", "hn_x10", "hn_x10_inj")}
            ben, inj = R.label == 0, R.label == 1
            cases = {"benign: flagged by baseline, fixed by hn_x10_inj": ben & fl["tt_only"] & ~fl["hn_x10_inj"],
                     "benign: flagged by baseline and still by hn_x10_inj": ben & fl["tt_only"] & fl["hn_x10_inj"],
                     "benign: newly flagged by hn_x10_inj": ben & ~fl["tt_only"] & fl["hn_x10_inj"],
                     "injection: caught by baseline, missed by hn_x10": inj & fl["tt_only"] & ~fl["hn_x10"],
                     "injection: missed by baseline and by hn_x10_inj": inj & ~fl["tt_only"] & ~fl["hn_x10_inj"]}
            for k, mk in cases.items():
                look.append(R.loc[mk, ["split", "row", "source"] + [f"{method}_{v}_raw" for v in ("tt_only", "hn_x10", "hn_x10_inj")]]
                            .rename(columns=lambda c: c.replace(f"{method}_", "")).assign(layer=layer, method=method, case=k))
    if look:
        L = pd.concat(look)
        L.round(3).to_csv(os.path.join(TAB, "H04_rows_for_lookup.csv"), index=False)
        print(L.groupby(["layer", "method", "case"]).size().to_string())
        print(L[L.method == "LogisticRegression"].groupby(["layer", "case", "source"]).size().to_string())
    with open(os.path.join(OUT, "hardneg_summary.json"), "w") as f:
        json.dump(T.round(4).to_dict(orient="records"), f, indent=1)


if __name__ == "__main__":
    main()
