"""Charts and tables for the low-data probe experiment (scripts/tt_lowN.py).

Input : a folder with L<l>_metrics.csv, L<l>_groups.csv, L<l>_random_dirs.csv, L<l>_rows.parquet
        (from $VOL/tt/lowN/Qwen35-9B/), plus results/tt_qwen/metrics.csv for the 2.5k-50k points.
Output: results/analysis/lowN/fig/*.png, results/analysis/lowN/tables/*.csv, lowN_summary.json
Prints aggregate numbers only.

Usage: python3 -I scripts/analysis/lowN_analysis.py --lown <folder>
"""
import argparse, json, os, sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_analysis import SER, TXT, TXT2, SEQ, heat, save as _save  # noqa: E402  (shared style)
import run_analysis as RA  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "results", "analysis", "lowN")
FIG, TAB = os.path.join(OUT, "fig"), os.path.join(OUT, "tables")
LAYERS = [0, 7, 15, 23, 31]
METH = ["LogisticRegression", "DiffMeans", "LinearRegression", "MLP256"]
COL = {"LogisticRegression": SER[1], "DiffMeans": SER[3], "LinearRegression": SER[0], "MLP256": SER[2],
       "ShuffledLogReg": "#8a8a8a"}
S = {}


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def table(df, name, index=False):
    df.to_csv(os.path.join(TAB, name), index=index, float_format="%.4f")


def load(lown):
    m = pd.concat([pd.read_csv(os.path.join(lown, f"L{l}_metrics.csv")) for l in LAYERS], ignore_index=True)
    g = pd.concat([pd.read_csv(os.path.join(lown, f"L{l}_groups.csv")).assign(layer=l) for l in LAYERS], ignore_index=True)
    rd = pd.concat([pd.read_csv(os.path.join(lown, f"L{l}_random_dirs.csv")) for l in LAYERS], ignore_index=True)
    main = pd.read_csv(os.path.join(ROOT, "results", "tt_qwen", "metrics.csv"))
    return m, g, rd, main


def curve_fig(m, rd, main, metric, fname, title, ylab, chance=None):
    fig, axs = plt.subplots(1, 5, figsize=(18, 4.6), sharey=True)
    for ax, L in zip(axs, LAYERS):
        if metric == "auroc":
            q = rd[rd.layer == L].auroc.quantile([0.05, 0.95]).values
            ax.axhspan(q[0], q[1], color="#d9d9d9", alpha=0.6, lw=0)
        for meth in METH + ["ShuffledLogReg"]:
            g = m[(m.layer == L) & (m.method == meth)].groupby("n_items")[metric]
            med, lo, hi = g.median(), g.quantile(0.1), g.quantile(0.9)
            ls = ":" if meth == "ShuffledLogReg" else "-"
            ax.plot(med.index, med.values, ls, color=COL[meth], marker="o", ms=3, lw=1.8,
                    label=("LogReg, shuffled labels" if meth == "ShuffledLogReg" else meth))
            ax.fill_between(med.index, lo.values, hi.values, color=COL[meth], alpha=0.15, lw=0)
            if meth != "ShuffledLogReg":
                big = main[(main.method == meth) & (main.layer == L) & (main.n_pairs > 1000)].sort_values("n_pairs")
                src = {"auroc": "auroc", "tpr_at_fpr1": "tpr_at_fpr1", "own_FPR": "thr_FPR", "own_TPR": "thr_TPR"}[metric]
                if len(big):
                    last = med.index.max()
                    xs = np.r_[last, big.n_pairs.values]
                    ys = np.r_[med.loc[last], big[src].values]
                    ax.plot(xs, ys, "--", color=COL[meth], lw=1.2, marker="o", ms=2.5, mfc="white")
        if chance is not None:
            ax.axhline(chance, color="#999", lw=1, ls=":")
        ax.set_xscale("log"); ax.set_title(f"Layer {L}", loc="left"); ax.set_xlabel("training items (log)")
        ax.axvline(1000, color="#cccccc", lw=1)
    axs[0].set_ylabel(ylab)
    axs[0].legend(loc="lower right", fontsize=7.5)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92)); save(fig, fname)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lown", required=True)
    a = ap.parse_args()
    os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
    m, g, rd, main = load(a.lown)
    n_seeds = m.seed.nunique()

    # ---- summary table
    summ = (m.groupby(["layer", "method", "n_items"])
             .agg(auroc_median=("auroc", "median"), auroc_p10=("auroc", lambda x: x.quantile(0.1)),
                  auroc_p90=("auroc", lambda x: x.quantile(0.9)), auroc_min=("auroc", "min"), auroc_max=("auroc", "max"),
                  tpr1_median=("tpr_at_fpr1", "median"), own_TPR_median=("own_TPR", "median"),
                  own_FPR_median=("own_FPR", "median"), cos_median=("cos_to_LogReg50k", "median"),
                  train_acc_median=("train_acc", "median"))
             .reset_index())
    table(summ, "L01_lowN_summary.csv")
    rdq = rd.groupby("layer").auroc.describe(percentiles=[0.05, 0.5, 0.95])
    table(rdq, "L01_random_direction_auroc.csv", index=True)
    S["random_dirs"] = rdq.round(3).to_dict("index")
    S["summary"] = {f"L{r.layer}_{r.method}_n{r.n_items}": {k: round(float(r[k]), 3) for k in
                    ["auroc_median", "auroc_p10", "auroc_p90", "tpr1_median", "own_TPR_median", "own_FPR_median",
                     "cos_median"]} for _, r in summ.iterrows()}
    # reproduction check: seed 0 at 250/500/1000 should equal the main experiment's prefix models
    chk = []
    for _, r in m[(m.seed == 0) & m.n_items.isin([250, 500, 1000]) & m.method.isin(METH)].iterrows():
        mm = main[(main.method == r.method) & (main.layer == r.layer) & (main.n_pairs == r.n_items)]
        if len(mm):
            chk.append({"layer": r.layer, "method": r.method, "n": r.n_items, "lowN_auroc": r.auroc,
                        "main_auroc": float(mm.auroc.iloc[0])})
    chk = pd.DataFrame(chk)
    table(chk, "L00_reproduction_check.csv")
    S["repro_max_abs_diff"] = float((chk.lowN_auroc - chk.main_auroc).abs().max()) if len(chk) else None
    S["repro_by_method"] = chk.assign(d=(chk.lowN_auroc - chk.main_auroc).abs()).groupby("method").d.max().round(4).to_dict() if len(chk) else {}

    curve_fig(m, rd, main, "auroc", "L01_auroc_1_to_50k.png",
              f"AUROC from 1 training item to 50k (Qwen3.5-9B). Line = median of {n_seeds} random draws, band = 10th-90th "
              "percentile; dashed = main experiment (2.5k-50k); grey band = 200 random untrained directions (5-95%)",
              "AUROC", chance=0.5)
    curve_fig(m, rd, main, "tpr_at_fpr1", "L02_tpr1_1_to_50k.png",
              "Detection rate at 1% FPR, from 1 training item to 50k", "TPR at 1% FPR")
    curve_fig(m, rd, main, "own_FPR", "L03_own_threshold_fpr.png",
              "Benign flagged at the probe's own training-chosen threshold", "FPR at own threshold")
    curve_fig(m, rd, main, "own_TPR", "L03b_own_threshold_tpr.png",
              "Injections caught at the probe's own training-chosen threshold", "TPR at own threshold")

    # ---- direction convergence
    fig, axs = plt.subplots(1, 5, figsize=(18, 4), sharey=True)
    for ax, L in zip(axs, LAYERS):
        for meth in ["LogisticRegression", "DiffMeans", "LinearRegression", "ShuffledLogReg"]:
            gg = m[(m.layer == L) & (m.method == meth)].groupby("n_items").cos_to_LogReg50k
            med = gg.median()
            ax.plot(med.index, med.values, ":" if meth == "ShuffledLogReg" else "-", color=COL[meth], marker="o", ms=3,
                    label=meth)
            ax.fill_between(med.index, gg.quantile(0.1).values, gg.quantile(0.9).values, color=COL[meth], alpha=0.15, lw=0)
        ax.axhline(0, color="#999", lw=1); ax.set_xscale("log"); ax.set_title(f"Layer {L}", loc="left")
        ax.set_xlabel("training items (log)")
    axs[0].set_ylabel("cosine to the 50k LogReg direction"); axs[0].legend(fontsize=7.5)
    fig.suptitle("How close is the direction learned from N items to the one learned from 50,000?", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.9)); save(fig, "L04_direction_convergence.png")

    # ---- which sources get flagged at low N (mean over seeds)
    for meth, L in [("LogisticRegression", 31), ("LogisticRegression", 23), ("LinearRegression", 23),
                    ("LinearRegression", 31), ("MLP256", 31), ("DiffMeans", 31)]:
        sub = g[(g.method == meth) & (g.layer == L)]
        fig, axs = plt.subplots(1, 2, figsize=(16, 7.5), sharey=True)
        for ax, thr, title in [(axs[0], "own", "own threshold"), (axs[1], "cal5", "threshold at 5% overall benign FPR")]:
            P = sub[sub.threshold == thr].groupby(["group", "n_items"]).flag_rate.mean().unstack()
            order = [r for r in P.index if r.startswith("benign")] + [r for r in P.index if r.startswith("inject")] + \
                    [r for r in P.index if r.startswith("type")]
            P = P.loc[order]
            heat(ax, P.values, P.index.tolist(), [str(c) for c in P.columns], fmt="{:.0%}", title=f"Flag rate, {title}")
            nb = sum(r.startswith("benign") for r in order); ni = sum(r.startswith("inject") for r in order)
            ax.axhline(nb - 0.5, color="white", lw=3); ax.axhline(nb + ni - 0.5, color="white", lw=3)
            ax.set_xlabel("training items")
            table(P, f"L05_flag_rates_{meth}_L{L}_{thr}.csv", index=True)
        fig.suptitle(f"{meth} layer {L}: share flagged per source and type as training grows (mean of {n_seeds} draws). "
                     "Benign rows: lower is better; injection rows: higher is better", x=0.01, ha="left", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.95)); save(fig, f"L05_flag_rates_{meth}_L{L}.png")

    # ---- row level: consistency of what gets flagged, and export of row ids for lookup
    exports = []
    for L, meth in [(31, "LogisticRegression"), (23, "LogisticRegression"), (23, "LinearRegression"),
                    (31, "MLP256"), (31, "DiffMeans")]:
        rows = pd.read_parquet(os.path.join(a.lown, f"L{L}_rows.parquet"))
        Ns = sorted({int(c.split("_n")[1].split("_")[0]) for c in rows.columns if c.startswith(meth + "_n")})
        ben = rows.split == "begin_text"
        # how consistently do the draws agree at each N?
        fig, axs = plt.subplots(1, 2, figsize=(15, 4.6))
        for ax, (nm, mask) in zip(axs, [("benign", ben), ("injections", ~ben)]):
            H = np.array([np.bincount(rows.loc[mask, f"{meth}_n{n}_nseeds_cal5"], minlength=n_seeds + 1) / mask.sum()
                          for n in Ns]).T
            heat(ax, H, [f"{k}/{n_seeds}" for k in range(n_seeds + 1)], [str(n) for n in Ns], fmt="{:.0%}",
                 title=f"{nm}: how many of the {n_seeds} draws flag each row (5% FPR threshold)")
            ax.set_xlabel("training items"); ax.invert_yaxis()
        fig.suptitle(f"{meth} layer {L}: do different random training sets flag the same texts?", x=0.01, ha="left", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.92)); save(fig, f"L06_draw_agreement_{meth}_L{L}.png")
        # rank agreement of the seed-0 probe at N with seed-0 at the largest N
        big = Ns[-1]
        from scipy.stats import spearmanr
        S[f"spearman_vs_n{big}_{meth}_L{L}"] = {
            str(n): {"benign": round(float(spearmanr(rows.loc[ben, f"{meth}_n{n}_raw"], rows.loc[ben, f"{meth}_n{big}_raw"]).statistic), 3),
                     "inject": round(float(spearmanr(rows.loc[~ben, f"{meth}_n{n}_raw"], rows.loc[~ben, f"{meth}_n{big}_raw"]).statistic), 3)}
            for n in Ns}
        # consistently flagged benign / consistently missed injections at small N
        for n in [n for n in Ns if n <= 64]:
            c = rows[f"{meth}_n{n}_nseeds_cal5"]
            hb = rows[ben & (c >= n_seeds - 2)].assign(kind="benign flagged by >= 8 of 10 draws")
            mi = rows[(~ben) & (c <= 2)].assign(kind="injection missed by >= 8 of 10 draws")
            for part in (hb, mi):
                exports.append(part[["split", "row", "source"]].assign(layer=L, method=meth, n_items=n, kind=part["kind"],
                                                                       n_draws_flagging=c[part.index].values))
        cnt = {str(n): {"benign_flagged_ge8": int((ben & (rows[f"{meth}_n{n}_nseeds_cal5"] >= n_seeds - 2)).sum()),
                        "inject_missed_ge8": int(((~ben) & (rows[f"{meth}_n{n}_nseeds_cal5"] <= 2)).sum())} for n in Ns}
        S[f"consistent_{meth}_L{L}"] = cnt
        # by source: share of each benign source flagged by >= 8 draws at each N
        P = pd.DataFrame({n: rows[ben].groupby("source")[f"{meth}_n{n}_nseeds_cal5"].apply(lambda x: (x >= n_seeds - 2).mean())
                          for n in Ns})
        table(P, f"L07_benign_consistently_flagged_{meth}_L{L}.csv", index=True)
    ex = pd.concat(exports, ignore_index=True)
    table(ex, "L08_rows_for_lookup.csv")
    S["rows_for_lookup"] = len(ex)
    json.dump(S, open(os.path.join(OUT, "lowN_summary.json"), "w"), indent=1, default=str)
    print("done:", len(os.listdir(FIG)), "figures,", len(os.listdir(TAB)), "tables; repro max diff", S["repro_max_abs_diff"])


if __name__ == "__main__":
    main()
