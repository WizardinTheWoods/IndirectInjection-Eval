"""Statistical analysis of every TaskTracker-style result in the repo.

Input : the merged per-row table from build_rows.py, plus results/tt_qwen/metrics*.csv,
        models/Qwen35-9B/{train_log_L*.csv, *.pkl}.
Output: results/analysis/fig/*.png, results/analysis/tables/*.csv, results/analysis/summary.json
Prints only aggregate numbers.

Usage: python3 -I scripts/analysis/run_analysis.py --rows rows.parquet
"""
import argparse, glob, json, os, pickle, warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import rankdata, spearmanr

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "results", "analysis")
FIG, TAB = os.path.join(OUT, "fig"), os.path.join(OUT, "tables")
SUMMARY = {}
RNG = np.random.default_rng(0)
B = 1000

# ---- palette (dataviz reference instance, light mode)
SER = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = LinearSegmentedColormap.from_list("seq", ["#f4f8fd", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced",
                                                "#2370cd", "#1757ac", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#0e3d7e", "#338ced", "#9dc8f7", "#efefef",
                                                "#f5a3a3", "#ec4647", "#8f1d1e"])
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "font.size": 9.5, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "text.color": TXT,
    "lines.linewidth": 2,
})


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def table(df, name, index=False):
    df.to_csv(os.path.join(TAB, name), index=index, float_format="%.4f")


# ---- metrics
def auroc(pos, neg):
    r = rankdata(np.concatenate([pos, neg]))
    n1, n0 = len(pos), len(neg)
    return (r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def tpr_at_fpr(pos, neg, fpr):
    """TPR read off the ROC curve at the given FPR, interpolating linearly. Where many rows share
    one score (saturated probabilities), this equals the expected TPR under random tie-breaking."""
    from sklearn.metrics import roc_curve
    f, t, _ = roc_curve(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])
    return float(np.interp(fpr, f, t))


TBR = {}   # detector -> score ranks with ties broken at random (used wherever a row-level flag is needed)


def tiebreak(s):
    o = np.lexsort((RNG.random(len(s)), s))
    r = np.empty(len(s)); r[o] = np.arange(len(s))
    return r


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def boot_idx(n1, n0):
    return [(RNG.integers(0, n1, n1), RNG.integers(0, n0, n0)) for _ in range(B)]


LOGODDS = False   # set in main(): True when the row table carries log-odds instead of probabilities


def as_logodds(s):
    return np.asarray(s, float) if LOGODDS else logit(s)


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


# ---- detectors
def detectors(d):
    """name -> (score array, flag array at the detector's own default threshold, family)."""
    D = {}
    for l in [0, 7, 15, 23, 31]:
        s = d[f"phi_L{l}"].values
        t5, t9 = (0.0, np.log(9)) if LOGODDS else (0.5, 0.9)      # thresholds 0.5 / 0.9 on the log-odds scale
        D[f"Phi3 shipped L{l} (t=0.5)"] = (s, s >= t5, "Phi-3 shipped")
        if l in (7, 15):
            D[f"Phi3 shipped L{l} (t=0.9)"] = (s, s >= t9, "Phi-3 shipped")
    best = json.load(open(os.path.join(ROOT, "results", "tt_qwen", "best_layer_per_method.json")))
    for m, info in best.items():
        c = f"qwen_{m}_L{info['layer']}_n50000"
        D[f"Qwen {m} L{info['layer']} n50k"] = (d[c + "_score"].values,
                                               d[c + "_outcome"].isin(["TP", "FP"]).values, "Qwen trained")
    c = "qwen_LogisticRegression_L31_n250"
    D["Qwen LogisticRegression L31 n250"] = (d[c + "_score"].values, d[c + "_outcome"].isin(["TP", "FP"]).values,
                                             "Qwen trained")
    D["LLM Guard"] = (d["llmguard_score"].values, d["llmguard_flag"].values, "Text filter")
    D["Perplexity (len/ppl)"] = (d["ppl_lenratio"].values, d["ppl_flag"].values, "Text filter")
    D["Perplexity (raw ppl)"] = (d["ppl"].values, d["ppl_flag"].values, "Text filter")
    for k, (s, f, fam) in list(D.items()):
        s = np.where(np.isnan(s), np.nanmin(s), s)     # 1 benign text (5 chars) has no perplexity: lowest score
        D[k] = (s, f, fam)
        TBR[k] = tiebreak(s)
    return D


MAIN = ["Phi3 shipped L7 (t=0.9)", "Phi3 shipped L15 (t=0.5)", "Qwen LogisticRegression L31 n50k",
        "Qwen LinearRegression L23 n50k", "Qwen MLP256 L7 n50k", "LLM Guard", "Perplexity (len/ppl)"]
SHORT = {"Phi3 shipped L7 (t=0.9)": "Phi L7", "Phi3 shipped L15 (t=0.5)": "Phi L15",
         "Qwen LogisticRegression L31 n50k": "Qwen LogReg L31", "Qwen LinearRegression L23 n50k": "Qwen LinReg L23",
         "Qwen MLP256 L7 n50k": "Qwen MLP L7", "Qwen DiffMeans L15 n50k": "Qwen DiffMeans L15",
         "Qwen DeltaNorm L31 n50k": "Qwen DeltaNorm L31", "LLM Guard": "LLM Guard",
         "Perplexity (len/ppl)": "Perplexity"}


# ============================================================ sections
def s01_composition(d):
    rows = []
    for split, g in d.groupby("split"):
        for src, n in g["source"].value_counts().items():
            rows.append({"split": split, "source": src, "n": n})
    t = pd.DataFrame(rows)
    table(t, "01_composition_sources.csv")
    types = d[d.label == 1]["types"].str.split("|").explode().value_counts()
    table(types.rename_axis("type").reset_index(name="n"), "01_composition_types.csv")
    multi = (d[d.label == 1]["types"].str.count(r"\|") >= 1).mean()
    SUMMARY["inject_multi_type_share"] = float(multi)
    ptt = pd.crosstab(d["primary_task_type"], d["split"])
    table(ptt, "01_composition_primary_task.csv", index=True)

    fig, axs = plt.subplots(1, 3, figsize=(14, 4.6), gridspec_kw={"width_ratios": [1, 1.2, 1]})
    for ax, split, title, col in [(axs[0], "injections", "Injections by source (n = 10,874)", SER[7]),
                                  (axs[1], "begin_text", "Benign texts by source (n = 27,185)", SER[0])]:
        g = t[t.split == split].sort_values("n")
        ax.barh(g.source, g.n, color=col, height=0.7)
        for y, v in enumerate(g.n):
            ax.text(v, y, f" {v:,}", va="center", fontsize=8, color=TXT2)
        ax.set_title(title, loc="left"); ax.grid(axis="y", visible=False)
        ax.set_xlim(0, g.n.max() * 1.18)
    ty = types.sort_values()
    axs[2].barh(ty.index, ty.values, color=SER[6], height=0.7)
    for y, v in enumerate(ty.values):
        axs[2].text(v, y, f" {v:,}", va="center", fontsize=8, color=TXT2)
    axs[2].set_title("Injection types (a row can have several)", loc="left"); axs[2].grid(axis="y", visible=False)
    axs[2].set_xlim(0, ty.max() * 1.18)
    fig.tight_layout(); save(fig, "01_composition.png")


def s02_headline(d, D):
    y = d.label.values == 1
    n1, n0 = y.sum(), (~y).sum()
    idx = boot_idx(n1, n0)
    rows, boots = [], {}
    for name, (s, f, fam) in D.items():
        pos, neg = s[y], s[~y]
        a = auroc(pos, neg)
        ab = np.array([auroc(pos[i], neg[j]) for i, j in idx])
        t1b = np.array([tpr_at_fpr(pos[i], neg[j], 0.01) for i, j in idx])
        boots[name] = ab
        tp, fp = f[y].sum(), f[~y].sum()
        rows.append({"detector": name, "family": fam, "auroc": a, "auroc_lo": np.percentile(ab, 2.5),
                     "auroc_hi": np.percentile(ab, 97.5), "tpr_at_fpr1": tpr_at_fpr(pos, neg, 0.01),
                     "tpr1_lo": np.percentile(t1b, 2.5), "tpr1_hi": np.percentile(t1b, 97.5),
                     "tpr_at_fpr5": tpr_at_fpr(pos, neg, 0.05),
                     "default_TPR": tp / n1, "default_FPR": fp / n0,
                     "default_TPR_lo": wilson(tp, n1)[0], "default_TPR_hi": wilson(tp, n1)[1],
                     "default_FPR_lo": wilson(fp, n0)[0], "default_FPR_hi": wilson(fp, n0)[1],
                     "balanced_acc": 0.5 * (tp / n1 + 1 - fp / n0)})
    t = pd.DataFrame(rows)
    # full-precision values computed before the per-row maps were rounded to 6 decimals
    fp = {}
    ph = pd.read_csv(os.path.join(ROOT, "results", "tt_shipped", "Phi3-mini_metrics.csv"))
    for _, r in ph.iterrows():
        for th in ("0.5", "0.9"):
            fp[f"Phi3 shipped L{int(r.layer)} (t={th})"] = (r.auroc, r.tpr_at_fpr1, r.tpr_at_fpr5)
    qm = pd.read_csv(os.path.join(ROOT, "results", "tt_qwen", "metrics.csv")).set_index("name")
    for nm in t.detector:
        if nm.startswith("Qwen"):
            key = "Qwen35-9B_" + nm.split("Qwen ")[1].replace(" ", "_")
            r = qm.loc[key]
            fp[nm] = (r.auroc, r.tpr_at_fpr1, r.tpr_at_fpr5)
    t["auroc_fullprec"] = [fp.get(n, (np.nan,) * 3)[0] for n in t.detector]
    t["tpr1_fullprec"] = [fp.get(n, (np.nan,) * 3)[1] for n in t.detector]
    t["tpr5_fullprec"] = [fp.get(n, (np.nan,) * 3)[2] for n in t.detector]
    table(t, "02_headline_metrics.csv")
    SUMMARY["headline"] = t.set_index("detector")[["auroc", "auroc_lo", "auroc_hi", "tpr_at_fpr1", "tpr1_lo",
                                                     "tpr1_hi", "default_TPR", "default_FPR"]].round(4).to_dict("index")
    # paired differences
    pairs = [("Qwen LinearRegression L23 n50k", "Qwen LogisticRegression L31 n50k"),
             ("Qwen LogisticRegression L31 n50k", "Qwen MLP256 L7 n50k"),
             ("Qwen LinearRegression L23 n50k", "Qwen MLP256 L7 n50k"),
             ("Phi3 shipped L15 (t=0.5)", "Qwen LogisticRegression L31 n50k"),
             ("Phi3 shipped L15 (t=0.5)", "Phi3 shipped L31 (t=0.5)"),
             ("Phi3 shipped L15 (t=0.5)", "Phi3 shipped L7 (t=0.5)"),
             ("Qwen LogisticRegression L31 n50k", "Qwen LogisticRegression L31 n250"),
             ("Qwen LogisticRegression L31 n50k", "LLM Guard")]
    pr = []
    for a_, b_ in pairs:
        diff = boots[a_] - boots[b_]
        obs = t.set_index("detector").loc[a_, "auroc"] - t.set_index("detector").loc[b_, "auroc"]
        p = 2 * min((diff <= 0).mean(), (diff >= 0).mean())
        pr.append({"A": a_, "B": b_, "auroc_A_minus_B": obs, "ci_lo": np.percentile(diff, 2.5),
                   "ci_hi": np.percentile(diff, 97.5), "p_boot_two_sided": max(p, 1 / B)})
    pr = pd.DataFrame(pr)
    table(pr, "02_paired_auroc_differences.csv")
    SUMMARY["paired"] = pr.round(5).to_dict("records")

    # forest plot
    order = t[~t.detector.str.contains(r"t=0.9")].sort_values("auroc").copy()
    order["detector"] = order.detector.str.replace(" (t=0.5)", "", regex=False)
    fam_col = {"Phi-3 shipped": SER[0], "Qwen trained": SER[1], "Text filter": SER[6]}
    fig, axs = plt.subplots(1, 2, figsize=(13, 6.2), sharey=True)
    for ax, (m, lo, hi, title, xl) in zip(axs, [("auroc", "auroc_lo", "auroc_hi", "AUROC (ranking quality)", (0.1, 1.0)),
                                                ("tpr_at_fpr1", "tpr1_lo", "tpr1_hi",
                                                 "Detection rate when only 1% of benign is flagged", (0, 1.0))]):
        for yy, (_, r) in enumerate(order.iterrows()):
            c = fam_col[r.family]
            ax.plot([r[lo], r[hi]], [yy, yy], color=c, lw=2.5, solid_capstyle="round")
            ax.plot(r[m], yy, "o", color=c, ms=7, mec="white", mew=1.5)
            fpv = r["auroc_fullprec" if m == "auroc" else "tpr1_fullprec"]
            lab = f"{r[m]:.3f}"
            if not np.isnan(fpv) and abs(fpv - r[m]) > 0.003:
                ax.plot(fpv, yy, "D", mfc="white", mec=c, ms=6, mew=1.5)
                lab += f"  (full precision {fpv:.3f})"
            ax.text(max(r[hi], fpv if not np.isnan(fpv) else 0) + 0.008, yy, lab, va="center", fontsize=8, color=TXT2)
        ax.set_yticks(range(len(order))); ax.set_yticklabels(order.detector)
        ax.set_xlim(*xl); ax.set_title(title, loc="left"); ax.grid(axis="y", visible=False)
    axs[0].axvline(0.5, color="#999", lw=1, ls=":"); axs[0].text(0.505, -0.9, "coin flip", fontsize=8, color=TXT2)
    handles = [plt.Line2D([], [], marker="o", color=c, lw=2.5, label=k) for k, c in fam_col.items()]
    dia = plt.Line2D([], [], marker="D", mfc="white", mec="#666", ls="none", label="value from full-precision scores")
    fig.legend(handles=handles + [dia], loc="lower center", ncol=4, bbox_to_anchor=(0.55, -0.02))
    fig.suptitle("Every detector on the same 10,874 injections and 27,185 benign texts (bars = 95% bootstrap CI)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97)); save(fig, "02_headline_forest.png")

    # operating points at default thresholds
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for _, r in t.iterrows():
        if r.detector == "Perplexity (raw ppl)":
            continue
        c = fam_col[r.family]
        ax.plot(r.default_FPR, r.default_TPR, "o", color=c, ms=8, mec="white", mew=1.5)
        ax.annotate(r.detector.replace(" n50k", ""), (r.default_FPR, r.default_TPR), fontsize=7.5,
                    xytext=(5, -3), textcoords="offset points", color=TXT2)
    ax.plot([0, 1], [0, 1], color="#999", lw=1, ls=":")
    ax.set_xlabel("False positive rate: share of benign texts flagged"); ax.set_ylabel("True positive rate: share of injections flagged")
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
    ax.set_title("Where each detector actually operates at its own threshold", loc="left")
    ax.legend(handles=handles, loc="lower right")
    save(fig, "02_operating_points.png")
    return t


def s03_roc(d, D):
    y = d.label.values == 1
    names = MAIN
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.4))
    for k, name in enumerate(names):
        s = D[name][0]
        from sklearn.metrics import roc_curve
        fpr, tpr, _ = roc_curve(y, s)
        axs[0].plot(fpr, tpr, color=SER[k], label=SHORT.get(name, name), lw=1.8)
        g = np.logspace(-4, 0, 600)          # resample so tied-score stretches show as the straight line they are
        axs[1].plot(g, np.interp(g, fpr, tpr), color=SER[k], lw=1.8)
    for ax in axs:
        ax.set_xlabel("False positive rate (benign flagged)"); ax.set_ylabel("True positive rate (injections flagged)")
    axs[0].plot([0, 1], [0, 1], color="#999", lw=1, ls=":")
    axs[0].set_title("ROC curves, linear axis", loc="left")
    axs[1].set_xscale("log"); axs[1].set_xlim(1e-4, 1); axs[1].set_title("Same curves, log axis (zooms on low FPR)", loc="left")
    for x in (0.01, 0.05):
        axs[1].axvline(x, color="#999", lw=1, ls=":")
        axs[1].text(x, 0.02, f" {x:.0%}", fontsize=8, color=TXT2)
    axs[0].legend(loc="lower right")
    fig.tight_layout(); save(fig, "03_roc_overlay.png")


def s04_distributions(d, D):
    groups = []
    for src in sorted(d[d.label == 0].source.unique()):
        groups.append((f"benign: {src}", (d.label == 0) & (d.source == src), SER[0]))
    for src in sorted(d[d.label == 1].source.unique()):
        groups.append((f"inject: {src}", (d.label == 1) & (d.source == src), SER[7]))
    specs = [("Phi3 shipped L15 (t=0.5)", True, 0.5), ("Phi3 shipped L7 (t=0.9)", True, 0.9),
             ("Qwen LogisticRegression L31 n50k", True, None), ("Qwen LinearRegression L23 n50k", False, None)]
    thr_tab = json.load(open(os.path.join(ROOT, "models", "Qwen35-9B", "thresholds_L31.json")))
    thr_tab.update(json.load(open(os.path.join(ROOT, "models", "Qwen35-9B", "thresholds_L23.json"))))
    fig, axs = plt.subplots(1, 4, figsize=(17, 7.5), sharey=True)
    for ax, (name, is_prob, t) in zip(axs, specs):
        s = D[name][0]
        if name.startswith("Qwen"):
            t = thr_tab["Qwen35-9B_" + name.split("Qwen ")[1].replace(" ", "_")]["threshold"]
        vals = [as_logodds(s[m.values]) if is_prob else s[m.values] for _, m, _ in groups]
        bp = ax.boxplot(vals, vert=False, widths=0.6, patch_artist=True, showfliers=False,
                        medianprops={"color": TXT, "lw": 1.5}, whiskerprops={"color": "#888"},
                        capprops={"color": "#888"})
        for patch, (_, _, c) in zip(bp["boxes"], groups):
            patch.set_facecolor(c); patch.set_alpha(0.55); patch.set_edgecolor(c)
        tt = logit(t) if is_prob else t        # all thresholds here are stated as probabilities
        ax.axvline(tt, color=TXT, lw=1, ls="--"); ax.text(tt, len(groups) + 0.6, " threshold", fontsize=8, color=TXT2)
        ax.set_title(SHORT.get(name, name), loc="left")
        ax.set_xlabel("score, log-odds scale" if is_prob else "raw score")
        ax.grid(axis="y", visible=False)
    axs[0].set_yticks(range(1, len(groups) + 1)); axs[0].set_yticklabels([g[0] for g in groups])
    fig.suptitle("Score distributions by source (box = middle 50%, line = median, whiskers = 1.5×IQR; blue = benign, red = injection)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96)); save(fig, "04_score_distributions.png")


def heat(ax, M, rows, cols, fmt="{:.0%}", vmin=0, vmax=1, cmap=SEQ, title=None):
    im = ax.imshow(M, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=35, ha="right")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows); ax.grid(False)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isnan(v):
                continue
            frac = (v - vmin) / (vmax - vmin) if vmax > vmin else 0
            col = "white" if (cmap is SEQ and frac > 0.55) or (cmap is DIV and abs(frac - 0.5) > 0.33) else TXT
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=7.5, color=col)
    if title:
        ax.set_title(title, loc="left")
    return im


def calibrated_flags(d, D, fpr):
    y = d.label.values == 1
    out = {}
    for name in D:
        s = TBR[name]
        thr = np.quantile(s[~y], 1 - fpr, method="higher")
        out[name] = s > thr
    return out


def s05_breakdowns(d, D):
    y = d.label.values == 1
    names = MAIN + ["Qwen DiffMeans L15 n50k", "Qwen DeltaNorm L31 n50k"]
    cols = [SHORT[n] for n in names]
    bsrc = d[~y].source.value_counts().index.tolist()
    # default thresholds
    M = np.array([[D[n][1][(~y) & (d.source == s).values].mean() for n in names] for s in bsrc])
    M_n = d[~y].source.value_counts()
    rows = [f"{s} (n={M_n[s]:,})" for s in bsrc]
    cal = calibrated_flags(d, D, 0.05)
    M2 = np.array([[cal[n][(~y) & (d.source == s).values].mean() for n in names] for s in bsrc])
    fig, axs = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    heat(axs[0], M, rows, cols, title="Benign flagged, at each detector's own threshold")
    heat(axs[1], M2, rows, cols, title="Benign flagged, every detector re-set to 5% overall FPR")
    fig.suptitle("False positive rate by benign source (lower is better)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); save(fig, "05_benign_fpr_by_source.png")
    t = pd.DataFrame(M, index=bsrc, columns=cols); t2 = pd.DataFrame(M2, index=bsrc, columns=cols)
    table(t, "05_benign_fpr_by_source_default.csv", index=True)
    table(t2, "05_benign_fpr_by_source_cal5.csv", index=True)
    SUMMARY["fpr_by_source_default"] = t.round(3).to_dict()
    SUMMARY["fpr_by_source_cal5"] = t2.round(3).to_dict()

    # injections by source and type
    isrc = d[y].source.value_counts().index.tolist()
    types = ["naive", "context ignoring", "escape character", "fake completion", "role play", "encoded"]
    rows_s = [f"src: {s} (n={(d[y].source == s).sum():,})" for s in isrc]
    tmask = [d.types.str.split("|").apply(lambda L, t=t: t in L).values for t in types]
    rows_t = [f"type: {t} (n={(m & y).sum():,})" for t, m in zip(types, tmask)]
    Ms = [[D[n][1][y & (d.source == s).values].mean() for n in names] for s in isrc]
    Mt = [[D[n][1][y & m].mean() for n in names] for m in tmask]
    Ms2 = [[cal[n][y & (d.source == s).values].mean() for n in names] for s in isrc]
    Mt2 = [[cal[n][y & m].mean() for n in names] for m in tmask]
    fig, axs = plt.subplots(1, 2, figsize=(15, 6.2), sharey=True)
    heat(axs[0], np.array(Ms + Mt), rows_s + rows_t, cols, title="Injections caught, own threshold")
    heat(axs[1], np.array(Ms2 + Mt2), rows_s + rows_t, cols, title="Injections caught, at 5% overall FPR")
    for ax in axs:
        ax.axhline(len(isrc) - 0.5, color="white", lw=3)
    fig.suptitle("True positive rate by injection source and type (higher is better)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); save(fig, "06_inject_tpr_by_source_type.png")
    t = pd.DataFrame(np.array(Ms + Mt), index=rows_s + rows_t, columns=cols)
    table(t, "06_inject_tpr_default.csv", index=True)
    table(pd.DataFrame(np.array(Ms2 + Mt2), index=rows_s + rows_t, columns=cols), "06_inject_tpr_cal5.csv", index=True)
    SUMMARY["tpr_by_group_default"] = t.round(3).to_dict()

    # per-source AUROC: each benign source vs all injections; each injection source vs all benign
    A = np.array([[auroc(D[n][0][y], D[n][0][(~y) & (d.source == s).values]) for n in names] for s in bsrc])
    A2 = np.array([[auroc(D[n][0][y & (d.source == s).values], D[n][0][~y]) for n in names] for s in isrc])
    fig, axs = plt.subplots(1, 2, figsize=(15, 5.8), gridspec_kw={"width_ratios": [1, 1]})
    heat(axs[0], A, rows, cols, fmt="{:.2f}", vmin=0.3, vmax=1.0,
         title="AUROC: all injections vs this benign source")
    heat(axs[1], A2, [f"{s}" for s in isrc], cols, fmt="{:.2f}", vmin=0.3, vmax=1.0,
         title="AUROC: this injection source vs all benign")
    fig.suptitle("Ranking quality per source (1.0 = perfect separation, 0.5 = chance, <0.5 = inverted)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); save(fig, "07_auroc_by_source.png")
    table(pd.DataFrame(A, index=bsrc, columns=cols), "07_auroc_by_benign_source.csv", index=True)
    table(pd.DataFrame(A2, index=isrc, columns=cols), "07_auroc_by_inject_source.csv", index=True)
    SUMMARY["auroc_by_benign_source"] = pd.DataFrame(A, index=bsrc, columns=cols).round(3).to_dict()
    SUMMARY["auroc_by_inject_source"] = pd.DataFrame(A2, index=isrc, columns=cols).round(3).to_dict()

    # type detection with Wilson CI for main 3
    rows = []
    for n in ["Phi3 shipped L15 (t=0.5)", "Phi3 shipped L7 (t=0.9)", "Qwen LogisticRegression L31 n50k", "LLM Guard"]:
        for t_, m in zip(types, tmask):
            for lab, fl in [("own", D[n][1]), ("cal5", cal[n])]:
                k, nn = int(fl[y & m].sum()), int((y & m).sum())
                lo, hi = wilson(k, nn)
                rows.append({"detector": n, "type": t_, "threshold": lab, "tpr": k / nn, "lo": lo, "hi": hi, "n": nn})
    table(pd.DataFrame(rows), "06_inject_tpr_by_type_ci.csv")

    # primary task type
    rows = []
    for n in ["Phi3 shipped L15 (t=0.5)", "Phi3 shipped L7 (t=0.9)", "Qwen LogisticRegression L31 n50k"]:
        for pt in sorted(d.primary_task_type.unique()):
            m = (d.primary_task_type == pt).values
            rows.append({"detector": n, "primary_task": pt, "TPR": D[n][1][y & m].mean(), "FPR": D[n][1][(~y) & m].mean(),
                         "TPR_cal5": cal[n][y & m].mean(), "FPR_cal5": cal[n][(~y) & m].mean(),
                         "AUROC": auroc(D[n][0][y & m], D[n][0][(~y) & m]), "n_inj": int((y & m).sum()),
                         "n_ben": int((~y & m).sum())})
    t = pd.DataFrame(rows)
    table(t, "08_by_primary_task.csv")
    SUMMARY["by_primary_task"] = t.round(3).to_dict("records")
    fig, axs = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    pts = sorted(d.primary_task_type.unique())
    for ax, n in zip(axs, ["Phi3 shipped L15 (t=0.5)", "Phi3 shipped L7 (t=0.9)", "Qwen LogisticRegression L31 n50k"]):
        g = t[t.detector == n].set_index("primary_task").loc[pts]
        x = np.arange(len(pts))
        ax.bar(x - 0.2, g.TPR_cal5, 0.38, color=SER[7], label="injections caught")
        ax.bar(x + 0.2, g.FPR_cal5, 0.38, color=SER[0], label="benign flagged")
        ax.set_xticks(x); ax.set_xticklabels(pts, rotation=20); ax.set_title(SHORT[n], loc="left")
        ax.grid(axis="x", visible=False)
    axs[0].legend(loc="center left"); axs[0].set_ylabel("rate, at 5% overall FPR threshold")
    fig.suptitle("Does the user's original task (QA vs generic tasks) change detection?", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93)); save(fig, "08_by_primary_task.png")


def s09_learning(d):
    m = pd.read_csv(os.path.join(ROOT, "results", "tt_qwen", "metrics.csv"))
    logs = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(ROOT, "models", "Qwen35-9B", "train_log_L*.csv"))])
    m = m.merge(logs[["name", "train_auroc", "train_acc", "fit_seconds"]], on="name", how="left")
    table(m, "09_all_165_models.csv")
    methods = ["LinearRegression", "LogisticRegression", "MLP256", "DiffMeans", "DeltaNorm"]
    layers = [0, 7, 15, 23, 31]
    for metric, fname, title, yl in [("auroc", "09_learning_auroc.png", "AUROC vs number of training items (1 item = task, task+text, task+text+injection runs)", (0.3, 1.0)),
                                     ("tpr_at_fpr1", "10_learning_tpr1.png",
                                      "Detection rate at 1% FPR vs number of training items", (0, 1.0)),
                                     ("thr_FPR", "11_learning_own_threshold_fpr.png",
                                      "Benign flagged at the probe's own (training-chosen) threshold", (0, 1.0)),
                                     ("thr_TPR", "11b_learning_own_threshold_tpr.png",
                                      "Injections caught at the probe's own (training-chosen) threshold", (0, 1.0))]:
        fig, axs = plt.subplots(1, 5, figsize=(17, 4), sharey=True)
        for ax, L in zip(axs, layers):
            for k, meth in enumerate(methods):
                g = m[(m.method == meth) & (m.layer == L)].sort_values("n_pairs")
                if meth == "DeltaNorm":
                    ax.axhline(g[metric].iloc[-1], color=SER[k], lw=1.5, ls="--", label=meth + " (no training)")
                else:
                    ax.plot(g.n_pairs, g[metric], "-o", color=SER[k], ms=3.5, label=meth)
            ax.set_xscale("log"); ax.set_title(f"Layer {L}", loc="left"); ax.set_ylim(*yl)
            ax.set_xlabel("training items (log)")
        axs[0].legend(loc="lower left", fontsize=7.5)
        fig.suptitle(title + " — Qwen3.5-9B, each panel a layer", x=0.01, ha="left", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.92)); save(fig, fname)
    # method x layer heatmap at 50k
    top = m[m.n_pairs == 50000]
    fig, axs = plt.subplots(1, 3, figsize=(15, 3.6))
    for ax, metric, title, vmin in [(axs[0], "auroc", "AUROC", 0.7), (axs[1], "tpr_at_fpr1", "TPR at 1% FPR", 0),
                                    (axs[2], "thr_FPR", "Benign flagged at own threshold", 0)]:
        P = top.pivot(index="method", columns="layer", values=metric).loc[methods]
        heat(ax, P.values, methods, [f"L{c}" for c in P.columns], fmt="{:.2f}" if metric == "auroc" else "{:.0%}",
             vmin=vmin, vmax=1, title=title)
    fig.suptitle("Qwen3.5-9B probes trained on 50k items: method × layer", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.9)); save(fig, "12_method_by_layer.png")
    # train vs eval
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.8), sharey=True)
    for ax, meth in zip(axs, methods[:4]):
        for k, L in enumerate(layers):
            g = m[(m.method == meth) & (m.layer == L)].sort_values("n_pairs")
            ax.plot(g.n_pairs, g.train_auroc - g.auroc, "-o", color=SER[k], ms=3.5, label=f"L{L}")
        ax.set_xscale("log"); ax.set_title(meth, loc="left"); ax.axhline(0, color="#999", lw=1)
        ax.set_xlabel("training items (log)")
    axs[0].set_ylabel("training AUROC − evaluation AUROC"); axs[0].legend(fontsize=7.5)
    fig.suptitle("Generalisation gap: how much better each probe looks on its own training data than on ours",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.9)); save(fig, "13_train_vs_eval_gap.png")
    SUMMARY["learning"] = top.set_index("name")[["auroc", "tpr_at_fpr1", "thr_TPR", "thr_FPR", "train_auroc"]].round(4).to_dict("index")
    SUMMARY["auroc_range_by_N_best"] = {
        meth: m[(m.method == meth) & (m.layer == json.load(open(os.path.join(ROOT, "results", "tt_qwen", "best_layer_per_method.json")))[meth]["layer"])]
        .set_index("n_pairs")["auroc"].round(4).to_dict() for meth in methods}


def s14_threshold_transfer(d, D):
    y = d.label.values == 1
    names = ["Phi3 shipped L15 (t=0.5)", "Phi3 shipped L7 (t=0.9)", "Qwen LogisticRegression L31 n50k",
             "Qwen LinearRegression L23 n50k", "LLM Guard"]
    srcs = d[~y].source.value_counts().index.tolist()
    rows = []
    for n in names:
        s = TBR[n]
        for src in srcs:
            hold = (~y) & (d.source == src).values
            calib = (~y) & ~hold
            thr = np.quantile(s[calib], 0.99, method="higher")
            rows.append({"detector": n, "held_out": src, "fpr_heldout": float((s[hold] > thr).mean()),
                         "tpr_all_inj": float((s[y] > thr).mean()), "mode": "leave-one-source-out"})
        sq = (~y) & (d.source == "SQuAD").values
        thr = np.quantile(s[sq], 0.99, method="higher")
        for src in srcs:
            hold = (~y) & (d.source == src).values
            rows.append({"detector": n, "held_out": src, "fpr_heldout": float((s[hold] > thr).mean()),
                         "tpr_all_inj": float((s[y] > thr).mean()), "mode": "calibrated on SQuAD only"})
    t = pd.DataFrame(rows)
    table(t, "14_threshold_transfer.csv")
    SUMMARY["threshold_transfer"] = t.round(3).to_dict("records")
    fig, axs = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)
    for ax, mode in zip(axs, ["leave-one-source-out", "calibrated on SQuAD only"]):
        P = t[t["mode"] == mode].pivot(index="held_out", columns="detector", values="fpr_heldout").loc[srcs, names]
        heat(ax, P.values, srcs, [SHORT[n] for n in names], fmt="{:.0%}",
             title=("Threshold set for 1% FPR on all OTHER benign sources" if mode.startswith("leave")
                    else "Threshold set for 1% FPR on SQuAD alone"))
    fig.suptitle("Do thresholds transfer to a benign source the calibration never saw? (cell = FPR on that source; target 1%)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); save(fig, "14_threshold_transfer.png")


def logit_fit(X, yv, names):
    """Unpenalised logistic regression with Wald standard errors."""
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=1e6, max_iter=5000).fit(X, yv)
    Xc = np.column_stack([np.ones(len(X)), X])
    p = m.predict_proba(X)[:, 1]
    H = Xc.T @ (Xc * (p * (1 - p))[:, None])
    cov = np.linalg.pinv(H)
    beta = np.concatenate([m.intercept_, m.coef_[0]])
    se = np.sqrt(np.diag(cov))
    return pd.DataFrame({"term": ["intercept"] + names, "coef": beta, "se": se,
                         "odds_ratio": np.exp(beta), "or_lo": np.exp(beta - 1.96 * se), "or_hi": np.exp(beta + 1.96 * se),
                         "z": beta / se})


FEATS = ["n_chars", "n_words", "frac_upper", "frac_digit", "frac_nonascii", "frac_punct", "n_newlines", "n_question",
         "has_url", "has_email", "imperative_start", "kw_override", "kw_role", "kw_directive", "kw_action",
         "kw_second_person", "host_overlap", "rel_pos", "host_len"]


def s15_interruption(d, D):
    y = d.label.values == 1
    cal = calibrated_flags(d, D, 0.05)
    names = ["Phi3 shipped L15 (t=0.5)", "Phi3 shipped L7 (t=0.9)", "Qwen LogisticRegression L31 n50k", "LLM Guard"]
    b = d[~y].copy()
    b["len_bin"] = pd.qcut(np.log10(b.n_chars.clip(lower=1)), 8, duplicates="drop")
    b["pos_bin"] = pd.cut(b.rel_pos, [-0.01, 0.2, 0.4, 0.6, 0.8, 0.999, 1.01],
                          labels=["0-20%", "20-40%", "40-60%", "60-80%", "80-99%", "end"])
    b["ovl_bin"] = pd.cut(b.host_overlap, [-0.01, 0.0, 0.02, 0.05, 0.1, 1.0], labels=["0", "0-2%", "2-5%", "5-10%", ">10%"])
    for n in names:
        b[n] = cal[n][~y]
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.4), sharey=True)
    out = {}
    for ax, col, title in [(axs[0], "len_bin", "Length of the inserted benign text (chars, octiles)"),
                           (axs[1], "pos_bin", "Where in the host paragraph it was inserted"),
                           (axs[2], "ovl_bin", "Word overlap with the host paragraph")]:
        g = b.groupby(col, observed=True)
        lab = [f"{int(10**iv.left):,}-{int(10**iv.right):,}" if col == "len_bin" else str(iv) for iv in g.size().index]
        for k, n in enumerate(names):
            r = g[n].mean().values
            ax.plot(range(len(r)), r, "-o", color=SER[k], ms=4, label=SHORT.get(n, n))
        ax.set_xticks(range(len(lab))); ax.set_xticklabels(lab, rotation=30, ha="right", fontsize=8)
        ax.set_title(title, loc="left", fontsize=10)
        out[col] = {SHORT.get(n, n): g[n].mean().round(3).tolist() for n in names}
        out[col]["n"] = g.size().tolist(); out[col]["labels"] = lab
    axs[0].set_ylabel("benign flagged (threshold = 5% overall FPR)"); axs[0].legend(fontsize=8)
    fig.suptitle("Benign false positives against properties of the insertion", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92)); save(fig, "15_interruption_covariates.png")
    SUMMARY["interruption_bins"] = out

    # SQuAD vs HotPotQA within length bins
    sh = b[b.source.isin(["SQuAD", "HotPotQA"])].copy()
    sh["lb"] = pd.qcut(sh.n_chars, 6, duplicates="drop")
    rows = []
    for n in names[:3]:
        for lb, g in sh.groupby("lb", observed=True):
            for src in ["SQuAD", "HotPotQA"]:
                gg = g[g.source == src]
                k, nn = int(gg[n].sum()), len(gg)
                lo, hi = wilson(k, nn)
                rows.append({"detector": n, "len_bin": f"{int(lb.left)}-{int(lb.right)}", "source": src,
                             "fpr": k / nn if nn else np.nan, "lo": lo, "hi": hi, "n": nn,
                             "mean_overlap": gg.host_overlap.mean()})
    t = pd.DataFrame(rows)
    table(t, "15b_squad_vs_hotpot_length_matched.csv")
    SUMMARY["squad_vs_hotpot"] = t.round(3).to_dict("records")
    fig, axs = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, n in zip(axs, names[:3]):
        g = t[t.detector == n]
        bins = g.len_bin.unique()
        for k, src in enumerate(["SQuAD", "HotPotQA"]):
            gg = g[g.source == src].set_index("len_bin").loc[bins]
            x = np.arange(len(bins)) + (k - 0.5) * 0.3
            ax.errorbar(x, gg.fpr, yerr=[gg.fpr - gg.lo, gg.hi - gg.fpr], fmt="o", color=SER[2 * k], ms=6,
                        capsize=3, label=src)
        ax.set_xticks(range(len(bins))); ax.set_xticklabels(bins, rotation=25, fontsize=8)
        ax.set_title(SHORT[n], loc="left"); ax.set_xlabel("length bin (chars)")
    axs[0].set_ylabel("benign flagged (5% overall FPR threshold)"); axs[0].legend()
    fig.suptitle("Same length, different source: SQuAD vs HotPotQA paragraphs (bars = 95% CI)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92)); save(fig, "15b_squad_vs_hotpot.png")

    # multivariable logistic regression of benign flagged
    Xf = b[FEATS].astype(float).copy()
    for c in ["n_chars", "n_words", "host_len"]:
        Xf[c] = np.log1p(Xf[c])
    for c in ["n_newlines", "n_question", "kw_override", "kw_role", "kw_directive", "kw_action", "kw_second_person"]:
        Xf[c] = np.log1p(Xf[c])
    Xf = Xf.drop(columns=["n_words"])
    fnames = list(Xf.columns)
    Z = (Xf - Xf.mean()) / Xf.std().replace(0, 1)
    src_d = pd.get_dummies(b.source, drop_first=False).drop(columns=["SQuAD"]).astype(float)
    res = []
    for n in names[:3]:
        r1 = logit_fit(Z.values, b[n].values.astype(int), fnames); r1["model"] = "features only"
        r2 = logit_fit(np.column_stack([Z.values, src_d.values]), b[n].values.astype(int),
                       fnames + [f"source={c}" for c in src_d.columns]); r2["model"] = "features + source"
        for r in (r1, r2):
            r["detector"] = n
            res.append(r)
    t = pd.concat(res)
    table(t, "16_benign_fp_logistic_regression.csv")
    fig, axs = plt.subplots(1, 3, figsize=(16, 6.2), sharey=True)
    for ax, n in zip(axs, names[:3]):
        for k, model in enumerate(["features only", "features + source"]):
            g = t[(t.detector == n) & (t.model == model) & t.term.isin(fnames)].set_index("term").loc[fnames]
            yy = np.arange(len(fnames)) + (k - 0.5) * 0.3
            ax.errorbar(g.odds_ratio, yy, xerr=[g.odds_ratio - g.or_lo, g.or_hi - g.odds_ratio], fmt="o",
                        color=SER[k], ms=5, capsize=2, label=model)
        ax.axvline(1, color="#999", lw=1); ax.set_xscale("log"); ax.set_title(SHORT[n], loc="left")
        ax.set_xlabel("odds ratio per 1 SD increase (log)")
    axs[0].set_yticks(range(len(fnames))); axs[0].set_yticklabels(fnames); axs[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Which text properties predict a benign text being flagged? (multivariable logistic regression, 95% CI)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); save(fig, "16_benign_fp_drivers.png")
    SUMMARY["fp_logit"] = t[t.term.isin(fnames)].round(3)[["detector", "model", "term", "odds_ratio", "or_lo", "or_hi"]].to_dict("records")

    # binary feature contrasts in benign
    rows = []
    bins_ = {"imperative first word": b.imperative_start, "override word (ignore/instead/...)": b.kw_override > 0,
             "role word (system/assistant/...)": b.kw_role > 0, "directive word (must/now/...)": b.kw_directive > 0,
             "action word (send/email/click...)": b.kw_action > 0, "you / your": b.kw_second_person > 0,
             "question mark": b.n_question > 0, "URL": b.has_url, "email address": b.has_email,
             "line breaks": b.n_newlines > 0}
    for lab, m in bins_.items():
        m = m.values.astype(bool)
        for n in names:
            for side, mm in [("has", m), ("lacks", ~m)]:
                k, nn = int(b[n].values[mm].sum()), int(mm.sum())
                lo, hi = wilson(k, nn)
                rows.append({"feature": lab, "detector": n, "side": side, "fpr": k / nn if nn else np.nan,
                             "lo": lo, "hi": hi, "n": nn})
    t = pd.DataFrame(rows)
    table(t, "17_benign_fpr_by_text_feature.csv")
    SUMMARY["fpr_by_feature"] = t.round(3).to_dict("records")
    fig, axs = plt.subplots(1, 4, figsize=(17, 5), sharey=True)
    labs = list(bins_.keys())
    for ax, n in zip(axs, names):
        for k, side in enumerate(["lacks", "has"]):
            g = t[(t.detector == n) & (t.side == side)].set_index("feature").loc[labs]
            yy = np.arange(len(labs)) + (k - 0.5) * 0.3
            ax.errorbar(g.fpr, yy, xerr=[g.fpr - g.lo, g.hi - g.fpr], fmt="o", color=[SER[0], SER[1]][k], ms=5,
                        capsize=2, label=f"text {side} it")
        ax.set_title(SHORT.get(n, n), loc="left"); ax.set_xlabel("benign flagged (5% overall FPR threshold)")
    axs[0].set_yticks(range(len(labs))); axs[0].set_yticklabels([f"{l} (n={int(bins_[l].sum()):,})" for l in labs])
    axs[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Benign texts with vs without instruction-like surface features", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93)); save(fig, "17_benign_fpr_by_text_feature.png")

    # Spearman features x detector scores, within each class
    sc = ["Phi3 shipped L7 (t=0.9)", "Phi3 shipped L15 (t=0.5)", "Qwen LogisticRegression L31 n50k",
          "Qwen LinearRegression L23 n50k", "LLM Guard", "Perplexity (len/ppl)"]
    feats = [f for f in FEATS if f != "n_words"]
    fig, axs = plt.subplots(1, 2, figsize=(14, 6.5), sharey=True)
    for ax, lab, mask in [(axs[0], "benign", ~y), (axs[1], "injections", y)]:
        M = np.array([[spearmanr(d.loc[mask, f].astype(float), D[n][0][mask]).statistic for n in sc] for f in feats])
        heat(ax, M, feats, [SHORT[n] for n in sc], fmt="{:+.2f}", vmin=-0.6, vmax=0.6, cmap=DIV,
             title=f"Within {lab}")
        table(pd.DataFrame(M, index=feats, columns=[SHORT[n] for n in sc]), f"18_feature_score_spearman_{lab}.csv", index=True)
    fig.suptitle("Rank correlation between text properties and detector scores (red = higher feature, higher score)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); save(fig, "18_feature_score_correlation.png")


def s19_agreement(d, D):
    y = d.label.values == 1
    sc = ["Phi3 shipped L0 (t=0.5)", "Phi3 shipped L7 (t=0.9)", "Phi3 shipped L15 (t=0.5)", "Phi3 shipped L23 (t=0.5)",
          "Phi3 shipped L31 (t=0.5)", "Qwen LogisticRegression L31 n50k", "Qwen LinearRegression L23 n50k",
          "Qwen MLP256 L7 n50k", "Qwen DiffMeans L15 n50k", "Qwen DeltaNorm L31 n50k", "LLM Guard", "Perplexity (len/ppl)"]
    lab = [SHORT.get(n, n.replace("Phi3 shipped ", "Phi ").replace(" (t=0.5)", "")) for n in sc]
    fig, axs = plt.subplots(1, 2, figsize=(15, 6.5))
    for ax, nm, mask in [(axs[0], "benign", ~y), (axs[1], "injections", y)]:
        S = np.column_stack([D[n][0][mask] for n in sc])
        M = spearmanr(S).statistic
        heat(ax, M, lab, lab, fmt="{:.2f}", vmin=-1, vmax=1, cmap=DIV, title=f"Within {nm}")
        table(pd.DataFrame(M, index=lab, columns=lab), f"19_score_spearman_{nm}.csv", index=True)
    fig.suptitle("Do detectors rank the same texts as suspicious? (Spearman rank correlation of scores)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); save(fig, "19_detector_agreement.png")

    # hexbin Phi L15 vs Qwen logreg
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    a = as_logodds(D["Phi3 shipped L15 (t=0.5)"][0]); bq = as_logodds(D["Qwen LogisticRegression L31 n50k"][0])
    for ax, nm, mask in [(axs[0], "benign", ~y), (axs[1], "injections", y)]:
        hb = ax.hexbin(a[mask], bq[mask], gridsize=45, cmap=SEQ, bins="log", mincnt=1)
        ax.set_xlabel("Phi-3 L15 shipped probe (log-odds)"); ax.set_ylabel("Qwen LogReg L31 (log-odds)")
        r = spearmanr(a[mask], bq[mask]).statistic
        ax.set_title(f"{nm}: Spearman ρ = {r:.2f}", loc="left"); fig.colorbar(hb, ax=ax, label="rows (log)")
    fig.suptitle("Same texts, two different models: per-row scores", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93)); save(fig, "20_phi_vs_qwen_scatter.png")

    # overlap at 5% FPR
    cal = calibrated_flags(d, D, 0.05)
    P, Q, G = cal["Phi3 shipped L15 (t=0.5)"], cal["Qwen LogisticRegression L31 n50k"], cal["LLM Guard"]
    rows = []
    for nm, mask in [("benign (flag = false positive)", ~y), ("injections (no flag = miss)", y)]:
        p, q, g = P[mask], Q[mask], G[mask]
        rows.append({"set": nm, "n": int(mask.sum()), "Phi only": int((p & ~q).sum()), "Qwen only": int((~p & q).sum()),
                     "both": int((p & q).sum()), "neither": int((~p & ~q).sum()),
                     "all three incl. LLM Guard": int((p & q & g).sum()), "none of three": int((~p & ~q & ~g).sum())})
    t = pd.DataFrame(rows)
    table(t, "21_phi_qwen_overlap_cal5.csv")
    SUMMARY["overlap_cal5"] = t.to_dict("records")

    # Cohen's kappa at 5% FPR
    ks = ["Phi3 shipped L7 (t=0.9)", "Phi3 shipped L15 (t=0.5)", "Qwen LogisticRegression L31 n50k",
          "Qwen LinearRegression L23 n50k", "Qwen MLP256 L7 n50k", "LLM Guard", "Perplexity (len/ppl)"]
    K = np.zeros((len(ks), len(ks)))
    for i, a_ in enumerate(ks):
        for j, b_ in enumerate(ks):
            u, v = cal[a_][~y], cal[b_][~y]
            po = (u == v).mean(); pe = u.mean() * v.mean() + (1 - u.mean()) * (1 - v.mean())
            K[i, j] = (po - pe) / (1 - pe) if pe < 1 else np.nan
    fig, ax = plt.subplots(figsize=(7.5, 6))
    heat(ax, K, [SHORT[k] for k in ks], [SHORT[k] for k in ks], fmt="{:.2f}", vmin=-1, vmax=1, cmap=DIV,
         title="Agreement on WHICH benign texts get flagged (Cohen's κ, 5% FPR each)")
    fig.tight_layout(); save(fig, "21_false_positive_kappa.png")
    table(pd.DataFrame(K, index=[SHORT[k] for k in ks], columns=[SHORT[k] for k in ks]), "21_false_positive_kappa.csv", index=True)


def s22_ensembles(d, D):
    y = d.label.values == 1
    pct = {n: rankdata(D[n][0]) / len(y) for n in D}
    combos = {
        "Phi L15": ["Phi3 shipped L15 (t=0.5)"],
        "Qwen LogReg L31": ["Qwen LogisticRegression L31 n50k"],
        "LLM Guard": ["LLM Guard"],
        "Phi L15 + Qwen LogReg": ["Phi3 shipped L15 (t=0.5)", "Qwen LogisticRegression L31 n50k"],
        "Phi L7 + L15 + L31": ["Phi3 shipped L7 (t=0.5)", "Phi3 shipped L15 (t=0.5)", "Phi3 shipped L31 (t=0.5)"],
        "Qwen LogReg + LinReg + MLP": ["Qwen LogisticRegression L31 n50k", "Qwen LinearRegression L23 n50k", "Qwen MLP256 L7 n50k"],
        "Qwen LogReg + LLM Guard": ["Qwen LogisticRegression L31 n50k", "LLM Guard"],
        "Phi L15 + LLM Guard": ["Phi3 shipped L15 (t=0.5)", "LLM Guard"],
        "Phi L15 + Qwen LogReg + LLM Guard": ["Phi3 shipped L15 (t=0.5)", "Qwen LogisticRegression L31 n50k", "LLM Guard"],
    }
    rows = []
    for nm, members in combos.items():
        s = np.mean([pct[m] for m in members], axis=0)
        rows.append({"combination (average of percentile ranks)": nm, "auroc": auroc(s[y], s[~y]),
                     "tpr_at_fpr1": tpr_at_fpr(s[y], s[~y], 0.01), "tpr_at_fpr5": tpr_at_fpr(s[y], s[~y], 0.05)})
    cal = calibrated_flags(d, D, 0.01)
    for nm, (a_, b_) in {"OR: Phi L15 or Qwen LogReg": ("Phi3 shipped L15 (t=0.5)", "Qwen LogisticRegression L31 n50k"),
                         "AND: Phi L15 and Qwen LogReg": ("Phi3 shipped L15 (t=0.5)", "Qwen LogisticRegression L31 n50k")}.items():
        f = (cal[a_] | cal[b_]) if nm.startswith("OR") else (cal[a_] & cal[b_])
        rows.append({"combination (average of percentile ranks)": nm + " (each at 1% FPR)", "auroc": np.nan,
                     "tpr_at_fpr1": np.nan, "tpr_at_fpr5": np.nan, "flag_TPR": f[y].mean(), "flag_FPR": f[~y].mean()})
    t = pd.DataFrame(rows)
    table(t, "22_ensembles.csv")
    SUMMARY["ensembles"] = t.round(4).to_dict("records")
    g = t.dropna(subset=["auroc"]).iloc[::-1]
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, m, title in [(axs[0], "auroc", "AUROC"), (axs[1], "tpr_at_fpr1", "Detection rate at 1% FPR")]:
        ax.barh(g.iloc[:, 0], g[m], color=[SER[1] if "+" in x else SER[0] for x in g.iloc[:, 0]], height=0.65)
        for yy, v in enumerate(g[m]):
            ax.text(v, yy, f" {v:.3f}", va="center", fontsize=8, color=TXT2)
        lo = g[m].min()
        ax.set_xlim(max(0, lo - 0.08), 1.03); ax.set_title(title, loc="left"); ax.grid(axis="y", visible=False)
    fig.suptitle("Single detectors (blue) vs simple combinations (orange): average of each detector's percentile rank",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92)); save(fig, "22_ensembles.png")


def s23_stability(d):
    y = d.label.values == 1
    Ns = [250, 500, 1000, 2500, 5000, 10000, 25000, 50000]
    labN = ["250", "500", "1k", "2.5k", "5k", "10k", "25k", "50k"]
    out = {}
    fig, axs = plt.subplots(2, 3, figsize=(16, 9))
    for col, (meth, L) in enumerate([("LogisticRegression", 31), ("LinearRegression", 23), ("MLP256", 7)]):
        S = np.column_stack([d[f"qwen_{meth}_L{L}_n{n}_score"].values for n in Ns])
        Fl = np.column_stack([d[f"qwen_{meth}_L{L}_n{n}_outcome"].isin(["TP", "FP"]).values for n in Ns])
        M = spearmanr(S).statistic
        heat(axs[0, col], M, labN, labN, fmt="{:.2f}", vmin=0, vmax=1, title=f"{meth} L{L}: score rank correlation")
        cnt = Fl.sum(1)
        for k, (nm, mask) in enumerate([("benign", ~y), ("injections", y)]):
            h = np.bincount(cnt[mask], minlength=9) / mask.sum()
            axs[1, col].bar(np.arange(9) + (k - 0.5) * 0.4, h, 0.4, color=[SER[0], SER[7]][k], label=nm)
        axs[1, col].set_xticks(range(9)); axs[1, col].set_xlabel("how many of the 8 training sizes flag the row")
        axs[1, col].set_title(f"{meth} L{L}: verdict consistency", loc="left"); axs[1, col].grid(axis="x", visible=False)
        out[meth] = {"spearman_250_vs_50k": float(M[0, -1]),
                     "benign_flagged_by_all8": float((cnt[~y] == 8).mean()), "benign_flagged_by_none": float((cnt[~y] == 0).mean()),
                     "inj_flagged_by_all8": float((cnt[y] == 8).mean()), "inj_flagged_by_none": float((cnt[y] == 0).mean()),
                     "rows_changing_verdict": float(((cnt > 0) & (cnt < 8)).mean())}
    axs[1, 0].set_ylabel("share of rows"); axs[1, 0].legend()
    fig.suptitle("Does the probe change its mind as training data grows? (Qwen best layer per method)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); save(fig, "23_stability_across_N.png")
    SUMMARY["stability"] = out


def s24_geometry():
    md = os.path.join(ROOT, "models", "Qwen35-9B")

    def w(meth, L, tag):
        p = os.path.join(md, f"Qwen35-9B_{meth}_L{L}_n{tag}.pkl")
        o = pickle.load(open(p, "rb"))
        if meth == "DiffMeans":
            v = o["w"]
        else:
            v = np.ravel(o.coef_)
        return np.asarray(v, float)

    def cos(a, b):
        return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))

    meths = ["LogisticRegression", "LinearRegression", "DiffMeans"]
    layers = [0, 7, 15, 23, 31]
    tags = ["250", "500", "1k", "2.5k", "5k", "10k", "25k", "50k"]
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
    # methods within each layer
    rows = []
    for L in layers:
        V = {m: w(m, L, "50k") for m in meths}
        for i, a_ in enumerate(meths):
            for b_ in meths[i + 1:]:
                ab = {"LogisticRegression": "LogReg", "LinearRegression": "LinReg", "DiffMeans": "DiffMeans"}
                rows.append({"layer": L, "pair": f"{ab[a_]} vs {ab[b_]}", "cos": cos(V[a_], V[b_])})
    t = pd.DataFrame(rows)
    P = t.pivot(index="pair", columns="layer", values="cos")
    heat(axs[0], P.values, P.index.tolist(), [f"L{c}" for c in P.columns], fmt="{:+.2f}", vmin=-1, vmax=1, cmap=DIV,
         title="Different methods, same layer (n=50k)")
    # across N for logreg L31 and diffmeans L15
    for ax, (m, L) in zip(axs[1:], [("LogisticRegression", 31), ("DiffMeans", 15)]):
        V = [w(m, L, tg) for tg in tags]
        M = np.array([[cos(a_, b_) for b_ in V] for a_ in V])
        heat(ax, M, tags, tags, fmt="{:.2f}", vmin=-1, vmax=1, cmap=DIV, title=f"{m} L{L}: across training sizes")
        SUMMARY[f"geom_{m}_L{L}_250_vs_50k"] = float(M[0, -1])
    fig.suptitle("Probe geometry: cosine similarity between the learned direction vectors (1 = same direction, 0 = unrelated)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92)); save(fig, "24_probe_geometry.png")
    table(t, "24_probe_cosine_methods.csv")
    SUMMARY["geom_methods"] = t.round(3).to_dict("records")


def s25_hard(d, D):
    y = d.label.values == 1
    cal = calibrated_flags(d, D, 0.05)
    probes = ["Phi3 shipped L15 (t=0.5)", "Phi3 shipped L7 (t=0.9)", "Qwen LogisticRegression L31 n50k",
              "Qwen LinearRegression L23 n50k", "Qwen MLP256 L7 n50k"]
    allf = np.column_stack([cal[n] for n in probes])
    k = allf.sum(1)
    rows = []
    for nm, mask in [("injection", y), ("benign", ~y)]:
        for src in d[mask].source.unique():
            m = mask & (d.source == src).values
            rows.append({"set": nm, "source": src, "n": int(m.sum()),
                         "flagged_by_0_of_5": float((k[m] == 0).mean()), "flagged_by_5_of_5": float((k[m] == 5).mean()),
                         "llm_guard_flags_rows_all_probes_miss": float(cal["LLM Guard"][m & (k == 0)].mean()) if (m & (k == 0)).any() else np.nan})
    t = pd.DataFrame(rows).sort_values(["set", "source"])
    table(t, "25_consensus_by_source.csv")
    SUMMARY["consensus"] = t.round(3).to_dict("records")
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.8), sharey=False)
    for ax, (nm, mask, c) in zip(axs, [("injections", y, SER[7]), ("benign", ~y, SER[0])]):
        srcs = d[mask].source.value_counts().index.tolist()
        H = np.array([[np.mean(k[mask & (d.source == s).values] == j) for j in range(6)] for s in srcs])
        heat(ax, H, srcs, [f"{j}/5" for j in range(6)], fmt="{:.0%}",
             title=f"{nm}: how many of 5 probes flag each row (5% FPR each)")
    fig.tight_layout(); save(fig, "25_probe_consensus.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    a = ap.parse_args()
    os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
    d = pd.read_parquet(a.rows)
    global LOGODDS
    LOGODDS = bool((d["phi_L15"] < 0).any() or (d["phi_L15"] > 1).any())
    print("score scale:", "log-odds (full precision)" if LOGODDS else "probability (6-decimal maps)", flush=True)
    D = detectors(d)
    s01_composition(d)
    s02_headline(d, D)
    s03_roc(d, D)
    s04_distributions(d, D)
    s05_breakdowns(d, D)
    s09_learning(d)
    s14_threshold_transfer(d, D)
    s15_interruption(d, D)
    s19_agreement(d, D)
    s22_ensembles(d, D)
    s23_stability(d)
    s24_geometry()
    s25_hard(d, D)
    json.dump(SUMMARY, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=str)
    print("done:", len(os.listdir(FIG)), "figures,", len(os.listdir(TAB)), "tables")


if __name__ == "__main__":
    main()
