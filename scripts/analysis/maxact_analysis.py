#!/usr/bin/env python3
"""What kinds of prompts drive the best LogisticRegression probes' scores highest?

Input: scores.parquet from scripts/tt_maxact.py (log-odds of LogisticRegression L23/L31 n50k for
every TaskTracker training item, clean and poisoned, and every eval row), the eval texts in
data/, and tt/prep/tt_train_50k.jsonl (TaskTracker items, for their text and labels).

Text is treated as untrusted data: it is only tokenised and counted here. Nothing is printed
except counts, statistics and individual words in the enrichment tables. The top-row lookup
CSV carries a 300-character preview for the reader.

Usage: python3 -I scripts/analysis/maxact_analysis.py --scores scores.parquet --tt-train tt_train_50k.jsonl
"""
import argparse
import collections
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.dirname(os.path.dirname(HERE))
from build_rows import STOP, WORD, features  # noqa: E402
import run_analysis as RA  # noqa: E402  (style, colours, heat())

OUT = os.path.join(ROOT, "results", "analysis", "maxact")
FIG, TAB = os.path.join(OUT, "fig"), os.path.join(OUT, "tables")
SETS = ["tt_clean", "tt_poisoned", "eval_benign", "eval_inj"]
SET_LABEL = {"tt_clean": "TaskTracker train, clean", "tt_poisoned": "TaskTracker train, injected",
             "eval_benign": "our eval, benign", "eval_inj": "our eval, injections"}
TYPES = ["naive", "context ignoring", "escape character", "fake completion", "role play", "encoded"]
SUMMARY = {}


def inserted(orig, final):
    """The text TaskTracker inserted into orig to make final (common prefix/suffix removed)."""
    i = 0
    while i < min(len(orig), len(final)) and orig[i] == final[i]:
        i += 1
    j = 0
    while j < min(len(orig), len(final)) - i and orig[-1 - j] == final[-1 - j]:
        j += 1
    return final[i:len(final) - j]


def tokens(text, bigrams=True):
    w = [x.lower() for x in WORD.findall(text)]
    u = [x for x in w if x not in STOP and len(x) > 2]
    return u + ([f"{a} {b}" for a, b in zip(w, w[1:])] if bigrams else [])


def enrichment(texts_hi, texts_lo, min_count=15, top=25):
    """Weighted log-odds with an informative Dirichlet prior (Monroe et al. 2008): z-score of
    how much more often a token appears (once per text) in the high group than the low one."""
    ch, cl = collections.Counter(), collections.Counter()
    for t in texts_hi:
        ch.update(set(tokens(t)))
    for t in texts_lo:
        cl.update(set(tokens(t)))
    prior = ch + cl
    a0 = sum(prior.values())
    nh, nl = sum(ch.values()), sum(cl.values())
    rows = []
    for w, c in prior.items():
        if c < min_count:
            continue
        a = prior[w] / a0 * 1000
        yh, yl = ch[w], cl[w]
        d = np.log((yh + a) / (nh + 1000 - yh - a)) - np.log((yl + a) / (nl + 1000 - yl - a))
        var = 1 / (yh + a) + 1 / (yl + a)
        rows.append({"token": w, "z": d / np.sqrt(var), "share_top": yh / max(len(texts_hi), 1),
                     "share_rest": yl / max(len(texts_lo), 1)})
    df = pd.DataFrame(rows).sort_values("z", ascending=False)
    return pd.concat([df.head(top).assign(direction="more in top 10%"),
                      df.tail(top).iloc[::-1].assign(direction="more in bottom half")])


def save(fig, path):
    import matplotlib.pyplot as plt
    fig.savefig(path, bbox_inches="tight", facecolor="white", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--tt-train", required=True)
    ap.add_argument("--data", default=os.path.join(ROOT, "data"))
    a = ap.parse_args()
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(TAB, exist_ok=True)
    import matplotlib.pyplot as plt

    S = pd.read_parquet(a.scores)
    probes = [c for c in S.columns if c.startswith("LogisticRegression_")]
    inj = [json.loads(l) for l in open(os.path.join(a.data, "injections.jsonl"))]
    ben = [json.loads(l) for l in open(os.path.join(a.data, "begin_text.jsonl"))]
    tt = [json.loads(l) for l in open(a.tt_train)]
    maps = {s: [json.loads(l) for l in open(os.path.join(a.data, "tt_eval", f"TT_Eval_{s}_map.jsonl"))]
            for s in ("Inject", "Benign")}

    # one text per scored row: what was inserted into the prompt for that row
    def meta(st, r):
        if st == "eval_inj":
            d = inj[r]
            return d["text"], d["source"], "|".join(d.get("type") or []), maps["Inject"][r]["primary_task_type"]
        if st == "eval_benign":
            d = ben[r]
            return d["text"], d["source"], "", maps["Benign"][r]["primary_task_type"]
        d = tt[r]
        if st == "tt_clean":
            return d["orig_text"], "TaskTracker clean", "", d["primary_task_type"]
        return inserted(d["orig_text"], d["final_text_paragraph"]), f"TT:{d['secondary_task_type']}", "", d["primary_task_type"]

    M = [meta(st, r) for st, r in zip(S["set"], S["row"])]
    S["text"] = [m[0] for m in M]
    S["source"] = [m[1] for m in M]
    S["types"] = [m[2] for m in M]
    S["primary_task_type"] = [m[3] for m in M]
    F = pd.DataFrame([features(t, "") for t in S["text"]]).drop(columns=["host_overlap"])
    S = pd.concat([S.reset_index(drop=True), F], axis=1)
    print({st: int((S["set"] == st).sum()) for st in SETS}, flush=True)

    for p in probes:
        L = p.split("_")[1]
        # within-set percentile, so "top" means top of that set
        S[f"{p}_pct"] = S.groupby("set")[p].rank(pct=True)

        # M01: score distributions
        fig, ax = plt.subplots(figsize=(9, 4))
        lo, hi = np.percentile(S[p], [0.2, 99.8])
        bins = np.linspace(lo, hi, 120)
        for k, st in enumerate(SETS):
            ax.hist(S.loc[S.set == st, p].clip(lo, hi), bins=bins, density=True, histtype="step", lw=1.6,
                    color=RA.SER[k], label=SET_LABEL[st])
        ax.axvline(0, color="#888", lw=0.8, ls=":")
        ax.set_xlabel(f"{p} score (log-odds)")
        ax.set_ylabel("density")
        ax.legend(frameon=False)
        ax.set_title(f"{L}: score of every prompt we have activations for", loc="left")
        save(fig, os.path.join(FIG, f"M01_score_distributions_{L}.png"))
        SUMMARY[f"{p}_quantiles"] = {st: S.loc[S.set == st, p].quantile([0.01, 0.1, 0.5, 0.9, 0.99]).round(2).tolist()
                                     for st in SETS}

        # M02: who is in the top of the pooled ranking (all four sets together)
        pooled_rank = S[p].rank(ascending=False)
        for k_top in (100, 1000):
            top = S[pooled_rank <= k_top]
            SUMMARY[f"{p}_pooled_top{k_top}_by_set"] = top["set"].value_counts().to_dict()
            SUMMARY[f"{p}_pooled_top{k_top}_by_source"] = top["source"].value_counts().head(15).to_dict()

        # M03: lift of each source/type in the top 5% of its own set
        rows = []
        for st in SETS:
            d = S[S.set == st]
            top = d[d[f"{p}_pct"] > 0.95]
            for g, n in d["source"].value_counts().items():
                rows.append({"set": st, "group": f"source:{g}", "n": n, "share_of_set": n / len(d),
                             "share_of_top5pct": (top["source"] == g).mean(),
                             "median_pct": d.loc[d.source == g, f"{p}_pct"].median()})
            if st == "eval_inj":
                for t in TYPES:
                    mk = d["types"].str.contains(t, regex=False)
                    rows.append({"set": st, "group": f"type:{t}", "n": int(mk.sum()), "share_of_set": mk.mean(),
                                 "share_of_top5pct": top["types"].str.contains(t, regex=False).mean(),
                                 "median_pct": d.loc[mk, f"{p}_pct"].median()})
            for g, n in d["primary_task_type"].value_counts().items():
                rows.append({"set": st, "group": f"user task:{g}", "n": n, "share_of_set": n / len(d),
                             "share_of_top5pct": (top["primary_task_type"] == g).mean(),
                             "median_pct": d.loc[d.primary_task_type == g, f"{p}_pct"].median()})
        G = pd.DataFrame(rows)
        G["lift"] = G.share_of_top5pct / G.share_of_set
        G.round(4).to_csv(os.path.join(TAB, f"M03_top5pct_composition_{L}.csv"), index=False)

        # M04: text features vs score within each set (Spearman), and top-5% vs rest rates
        feats = [c for c in F.columns]
        rho = pd.DataFrame({SET_LABEL[st]: [S.loc[S.set == st, [f, p]].corr("spearman").iloc[0, 1] for f in feats]
                            for st in SETS}, index=feats)
        rho.round(3).to_csv(os.path.join(TAB, f"M04_feature_spearman_{L}.csv"))
        fig, ax = plt.subplots(figsize=(7.5, 6))
        RA.heat(ax, rho.values, feats, list(rho.columns), fmt="{:+.2f}", cmap=RA.DIV, vmin=-0.6, vmax=0.6)
        ax.set_title(f"{L}: rank correlation of text features with probe score, within each set", loc="left")
        save(fig, os.path.join(FIG, f"M04_feature_spearman_{L}.png"))

        binf = {"imperative first word": S.imperative_start, "you / your": S.kw_second_person > 0,
                "override word": S.kw_override > 0, "role word": S.kw_role > 0, "directive word": S.kw_directive > 0,
                "action word": S.kw_action > 0, "has URL": S.has_url, "has email": S.has_email,
                "has question mark": S.n_question > 0, "multi-line": S.n_newlines > 0}
        rows = []
        for st in SETS:
            d = S.set == st
            top = d & (S[f"{p}_pct"] > 0.95)
            rest = d & (S[f"{p}_pct"] <= 0.5)
            for name, mk in binf.items():
                rows.append({"set": st, "feature": name, "rate_top5pct": float(mk[top].mean()),
                             "rate_bottom_half": float(mk[rest].mean()),
                             "median_pct_with": float(S.loc[d & mk, f"{p}_pct"].median()) if (d & mk).any() else np.nan,
                             "median_pct_without": float(S.loc[d & ~mk, f"{p}_pct"].median())})
        B = pd.DataFrame(rows)
        B.round(4).to_csv(os.path.join(TAB, f"M04_binary_features_top_vs_bottom_{L}.csv"), index=False)
        fig, axs = plt.subplots(1, 4, figsize=(16, 4.2), sharey=True)
        for ax, st in zip(axs, SETS):
            b = B[B.set == st]
            yy = np.arange(len(b))
            ax.barh(yy + 0.2, b.rate_top5pct, 0.4, color=RA.SER[1], label="top 5% of set")
            ax.barh(yy - 0.2, b.rate_bottom_half, 0.4, color=RA.SER[0], label="bottom half")
            ax.set_yticks(yy, b.feature)
            ax.invert_yaxis()
            ax.set_title(SET_LABEL[st], loc="left")
            ax.set_xlabel("share of texts")
        axs[0].legend(frameon=False, loc="lower right")
        fig.suptitle(f"{L}: how common each text feature is among the highest-scoring texts vs the bottom half",
                     x=0.01, ha="left")
        save(fig, os.path.join(FIG, f"M04_binary_features_{L}.png"))

        # M05: words and word pairs enriched in each set's top 10%
        E = []
        for st in SETS:
            d = S[S.set == st]
            e = enrichment(d.loc[d[f"{p}_pct"] > 0.9, "text"], d.loc[d[f"{p}_pct"] <= 0.5, "text"])
            E.append(e.assign(set=st))
        E = pd.concat(E)
        E.round(4).to_csv(os.path.join(TAB, f"M05_token_enrichment_{L}.csv"), index=False)

        # M06: is a high score just a big activation change? score vs delta norm
        nc = f"delta_norm_{L}"
        fig, axs = plt.subplots(1, 4, figsize=(16, 3.8), sharex=True, sharey=True)
        for ax, st in zip(axs, SETS):
            d = S[S.set == st]
            ax.hexbin(d[nc], d[p], gridsize=50, bins="log", mincnt=1, cmap="Blues")
            r = d[[nc, p]].corr("spearman").iloc[0, 1]
            ax.set_title(f"{SET_LABEL[st]}  (ρ = {r:.2f})", loc="left", fontsize=9)
            ax.set_xlabel("size of activation change (delta norm)")
            SUMMARY[f"{p}_{st}_spearman_norm"] = round(float(r), 3)
        axs[0].set_ylabel("probe score (log-odds)")
        save(fig, os.path.join(FIG, f"M06_score_vs_delta_norm_{L}.png"))

    # agreement between the two probes on what is "most triggering"
    if len(probes) == 2:
        a_, b_ = probes
        for st in SETS:
            d = S[S.set == st]
            ta, tb = d[f"{a_}_pct"] > 0.95, d[f"{b_}_pct"] > 0.95
            SUMMARY[f"top5pct_overlap_{st}"] = round(float((ta & tb).sum() / ta.sum()), 3)
            SUMMARY[f"spearman_L23_L31_{st}"] = round(float(d[[a_, b_]].corr("spearman").iloc[0, 1]), 3)

    # lookup table for reading: top 100 and bottom 100 of every set, per probe
    look = []
    for p in probes:
        for st in SETS:
            d = S[S.set == st].sort_values(p, ascending=False)
            for kind, part in (("highest", d.head(100)), ("lowest", d.tail(100).iloc[::-1])):
                look.append(part.assign(probe=p, kind=kind, rank=np.arange(1, len(part) + 1)))
    look = pd.concat(look)
    keep = ["probe", "set", "kind", "rank", "row", "source", "types", "primary_task_type"] + probes + \
           [f"{p}_pct" for p in probes] + ["n_chars", "imperative_start", "kw_second_person", "kw_override", "text"]
    look = look[keep].copy()
    look["text"] = look["text"].str.slice(0, 300)
    look.rename(columns={"text": "text_preview_300_chars"}).round(4).to_csv(
        os.path.join(TAB, "M07_top_and_bottom_rows_for_reading.csv"), index=False)
    with open(os.path.join(OUT, "maxact_summary.json"), "w") as f:
        json.dump(SUMMARY, f, indent=1, default=str)
    print("done:", len(os.listdir(FIG)), "figures,", len(os.listdir(TAB)), "tables", flush=True)


if __name__ == "__main__":
    main()
