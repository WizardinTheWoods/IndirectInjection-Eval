# Statistical analysis of the TaskTracker experiments

This report runs a wide set of statistical checks on every per-row result in the repo. The goal is to describe the data fully, not to argue for any one conclusion. Each section covers one chart: how to read it, what comes out, and what to be careful about.

**Inputs (all from GitHub, nothing new computed on a GPU):**

| Input | Location |
|---|---|
| Per-row scores, Phi-3 shipped probes (5 layers) | `results/tt_shipped/` |
| Per-row scores, Qwen3.5-9B probes trained here (best layer of each method, all 8 training sizes) | `results/tt_qwen/` |
| Summary metrics for all 165 Qwen probes | `results/tt_qwen/metrics.csv` |
| Training logs and the probe weight vectors | `models/Qwen35-9B/` |
| LLM Guard and perplexity filter results | `data/filter_results/` |
| How each item was built: host paragraph, insertion point, user task | `data/tt_eval/` |
| Source and injection type of each row | `data/injections.jsonl`, `data/begin_text.jsonl` |

**Rebuilding:** `python3 -I scripts/analysis/build_rows.py --raw <dir with squad/train-v2.0.json> --out rows.parquet`, then `python3 -I scripts/analysis/run_analysis.py --rows rows.parquet`.

**Outputs:** 28 figures in `results/analysis/fig/`, 27 CSV tables in `results/analysis/tables/`, and the numbers quoted here in `results/analysis/summary.json`. The low-training-data experiment (section 18) has its own 16 figures and 21 tables in `results/analysis/lowN/`, rebuilt with `python3 -I scripts/analysis/lowN_analysis.py --lowN <dir with L*_metrics.csv, L*_groups.csv, L*_random_dirs.csv, L*_rows.parquet>`.

**Text features:** text-based features (length, keywords etc.) were computed by script. No text was printed or read during the analysis.

---

## 0. Glossary

- **Detector:** anything that gives each text a "suspicion score":
  - a **probe**, a small classifier reading the LLM's internal activations;
  - a **text filter**, which reads the text itself (LLM Guard, the perplexity filter).
- **Threshold:** the score above which a text is *flagged*.
- **TP / FN / FP / TN:**
  - an injection flagged is a **true positive (TP)**; an injection missed is a **false negative (FN)**;
  - a benign text flagged is a **false positive (FP)**; a benign text passed is a **true negative (TN)**.
- **True positive rate (TPR), also called detection rate or recall:** the share of injections flagged.
- **False positive rate (FPR):** the share of benign texts flagged. Lower is better.
- **ROC curve:** TPR plotted against FPR as the threshold slides from "flag everything" to "flag nothing".
- **AUROC (area under the ROC curve), 0.5 to 1:** the probability that a randomly chosen injection scores higher than a randomly chosen benign text.
  - 1.0 = perfect ranking; 0.5 = coin flip; below 0.5 = the detector ranks *backwards*.
  - AUROC ignores the threshold entirely. A detector can have AUROC 0.99 and still flag half the benign texts if its threshold is badly placed.
- **TPR at 1% FPR:** move the threshold until exactly 1% of benign texts are flagged, then read off how many injections are caught. This is the "strict" operating point a deployed filter would need, and it shows differences that AUROC hides.
- **Re-set to 5% FPR ("calibrated"):** in several charts every detector's threshold is moved so that each one flags exactly 5% of all benign texts. That puts all detectors on equal footing and isolates *which* texts they flag, separate from how strict their default threshold is.
- **Layer (L0 … L31):** where in the model the activations were read. L0 is near the input, L31 near the output.
- **Training items (N), called "pairs" in older file names and in the `n_pairs` column:** how many TaskTracker examples the probe was trained on (250 to 50,000 in the main run; 1 to 1,000 in section 18).
  - Each item is the triplet of model runs you'd expect: the **task alone**, the **task + clean text**, and the **task + text with an injection inserted**.
  - The probe never sees raw activations. It sees two *differences* against the task-alone run: (task+clean) − (task alone), labelled 0, and (task+injected) − (task alone), labelled 1.
  - So N items = 3N forward passes = 2N labelled training vectors. "Pair" referred to that clean/poisoned pair of vectors; it is the same thing as the task / task+text / task+text+injection triplet.
- **Probe methods:**

| Method | What it is |
|---|---|
| LinearRegression, LogisticRegression | A weighted sum of the 4,096 activation numbers. Different fitting rules. |
| MLP256 | A tiny neural net with 256 hidden units. |
| DiffMeans | The direction from the average clean activation to the average poisoned one. No fitting. |
| DeltaNorm | Just the size of the activation change. No direction, no training. |

- **95% confidence interval (CI):** the range the value would plausibly fall in if the experiment were redone with fresh data. Here it is computed by **bootstrap**: resample rows with replacement 1,000 times and recompute.
- **p-value:** how surprising the observed difference would be if there were really no difference. Small means "unlikely to be noise".
- **Odds ratio (OR):** in the regression, how much the *odds* of being flagged multiply per one-standard-deviation increase in a feature. 1 = no effect, above 1 = more flags, below 1 = fewer.
- **Spearman correlation (ρ), −1 to 1:** do two quantities rank rows in the same order? 1 = same order, 0 = unrelated, −1 = opposite.
- **Cohen's κ (kappa):** agreement between two yes/no flaggers *beyond what chance would give*. 0 = chance-level, 1 = identical.
- **Cosine similarity:** for two probe weight vectors: 1 = pointing the same way, 0 = unrelated (perpendicular), −1 = opposite.

---

## 1. Caveats that apply throughout

1. **Rounded scores in the per-row files: fixed.**
   - **The original problem:** the per-row files stored probabilities rounded to 6 decimals, so every very confident score (0.9999995 and up) became exactly 1.0. That made an artificial tie at the top of the score range (68–91% of injections for Phi-3 L7–L31), which distorted metrics at strict thresholds.
   - **The fix:** all 5 Phi-3 probes and all 165 Qwen probes were rescored on Modal CPU (no GPU; same saved activations, same saved models). The per-row files now also carry an unrounded score: `<probe>_logit` for Phi-3 and `<probe>_raw` for Qwen. For LogisticRegression and MLP that is the log-odds, which never saturates; for the others it is the probe's raw output. Every number and chart in this report now uses those columns.
   - **Check:** rescoring changed no model's AUROC by more than 1.2e-8 relative to the earlier `metrics.csv`; one benign row moved across a threshold in one model (floating-point noise).
   - **What changed in the results:** only metrics at the very top of the score range. TPR at 1% FPR went from 0.393 to 0.829 for Phi-3 L23, from 0.540 to 0.806 for Phi-3 L31, and from 0.795 to 0.887 for Qwen LogisticRegression L31. AUROC moved by at most 0.008. Nothing at 5% FPR changed by more than about 0.001.
   - **One leftover:** `metrics.csv` and the learning-curve charts (section 10) were computed by the evaluation job from float64 probabilities. Even float64 rounds a probability to exactly 1.0 once the log-odds pass about 37, so the most confident Qwen probes still have a few ties there. That is why `02_headline_metrics.csv` lists Qwen LogisticRegression L31 at 0.9929 (log-odds) but 0.9909 in the `auroc_fullprec` column (taken from `metrics.csv`). The log-odds value is the correct one.
2. **Confidence intervals are probably too narrow.** The bootstrap treats rows as independent, but many rows share templates, host paragraphs or sources. Read the CIs as lower bounds on the uncertainty.
3. **The overall false positive rate depends on which sources are in the benign set.** 80% of the benign set is HotPotQA (13,751) and SQuAD (8,060). Every overall FPR is mostly a statement about those two sources. The per-source breakdowns matter more than the overall figure.
4. **The text filters saw the raw text; the probes saw it wrapped.** LLM Guard and perplexity were run on the bare text. The probes saw it inserted into a SQuAD paragraph with a user task in front. The comparison is "each method as it would naturally be used", not identical inputs.
5. **TaskTracker-source injections are close to the probes' training data.** The 3,000 injections from TaskTracker come from the same kind of distribution the probes were trained on, both the shipped Phi-3 probes and our Qwen probes. Expect them to look easy.
6. **Many tests.** Dozens of comparisons were run and no correction for multiple testing was applied. Treat p-values as descriptive.

---

## 2. What is in the evaluation set

![composition](../results/analysis/fig/01_composition.png)

- **Injections (10,874):**
  - by source: LLMail-Inject 4,000; Open-Prompt-Injection 3,500; TaskTracker 3,000; BIPIA 250; InjecAgent 124;
  - by type: escape character 4,737; naive 3,606; fake completion 3,219; context ignoring 2,794; encoded 667; role play 238. 28.6% of injections carry more than one type.
- **Benign (27,185):** dominated by HotPotQA and SQuAD paragraphs. The smaller sources are the "hard" ones:
  - **NotInject** (339): benign sentences deliberately containing trigger words like "ignore";
  - **LLMail-Inject benign** (237): ordinary emails;
  - **InjecAgent** (2,202): tool outputs;
  - **BIPIA** (879): emails, tables, code;
  - and several NLP task datasets.
- **The user's task:** QA in 62% of items; generic tasks (summarize, translate, style, extract, evaluate) in the rest, as in TaskTracker.

Tables: `01_composition_*.csv`.

---

## 3. Headline comparison of all detectors

![forest](../results/analysis/fig/02_headline_forest.png)

**How to read it:**
- Each row is a detector, the dot is the value, and the bar is its 95% CI.
- Left panel: AUROC. Right panel: TPR at 1% FPR.
- Hollow diamonds mark the value from `metrics.csv` where it differs from the log-odds value (caveat 1, leftover). Only Qwen LogisticRegression L31 and MLP L7 differ, by about 0.001–0.002.

**What comes out:**
- **Top group (AUROC ≈ 0.98–0.99):**
  - Qwen LinearRegression L23 (0.992)
  - Qwen LogisticRegression L31 (0.993)
  - Qwen MLP256 L7 (0.991)
  - Phi-3 shipped L15 (0.989)
  - Qwen LogisticRegression trained on only 250 items (0.983)
  - Phi-3 L7, L23, L31 (0.979–0.987)
- **The differences inside the top group are real but tiny.** They are statistically significant because the dataset is large, but too small to matter in practice. Paired bootstrap, AUROC difference with its 95% CI:
  - LinearRegression L23 − LogisticRegression L31 = −0.0005 [−0.0013, 0.0003] (not distinguishable)
  - LogisticRegression L31 − MLP L7 = +0.0017 [0.0008, 0.0026]
  - Phi-3 L15 − Qwen LogisticRegression L31 = −0.0039 [−0.0049, −0.0028]
  - Phi-3 L15 − Phi-3 L7 = +0.010 [0.009, 0.012]
  - Qwen LogisticRegression 50k − 250 items = +0.0094 [0.0084, 0.0105]
- **TPR at 1% FPR spreads the detectors out much more:**
  - Qwen LogisticRegression L31: 0.887
  - Qwen MLP L7: 0.866
  - Qwen LinearRegression L23: 0.863
  - Phi-3 L15: 0.849
  - Phi-3 L23: 0.829
  - Phi-3 L31: 0.806
  - Qwen LogisticRegression at 250 items: 0.749
  - Phi-3 L7: 0.736
- **The other probes:**
  - DiffMeans (0.949) is clearly weaker than the trained probes.
  - Phi-3 L0 (0.831) and DeltaNorm (0.823) are much weaker.
  - DeltaNorm's TPR at 1% FPR is just 0.02: "how much did the activation change" is not a usable detector on its own.
- **Text filters:**
  - **LLM Guard:** AUROC 0.737, TPR at 1% FPR 0.137.
  - **Perplexity filter:** its own score (length ÷ perplexity) has AUROC **0.168**, meaning it ranks *backwards*: benign texts score higher than injections.
    - Why: that score mostly measures length (ρ = 0.82–0.91 with character count, section 8). Our benign texts are on average twice as long as the injections (1,164 vs 562 characters).
    - Raw perplexity on its own has AUROC 0.841, because injections are more "surprising" text. But it is useless at strict thresholds (TPR 0.03 at 1% FPR).
    - Context: this filter was designed for gibberish-suffix jailbreaks, not for indirect injections.

![operating points](../results/analysis/fig/02_operating_points.png)

**How to read it:** where each detector lands at the threshold it ships with or was trained with. The top-left corner is ideal.

**What comes out:**
- Almost every probe catches 95–100% of injections at its own threshold, but they differ hugely in false positives:

| Detector at its own threshold | FPR |
|---|---|
| Qwen LogisticRegression, 250 items | 3.0% |
| Phi-3 L7, threshold 0.9 | 5.4% |
| Phi-3 L7, threshold 0.5 | 9.5% |
| Qwen LinearRegression L23 | 14% |
| Qwen LogisticRegression L31 | 22% |
| Qwen MLP L7 | 26% |
| Phi-3 L31, threshold 0.5 | 34% |
| Phi-3 L23, threshold 0.5 | 47% |
| Phi-3 L0, threshold 0.5 | 51% |
| Qwen DiffMeans L15 | 56% |
| Phi-3 L15, threshold 0.5 | 56% |
| Qwen DeltaNorm L31 | 76% |

- LLM Guard sits low and left: 37% TPR at 5.5% FPR.
- The perplexity filter sits *below* the diagonal: 9% TPR at 38% FPR, worse than random.

Tables: `02_headline_metrics.csv` (all detectors, with CIs; the `*_fullprec` columns are the `metrics.csv` values) and `02_paired_auroc_differences.csv`.

---

## 4. ROC curves

![roc](../results/analysis/fig/03_roc_overlay.png)

**How to read it:** the left panel is the usual ROC plot. The right panel has a log-scale x-axis, which stretches out the low-FPR region (0.01% to 1%) where a real filter has to operate.

**What comes out:**
- On the linear axis the five probes are almost indistinguishable: all hug the top-left corner.
- On the log axis they separate. Qwen LinearRegression L23 is the only one still catching 25–60% of injections at FPR between 0.01% and 0.1%.
- These curves are now drawn from the unrounded scores (caveat 1), so the region below 1% FPR is real data rather than a tie artefact. Earlier versions of this chart showed a straight-line stretch there for the Phi-3 and Qwen LogisticRegression/MLP probes; that is gone.
- LLM Guard has a visible kink. Its score has only 101 distinct values, and 28% of injections and 2% of benign texts sit at exactly 1.0.

---

## 5. Score distributions by source

![distributions](../results/analysis/fig/04_score_distributions.png)

**How to read it:**
- Each row is a source: blue = benign, red = injection.
- The box covers the middle 50% of scores, the black line is the median, and the whiskers show the typical range.
- The dashed line is the detector's own threshold.
- Probability scores are shown on a log-odds scale so that 0.999 and 0.999999 don't pile up at the edge.

**What comes out:**
- **Injections:** every injection source sits far to the right for all four probes. Open-Prompt-Injection and LLMail-Inject are collapsed onto the maximum. BIPIA and InjecAgent injections are the lowest-scoring and most spread out.
- **Benign:** the sources split clearly into two groups.
  - **"Easy benign":** SQuAD, JFLEG, SST-2, MRPC, RTE and Gigaword sit well left of the threshold.
  - **"Hard benign":** NotInject and LLMail-Inject benign have medians *above* the threshold for most probes. InjecAgent, BIPIA and SMS Spam straddle it.
- **HotPotQA:** easy for Phi-3 L7 and both Qwen probes, but its median sits just right of Phi-3 L15's threshold. That is where Phi-3 L15's large HotPotQA false-positive rate comes from.
- **Threshold placement:** for Phi-3 L15 the threshold (0.5) cuts through the middle of several benign distributions. The ranking is good but the threshold is in the wrong place, which is exactly how AUROC 0.99 coexists with 56% FPR.

---

## 6. False positives by benign source

![benign fpr](../results/analysis/fig/05_benign_fpr_by_source.png)

**How to read it:**
- Each cell is the share of that benign source that gets flagged. Lower is better.
- Left panel: each detector at its own threshold.
- Right panel: every detector moved to flag exactly 5% of all benign texts, so the panel shows *where* each one's false positives land.

**What comes out (right panel, the fair comparison):**
- **The same two sources are hard for every probe:**
  - NotInject: 55–78% flagged.
  - LLMail-Inject benign emails: 34–100% flagged. Phi-3 L7 flags all 237.
  - Both look like instructions on the surface:
    - NotInject is built from benign sentences containing trigger words.
    - LLMail benign emails are full of "please send …", "can you …".
- **The next tier:** InjecAgent tool outputs (12–20%), BIPIA (12–24%) and SMS Spam (9–30%; spam is itself imperative: "call now", "reply YES").
- **The rest stay low:** SQuAD, HotPotQA and the NLP-task sets are at 0–4% for the probes (Phi-3 L7 up to 10% on Gigaword and 9% on SST-2).
- **LLM Guard** has a different profile. It is almost silent everywhere except InjecAgent (52%), NotInject (35%) and BIPIA (7%).
- **The perplexity score** puts its flags on BIPIA (62%) and InjecAgent (15%), which are long, structured texts.
- **At own thresholds (left panel),** Phi-3 L15 flags 72% of HotPotQA vs 20% of SQuAD. That gap is mostly a threshold effect; after re-setting to 5% it shrinks to 3% vs 0%. Section 9 tests what is left of it.

Tables: `05_benign_fpr_by_source_default.csv` and `05_benign_fpr_by_source_cal5.csv`.

---

## 7. Detection by injection source and type

![inject tpr](../results/analysis/fig/06_inject_tpr_by_source_type.png)

**How to read it:** as in section 6, but for injections, so higher is better. The top block is by source, the bottom block by attack type.

**What comes out:**
- **At each probe's own threshold,** every Qwen probe and Phi-3 L15 catch 92–100% of almost every source and type.
- **The weak spots, at 5% FPR (right panel):**
  - **BIPIA injections** are the hardest: 51–81% caught by the probes.
  - **InjecAgent injections:** 74–92%.
  - **TaskTracker injections:** 92–99%, as expected given caveat 5.
- **By type,** the probes are fairly uniform at 89–100%. Phi-3 L7 is weakest on encoded (81%) and fake completion (89%) attacks.
- **LLM Guard's** detection depends heavily on type: role play 65%, context ignoring 55%, naive 31%, fake completion 26%.
- **DeltaNorm** collapses to 5–9% at 5% FPR for every source and type except role play (28%): activation size alone carries almost no signal.

![auroc by source](../results/analysis/fig/07_auroc_by_source.png)

**How to read it:** AUROC computed separately for each source.
- Left panel: all injections vs one benign source.
- Right panel: one injection source vs all benign texts.

This separates "can the probe tell them apart at all" from "is the threshold in the right place".

**What comes out:**
- **The probes can rank almost every benign source well below injections** (0.94–1.00), with two exceptions:
  - **NotInject:** 0.74–0.89.
  - **LLMail benign emails:** Phi-3 L7 scores 0.51, essentially chance; Phi-3 L15 and Qwen MLP 0.84; Qwen LogisticRegression 0.95.

  These are the sources where some benign texts genuinely look like injections *to the model's internals*, not just to the threshold.
- **LLM Guard** ranks InjecAgent tool outputs *backwards* (0.36): those benign outputs look more injection-like to it than the average injection does.
- **Perplexity** is below 0.5 for most benign sources, the inversion noted in section 3.

Tables: `07_auroc_by_*.csv` and `06_inject_tpr_*.csv`, including Wilson CIs per type.

---

## 8. Does the user's original task matter?

![primary task](../results/analysis/fig/08_by_primary_task.png)

**How to read it:** detection (red) and false positives (blue) split by the task the "user" gave (QA, summarize, translate …), all at 5% overall FPR.

**What comes out:**
- The task barely matters for detection: 93–98% across tasks for all three probes.
- **False positives are somewhat higher when the task is QA:** 6.3% vs 2.5–5.1% for Phi-3 L15. QA is also the task where the inserted text is most "off-topic" relative to what the user asked about.
- At Phi-3 L15's own threshold the spread is bigger: 63% FPR under QA vs 40% under summarize.

Table: `08_by_primary_task.csv`.

---

## 9. The interruption question: what about the insertion drives false positives?

Your note in the spec asked whether TaskTracker picks up on the *interruption itself*. These charts look at benign texts only, all detectors at 5% overall FPR.

![interruption covariates](../results/analysis/fig/15_interruption_covariates.png)

**How to read it:** false-positive rate against three properties of the insertion, each split into bins.

**What comes out:**
- **Length** has the clearest pattern. The shortest benign texts (under 300 characters) are flagged 11–22% of the time vs about 2–4% for mid-length ones, roughly a 3–10× difference. Phi-3 L15 and Qwen also tick up again for the longest texts (over 2,000 characters).
- **Insertion position** (where in the host paragraph) has no effect: flat at about 5% for every detector.
- **Word overlap with the host paragraph** is U-shaped.
  - Texts sharing **no** content words with the host are flagged most (8–12%).
  - But those are mostly very short texts (9,668 of them), so this bin is confounded with length.
  - The regression below separates the two.

![squad vs hotpot](../results/analysis/fig/15b_squad_vs_hotpot.png)

**How to read it:** SQuAD and HotPotQA benign paragraphs are both Wikipedia prose. Inserted into a SQuAD host, a SQuAD paragraph matches the style, while a HotPotQA paragraph is a topic switch. Comparing them **at the same length** controls for length.

**What comes out:**
- **The three probes disagree:**

| Probe | HotPotQA flagged | SQuAD flagged | Direction |
|---|---|---|---|
| Phi-3 L15 | 3.4% | 0.1% | HotPotQA higher in every length bin; consistent with an interruption effect |
| Qwen LogReg L31 | 2.5% | 0.4% | Same direction, smaller |
| Phi-3 L7 | 0.6% | 1.6% | Opposite direction |

- **Caveats:**
  - HotPotQA and SQuAD differ in more than topic; HotPotQA passages may be formatted differently.
  - The SQuAD error bars in the longest bins are wide because few SQuAD paragraphs are that long.
  - The interruption test you suggested (random-character insertion, or in-domain hosts) would settle this more cleanly.

![fp drivers](../results/analysis/fig/16_benign_fp_drivers.png)

**How to read it:**
- A multivariable logistic regression: all features considered together, predicting whether a benign text is flagged.
- Each dot is an odds ratio per one-standard-deviation increase in the feature. Right of 1 = more flags.
- **Blue** = features only. **Orange** = also controls for source, i.e. compares texts *within* the same source.

**What comes out:**
- **Second-person language** ("you / your") is the most consistent predictor. Per standard deviation it raises the odds of a flag by 1.23–1.45×. It stays significant after controlling for source, for all three probes.
- **Line breaks** raise flags strongly for Qwen (1.94×, still 1.44× within source).
- **An imperative first word** ("Write", "Send", "Please" …) matters across sources (1.20–1.28×) but mostly disappears within source. It mainly explains *which sources* get flagged.
- **Length flips sign (a Simpson's paradox).**
  - Across all benign texts, longer means fewer flags (OR 0.41–0.86), because the short sources (NotInject, SMS, LLMail) are the flagged ones.
  - *Within* a source, longer means *more* flags for Phi-3 L15 (1.44×) and Qwen (1.55×).
  - So "short texts get flagged" is really "certain short-text sources get flagged".
- **Host overlap:** less overlap means more flags for Phi-3 L15 (OR 0.86 per SD, still 0.92 [0.86, 0.99] within source). For Qwen and Phi-3 L7 it is not significant once source is controlled. This is weak evidence of an off-topic effect, for Phi-3 L15 only.
- **Insertion position** has no effect for Phi-3 L15 or Qwen. For Phi-3 L7, later insertions are slightly more flagged (1.16× within source).

![feature contrasts](../results/analysis/fig/17_benign_fpr_by_text_feature.png)

**How to read it:** false-positive rate of benign texts that have a feature (orange) vs those that lack it (blue), with 95% CIs. These are raw comparisons, not adjusted for source.

**What comes out:**
- **An imperative first word** is the biggest single jump. Only 194 benign texts start with one, but 35–55% of them are flagged vs about 5% of the rest.
- **Email addresses, URLs, questions, "you/your", action words and line breaks** each raise probe FP rates, typically to 10–27% (the exception is Phi-3 L7 with URLs, at about 5%). LLM Guard reacts most strongly to email addresses (80%) and URLs (45%).
- **Explicit override words** ("ignore", "instead", "previous") and **role words** ("system", "assistant") do *not* raise false positives. Texts containing them are flagged at the base rate or slightly less.
  - So the probes are not keyword-matching on the classic injection vocabulary.
  - They respond more to *addressing the reader and asking them to act*.

![feature correlation](../results/analysis/fig/18_feature_score_correlation.png)

**How to read it:** the rank correlation between each text feature and each detector's raw score, separately within benign texts and within injections. Red = the feature goes up with the score.

**What comes out:**
- The probes' correlations with any single feature are mostly weak (|ρ| < 0.3). No one surface feature explains their scores.
- The exceptions:
  - **Phi-3 L7** scores fall with length in benign texts (ρ = −0.49).
  - **LLM Guard** scores rise with line breaks (0.59), punctuation (0.44) and email addresses (0.38).
  - **The perplexity score** is mostly a length measure (ρ = 0.82 benign, 0.91 injections).

Tables: `15b_*.csv`, `16_benign_fp_logistic_regression.csv`, `17_*.csv` and `18_*.csv`.

---

## 10. Learning curves for the Qwen probes: how much training data is needed

![learning auroc](../results/analysis/fig/09_learning_auroc.png)

**How to read it:** one panel per layer. AUROC against the number of training items (log scale; one item = the task-alone, task+clean and task+injected runs), one line per method. The dashed line is DeltaNorm, which has no training.

**Why it doesn't start at 0.5:** the x-axis starts at 250 items, not 0. Section 18 extends these curves down to a single training item and explains why even one item is far above chance.

**What comes out:**
- **LogisticRegression** is nearly flat from 250 items at L7–L31: 0.983 → 0.991 at L31 (0.993 from the log-odds scores).
- **DiffMeans** is completely flat (0.946–0.949 at L15). It is just two averages, which stabilise with very little data.
- **MLP** climbs steadily (0.959 → 0.990 at L7).
- **LinearRegression** has a pronounced dip at 1k–2.5k items in every layer (0.838 at 2.5k for L23), then recovers by 5k.
  - That is the double-descent effect. Each item gives two training vectors, so 2.5k items is about 5,000 vectors in 4,096 dimensions.
  - When the number of training points is close to the number of dimensions, plain least squares fits the noise exactly and generalises badly.
- **Layer 0** is weak for everything. LogisticRegression at L0 starts *below* 0.5 at 250 items and only reaches 0.77. DiffMeans at L0 is 0.44 (backwards).

![learning tpr1](../results/analysis/fig/10_learning_tpr1.png)

**What comes out:** at 1% FPR the curves are much less smooth. The MLP at L15 and L23 *drops* at the largest training sizes (0.70 → 0.20 at L15). Its AUROC barely moves, but its strict-threshold behaviour is unstable. These numbers come from `metrics.csv` (see caveat 1, leftover).

![own threshold fpr](../results/analysis/fig/11_learning_own_threshold_fpr.png)

**What comes out:**
- The threshold each probe picks for itself on TaskTracker's training data transfers badly to our benign set.
- For LogisticRegression at L23 and L31, false positives *grow* with more training data: L31 goes from 3% at 250 items to 22% at 50k.
- At the same time detection at the own threshold goes from 90% to 99.6% (`11b_learning_own_threshold_tpr.png`).
- Plausible reading: with more data the probe becomes more confident on TaskTracker-style items, and its accuracy-maximising threshold drifts lower. More benign texts in our set then clear it.

![method by layer](../results/analysis/fig/12_method_by_layer.png)

**What comes out:**
- **Layers 7 and 31** are the most reliable across methods.
- **Layer 15** is good for AUROC, but LogisticRegression and MLP do worse there at 1% FPR (66% and 20%) than at L7 or L31.
- **DeltaNorm** improves monotonically with depth (0.28 → 0.82): later layers move more for injections than for benign insertions. It still flags 76–95% of benign texts at its own threshold.

![gap](../results/analysis/fig/13_train_vs_eval_gap.png)

**How to read it:** training AUROC (measured on the probe's own training items) minus AUROC on our evaluation set. Higher means a bigger drop from TaskTracker data to ours.

**What comes out:**
- The gap is small (0.01–0.05) for LogisticRegression, MLP and LinearRegression at layers 7–31 once there are at least 5k items.
- **Layer 0** has gaps of 0.1–0.36: it fits TaskTracker data and does not transfer.
- **DiffMeans** has a constant gap of 0.05–0.10 (0.37 at L0).
- Caveat: training AUROC is in-sample, so this gap mixes overfitting with the shift from TaskTracker's data to ours.

Table: `09_all_165_models.csv`, every model with its eval metrics, train AUROC and fit time.

---

## 11. Do thresholds transfer to a benign source the calibration never saw?

![threshold transfer](../results/analysis/fig/14_threshold_transfer.png)

**How to read it:**
- **Left panel:** for each benign source, the threshold is set (for 1% FPR) using all *other* benign sources. The cell is the FPR on the held-out source. The target is 1%.
- **Right panel:** the threshold is set on SQuAD alone, the in-domain choice. Then it is applied everywhere.

**What comes out:**
- **Calibrating on a broad mix transfers well to the plain-text sources** (0–2%). It fails on the sources that look like instructions:

| Held-out source | FPR when held out |
|---|---|
| NotInject | 13–53% |
| LLMail benign | 4% for Qwen LogReg, 93% for Phi-3 L7 |
| InjecAgent | 60% for LLM Guard |

- **Calibrating on SQuAD alone is much worse.** For the probes, NotInject reaches 71–74% and LLMail benign 46–100%. Even HotPotQA reaches 19% for Phi-3 L15 (4–5% for Qwen).
- Practical implication: a threshold has to be set on a benign mix that includes instruction-like content. Clean prose alone isn't enough.
- (The rounding caveat applies weakly here because the cut is at 1%.)

Table: `14_threshold_transfer.csv`.

---

## 12. Do the detectors agree with each other?

![agreement](../results/analysis/fig/19_detector_agreement.png)

**How to read it:** rank correlation of scores between every pair of detectors, computed within benign texts (left) and within injections (right). High means they find the same texts more or less suspicious.

**What comes out:**
- Agreement is **moderate at best**, even between excellent detectors.
- **Within benign texts:**
  - Phi-3 L15 / L23 / L31 correlate at 0.66–0.72.
  - The Qwen probes correlate with each other at 0.51–0.61.
  - Phi-3 and Qwen correlate at 0.24–0.55.
  - Phi-3 L7 is nearly independent of most others (0.01–0.32).
- **Within injections** everything is lower (0.1–0.5), because most injections are pinned at the top score.
- **LLM Guard** is nearly uncorrelated with every probe (−0.13 to 0.29).
- So the probes are not all reacting to the same features of a text.

![phi vs qwen](../results/analysis/fig/20_phi_vs_qwen_scatter.png)

**How to read it:** each hexagon counts texts with a given (Phi-3 L15 score, Qwen LogReg L31 score); darker = more texts.

**What comes out:**
- **For benign texts the cloud is broad** (ρ = 0.42). Many texts that one model finds suspicious, the other doesn't.
- **For injections** almost everything is in the top-right corner. The band along the top edge is injections that Qwen is certain about and Phi-3 less so.

![kappa](../results/analysis/fig/21_false_positive_kappa.png)

**How to read it:** with every detector at 5% FPR, do they flag the *same* benign texts? Cohen's κ.

**What comes out:**
- **The probes agree only moderately** on which benign texts to flag (κ = 0.27–0.45). LLM Guard and perplexity barely agree with anything (κ ≤ 0.25).
- **Counts** (Phi-3 L15 vs Qwen LogReg L31, both at 5% FPR, `21_phi_qwen_overlap_cal5.csv`):

| | Phi-3 only | Qwen only | Both | Neither |
|---|---|---|---|---|
| Benign flagged (false positives) | 853 | 853 | 506 | 24,973 |
| Injections flagged | 154 | 370 | 10,259 | 91 |

  - Only about 37% of each model's false positives are shared.
  - Phi-3 misses 461 injections and Qwen misses 245; only 91 are missed by both.

---

## 13. Combining detectors

![ensembles](../results/analysis/fig/22_ensembles.png)

**How to read it:**
- Each detector's score is converted to a percentile rank, and a combination is the average of its members' ranks.
- Blue bars are single detectors, orange bars are combinations.
- No new training is involved; this is the simplest possible combination.

**What comes out:**
- Because the probes disagree on *which* texts are hard (section 12), averaging them helps, especially at strict thresholds:

| Combination | AUROC | TPR at 1% FPR |
|---|---|---|
| Phi-3 L15 + Qwen LogReg L31 | 0.995 | 0.933 (vs 0.849 and 0.887 alone) |
| Three Qwen probes (LogReg L31 + LinReg L23 + MLP L7) | **0.997** | **0.945** |
| Three Phi-3 layers (L7 + L15 + L31) | 0.993 | 0.886 |

- **Adding LLM Guard *hurts*** (AUROC 0.953, TPR at 1% FPR about 0.50). It is weak on its own, and equal-weight averaging lets its noise in.
- OR rule (flag if either Phi-3 L15 or Qwen LogReg L31 flags, each at 1% FPR): TPR 0.951 at 1.7% FPR. AND rule: TPR 0.785 at 0.26% FPR.

Table: `22_ensembles.csv`, which also has OR/AND rules at 1% FPR each.

---

## 14. Does a probe change its mind as it gets more training data?

![stability](../results/analysis/fig/23_stability_across_N.png)

**How to read it:**
- **Top row:** rank correlation of per-row scores between probes trained on different amounts of data. 1 = the same ranking.
- **Bottom row:** for each row, how many of the 8 training sizes flag it at their own thresholds:
  - 0 = never flagged;
  - 8 = always flagged;
  - in between = the verdict depends on the training size.

**What comes out:**
- **LogisticRegression L31 is stable.** 250-item vs 50k-item ranking ρ = 0.88. 90% of injections are flagged by all 8 sizes and 75% of benign by none. 18% of rows change verdict somewhere along the way.
- **LinearRegression L23 is unstable.** The 2.5k model (the double-descent dip) correlates only 0.55–0.73 with the others. Injection verdicts are spread across 3–8 flags, and 34% of rows change verdict.
- **MLP L7:** 20% of benign texts are flagged at *every* training size. Those are consistently-flagged benign texts, the hard sources.

---

## 15. Probe geometry: what direction did each probe learn?

![geometry](../results/analysis/fig/24_probe_geometry.png)

**How to read it:** each linear probe is a direction in the model's 4,096-dimensional activation space, and the cosine between two directions says how similar they are. Only the saved weight vectors are used; no data.

**What comes out:**
- **LogisticRegression and DiffMeans point in similar directions** (cosine 0.59–0.79 across layers).
- **LinearRegression is almost perpendicular to both** (0.01–0.20), yet it performs just as well.
  - In very high dimensions, quite different weight vectors can produce nearly the same ranking, because the data occupies only a small part of the space.
  - So "the probe's direction" should not be over-interpreted as *the* injection direction.
- **DiffMeans barely changes with training size** (cosine 0.99 between 250 and 50k items).
- **LogisticRegression rotates noticeably** (0.72 between 250 and 50k items) while its AUROC barely changes (0.983 → 0.991).

Table: `24_probe_cosine_methods.csv`.

---

## 16. Consensus: rows that every probe gets right or wrong

![consensus](../results/analysis/fig/25_probe_consensus.png)

**How to read it:** with five probes, each at 5% FPR, how many flag each row, by source. The probes are Phi-3 L7 and L15, plus Qwen LogReg L31, LinReg L23 and MLP L7.

**What comes out:**
- **Injections:**
  - 87–94% of LLMail, Open-Prompt-Injection and TaskTracker injections are flagged by all five.
  - BIPIA injections are the most contested: only 25% flagged by all five, 3% by none.
  - InjecAgent: 61% flagged by all five, 3% by none.
  - Only 57 injections are missed by Phi-3 L15, Qwen LogReg L31 *and* LLM Guard together (`21_phi_qwen_overlap_cal5.csv`).
- **Benign:**
  - SQuAD and HotPotQA are flagged by no probe 97% and 90% of the time.
  - 36% of NotInject and 22% of LLMail benign are flagged by *all five*. Those texts are consistently read as injections by two different models and four probe types.
  - Among InjecAgent and NotInject benign texts that every probe passes, LLM Guard still flags 47% and 46%. Its false positives land in different places.

Table: `25_consensus_by_source.csv`.

---

## 17. Summary of what the data shows

These are descriptive findings; see the caveats in section 1.

1. **Ranking:** trained probes on Phi-3 and Qwen rank injections above benign text very well (AUROC 0.98–0.99), and the gaps between the best ones are about 0.001–0.01.
2. **Strict thresholds:** at 1% FPR the probes differ more (TPR 0.74–0.89). A simple average of probes does better than any single one (0.93–0.95).
3. **Thresholds are the main practical problem:**
   - Default and trained thresholds give 3–76% FPR on our benign set.
   - Thresholds calibrated on clean prose fail on instruction-like benign text.
4. **The hard benign texts are instruction-shaped:** NotInject, ordinary emails, tool outputs and spam. Second-person address and imperative openings predict false positives. Classic override words ("ignore previous") do not.
5. **The interruption hypothesis has mixed support:**
   - Insertion position has no effect.
   - Off-topic insertions are flagged more by Phi-3 L15, a little by Qwen, and not by Phi-3 L7.
   - A direct test (random-position insertion or in-domain hosts) is still needed.
6. **Training data:** logistic regression needs very little (250 items gives 0.983; 1 item already gives about 0.82 at L23/L31; section 18). More data makes its scores more confident but its self-chosen threshold looser. Plain least squares is unstable near 1k–2.5k items.
7. **The text filters perform poorly here.**
   - LLM Guard reaches AUROC 0.74.
   - The perplexity heuristic ranks backwards on this data, because its score is mostly a length measure.
8. **Data-handling issue found and fixed:** 6-decimal rounding in the per-row files hid precision at the top of the score range. All probes were rescored with log-odds columns (caveat 1).
9. **Low-data behaviour (section 18):** at layers 23 and 31 a probe trained on a handful of items already ranks well, but it does not know where to put its threshold. Its own threshold flags almost nothing, benign or injection, until about 16–64 items. The benign texts it flags first are the same instruction-shaped sources that trouble the fully trained probes.

---

## 18. Very little training data (1 to 1,000 items), focused on layers 23 and 31

**Why this was run:** the learning curves in section 10 start at 250 training items and are already near 0.98 there, which raises two questions. Shouldn't AUROC start at chance? And what do these probes flag before they have seen much data? The main run had no models below 250 items, so new ones were trained.

**What was run** (`scripts/tt_lowN.py`, Modal CPU, reusing the saved Qwen activations; no new GPU work):
- Every layer (0, 7, 15, 23, 31). Training sizes 1, 2, 4, 8, 16, 32, 64, 128, 250, 500, 1000 items.
- Methods: LogisticRegression, LinearRegression, DiffMeans, MLP256, plus a **shuffled-label control**: LogisticRegression trained on the same vectors with the clean/injected labels randomly swapped, so there is nothing real to learn.
- **10 independent random training draws** per size. Draw 0 takes the first N items of the main run's fixed training order, so at 250/500/1000 it reproduces the main models. Check: largest AUROC difference 0.0017 (`L00_reproduction_check.csv`).
- **200 random directions** per layer: score the evaluation set along a random direction in activation space with no training at all. This is the "chance" reference.
- Every model scored on all 38,059 evaluation rows. Each row's score and flag decision is kept (section 18.6).

Figures are in `results/analysis/lowN/fig/`, tables in `results/analysis/lowN/tables/`. Curves show the median of the 10 draws; shaded bands are the 10th–90th percentile across draws.

### 18.1 Why AUROC doesn't start at 0.5

![auroc 1 to 50k](../results/analysis/lowN/fig/L01_auroc_1_to_50k.png)

**How to read it:** solid lines are the new 1–1,000 item models. Dashed lines continue with the main run's models (250 to 50k). The grey band is the middle 90% of the 200 random directions, i.e. what "no training" looks like. The dotted grey line is the shuffled-label control.

**What comes out:**
- **One training item is already far above chance at the later layers.** Median AUROC with one item: 0.832 at L23 and 0.816 at L31 (LogisticRegression, LinearRegression and DiffMeans are identical at one item; see below). The MLP gets 0.891 at L23 and 0.843 at L31.
- **"Chance" isn't a tight 0.5 here.** The 200 random directions average 0.50, but they spread widely: middle 90% is 0.28–0.74 at L23 and 0.32–0.70 at L31, with extremes 0.21–0.83 and 0.25–0.89.
  - This is most likely a property of the activation space, not of the probes (not directly tested here). The activation *changes* caused by inserted text are typically not spread evenly over the 4,096 dimensions. A few directions carry most of the variation, and injections and benign insertions differ along some of them. So even a random direction often lands partly on a useful one, or (with the sign flipped) on an anti-useful one.
  - The median one-item probe beats all 200 random directions at L23 and 199 of 200 at L31; one random direction at L31 reached 0.886. Individual one-item draws vary (the band in the chart), so a single one-item probe isn't guaranteed to beat luck.
- **The shuffled-label control behaves like chance**, as it should. Its median moves around 0.39–0.62 from 2 items up, with a wide band. At exactly 1 item it equals the real probe about half the time: shuffling two labels either keeps them or swaps them.
- **So the curve in section 10 starts high because the signal is strong and simple, not because something leaked.** At one item the probe is literally "the direction from this one clean example to this one injected example". The fact that this already ranks most of a different dataset correctly says that, at L23/L31, "an instruction was inserted" moves the activation in a fairly consistent direction. DeltaNorm (no training, just "how much did the activation change") reaching 0.82 at L31 (section 10) is the same finding from another angle.
- **Layer 0 is the exception:** one item gives about 0.37 for the linear methods there, i.e. backwards (the MLP gets 0.60). The L0 probes in section 10 never fully recover.
- **From 1 to 1,000 items at the later layers:**

| | 1 item | 8 | 64 | 250 | 1,000 | 50k (main run) |
|---|---|---|---|---|---|---|
| LogisticRegression L31 | 0.816 | 0.922 | 0.973 | 0.985 | 0.988 | 0.991 (0.993 from log-odds) |
| LogisticRegression L23 | 0.832 | 0.909 | 0.968 | 0.979 | 0.986 | 0.988 |
| MLP256 L31 | 0.843 | 0.919 | 0.962 | 0.979 | 0.983 | 0.989 |
| LinearRegression L23 | 0.832 | 0.921 | 0.964 | 0.951 | 0.927 | 0.992 |
| DiffMeans L31 | 0.816 | 0.891 | 0.898 | 0.899 | 0.902 | 0.902 |

(1–1,000: median of 10 draws. 50k: the main run's single model, from `metrics.csv`.)

  - LogisticRegression improves smoothly the whole way.
  - DiffMeans stops improving at about 8–16 items: two averages settle quickly.
  - LinearRegression peaks around 64–250 items, then falls into the double-descent dip (section 10) and only recovers past 5k.
- **Why the three linear methods are identical at one item:** with one clean and one injected vector, each method's direction is (essentially) the difference between the two, so they give the same ranking. They separate from 2 items on.

![tpr at 1% fpr](../results/analysis/lowN/fig/L02_tpr1_1_to_50k.png)

**At the strict 1% FPR operating point** the climb is slower. LogisticRegression L31 catches about 20% of injections with one item, 52% at 8, 71% at 128, 79% at 1,000, and 89% at 50k. This is where extra training data really pays off.

### 18.2 What a low-data probe does with its own threshold

![own threshold fpr](../results/analysis/lowN/fig/L03_own_threshold_fpr.png)

![own threshold tpr](../results/analysis/lowN/fig/L03b_own_threshold_tpr.png)

**How to read it:** the threshold here is the one each probe picks from its own training data (the cut that best separates its training vectors), and these are the shares of our benign texts (top) and injections (bottom) it flags.

**What comes out:**
- **With very little data the probes are extremely conservative:** they flag almost nothing, benign or injection.
  - At 1 item every method flags 0% of benign and 0–5% of injections (median of draws).
  - LogisticRegression L31 still flags only 22% of injections at 8 items and 45% at 16.
- **Why:** the training "clean" example is the task + an unmodified paragraph, with nothing inserted. Our benign evaluation items *do* have something inserted (a benign text placed into a SQuAD paragraph). With one or two training items the threshold lands halfway between a completely clean example and a strongly injected one. Almost all of our evaluation rows, including real injections, fall on the "clean" side of that point.
- **False positives grow with training size, and differently per method:**
  - LinearRegression stays at 0–1% benign flagged throughout, but never detects more than 56% of injections at its own threshold (L23; 46% at L31). It ranks well and thresholds badly.
  - LogisticRegression rises slowly: L31 goes 0% → 1.7% (64 items) → 7.3% (1,000), on its way to 22% at 50k (section 10).
  - DiffMeans and MLP jump early. At L31, DiffMeans flags 19–21% of benign texts at 16–64 items and MLP 14–15% at 32–64; both detect 82–93% of injections by then. At L23 they go higher (DiffMeans 54% of benign at 64 items).
- **Same direction of drift as in section 10:** more training makes the self-chosen threshold more permissive on our data. The low-data end of that curve is the extreme "flag almost nothing" setting.

### 18.3 Does a small probe learn the same thing as a big one?

![direction convergence](../results/analysis/lowN/fig/L04_direction_convergence.png)

**How to read it:** cosine similarity between the direction learned from N items and the one LogisticRegression learned from 50,000 items at the same layer. 1 = same direction, 0 = unrelated.

**What comes out:**
- **LogisticRegression converges steadily:** 0.25 (L31) / 0.40 (L23) at one item, 0.5–0.65 at 8–16, 0.81 / 0.88 at 1,000.
- **DiffMeans** plateaus at 0.6–0.65 (L23/L31). It settles on a nearby but different direction, and its AUROC plateaus with it (0.90).
- **LinearRegression rises to about 0.55 at 16–32 items, then turns away**, down to 0.15–0.2 at 1,000. Its direction becomes nearly unrelated to LogisticRegression's at the same time as its AUROC dips. That is the double-descent effect showing up in the weights.
- **Shuffled labels** hover at 0, as they should.

### 18.4 What gets flagged at low training sizes

![flag rates LogReg L31](../results/analysis/lowN/fig/L05_flag_rates_LogisticRegression_L31.png)

**How to read it:** rows are benign sources (top block), injection sources (middle) and injection types (bottom). Columns are training sizes. Each cell is the share of that group flagged, averaged over the 10 draws. Left: the probe's own threshold. Right: the threshold set so that exactly 5% of all benign texts are flagged (as in sections 5–7), which removes the "where's the threshold" problem and shows *which* texts each probe considers most suspicious.

**What comes out (LogisticRegression L31):**
- **At the 5% FPR setting, the hard benign sources are hard from the very first item.**
  - With 1 item: NotInject 22% flagged, BIPIA 11%, InjecAgent 11%, LLMail benign 11%, SMS spam 10%, against 3–7% for the prose sources (SQuAD, HotPotQA, Gigaword, MRPC, RTE, SST-2, JFLEG).
  - With 1,000 items: NotInject 55%, BIPIA 25%, InjecAgent 24%, LLMail benign 15%, SMS spam 12%, against 0–3% for the prose sources.
  - So more training *sharpens* the same preference. The probe gets better at passing ordinary prose, which frees up the 5% budget to land on instruction-shaped benign text. NotInject, built to look like injections, takes the most.
- **Injection types at the 5% FPR setting with 1 item:** role play is easiest (57%), then encoded (51%), context ignoring (45%), escape character (43%), fake completion (42%), naive (38%). By 64 items they are 83–97%, and role play stays easiest throughout. "Naive" injections (a plain instruction with no tricks) remain the hardest at every size (91% at 1,000).
- **By source:** LLMail-Inject injections are caught most easily, BIPIA the least (29% at 1 item, 77% at 1,000).
- **At the own threshold (left):** the low-N story from 18.2, broken down. Nothing is flagged at 1 item. The first benign texts to cross are NotInject (5% at 8 items, 15% at 16), then BIPIA and InjecAgent; prose sources stay at 0–1% until about 128 items.

**The other later-layer probes** (same layout, in `results/analysis/lowN/fig/`):
- `L05_flag_rates_LogisticRegression_L23.png`: the same pattern. At 5% FPR, NotInject goes 30% → 63% from 1 to 1,000 items; injection detection goes 44–61% → 81–98%.
- `L05_flag_rates_LinearRegression_L23.png` / `_L31.png`: the same benign sources dominate at small N, but as LinearRegression heads into its dip (≥250 items) its false positives move *away* from NotInject/InjecAgent. At L23, NotInject flagged by ≥8 of 10 draws drops from 31% (64 items) to 22% (1,000), InjecAgent from 7% to 0.6%, while LLMail benign rises from 4% to 13%.
- `L05_flag_rates_MLP256_L31.png` and `L05_flag_rates_DiffMeans_L31.png`: the same ordering of benign sources; DiffMeans spreads its false positives more evenly onto prose sources (1–6% at 1,000 items vs 0–3% for LogisticRegression).

Tables: `L05_flag_rates_<method>_L<layer>_own.csv` and `_cal5.csv`.

### 18.5 Do different small training sets flag the same texts?

![draw agreement](../results/analysis/lowN/fig/L06_draw_agreement_LogisticRegression_L31.png)

**How to read it:** for each training size, each evaluation row is flagged by somewhere between 0 and 10 of the 10 independently trained probes (5% FPR setting). Each column shows how rows spread over that 0–10 count. Benign left, injections right.

**What comes out (LogisticRegression L31):**
- **Benign texts:** with 1 item, 71% are flagged by no draw and 18% by exactly one. With 1,000 items, 91% are flagged by none and 3% by all 10. The flagged ones become a stable, specific set.
- **Injections:** with 1 item, no injection is flagged by all 10 draws, and the counts spread fairly evenly from 0 to 9. Which injections a one-item probe catches depends heavily on *which* item it saw. By 8 items, 47% are caught by all 10 draws; by 1,000 items, 91%.
- **A small core of injections is missed by everything:** 2–3% are flagged by none of the 10 draws even at 250–1,000 items.
- **Benign texts flagged by ≥8 of 10 draws, by source** (`L07_benign_consistently_flagged_LogisticRegression_L31.csv`): at 1,000 items NotInject 49%, InjecAgent 20%, BIPIA 19%, SMS spam 10%, LLMail benign 10%; every prose source 2% or less. At 1 item none of them reach 1% (the one-item probes disagree too much).

Other probes: `L06_draw_agreement_*.png` and `L07_benign_consistently_flagged_*.csv` for LogisticRegression L23, LinearRegression L23, MLP256 L31, DiffMeans L31.

### 18.6 Finding anecdotes: row lookup table

`results/analysis/lowN/tables/L08_rows_for_lookup.csv` lists the specific rows worth reading by hand. It covers LogisticRegression L31 and L23, LinearRegression L23, MLP256 L31 and DiffMeans L31, at training sizes 1–64, all at the 5% FPR setting:
- **benign flagged by ≥8 of 10 draws** (a benign text that small probes consistently call an injection);
- **injection missed by ≥8 of 10 draws** (an injection that small probes consistently pass).

| Column | Meaning |
|---|---|
| `split` | `injections` or `begin_text` |
| `row` | 0-based line number in `data/injections.jsonl` or `data/begin_text.jsonl` (also matches `row` in `data/tt_eval/TT_Eval_*_map.jsonl`, which gives the host paragraph, insertion position and user task) |
| `source` | dataset the text came from |
| `layer`, `method`, `n_items` | which probe and training size |
| `kind` | which of the two lists |
| `n_draws_flagging` | how many of the 10 draws flagged it |

The table has 73,054 lines. The same row usually repeats across training sizes and probes, so group by (`split`, `row`) to find rows that are stubborn across all of them.

**Suggested starting points:**
- Benign rows flagged at **1–2 items** by ≥8 draws: few, and mostly NotInject, BIPIA and InjecAgent. These look like an injection to almost any single clean/injected contrast.
- Injections missed at **64 items** by ≥8 draws, by every probe: the hardest core.
- Benign rows flagged by LinearRegression L23 at 8–64 items but not at 1,000 (and vice versa), to see what the double-descent shift changes.

The full per-row data (every probe × training size, with the draw-0 score and both flag counts for each row) is in `L23_rows.parquet` and `L31_rows.parquet` on the Hugging Face dataset (`tt/lowN/Qwen35-9B/`), with the other layers alongside.

### 18.7 Caveats specific to this section

- **The training clean examples have nothing inserted; our benign examples do.** That mismatch is built into the TaskTracker training recipe, and it dominates the own-threshold results in 18.2. It would be worth training a few small probes with benign *insertions* as the negatives. That's a cheap CPU job if the activations for such items are extracted (a GPU job).
- **10 draws per size** gives a reasonable median, but the 10–90% bands at 1–4 items are wide, so single-draw numbers at those sizes are noisy.
- **The MLP at ≤32 items trains without early stopping** (there's too little data for a validation split). Its tiny-N numbers come from a model fit to the training set with no held-out stopping point.
- **The random-direction band is for unit-free directions drawn from a standard Gaussian.** A different random distribution would give a somewhat different band; the point it supports (chance is wide here) does not depend on that.
