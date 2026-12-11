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

**Outputs:** 28 figures in `results/analysis/fig/`, 27 CSV tables in `results/analysis/tables/`, and the numbers quoted here in `results/analysis/summary.json`.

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
- **Training pairs (N):** how many TaskTracker clean/poisoned examples the probe was trained on (250 to 50,000).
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

1. **Rounded scores in the per-row files** (a flaw in how I saved the results; found during this analysis).
   - **The problem:** the per-row result files store probabilities rounded to 6 decimals. Very confident scores (0.9999994 and up) all become exactly 1.0. For example, 68–91% of injections and 0.4–2.3% of benign texts sit at exactly 1.0 for the Phi-3 L7–L31 probes.
   - **The consequence:** an artificial tie at the very top of the score range, which only distorts metrics at FPR ≈ 1% or stricter. AUROC moves by at most 0.008, and anything at 5% FPR is unaffected.
   - **Affected:** TPR at 1% FPR for Phi-3 L23 (true value 0.829; rounded files give 0.393), Phi-3 L31 (0.806 vs 0.540) and Qwen LogisticRegression L31 (0.888 vs 0.795).
   - **What this report does:** where full-precision values exist (`metrics.csv`, `Phi3-mini_metrics.csv`), they are shown next to the rounded ones. The chart-level analyses mostly use the 5% FPR operating point, which these ties don't affect.
   - **Fix:** re-export the maps with log-odds instead of probabilities. That is a cheap Modal CPU job; it hasn't been done.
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
- Hollow diamonds mark the full-precision value where the 6-decimal rounding changed it (caveat 1).

**What comes out:**
- **Top group (AUROC ≈ 0.98–0.99):**
  - Qwen LinearRegression L23 (0.992)
  - Qwen LogisticRegression L31 (0.990; 0.991 at full precision)
  - Qwen MLP256 L7 (0.989)
  - Phi-3 shipped L15 (0.988)
  - Qwen LogisticRegression trained on only 250 pairs (0.983)
  - Phi-3 L7, L23, L31 (0.978–0.987)
- **The differences inside the top group are real but tiny.** They are statistically significant because the dataset is large, but too small to matter in practice. Paired bootstrap, AUROC difference with its 95% CI:
  - LinearRegression − LogisticRegression = +0.0027 [0.0018, 0.0037]
  - LogisticRegression − MLP = +0.0010 [0.0000, 0.0021]
  - Phi-3 L15 − Qwen LogisticRegression = −0.0015 [−0.0026, −0.0003]
  - Phi-3 L15 − Phi-3 L7 = +0.011 [0.009, 0.012]
  - Qwen LogisticRegression 50k − 250 pairs = +0.0062 [0.0051, 0.0073]
- **TPR at 1% FPR spreads the detectors out much more:**
  - Qwen LogisticRegression L31: 0.888 at full precision
  - Qwen MLP L7: 0.866
  - Qwen LinearRegression L23: 0.863
  - Phi-3 L15: 0.849
  - Phi-3 L23: 0.829 (full precision)
  - Phi-3 L31: 0.806 (full precision)
  - Qwen LogisticRegression at 250 pairs: 0.749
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
| Qwen LogisticRegression, 250 pairs | 3.0% |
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

Tables: `02_headline_metrics.csv` (all detectors, with CIs and the full-precision columns) and `02_paired_auroc_differences.csv`.

---

## 4. ROC curves

![roc](../results/analysis/fig/03_roc_overlay.png)

**How to read it:** the left panel is the usual ROC plot. The right panel has a log-scale x-axis, which stretches out the low-FPR region (0.01% to 1%) where a real filter has to operate.

**What comes out:**
- On the linear axis the five probes are almost indistinguishable: all hug the top-left corner.
- On the log axis they separate. Qwen LinearRegression L23 is the only one still catching 25–60% of injections at FPR between 0.01% and 0.1%.
- Caveat: the smooth rising stretch of the Phi and Qwen probability-based curves below ~1% FPR is the rounding tie (caveat 1), drawn as the straight line that random tie-breaking implies. So those curves are uncertain there. LinearRegression outputs raw scores that weren't rounded into ties, which is partly why its curve stays informative.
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

**How to read it:** one panel per layer. AUROC against the number of training pairs (log scale), one line per method. The dashed line is DeltaNorm, which has no training.

**What comes out:**
- **LogisticRegression** is nearly flat from 250 pairs at L7–L31: 0.983 → 0.991 at L31.
- **DiffMeans** is completely flat (0.946–0.949 at L15). It is just two averages, which stabilise with very little data.
- **MLP** climbs steadily (0.959 → 0.990 at L7).
- **LinearRegression** has a pronounced dip at 1k–2.5k pairs in every layer (0.838 at 2.5k for L23), then recovers by 5k.
  - That is the double-descent effect. Each pair gives two training vectors, so 2.5k pairs is about 5,000 vectors in 4,096 dimensions.
  - When the number of training points is close to the number of dimensions, plain least squares fits the noise exactly and generalises badly.
- **Layer 0** is weak for everything. LogisticRegression at L0 starts *below* 0.5 at 250 pairs and only reaches 0.77. DiffMeans at L0 is 0.44 (backwards).

![learning tpr1](../results/analysis/fig/10_learning_tpr1.png)

**What comes out:** at 1% FPR the curves are much less smooth. The MLP at L15 and L23 *drops* at the largest training sizes (0.70 → 0.20 at L15). Its AUROC barely moves, but its strict-threshold behaviour is unstable. These numbers come from `metrics.csv` at full precision, so the rounding caveat doesn't apply.

![own threshold fpr](../results/analysis/fig/11_learning_own_threshold_fpr.png)

**What comes out:**
- The threshold each probe picks for itself on TaskTracker's training data transfers badly to our benign set.
- For LogisticRegression at L23 and L31, false positives *grow* with more training data: L31 goes from 3% at 250 pairs to 22% at 50k.
- At the same time detection at the own threshold goes from 90% to 99.6% (`11b_learning_own_threshold_tpr.png`).
- Plausible reading: with more data the probe becomes more confident on TaskTracker-style items, and its accuracy-maximising threshold drifts lower. More benign texts in our set then clear it.

![method by layer](../results/analysis/fig/12_method_by_layer.png)

**What comes out:**
- **Layers 7 and 31** are the most reliable across methods.
- **Layer 15** is good for AUROC, but LogisticRegression and MLP do worse there at 1% FPR (66% and 20%) than at L7 or L31.
- **DeltaNorm** improves monotonically with depth (0.28 → 0.82): later layers move more for injections than for benign insertions. It still flags 76–95% of benign texts at its own threshold.

![gap](../results/analysis/fig/13_train_vs_eval_gap.png)

**How to read it:** training AUROC (measured on the probe's own training pairs) minus AUROC on our evaluation set. Higher means a bigger drop from TaskTracker data to ours.

**What comes out:**
- The gap is small (0.01–0.05) for LogisticRegression, MLP and LinearRegression at layers 7–31 once there are at least 5k pairs.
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
| Phi-3 L15 + Qwen LogReg L31 | 0.995 | 0.922 (vs 0.849 and 0.795 alone, from rounded scores) |
| Three Qwen probes (LogReg L31 + LinReg L23 + MLP L7) | **0.996** | **0.937** |
| Three Phi-3 layers (L7 + L15 + L31) | 0.992 | 0.872 |

- **Adding LLM Guard *hurts*** (AUROC 0.953, TPR at 1% FPR about 0.50). It is weak on its own, and equal-weight averaging lets its noise in.
- This uses the rounded per-row scores, so the single-probe TPR at 1% FPR values here are the lower, rounded ones.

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
- **LogisticRegression L31 is stable.** 250-pair vs 50k-pair ranking ρ = 0.88. 90% of injections are flagged by all 8 sizes and 75% of benign by none. 18% of rows change verdict somewhere along the way.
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
- **DiffMeans barely changes with training size** (cosine 0.99 between 250 and 50k pairs).
- **LogisticRegression rotates noticeably** (0.72 between 250 and 50k pairs) while its AUROC barely changes (0.983 → 0.991).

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
2. **Strict thresholds:** at 1% FPR the probes differ more (TPR 0.74–0.89). A simple average of probes does better than any single one (0.92–0.94).
3. **Thresholds are the main practical problem:**
   - Default and trained thresholds give 3–76% FPR on our benign set.
   - Thresholds calibrated on clean prose fail on instruction-like benign text.
4. **The hard benign texts are instruction-shaped:** NotInject, ordinary emails, tool outputs and spam. Second-person address and imperative openings predict false positives. Classic override words ("ignore previous") do not.
5. **The interruption hypothesis has mixed support:**
   - Insertion position has no effect.
   - Off-topic insertions are flagged more by Phi-3 L15, a little by Qwen, and not by Phi-3 L7.
   - A direct test (random-position insertion or in-domain hosts) is still needed.
6. **Training data:** logistic regression needs very little (250 pairs gives 0.983). More data makes its scores more confident but its self-chosen threshold looser. Plain least squares is unstable near 2.5k pairs.
7. **The text filters perform poorly here.**
   - LLM Guard reaches AUROC 0.74.
   - The perplexity heuristic ranks backwards on this data, because its score is mostly a length measure.
8. **Data-handling issue found:** 6-decimal rounding in the per-row files hides precision at the top of the score range. Re-exporting as log-odds would fix it.
