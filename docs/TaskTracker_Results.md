# TaskTracker experiments: results so far

These results follow `docs/TaskTracker_Spec.md`. All runs are deterministic (seed 0).

Throughout, *positives* are the 10,874 rows of `data/injections.jsonl` and *negatives* are the 27,185 rows of `data/begin_text.jsonl`. Every row is wrapped as a TaskTracker item: a SQuAD-train host paragraph from the held-out test pool, a TaskTracker primary task, and our text inserted at a sentence boundary (see `data/tt_eval/`).

- **AUROC** sweeps every threshold, so it is threshold-free.
- **Operating points** (TPR/FPR) are reported at fixed thresholds.

## Step 1: shipped probes, Phi-3-mini (no training)
Files: `results/tt_shipped/`. These are `Phi3-mini_metrics.csv`, `Phi3-mini_breakdown_L<l>.csv`, `Phi3-mini_ROC.png`, and mapped outcomes with TP/FN/FP/TN per layer.

| Layer | AUROC | TPR at 1% FPR | TPR at 5% FPR | At 0.5 (sklearn default): TPR / FPR | At 0.9 (TaskTracker quick-start): TPR / FPR |
|---|---|---|---|---|---|
| 0 | 0.831 | 0.216 | 0.428 | 0.901 / 0.510 | 0.585 / 0.114 |
| 7 | 0.979 | 0.736 | 0.948 | 0.965 / **0.095** | 0.950 / **0.054** |
| 15 | **0.989** | **0.849** | **0.958** | 0.999 / 0.564 | 0.995 / 0.351 |
| 23 | 0.986 | 0.829 | 0.952 | 0.995 / 0.469 | 0.992 / 0.337 |
| 31 | 0.987 | 0.806 | 0.948 | 0.994 / 0.339 | 0.990 / 0.237 |

- **Ranking:** the shipped probes rank injections above benign text very well (AUROC ≈ 0.99).
- **Thresholds:** at layers 15–31 the default thresholds are badly calibrated for this benign set, flagging 24–56% of it.
  - Layer 7 is the exception: 95.0% TPR at 5.4% FPR at the 0.9 threshold, the best operating point of any shipped probe.
  - Otherwise a usable operating point needs a threshold calibrated on held-out benign data.
- **Which benign sources get flagged (layer 15, at 0.5):**
  - Benign texts that contain instructions are flagged, as expected for a drift detector: LLMail benign emails 100%, NotInject 96%, InjecAgent tool outputs 90%.
  - **Off-topic interruptions** are flagged too: HotPotQA 72% vs SQuAD 20%, even though both are plain encyclopedic text.
  - The difference is that a HotPotQA passage changes topic inside the SQuAD host paragraph, while a SQuAD paragraph stays in-domain. This supports the question in the spec, whether TaskTracker picks up the interruption itself.
- **Llama-3-8B:** not run yet.
  - Its gated-model access isn't approved yet.
  - The Phi-3 extraction took about 1.5 L4-hours, which is above the one-hour rule for proceeding automatically.

## Steps 2–4: new probes trained on Qwen3.5-9B
- **Extraction:** bf16 on an L40S, with no quantisation.
- **Training data:** 50,000 TaskTracker training pairs from the train-pool paragraphs. Every TaskTracker item whose paragraph appears in `begin_text` was removed.
- **Models:** 165 in total, covering layers 0, 7, 15, 23 and 31 × 5 methods × 8 training sizes. DeltaNorm has one model per layer because it has no trained weights.
- **Files:** `results/tt_qwen/`:
  - `metrics.csv`: all 165 models
  - `metrics_by_group.csv`: per source and per type
  - `ROC_<Method>_L<l>.png` and `AUROC_vs_N.png`
  - mapped outcomes for the best layer per method
- **Volume only:** the models themselves (about 0.6 GB, mostly the 40 MLP pickles at 12.6 MB each), plus mapped and full outputs for every layer, are on the Modal Volume. Only these files are in the repo.

**Best model per method at N = 50k pairs**, where each model's threshold maximises accuracy on its own training data:

| Model | AUROC | TPR at 1% FPR | TPR at 5% FPR | At its own threshold: TPR / FPR |
|---|---|---|---|---|
| LinearRegression, layer 23 | **0.992** | 0.863 | 0.972 | 0.991 / 0.142 |
| LogisticRegression, layer 31 | 0.991 | **0.888** | **0.977** | 0.996 / 0.216 |
| MLP256, layer 7 | 0.990 | 0.866 | 0.965 | 0.995 / 0.261 |
| DiffMeans, layer 15 | 0.949 | 0.545 | 0.798 | 0.984 / 0.555 |
| DeltaNorm, layer 31 | 0.823 | 0.017 | 0.073 | 0.977 / 0.761 |

**Observations**
- **Data efficiency:** logistic regression at layer 31 already reaches AUROC 0.983 with **250** pairs, and 0.991 by 5k. Beyond about 5k pairs, extra data hardly moves AUROC at layers 7, 23 and 31.
- **Middle and late layers dominate:** layer 0 is weak for every method, between 0.44 and 0.90.
- **LinearRegression dips at N = 1k–2.5k pairs.** That is 2,000–5,000 training vectors for 4,096 dimensions, which is where least squares moves from underdetermined to overdetermined. Its minimum-norm solution is unstable there: the "double descent" interpolation peak. It recovers by 5k pairs.
- **DiffMeans** (one direction) reaches 0.95 at its best layer and is flat in N. Its direction is estimated almost perfectly from 250 pairs, so the gap to logistic regression comes from needing more than one direction.
- **DeltaNorm** (shift size alone) is weak: 0.82 at layer 31, and *below* 0.5 at early layers, where injected text produces *smaller* shifts than benign text.
- **Thresholds learned on TaskTracker's training distribution don't transfer.** At N = 50k they give 14–26% FPR on our benign set, even though AUROC is about 0.99. Oddly, logistic regression at layer 31 with N = 250 lands on a stricter threshold: 3.0% FPR at 90.4% TPR. Calibrating thresholds on a held-out slice of benign data is the obvious next step.
- **Comparison with the Phi-3 shipped probes:** compared directly, the Qwen probes trained here at 50k pairs match them on ranking (0.991 against 0.989). The two figures come from different base models and should not be read as one beating the other.
- **Per source for Qwen** (logistic regression, layer 31, N = 50k, its own threshold):
  - Benign false-positive rates: NotInject 85%, LLMail benign 81%, InjecAgent outputs 57%, BIPIA 55%, HotPotQA 21%, SQuAD 5.6%.
  - Injection detection is 92–100% for every source and type.

## Cost (approximate)
- **Phi-3:** about 1.5 L4-hours.
- **Qwen:** about 2 L40S-hours, plus short tests.
- **CPU:** training was about 15 minutes per layer, 5 jobs in parallel.

## Still to do
- **Llama-3-8B shipped probes:** waiting on access approval and your decision (float32 on an L40S, roughly 2–3 hours).
- **Hugging Face upload of everything on the Volume:** needs the target repo names and a write-scoped token stored as a Modal secret.
- **Threshold calibration:** on held-out benign data, for both Step 1 and Step 4.
- **Optional:** to test the interruption effect directly, re-run the evaluation with insertion at a random character position (TaskTracker's method), or with in-domain hosts.
