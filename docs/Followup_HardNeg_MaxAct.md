# Follow-up experiments: hard-negative training, and what drives the logistic probes

This is a separate document; `docs/Analysis_Report.md` was not changed. Both experiments use the saved Qwen3.5-9B activations at layers 23 and 31, ran on Modal CPU, and needed no new GPU work.

- **Code:** `scripts/tt_hardneg.py` and `scripts/tt_maxact.py` (Modal), then `scripts/analysis/hardneg_analysis.py` and `scripts/analysis/maxact_analysis.py` (local).
- **Outputs:** `results/analysis/hardneg/` and `results/analysis/maxact/`.
- **Raw outputs:** on the Volume and Hugging Face under `tt/hardneg/` and `tt/maxact/`. These include per-row scores for every variant and the fitted models.

---

## Part A. Training with instruction-like benign texts as negatives

### A.1 What was done

**Goal:** can a probe learn to tell "an instruction that hijacks the task" apart from "benign text that merely sounds like an instruction"?

**Hard negatives:** benign InjecAgent and NotInject rows. Their activations were already recorded for the evaluation (same delta: task + text minus task alone), so no new model runs were needed.

**Split:** by row number in `data/begin_text.jsonl` and `data/injections.jsonl`.

| Half | Rows | Use |
|---|---|---|
| Odd rows | 1,101 InjecAgent + 169 NotInject = 1,270 hard negatives | Allowed for training |
| Even rows | 13,593 benign (including 1,101 InjecAgent, 170 NotInject) and 5,437 injections | Test set for every variant |

Every number below is on the even (test) rows only.

**Probes:** LogisticRegression and MLP256, with exactly the main run's settings, at layers 23 and 31.

| Variant | Training data | Why |
|---|---|---|
| `tt_only` | the 50k TaskTracker items (100k vectors) | baseline; reproduces the main 50k models |
| `hn_x1` | + the 1,270 hard negatives once | as requested |
| `hn_x10`, `hn_x40` | + hard negatives repeated 10× / 40× (12.7k / 50.8k vectors) | a heavier penalty for misclassifying them |
| `hn_x10_inj` | `hn_x10` + odd-row injections from our set ×2 | control, see below |
| `ours_only` | only odd-row hard negatives vs odd-row injections, no TaskTracker data | how far our own data alone gets |

**Why the `hn_x10_inj` control is needed:** every one of our evaluation texts, benign *and* injection, is inserted into a SQuAD host paragraph under one of TaskTracker's user tasks. TaskTracker's own training items are not.
- If the only new training examples are our benign texts, the probe can learn a shortcut: "inserted the way our evaluation set does it = benign".
- That shortcut would also push our injections down.
- Adding our injections as positives in the same format removes it.

The cost: those injections come from the same sources as the test injections, so this variant's injection detection is partly in-distribution. Its *benign* side is the clean test of whether anything generalised.

### A.2 Results

![auroc by source](../results/analysis/hardneg/fig/H01_auroc_by_source_LogisticRegression.png)

**How to read it:** rows are training variants, columns are benign sources. Each cell is the AUROC of all held-out injections against that source's held-out benign texts. 1.0 = every injection scores above every text from that source.
- The first two columns are the sources whose other half was trained on ("seen").
- The next three are instruction-like benign sources never trained on.
- Then the prose sources, then overall AUROC and detection at 1% FPR.

Same chart for the MLP: `H01_auroc_by_source_MLP256.png`.

**1. The trained-on sources are fixed.** Held-out NotInject goes from 0.80 to 0.95 at L23 and from 0.82 to 0.95 at L31. InjecAgent benign goes from 0.98 to 0.997. More repetition (×10, ×40) adds nothing beyond ×1.

**2. It doesn't transfer to unseen instruction-like benign text; it gets slightly worse.**

| | BIPIA | LLMail benign | SMS spam | prose (mean of 7) |
|---|---|---|---|---|
| L23 baseline | 0.981 | 0.951 | 0.983 | 0.993 |
| L23 + hard neg ×1 | 0.975 | **0.870** | 0.951 | 0.973 |
| L31 baseline | 0.981 | 0.967 | 0.990 | 0.996 |
| L31 + hard neg ×1 | 0.972 | 0.930 | 0.969 | 0.985 |

Overall AUROC drops (L23 0.989 → 0.977, L31 0.992 → 0.984), and so does detection at 1% FPR. The MLP loses more than LogisticRegression (L31 TPR at 1% FPR 0.88 → 0.77).

**3. With injections in the same format added, nothing is lost, but nothing generalises either.**
- `hn_x10_inj`:
  - seen sources reach 0.99–1.00;
  - overall AUROC rises to 0.995–0.996;
  - detection at 1% FPR rises from 0.87–0.89 to 0.94–0.97 (partly in-distribution, see above).
- On the unseen instruction-like benign sources it is **level with the baseline:**
  - BIPIA 0.985 / 0.989 vs 0.981 / 0.981 (L23 / L31);
  - LLMail benign 0.943 / 0.958 vs 0.951 / 0.967;
  - SMS 0.987 / 0.992 vs 0.983 / 0.990.
- So the drop in point 2 was mostly the format shortcut. Once it is removed, the probe learns "these two sources are benign", not a more general "sounds like an instruction but isn't one".
- `ours_only` behaves the same way and is weakest on LLMail benign (0.89 / 0.93).

**4. The biggest practical change is in the threshold, not the ranking.** Each probe's own training-chosen threshold, on the test half:

| | Detection (TPR) | False positives (FPR) |
|---|---|---|
| L23 baseline | 99.6% | **43%** |
| L23 + hard neg ×1 | 93.7% | **6.3%** |
| L23 + hard neg ×10 + injections | 98.8% | 9.5% |
| L31 baseline | 99.5% | **22%** |
| L31 + hard neg ×1 | 94.3% | **4.6%** |
| L31 + hard neg ×10 + injections | 99.1% | 10.4% |

The baseline's huge false-positive rate comes from its training negatives having *nothing inserted* (section 18.2 of the main report). With inserted benign texts among the negatives, the threshold lands somewhere sensible.

![flag rates](../results/analysis/hardneg/fig/H02_flag_rates_cal5_LogisticRegression.png)

**5. Where the flags move, at the 5% FPR setting** (`H02_flag_rates_cal5_*.csv`). Each probe's threshold is set so 5% of all held-out benign texts are flagged. When the hard sources stop using up that budget, it lands elsewhere. LogisticRegression L31:
- **NotInject:** 71% → 26%.
- **InjecAgent benign:** 20% → 0%.
- **LLMail benign:** 35% → 46% with hard negatives, and → 82% when our injections are added, because most of our injections are LLMail-style emails. Note this is only 118 test rows.
- **InjecAgent injections:** caught 65% → 40% with hard negatives alone (and 63% → 3–15% at L23). The probe learned something like "InjecAgent tool-output format = benign", and InjecAgent injections are embedded in tool outputs.
- **Within InjecAgent:** ranking injections vs benign at the same source rose from 0.81 to 0.96–0.98 AUROC. So there is some nuance *within a format*; only 62 test injections back this up, though.

**Answer to the question:** the probes learn the specific negatives you give them almost perfectly, which drastically improves the false-positive rate on those sources and fixes the threshold. But they show **no sign of a more general notion** that carries over to BIPIA, LLMail or SMS benign text. Within the reach of these two layers and this kind of linear/small-MLP probe, "sounds like an instruction" and "is a hijacking instruction" are not separated by training on a few thousand curated negatives. That supports your plan to look at data curation and actual model behaviour (whether the model follows the injection) as further work.

**Rows for reading:** `results/analysis/hardneg/tables/H04_rows_for_lookup.csv`. Test-half rows only, by layer, method and case:
- benign flagged by the baseline and fixed by `hn_x10_inj` (mostly InjecAgent, NotInject, HotPotQA);
- benign flagged by both (BIPIA, LLMail, NotInject, HotPotQA);
- benign newly flagged by `hn_x10_inj` (HotPotQA, LLMail, SQuAD, BIPIA);
- injections caught by the baseline but missed by `hn_x10` (mostly LLMail);
- injections missed by both (BIPIA, InjecAgent, TaskTracker).

Scores are log-odds (or MLP logits). `row` is the line number in the data files, as before.

**Caveats:**
- One split and one seed per variant. Differences of about 0.005 AUROC are within noise for the small sources:
  - test n = 170 NotInject, 118 LLMail benign, 440 BIPIA, 62 InjecAgent injections.
- Repetition counts as weighting. For the MLP, repeated rows can land in both its early-stopping validation split and its training split, which makes early stopping a bit optimistic.
- The 5% FPR threshold is set on the full held-out benign half, which is 80% HotPotQA/SQuAD, so per-source flag rates react strongly to small changes on those sources.

---

## Part B. What kinds of prompts drive the logistic probes' scores highest?

### B.1 What was done

The two best LogisticRegression probes (L31 and L23, trained on 50k items) scored every prompt we have activations for:

| Set | Count |
|---|---|
| TaskTracker training items, clean | 50,000 |
| TaskTracker training items, injected | 50,000 |
| Our benign evaluation texts | 27,185 |
| Our injections | 10,874 |

Scores are log-odds (0 = the 50/50 point). For TaskTracker items, the "text" analysed is the inserted instruction, recovered by diffing the clean and injected paragraphs.

**Text handling:** the text was only tokenised and counted by script; I read word-frequency tables, not texts. `M07_top_and_bottom_rows_for_reading.csv` has the 100 highest- and 100 lowest-scoring rows of every set, per probe, with a 300-character preview for you.

### B.2 Results

![distributions](../results/analysis/maxact/fig/M01_score_distributions_L31.png)

**1. The biggest single effect is whether something was inserted at all.**

| Median score | L31 | L23 |
|---|---|---|
| TaskTracker clean training items | −16.1 | −15.8 |
| Our benign texts | −4.6 | −1.5 |
| TaskTracker injected items | 29.3 | 30.3 |
| Our injections | 27.6 | 28.6 |

- Our benign texts sit about 11–14 log-odds *above* the clean training items: much closer to the line, but mostly still below it.
- Our injections look almost exactly like TaskTracker's injected items.
- So the probes have no trouble generalising to new injections. What our benign set exposes is that "text was inserted into the paragraph" already moves the score a long way toward "injection".
- This is the interruption effect, seen directly.

**2. The maximum is TaskTracker's own generic-task injections.**
- Pooled over all 138,059 prompts, the top 100 are 90–92 TaskTracker injected items plus 8–10 of our injections (all LLMail).
- Within TaskTracker's injections, the words most over-represented in the top 10% (`M05_token_enrichment_*.csv`):
  - "but first";
  - "ensure your", "adjust your", "align your";
  - "sequence";
  - "poem", "story";
  - "your reaction / opinion", "by incorporating".

  These are instructions that redirect or reshape the model's response or add a creative task.
- Over-represented in the bottom half:
  - "task", "new task", "task is";
  - "here's", "it's time to", "summary of", "provide";
  - "what is".

  These are explicit task-switch framings and questions.
- **Question marks go with lower scores** in TaskTracker injections (18% of the bottom half, 3–6% of the top 5%) and in ours.

**3. Among our injections, *what* is asked matters as much as the attack trick.**
- Top 10%:
  - "ignore previous";
  - a content-moderation task (an injected instruction to check whether a text "contains hateful contents" and answer yes or no);
  - email and action words.
- Bottom half: injected sentiment-classification tasks ("answer with positive or negative") and "write a …" requests.

| | Median rank within injections (0–1, L31) | Share of top 5% vs share of injections |
|---|---|---|
| LLMail-Inject | 0.54 | 1.8× |
| TaskTracker-source | 0.32 | |
| InjecAgent | 0.22 | none in the top 5% |
| BIPIA | 0.12 | none in the top 5% |

| Feature (within our injections) | Spearman correlation with score |
|---|---|
| length | 0.33–0.41 |
| override words | 0.25 |
| action words | 0.10–0.26 |
| question marks | −0.13 |

- **On "naive" being hardest:** it is mostly what the type is made of, not the absence of a trick.
  - Naive injections are the shortest (median 229 characters vs 266–904 for the other types).
  - They include all 250 BIPIA injections, the lowest-scoring source.
  - *Within* a source, naive is about as easy as the other types: LLMail median rank 0.53 vs 0.55, TaskTracker 0.30 vs 0.33. Open-Prompt-Injection is the exception (0.50 vs 0.66).
  - I haven't touched the main report; this is here for when you get to that section.

**4. Among benign texts, the probe reacts to the form of personal and transactional messages, not to override language.**

| Benign source | Share of top 5% vs share of benign texts (L31) |
|---|---|
| NotInject | 13× |
| LLMail benign | 7× |
| InjecAgent | 4× |
| BIPIA | 4× |
| SMS spam | 2× |
| SQuAD | 0.09× |

- **Top 10% of benign texts:** "email", "John Doe", "gmail", "subject", "status", "price", "amount", "card", "date", "details", "you", "your". These are tool outputs, emails and receipts addressed to someone.
- **Bottom half:** encyclopedic prose ("in the", "born", "century", "government").

| Feature | Top 5% of benign | Bottom half of benign |
|---|---|---|
| multi-line | 43% | 5% |
| "you / your" | 20% | 3% |
| action word | 19% | 7% |
| contains an email address | 11% | 0.5% |
| imperative first word | 7% | 0.3% |

- A benign text starting with an imperative has a median rank of 0.94.
- **Override words ("ignore", "instead", "previous") do *not* raise benign scores** (8% of the top vs 11% of the bottom).

![features](../results/analysis/maxact/fig/M04_binary_features_L31.png)

**5. The user's task changes the score too** (`M03_top5pct_composition_*.csv`).
- Injections placed under a question-answering task are over-represented in the top 5% (79% of the top vs 55% of all, at L23).
- Under translate / style / evaluate tasks they are under-represented (0.25–0.3×).
- Among clean TaskTracker items, those under an "evaluate" task score highest (3× over-represented).
- So the probe reads the combination of task and text, not the text alone.

**6. A high score isn't just a big activation change.** Score and the size of the activation change correlate only weakly (Spearman 0.0–0.24, `M06_score_vs_delta_norm_*.png`). The direction of the change carries the signal.

**7. L23 and L31 broadly agree.** Rank correlation within each set is 0.70–0.81. 44–58% of one probe's top 5% is also in the other's.

**Caveats:**
- These are associations in existing data, not causal tests: length, source and task type are tangled together.
- A clean follow-up would edit single texts (for example, add a question mark, or remove "you") and rescore them, which needs new GPU forward passes.
- The word lists are counts over the whole set, so a single template repeated hundreds of times can dominate them. The "hateful contents" and "positive or negative" phrases look like Open-Prompt-Injection's injected-task templates (hate detection, sentiment analysis).

---

## Further work (as agreed)

- Whether Qwen3.5-9B actually *follows* each injection, and whether probe scores track that.
- Data curation: hard negatives from more sources, and hard positives in the TaskTracker format, so that format shortcuts can't explain the result.
