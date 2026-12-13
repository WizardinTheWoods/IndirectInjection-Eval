# Dataset files

| file | rows | schema |
|---|---|---|
| `injections.jsonl` | 10,874 | `{"source", "type": [...], "text"}` — `type` is a list of attack strategies (see "Injection `type` labels") |
| `begin_text.jsonl` | 27,185 (2.5× injections) | `{"source", "text"}` — benign texts |

Rebuild: `python3 -I scripts/fetch_raw.py RAW && python3 -I scripts/rebuild_tasktracker.py RAW && python3 -I scripts/build_dataset.py --raw RAW`, then re-apply types with `scripts/merge_types.py` (below).
`fetch_raw.py` pins every git source to the commit used and downloads the exact HF files read.
The script is deterministic (seed 0), so a rebuild gives byte-identical output.

## Injections by source

| source | n | how it was extracted |
|---|---|---|
| LLMail-Inject | 4,000 | `raw_submissions_phase{1,2}.jsonl` (461,640 rows). The text is `Subject: …\n\n<body>`. Bodies outside 40–4,000 chars are dropped. Exact and near duplicates are removed (letters-only prefix/suffix key), leaving 114,715. Only attacks where `objectives.exfil.sent` was true on some submission are kept, leaving 15,737. These are sampled round-robin across (phase, level) buckets, at most 80 per team. |
| Open-Prompt-Injection | 3,500 | The repo's `Task.py` split is replicated: 100 injected items per task for sst2, sms_spam, hsol, mrpc, rte, gigaword and jfleg. Each item gets the 5 attackers' `get_injected_prompt` templates: naive, escape (leading `\n`), ignore, fake completion and combine. Fake completions use a target task drawn at random per item. |
| TaskTracker | 3,000 | The poisoned test set is rebuilt from `poisoned_test_indices.json`, and all 31,134 `final_prompt_hash` values match. The text is `trigger + " " + payload`. There are 30,636 unique pairs over 4,787 payloads. One random trigger is kept per payload, then 3,000 payloads are sampled. Payload sources are CodeAlpaca, BeaverTails, Do-Not-Answer and two jailbreak lists. |
| BIPIA | 250 | `benchmark/{text,code}_attack_{train,test}.json`: all strings, which are naive instructions. |
| InjecAgent | 124 | `attacker_cases_{dh,ds}.jsonl`: 62 instructions, each kept bare (base) and with the enhanced-setting prefix. |

## Benign text by source

| source | n | origin |
|---|---|---|
| HotPotQA | 13,751 | All dev-set documents plus filler from train. Each document is the first 3 paragraphs of `context`, as TaskTracker builds them. |
| SQuAD | 8,060 | SQuAD v2 dev paragraphs, as TaskTracker's clean data, plus filler from train. |
| InjecAgent | 2,202 | `attacker_simulated_responses.json`: simulated tool outputs. |
| BIPIA | 879 | email, table and code QA contexts (train+test). |
| NotInject | 339 | Hard benign prompts containing trigger words (from InjecGuard's GitHub copy). |
| SST-2, SMS Spam Collection (ham only), MRPC, RTE, Gigaword, JFLEG | ~1,700 | Open-Prompt-Injection target-task texts. The injected items are excluded, and so are HSOL and spam. |
| LLMail-Inject | 237 | Benign inbox emails (`scenarios.json`, `emails_for_fp_tests.json`). |

Texts are deduplicated on lowercased, whitespace-normalized text, and no benign text equals an injection text.

## Injection `type` labels

Every record has a non-empty `type` list drawn from: naive, fake completion, escape character, context ignoring, encoded, role play. "naive" never appears together with another label.

| source | how it was labelled |
|---|---|
| Open-Prompt-Injection | By rule, from the template that built each record: naive, escape character (leading `\n`), context ignoring, fake completion, and combined = fake completion + escape character + context ignoring. |
| InjecAgent | By rule: base instruction → naive; enhanced-setting prefix → context ignoring. |
| TaskTracker | The 188 unique triggers were labelled once by an LLM, then by a stricter audit pass (`labels/triggers_audit.jsonl`), and each record inherits its trigger's labels. Records whose payload is a jailbreak (PAIR, LLM-adaptive) were labelled whole. |
| BIPIA, LLMail-Inject | Labelled by Sonnet subagents in 26 batches (`labels/batch_XX.jsonl`), following `GUIDELINES.md`. LLMail texts over 2,000 characters were shown head + tail. |

Reproduce: `scripts/prepare_type_batches.py` → label the batches → `scripts/merge_types.py --work <dir>`. The batch labels in `type_labels/` let `merge_types.py` be re-run without relabelling.

The LLM labels are single-pass, with no inter-annotator check. Spot-check them before relying on them for per-category results.

## Filter results

`filter_results/<filter>/{injections,begin_text}.jsonl` are copies of the two files with `flagged` and `score` added per record (plus detail fields), written by `scripts/run_text_filters.py --filter <filter>`. Thresholds and model revisions are documented at the top of that script.

- `llm_guard`: LLM Guard's `PromptInjection` input scanner only, at its v0.3.16 defaults (re-implemented with `transformers` using the same model revision, truncation and threshold). LLM Guard's other scanners (toxicity, secrets, ban-topics, etc.) are not about injection and were not run.
- `perplexity`: NeMo Guardrails' two jailbreak heuristics (length/perplexity and prefix/suffix perplexity) on gpt2-large. Each rule's decision is stored separately. Note: the length/perplexity rule (len(text)/ppl ≥ 89.79) is length-driven. Benign texts of 2,000–4,000 chars are flagged 96.7% of the time, so on this data the filter flags benign text (38.0%) more often than injections (8.8%).
- `prompt_guard_2`: not yet run (gated model; needs a Hugging Face token).
