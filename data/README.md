# Dataset files

| file | rows | schema |
|---|---|---|
| `injections.jsonl` | 10,874 | `{"source", "type": [], "text"}` — `type` is left empty for now; it is filled in a later classification pass |
| `begin_text.jsonl` | 27,185 (2.5× injections) | `{"source", "text"}` — benign texts |

Rebuild: `python3 -I scripts/rebuild_tasktracker.py RAW && python3 -I scripts/build_dataset.py --raw RAW`.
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
