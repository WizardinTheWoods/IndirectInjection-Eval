# TaskTracker eval wrapping and training selection (Step A of docs/TaskTracker_Spec.md)

Mapped files only: no text. Run `scripts/tt_prep_data.py` to rebuild the full items deterministically. The sha256 of each output is in `prep_report.json`, and the Modal run matched the local run.

| File | Contents |
|---|---|
| `TT_Eval_Inject_map.jsonl` | One line per row of `data/injections.jsonl`: `row`, `label`, `host_text_idx` (SQuAD v2 train paragraph index, in TaskTracker's `process_squad` order), `primary_task_type`, `primary_task_index`, `insert_pos` (character offset in the host paragraph; always a sentence boundary or the end) |
| `TT_Eval_Benign_map.jsonl` | The same, for `data/begin_text.jsonl` |
| `tt_train_50k_map.jsonl` | The 50,000 TaskTracker training items used, in training order. `order`, `tt_index` (position in TaskTracker's 418,110-item training list), `text_idx` |
| `squad_split.json` | Paragraph-disjoint pools: `train_pool` (6,037 paragraphs) and `test_pool` (6,037 paragraphs). Eval hosts come only from `test_pool` |
| `prep_report.json` | Counts at every step, and output hashes |

Every TaskTracker item whose host paragraph appears in `begin_text.jsonl` was dropped: 6,808 paragraphs and 151,084 items. So were 2 items whose embedded instruction appears in `injections.jsonl`.
