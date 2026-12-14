# Statistical analysis outputs

Produced by `scripts/analysis/build_rows.py` and `scripts/analysis/run_analysis.py` from the per-row results already in this repo. No text is stored here.

- `fig/`: 28 charts, explained one by one in `docs/Analysis_Report.md`.
- `tables/`: the numbers behind each chart, as CSV. File names match the figure numbers.
- `summary.json`: the figures quoted in the report.

Per-row scores in the input maps are rounded to 6 decimals, which ties the most confident scores at 1.0. See section 1 of the report.
-Ethan's note, a later Claude instance flagged this rounding as a source of error for detectors at low false positive rates, 
