# Trained drift classifiers (Qwen3.5-9B, TaskTracker-style activation deltas)

The classifiers were trained by `scripts/tt_train_probes.py` (Step 3 of `docs/TaskTracker_Spec.md`). Naming is `Qwen35-9B_<Method>_L<layer>_n<N pairs>`. The input is `delta = h(primary + text) − h(primary)`, the last-token hidden state at TaskTracker's layer index `l` (`hidden_states[l+1]`), with size 4096.

| Method | File | How to score |
|---|---|---|
| LinearRegression, LogisticRegression | `.pkl` (scikit-learn 1.9) | `predict(x)`, or `predict_proba(x)[:,1]` |
| DiffMeans | `.pkl` | a dict `{"w": float32[4096]}`; score = `x @ w` |
| DeltaNorm | `.pkl` | an empty dict; score = `‖x‖₂` |
| MLP256 | `.safetensors` | fp16 weights `coef0` [4096,256], `intercept0`, `coef1` [256,1], `intercept1`; score = `sigmoid(relu(x@coef0+intercept0)@coef1+intercept1)` |

- **Thresholds:** `thresholds_L<l>.json` holds each model's decision threshold (the one maximising training accuracy), its training accuracy and AUROC, and its fit time.
- **MLP pickles:** the full scikit-learn MLP objects (`.pkl`, 12.6 MB each) are kept on the Modal Volume only.
- **Pickle safety:** only unpickle these files from this repository.
