# verl PR #9130: the minimal Dr.GRPO case, run (prior-art check, not a finding of ours)

**What was checked.** NOVELTY #20 cited PR #9130's minimal case without running it. Here it
is run through verl's own `ppo_loss` at three commits. The case uses the PR's own test
helper. Nothing was filed or posted.

**Intended objective.** Dr.GRPO (`seq-mean-token-sum-norm`) divides by a *constant*.
verl's `agg_loss` docstring at the pin says: "Set this to a constant value to ensure
consistent normalization throughout training." With `loss_scale_factor=None` it divides by
`loss_mask.shape[-1]` instead, the padded width of the *micro-batch*. The PR description
says that this width "can vary across splits".

**Commits.**

| commit | role |
|---|---|
| `16b9826e7b` | merge base of the PR |
| `1edc46a4` | PR head, 2026-12-10 |
| `6e278ed7` | our `frameworks.lock` pin |

**Command** (per worktree):
```bash
PYTHONPATH=<verl worktree> .venv/bin/python experiments/verl9130_check/check.py <verl worktree> <PR worktree>/tests/workers/utils/test_drgrpo_scale_on_cpu.py
```

**Result** (raw: `raw.txt` for base and PR head, `raw_pinned.txt` for the pin). Lengths 2 and 8,
A = 1, on-policy, global batch 2. The value shown is sample 0's gradient per response token:

| commit | horizon given | one micro-batch [2, 8] | split [2] \| [8] |
|---|---|---|---|
| merge base | no | −0.0625 | **−0.25** |
| merge base | 8 (ignored) | −0.0625 | **−0.25** |
| pin 6e278ed7 | no / 8 | −0.0625 | **−0.25** |
| PR head | no (falls back, warns once) | −0.0625 | **−0.25** |
| PR head | 8 | −0.0625 | −0.0625 |

- These match −1/(padded width × global batch): −1/(8·2) and −1/(2·2). Sample 1's gradient
  is −0.0625 in every row. The total loss is −0.625 for the whole batch and −1.0 when
  split, except in the last row.
- **This is exact and per token.** Splitting the micro-batch multiplies the gradient of a
  short sample by 4 relative to the long one. That is a reweighting across samples, not a
  global rescale.

**The PR's own tests** (`tests/workers/utils/test_drgrpo_scale_on_cpu.py`, 25 tests):
- PR head: `25 passed` (`pytest_pr_head.txt`).
- Merge base, with the test file copied in: `13 failed, 12 passed`
  (`pytest_base_failures.txt`).
  - 8 failures are `AttributeError`s. Their tests monkeypatch a module flag
    (`_warned_missing_rollout_response_length`) that only the PR adds.
  - The other 5 are assertion failures: micro-batch invariance (actor, critic), horizon
    use (actor, critic), and the distillation loss.
  - This matches the PR's statement that 5 of the new tests fail on main.

**Relevance here.** This is a micro-batch-layout dependence of class (i), a structural
per-row weight (THEORY §0). It is already known and already fixed upstream (open PR), so it
is **not** claimed as ours.
