# tools/unit_audit.py: a log-only storage-unit audit for GSPO

**The question it answers:** on one batch from *your* run, does storing an episode as several
rows change GSPO's clip decisions and per-token credits, compared with the episode-level
objective?
- It needs no model, no GPU and no backward pass through a network.
- It is the cheap substitute for the training experiment in DEFENSE.md §2.

```bash
.venv/bin/python tools/unit_audit.py batch.npz --json audit.json
```

**Input.** Flat per-token arrays over response tokens only:
- `log_prob`, `old_log_prob`, and optionally `rollout_log_prob` (select it with `--old rollout`);
- `episode` and `row` ids;
- `advantage` per token, or `episode_advantage` per episode.

A storage row must not span episodes; the tool checks this. `--e4` reads this project's E4
array files directly.

**Output, for the row unit vs the episode unit:**
- the zeroed (clip-active) fraction, token-weighted and episode-weighted;
- the clip-decision mismatch fraction, over all tokens and over tokens with A ≠ 0;
- the share of episodes with at least one mismatching token;
- the credit-space gap D_c = ‖c_row − c_ep‖/‖c_ep‖ and the cosine between the two;
- quantiles of |m_row − m_episode| and of |δ|.

**What it is checked against:** `tools/test_unit_audit.py`, 27 tests, raw output in
`tools/test_output.txt`.
- The credits equal verl 6e278ed7's own `compute_policy_loss_gspo` within 1e-12 (float64,
  token-mean, 20 random batches).
  - Row unit: compared with verl's default path.
  - Episode unit: compared with the patched `episode_log_ratio` path.
- A guard test checks that those batches contain clip mismatches.
- The 3-token counterexample gives the analytic credits of `minimal_repro.py`.
- With one row per episode, or on-policy (δ = 0), mismatch and D_c are exactly 0.
- Results do not depend on token order.

**Limits:**
- Only token-mean aggregation is modelled. Under `seq-mean-*` modes each row is weighted as
  a sequence, which is a second storage dependence that this tool does not measure.
- Sequence-level rollout IS/RS weights are not modelled.
- D_c is a credit-space quantity. How much the *parameter* gradient changes depends on the
  model's Jacobian, which is what E4 measures.
- **No capture hook is provided for any framework.** At the pinned commit, verl's
  `rollout_data_dir` dump does not include log-probs (`verl/trainer/ppo/v1/trainer_base.py:1390`,
  fields: uid, prompts, responses, rm_scores, reward_model). The arrays have to be saved at
  the policy-loss call, together with the row → episode map. How to obtain that map is
  framework-specific, and we have not built it.
