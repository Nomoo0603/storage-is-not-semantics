# 003: SkyRL step-wise training: the KL loss is a mean over step rows

**Status:** an extension of a known issue, SkyRL#1278. use_kl_loss is not listed there or in
draft PR #1432's guardrails. Not filed.
**Evidence level:** 3. There is a minimal repro on the real worker block, a full-path harness
cell, and file:line.
**Pinned:** SkyRL `22151940`.

## Claim
In step-wise training, every step of an episode is a row. The policy loss is normalised at the
episode or step level through `MinibatchLossNormalization` folded into the advantages, and it
passes every relation in the harness. The KL loss is different:
`kl_loss = sequence_mean_contribution(masked_mean(kl, loss_mask, dim=-1), real_sample_mask)`
(`skyrl/backends/skyrl_train/workers/worker.py:1329-1341`) is always a mean over rows, whatever
`loss_reduction` says, and `num_sequences` counts rows (`utils/loss_normalization.py:26, 34-52, 75-77`).
So an episode's KL weight scales with its step count. Within an episode, a token's KL weight is
1/(step length): short tool-call steps are regularised much harder than long answer steps.

## Objective
- **Episode-weighted (sequence_mean over episodes):** every episode gets equal total KL weight.
- **Token-weighted (token_mean):** every token gets equal KL weight.

The implementation is neither: it is step-weighted. The difference is exact and per-token. At the
default coefficient (0.001) the effect on the total gradient is small: matrix err 1.6e-4 relative
to the largest credit. The relative distortion inside the KL term is O(1).

## Repro
```
.venv/bin/python repro/skyrl_kl_loss_stepwise.py
```
```
SkyRL @ 22151940  skyrl/backends/skyrl_train/workers/worker.py:1329-1341
num_sequences counted by MinibatchLossNormalization: 3 (rows)
KL-gradient weight per token, relative to a token of episode A:
  A         [1.0, 1.0, 1.0, 1.0]
  B step 1  [4.0]
  B step 2  [1.333, 1.333, 1.333]
total KL weight: episode A 4.000, episode B 8.000   (episode-weighted objective: equal)
```
Matrix cells: skyrl / default (use_kl_loss with coef 0.001) and grpo/token_mean+kl (coef 0.05),
R15-R18 `XXX`. The same modes without KL pass.

## Consequence (analytic, not measured)
Take an agent episode with a 20-token tool call and a 500-token answer. A tool-call token gets
500/20 = 25x the KL weight of an answer token. An episode with 10 steps has 10x the total KL
weight of a one-step episode. No learning experiment was run: at the default coefficient the
term is small, and a toy would mostly measure the toy.

## Prior art (skyrl-project/SkyRL)
- **SkyRL#1278** (open): "Feature parity of step-wise training and default (non step-wise)
  training". It lists GSPO, non-token off-policy correction, sequence_mean,
  seq_mean_token_sum_norm and use_kl_in_reward. It does not list use_kl_loss.
- **Draft PR #1432:** guardrails for those, not for use_kl_loss.
- **Searches:** "step-wise kl", "step_wise kl_loss", "kl loss sequence mean",
  "kl_loss normalization". Nothing.
- **Neighbours:** #2873 (DP padding rows in whitening), #2859.

## Draft comment for SkyRL#1278 (draft only; not posted)
> One more item for the step-wise parity list: the KL loss (`use_kl_loss`, on in the default
> config). `worker.py:1329-1341` always reduces it as
> `sequence_mean_contribution(masked_mean(kl, loss_mask, dim=-1), ...)` over rows, so in
> step-wise mode it is a mean over steps. An episode with steps of 1 and 3 tokens gets twice
> the total KL weight of a one-step 4-token episode, and its 1-token step gets 4x the per-token
> weight (CPU repro on the real worker block and `MinibatchLossNormalization.from_batch`:
> per-token weights A [1,1,1,1], B [4], [1.33,1.33,1.33]). A guardrail like #1432's, or
> routing the KL through the same normalisation as the policy loss, would cover it.

## Teach-back
- **Concrete:** see the repro. Episode B's single-token step dominates its KL.
- **Formal:** with R rows in the step and row r of length n_r, the KL gradient weight of a token
  in row r is c/(R n_r). The episode-mean objective gives c/(E |T_e|); the token-mean objective
  gives c/N. They agree only when every episode has one row and all rows have equal length.
- **Skeptic Q:**
  - *"The coefficient is 0.001; who cares?"* At 0.001 it barely moves the gradient. It matters
    for users who raise the KL coefficient (0.05 gives err 4.3e-3 in the matrix) or rely on KL
    to keep tool-call formatting close to the reference. That is a claim about weights, not a
    measured learning effect.
  - *"Isn't this just #1278?"* It is the same class, a sequence-level reduction over step rows,
    but a different term, and one that is on by default. That is why this is drafted as a
    comment, not a new issue.
  - *"Could step weighting be intended?"* Nothing in the docs or comments says so. The
    `MinibatchLossNormalization` docstring talks about trajectories.
- **For you:** derive the KL weight for the case where `loss_reduction=prompt_mean` normalises
  the policy loss per prompt. Then propose the one-line change that makes the KL follow it.
