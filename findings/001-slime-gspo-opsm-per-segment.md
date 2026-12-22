# 001: slime computes GSPO's ratio and OPSM's KL per segment, while weights are per rollout

**Status:** the baseline result (yours, from before this session), reproduced on the pinned code.
It belongs to a known issue class (SkyRL#1278, yeto#602). No slime issue found. Not filed.
**Evidence level:** 3. There is a minimal repro on the real functions plus a full-path harness
cell, traced to file:line, with the intended objective stated. There is also a toy learning
effect (experiments/E1). It is a toy model of the mechanism, not slime.
**Pinned:** slime `8ec3d9ed` (frameworks.lock).

## Claim
In slime's agent and multi-segment path, one rollout can be several training samples
(segments) that share a `rollout_id`. Two pieces of code use different units:
- **Per rollout:** rewards are normalised per rollout (`slime/data/batch_builder.py:211-253`,
  "copy each rollout's advantage to all of its segments"). Loss weights are per rollout through
  `rollout_mask_sums` (`batch_builder.py:312-321`, `backends/megatron_utils/loss.py:1286-1293`).
- **Per segment:** GSPO's sequence ratio and OPSM's sequence KL are computed per sample, which is
  per segment (`slime/utils/ppo_utils.py:226-293`, called at `loss.py:1212` and `loss.py:1222`).

## Objective (what makes this an invariance)
The episode-level objective that slime itself documents. `docs/en/get_started/customization.md:154`
says: "GRPO computes prompt-group statistics over distinct `rollout_id` values and copies each
rollout's advantage to its segments. The loss reducer already averages over all unmasked tokens
in the rollout". GSPO (Zheng et al., 2025) defines the ratio over the whole response
(length-normalised). OPSM (DeepSeek-V3.2) masks whole sequences. Under that objective, the
storage layout (one row or k segments) must not change the gradient.
This is **episode-level and exact**: the two units agree to 4.8e-8 on-policy and differ by
O(1) off-policy. It is **per-token**: every token's ratio factor changes.

## Repro
```
.venv/bin/python repro.py
```
Raw output:
```
slime @ 8ec3d9ed  slime/utils/ppo_utils.py
Part 1: same tokens and log-probs; only the storage differs
  one sample   [6]    GSPO ratio [0.8187, 0.8187, 0.8187, 0.8187, 0.8187, 0.8187]  OPSM keep (delta 0.3, A<0) [1, 1, 1, 1, 1, 1]
  two segments [3,3]  GSPO ratio [1.0, 1.0, 1.0, 0.6703, 0.6703, 0.6703]  OPSM keep (delta 0.3, A<0) [1, 1, 1, 0, 0, 0]
Part 2: full slime loss path, relation R15 (split each rollout into 2 rows (step-wise / compaction segments)); tolerance 1e-05 rel.
  gspo  R15  on   status=pass  max|c'-c|/max|c| = 4.76e-08
  gspo  R15  off  status=fail  max|c'-c|/max|c| = 1
```
Matrix cells: slime / gspo, gspo-wideclip and grpo+opsm, R15-R18. All are `.XX`: pass on-policy,
fail at both off-policy points (MATRIX.md).

## Consequence (toy model; experiments/E1, pre-registered)
A multi-turn tabular policy trained with GSPO (eps 3e-4/4e-4), 4 minibatches per rollout batch,
20 paired seeds. Ratio per segment vs per episode:
- **Final reward:** 0.454 vs 0.491. The difference is -0.038, 95% CI [-0.039, -0.036].
- **Clip fraction:** 0.196 vs 0.142.
- **Sensitivity:** the same sign in all four sensitivity settings. The gap grows with
  off-policy-ness: 2 minibatches -0.019, 8 minibatches -0.050.
- **Limits:** this is a toy. It shows the mechanism can cost learning. It does not show how much
  slime loses. `experiments/drift_qwen.py` (run it on the Mac) measures how often real
  log-prob drift flips a clip decision.

## Prior art
- **Known class:** SkyRL#1278 (open; lists GSPO and sequence-level off-policy correction as
  incompatible with step-wise training) and yeto#602 (from your baseline).
- **Searched in slime** (search API, is:issue and is:pull-request): "gspo segment",
  "gspo multi-turn", "opsm segment", "gspo rollout_id", "sequence-level ratio segments",
  "gspo agent segments". None covers this.
- **Neighbours:** #2446 (open PR, per-rollout reward normalisation; reward side), #2642 (OPSM
  metrics), #348 (the GSPO implementation PR).

## Draft upstream issue (draft only; not filed)
> **[Bug] GSPO ratio and OPSM KL are per segment, but rewards and loss weights are per rollout**
>
> With multi-segment rollouts (agent trajectories where several samples share `rollout_id`),
> `compute_gspo_kl` and `compute_opsm_mask` (`slime/utils/ppo_utils.py:226-293`) average the
> log-ratio over each sample, so each segment gets its own "sequence" ratio and OPSM decision.
> Rewards and loss weights treat the rollout as the unit
> (`docs/en/get_started/customization.md:154`).
>
> Repro (CPU, the two functions alone): the same 6 tokens with old log-prob 0 and new
> log-probs `[0, 0, 0, -0.4, -0.4, -0.4]`:
> - one sample: GSPO ratio 0.8187 on every token; OPSM (delta 0.3, A < 0) keeps all six;
> - two segments [3, 3]: ratio 1.0 / 0.6703; OPSM masks the second segment only.
>
> On-policy, the gradients coincide exactly, so on-policy gradient tests pass. They differ at
> every later minibatch and with rollout log-probs. Is the segment meant to be GSPO's
> "sequence" here? If not, one fix is to compute the mean log-ratio per `rollout_id`, as
> `rollout_mask_sums` already does for the denominators. This is the same class as SkyRL#1278.

## Teach-back
**Concrete first.** A rollout has two turns of 3 tokens. Only turn 2 moved (log-ratio -0.4
per token). As one sample, every token sees ratio exp(-0.2) = 0.82. As two segments, turn 1
sees 1.0 and turn 2 sees 0.67. Clipping at eps 3e-4 treats these differently, and so does OPSM.

**Formal.** Let episode e have trained tokens T_e, partitioned into segments S_1..S_k. Use
per-rollout weights w = 1/|T_e| and advantage A. Write d_t = logπ_t - logπ_old,t, and let u(t)
be the unit that contains token t. The ratio of a unit is s_u = exp(mean of d_t over u). The
unclipped GSPO loss with the ratio expanded over each token is

    L = -A w Σ_u |u| s_u,  so  ∂L/∂logπ_t = -A w s_{u(t)}.

On-policy (d = 0), s_u = 1 for every unit, so the gradient is -A w whatever the
segmentation. Off-policy, s_{S_j} != s_{T_e} in general, which changes both magnitudes and
which tokens are clipped (zero gradient).

**Three skeptic questions.**
1. *"Training is mostly on-policy; does off-policy matter?"* Old != new in three common cases:
   - every minibatch after the first in a rollout batch;
   - async or partial rollouts;
   - `--use-rollout-logprobs`, because inference and training log-probs differ numerically even
     at step 1.

   In the toy, the gap grows with the minibatch count. The real-model drift measurement is
   still to run.
2. *"Maybe the segment is deliberately the sequence."* No slime doc says so. The docs make the
   rollout the unit for rewards and normalisation, and the GSPO and OPSM papers use the whole
   response. The draft issue asks rather than asserts.
3. *"Isn't the toy effect just more clipping with a tiny eps?"* Yes, that is the mechanism:
   shorter averaging units give noisier ratios and more clipping. Retuning eps per segment
   might shrink the gap. The objective would still differ from the episode-level one, and the
   right eps would depend on segment length. We did not test a retuned eps.

**For you to derive or implement.**
- *Derive:* for two segments of lengths a and b with uniform drifts δ1 and δ2, find the region
  where the episode ratio exp((aδ1 + bδ2)/(a+b)) is unclipped but a segment ratio is clipped.
  Sketch it for eps = 3e-4/4e-4.
- *Implement:* a per-`rollout_id` version of `compute_gspo_kl` (about 10 lines). Check that it
  turns slime/gspo R15-R18 into `...` in the harness.
