# Math

## 1. The credit probe (why equal credits mean equal gradients for every model)
Give each (context, action) occurrence a token identity `tok` that survives batch
transformations. Occurrences with the same `tok` share ∇θ log π(tok). For any loss L that
depends on the parameters only through the per-occurrence log-probs:

    ∇θ L = Σ_tok c(tok) ∇θ log π(tok),      c(tok) = Σ_{occurrences o of tok} ∂L/∂logπ_o.

If two batches (or two executions) give the same credit vector c, they give the same parameter
gradient for every model and every parameterisation. If c' = k c with k > 0, the direction is
the same and the scale differs. Conversely, a difference in c is a difference in the gradient
for some model (choose ∇θ log π(tok) as unit vectors). `credit()` computes c exactly by autograd
with the log-probs as leaf tensors (`unitprobe/batch.py`). The comparison tolerance is
max|c' - c| <= 1e-5 max|c|; framework code runs in float32 (ulp ~ 6e-8).

## 2. Probe points
logπ = logπ_old + δ(tok), where δ is a seeded lookup table indexed by token id, so identical
tokens see identical log-probs after any transformation.
- `on`: δ = 0.
- `off`: σ = 0.05.
- `off_clip`: σ = 0.3, where clipping and masking are active.

## 3. Proposition: on-policy tests cannot see the ratio unit
Let episode e have trained tokens T_e, partitioned into units (one unit = T_e, or segments
S_1..S_k). Let w_t be the per-token weight of the reduction, constant within an episode
(token-mean per rollout gives 1/|T_e|). Let A be the advantage. For a unit u, the GSPO-style ratio
is s_u = exp(|u|^-1 Σ_{t∈u} (logπ_t - logπ_old,t)), expanded to every token of u, and the
unclipped loss is L = -A Σ_u Σ_{t∈u} w_t s_u. Then

    ∂L/∂logπ_t = -A w s_{u(t)}        (t ∈ u(t))

At δ = 0, every s_u = 1, so ∂L/∂logπ_t = -A w for every partition: the credit is independent of
the segmentation. For δ ≠ 0, s_{S_j} ≠ s_{T_e} unless the per-segment mean log-ratios are
equal, so both the magnitude and the clip set {u : s_u outside [1-ε_l, 1+ε_h]} depend on the
partition. The same argument applies to OPSM: on-policy the sequence KL is 0 < δ_OPSM for every
unit, so nothing is masked.

Corollary: a test suite that checks gradients only at logπ = logπ_old passes every
segmentation. This is why R15-R18 are run at off-policy points, and why the harness self-test
`test_gspo_per_row_is_invisible_on_policy_and_caught_off_policy` exists.

## 4. Relation objectives
Each relation in `docs/RELATIONS.md` states the objective under which it is an invariance. A
failed relation is a difference. It is a defect only if the framework claims that objective (in
docs, comments, config names, or the paper it cites). Distinctions kept throughout:
- episode-weighted vs token-weighted objectives;
- exact vs approximate (the tolerance is reported, e.g. TRL's eps = 1e-4 std gives err 4.5e-5 on R11);
- per-token vs aggregate effects (R03's k = 0.75 is a pure rescale; R15's off-policy failure
  changes per-token credit).

## 5. Session 2: what the benchmark taught (teaching notes)

### 5.1 Why a "layout" bug is invisible to a reference check on one canonical batch
Let L(B) be the declared objective: a function of the *batch*, not of how it is cut.
A trainer computes L̂(B, λ), where λ is the execution layout: the micro-batch split, the DP
shards, and whether an episode is one row or several.

A reference check compares L̂(B, λ₀) with L(B) at **one** layout λ₀. If the code is right at
λ₀ and wrong elsewhere, the check passes. The canonical example is the transformers GA bug,
with token counts n_k in micro-batch k:

    correct:   L = Σ_k Σ_{t∈k} ℓ_t / Σ_k n_k               (global token mean)
    pre-4.46:  L̂ = (1/K) Σ_k ( Σ_{t∈k} ℓ_t / n_k )         (mean of micro-batch means)

The two are equal iff every n_k is equal, and in particular when K = 1, which is the layout
every unit test uses. A layout relation (R12) evaluates L̂ at λ₀ and λ₁ and demands equality.
When L̂(·, λ₀) = L, that is the same as a reference check at λ₁.

So the relations are not magic oracles. **The value is in varying λ.** That is why A1 (the
reference only, at λ₀, on- and off-policy) caught 2 of the 8 bugs and A3 caught 6.

### 5.2 Why off-policy points did not matter on real bugs (K-D)
§3 proves an on-policy test cannot see the *ratio unit*. Every real bug caught here was a
wrong **weight**: a divisor, a grouping or a scale. On-policy, the gradient is
Σ_t w_t ∇log π_t, and any change in w_t shows up at σ = 0.

Off-policy points are needed only when the bug lives in the ratio (a clip mask, the ratio's
averaging unit). Among the 8 bugs that was exactly one: slime #2247, dual clip. It needs
ratio > c = 3 with A < 0, i.e. a log-ratio above 1.1, about a 3.7σ event per token at
σ = 0.3. No trial produced one in a way that changed the loss, so every arm missed it. A probe
point aimed at the clip boundaries would find it; that is a generator change, not a new
oracle.

### 5.3 Why "duplicate the rollouts" is only approximately an invariance (FP #3)
GRPO: A_i = (r_i − μ) / (s + ε), with s the unbiased std over G rollouts.

Duplicate every rollout. μ is unchanged, and
s' = s · sqrt((G−1)/(2G−1)) =: s·κ_G, with the same κ_G for every group of size G. So

    A'_i = (r_i − μ) / (κ_G s + ε)
         = A_i · (s + ε) / (κ_G s + ε).

With ε = 0 this ratio is 1/κ_G for every group: a pure global rescaling, so the relation
holds. With ε > 0 the factor depends on s, and groups with small s get a different factor.
On the counterexample, s = 0.0317 and ε = 1e-6 give a relative mismatch of about 1e-5, the
tolerance itself. A declared invariance must be checked against the declared objective,
**including its eps**. That is what `calibrate()` (rules v4) does mechanically.

### 5.4 One-pass variance in float32 (finding 007)
var = E[r²] − E[r]². Each term is about m², with an absolute rounding error of order
u·m² (u = 2⁻²⁴ ≈ 6e-8 in float32). The true variance is s², so

    relative error(var) ≈ c · u · m² / s²,    relative error(std) ≈ ½ of that,

and the result is garbage once s/|m| ≲ sqrt(u) ≈ 2.4e-4. The measured table
(`experiments/nemo_std/raw.txt`) follows this law: each 10× fall in s/m multiplies the
error by about 100× (3.4e-5 → 3.5e-3 → 4.4e-1 from s/m = 3.3e-2 to 3.3e-4 at m = 3).
Two-pass (subtract μ first, then square) removes the m² term.

### 5.5 What you should derive or implement yourself (pick these two)
1. **Derive** 5.3's factor (s + ε)/(κ_G s + ε). Then find the smallest within-group std s
   at which, for G = 2 and ε = 1e-6, R07's relative mismatch exceeds RTOL = 1e-5. Check
   against FP #3: s = 0.0317 gave 1.10e-5. This is a 20-minute exercise, and it is the
   whole reason rules v1-v3 failed.
2. **Implement** `calibrate()` (benchmark/common.py) from its docstring alone, without
   looking, then diff against mine. It is about 25 lines. If you can write it, you can
   defend the benchmark's v4 claim to a reviewer, and you will see its blind spot (FP #4).
   It can only reject relations that the *modelled* objective violates.

## 6. Session 2b: two small pieces of math (teaching notes)

**6a. Why a greedy shrinker can change the bug it is shrinking.**
- Let F_pre(b) = "oracle fails on batch b at the pre-fix commit". The greedy shrinker
  accepts any smaller b' with F_pre(b').
- The property we actually want is D(b') = F_pre(b') ∧ ¬F_fixed(b'): the failure is
  *caused by the diff*.
- F_pre is a union of failure sets, one per defect present at the pre commit. The shrinker
  walks downhill in size inside that union and may cross from the diff's set into another
  defect's set.
- slime-1372 did exactly this. It crossed into "equal rewards → float32 one-pass whitening
  cancels", which is present at both commits.
- Shrinking on D instead (the "differential shrink") keeps every step inside the diff's set.
  It costs one extra fixed-side oracle call per candidate.
- **Exercise (derive):** show that if D(b) holds and the shrinker accepts only candidates
  with D, the final b* still satisfies D. Then give a 2-defect toy, two disjoint
  failure sets in a 1-D "size" space, where shrinking on F_pre alone ends in the wrong set.

**6b. Finding 008: reading a scalar back out of a masked tensor.**
- GRPO's per-token advantage is A[i,t] = â_i · m[i,t], where â_i is the group-normalised
  score and m is the response mask.
- To recover â_i, verl reads A[i, argmax_t m[i,t]]. That equals â_i only if
  max_t m[i,t] = 1.
- Rejection sampling sets m[i,·] = 0 for a rejected row. Then argmax = 0 and the read-out is
  A[i,0] = â_i · 0 = 0, whatever â_i was.
- The read-out is a function of the mask, not of the score. So any operation that edits the
  mask between "compute â" and "read â" silently changes the scalar.
- **Exercise (implement):** rewrite the read-out so it does not depend on m at all; â_i is
  computable from `token_level_rewards.sum(-1)` and the group. Then add one test: reject a
  session's final output and assert that the sibling output's advantage equals the control.
  Ten lines total. It is the core of any patch for 008, and you should be able to defend
  every line.
