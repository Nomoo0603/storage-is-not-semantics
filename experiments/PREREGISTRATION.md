# Toy learning experiments: analysis plan (written before the full runs)

## E1 `toy_gspo_segments.py`: GSPO ratio per episode vs per segment
Written 2026-12-14, before any run with more than 3 seeds.  The smoke runs before this note:
3 seeds x 20 iters at lr 0.05 (diff -0.012 final reward; not used for any decision), then
learning-rate calibration on the **episode arm only** (no arm comparison was looked at).

- **lr rule** (fixed before calibration finished): the largest lr in {0.05, 0.02, 0.01, 0.005,
  0.002, 0.001} whose episode-arm clip fraction is at most 0.2 (2 seeds, 20 iters).  The GSPO
  paper reports clip fractions far above GRPO's, around 0.15 (from memory; check the paper's
  clipping-fraction figure before quoting).  Calibration: 0.05 -> 0.454, 0.02 -> 0.413,
  0.01 -> 0.370, 0.005 -> 0.289, **0.002 -> 0.131**, 0.001 -> 0.040.  Primary lr = 0.002.
- **Primary run**: 20 seeds (paired: same targets, same rollout RNG seed per arm), 600 iters,
  4 minibatches per rollout batch, P=8 prompts x G=8, K ~ U{1..4} turns of L=4 tokens, V=6.
- **Primary outcome**: final reward (mean of last 10 iters' rollout batches), paired difference
  segment - episode, 95% t interval (and bootstrap), d_z.
- **Secondary**: AUC (mean reward over all iters); clip fraction (mechanism check).
- **Sensitivity** (10 seeds each, reported whatever they show): lr 0.001 and 0.005;
  minibatches 2 and 8 at lr 0.002.
- A null (CI containing 0) is reported as a null.  No other settings will be tried and then
  hidden; anything run is listed in RESULTS.md.
