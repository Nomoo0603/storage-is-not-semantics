# Experiment results

Everything that was run is listed here, nulls included. Raw outputs are in `results/*.txt` and
per-seed data in `results/*.json`. The analysis plan was written and committed before the full
runs: `PREREGISTRATION.md`, commit 9895840.

![E1](e1.png)

## E1: GSPO ratio per episode (intended) vs per segment (slime and miles behaviour), toy model
`toy_gspo_segments.py`. Tabular multi-turn policy: P=8 prompts x G=8, K ~ U{1..4} turns of 4
tokens, V=6. GSPO with eps 3e-4/4e-4, Adam. Seeds are paired: same targets and same rollout
seed in both arms.

| setting | seeds | final reward, episode | final reward, segment | diff (seg - ep), 95% t CI | clip frac ep -> seg |
|---|---|---|---|---|---|
| **primary** lr 0.002, 4 minibatches | 20 | 0.4913 | 0.4537 | **-0.0376 [-0.0393, -0.0360]** | 0.142 -> 0.196 |
| lr 0.001 | 10 | 0.3232 | 0.3122 | -0.0110 [-0.0127, -0.0094] | 0.042 -> 0.088 |
| lr 0.005 | 10 | 0.8234 | 0.7569 | -0.0664 [-0.0686, -0.0642] | 0.281 -> 0.307 |
| 2 minibatches | 10 | 0.4003 | 0.3812 | -0.0191 [-0.0200, -0.0181] | 0.038 -> 0.086 |
| 8 minibatches | 10 | 0.6065 | 0.5570 | -0.0495 [-0.0520, -0.0471] | 0.252 -> 0.290 |
| *exploratory, not pre-registered:* per-token ratio, primary setting | 10 | 0.4917 | token 0.3481 | token - ep: -0.1436 [-0.1469, -0.1403] | 0.142 -> 0.249 |

The bootstrap CIs agree with the t CIs (see the .txt files). AUC, the mean reward over all
iterations, has the same sign in every setting.

**Reading.**
- **Direction.** In this toy, computing the sequence ratio per segment costs learning in every
  setting. The relative loss in final reward ranges from 3% (lr 0.001) to 8% (lr 0.005, 8
  minibatches).
- **Mechanism.** The cost grows with off-policy-ness (more minibatches per rollout batch) and
  with step size. The clip fraction rises when the averaging unit shrinks, and the exploratory
  per-token arm continues the same ordering (episode > segment > token).
- **Interval widths.** The CIs are narrow because the arms share all randomness up to the
  first differing update. The between-seed spread of each arm is much larger than the spread of
  the paired differences.

**What this does not show.**
- Anything about slime's or miles's real training: the policy is tabular and the task is a
  toy.
- Whether a per-segment eps retune would close the gap. That was not run.
- On-policy training. With one minibatch the arms are identical by construction (theorem in
  findings/001).

## E2: real-model drift (Qwen2.5-0.5B-class, outside this container): NOT RUN HERE
`drift_qwen.py` measures, for real log-prob drift, how often the per-segment and per-episode
units disagree on GSPO clipping or OPSM masking. Drift comes from (a) bf16/fp16 rollout vs fp32
trainer and (b) one Adam step at lr 1e-6. This container cannot reach huggingface.co, so the
script was only self-tested on a random-weight tiny Qwen2 (`--tiny-random`), and those numbers
mean nothing. To run it on the Mac:

    pip install torch transformers
    python experiments/drift_qwen.py --model Qwen/Qwen2.5-0.5B-Instruct --episodes 64 --turns 3

## H9: slime trailing-rollout drop (code reading plus a real-function repro)
See findings/006. Length bias: not supported. The dropped rollouts are the highest dataset
indices.

## Correction (2026-12-17): E1's gap does not survive fair calibration
E3 (`experiments/e3_calibration/`, preregistered) tunes lr and ε per arm with equal budget
and evaluates on 30 new paired seeds. Tuned segment GSPO and tuned episode GSPO differ by
−0.0006 [−0.0016, +0.0004] in final reward and −0.0038 [−0.0048, −0.0029] in AUC.
- E1's −0.0376 came from a learning rate tuned only on the episode arm, combined with a fixed ε.
- Matching the clip rate alone closes about 88% of the gap.
- In this toy, clipping never helps, so the toy cannot say whether the ratio unit matters
  where trust regions matter. See EXPERIMENTS.md, E3.

**E1 should not be cited as evidence that segment storage harms learning.**
