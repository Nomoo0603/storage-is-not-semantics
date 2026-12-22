# What your RL framework's gradient tests can't see

*Draft. Not for publication without review.*

> **Session-2 note: this framing is superseded. Do not publish as is.**
> - The proof below (an on-policy test cannot see the ratio unit) is correct, and the class
>   is real (findings 001-003). It is also known (SkyRL#1278, yeto#602), and polgrad already
>   tests off-policy.
> - The opening premise, "almost always this happens at the point where the current policy
>   equals the old policy", was never measured (LEDGER.md C11).
> - On a benchmark of 8 real, fixed gradient bugs (benchmark/RESULTS.md), **no detection
>   needed an off-policy point** (kill criterion K-D triggered). The axes that mattered were
>   execution layout (grad-accum split, DP split) and the accounting unit (one episode as
>   several rows): 4 of the 6 bugs caught were invisible to a reference check on the
>   canonical batch.
> - A rewrite should lead with that and keep this proof as one section.

Most RL post-training frameworks test their loss the same way: build a batch, compute the
loss, compare the gradient with a reference. Almost always this happens at the point where the
current policy equals the old policy, because that is where the reference is easy to write.

There is a class of bugs that such tests cannot catch. **It is not that they usually miss it;
they provably cannot.**

## A six-token example
One agent rollout, two turns, three tokens each. The trainer stores it as two training samples
(segments), as multi-turn agent pipelines often do when they cannot keep the turns in one token
sequence. The rewards and the loss normaliser correctly treat the rollout as one unit.

GSPO uses a *sequence-level* ratio: the exponential of the average log-ratio between the
current and old policy over the sequence. Suppose the policy moved only on turn 2, by -0.4 per
token.

- Treat the rollout as the sequence, and every token gets ratio exp(-0.2) = 0.82.
- Treat each segment as a sequence, and turn 1 gets 1.00 while turn 2 gets 0.67.

With GSPO's clipping range of about ±4e-4, these are different updates. OPSM, which masks
whole sequences that drifted too far, keeps the rollout in the first case and masks half of it
in the second.

On-policy, both ratios are exactly 1 and the gradients coincide **for every way of cutting the
rollout**. The proof is one line (the derivative of exp(mean) with respect to one log-prob is
the ratio divided by the unit length, and the unit length cancels), so an on-policy test
passes. It is the later minibatches, async rollouts and rollout log-probs, where old ≠ new,
that see the difference.

## Testing what the objective promises, not one gradient
Instead of comparing against a hand-written reference, we asked what the objective *promises*
and tested that promise as a metamorphic relation:

- splitting a rollout into segments must not change the gradient (episode-level objective);
- micro-batching and data parallelism must not change it;
- shifting the rewards must not change a baseline-subtracting estimator;

and so on, 18 relations in total. Each one is checked on the framework's real code (imported
or extracted from source, never retyped) at three points: on-policy and two off-policy.

Across six frameworks (slime, verl, TRL, SkyRL, prime-rl, NeMo RL), a few things stood out.

- **The newest designs pass the core relations.** SkyRL's token-mean and prompt-mean modes,
  prime-rl, and NeMo RL's DP and micro-batch handling keep the gradient fixed under
  micro-batching and DP. SkyRL's and prime-rl's also pass when an episode is split across rows.
  One global normaliser, applied once, works.
- **The failures cluster where sequence-level statistics meet multi-row episodes.**
  - the GSPO ratio and OPSM KL (slime; also miles, at function level);
  - sequence-mean losses and the KL loss in step-wise training (SkyRL; the first already
    tracked upstream in SkyRL#1278).
- **The harness rediscovers known issues on its own:**
  - a phantom-token normaliser and a crash on fully masked rows (slime#2560);
  - a Dr.GRPO divisor that depends on micro-batch width (verl#9130);
  - two documented behaviours (TRL's `bnpo`, NeMo RL's leave-one-out std).

  Others found all of these first. We count them as evidence that the method works, not as
  discoveries.

## Does it matter?
In a toy multi-turn task, computing GSPO's ratio per segment instead of per episode cost 3-8%
of final reward in every pre-registered setting. The loss grew with the number of minibatches
per rollout batch, through more clipping. That is a toy. The real-model measurement (how often
real drift flips a clip decision) is next.

## What to do in your own framework
1. Run your gradient tests off-policy as well: perturb the current log-probs by a fixed
   per-token amount.
2. Write down the unit of your objective (token, sequence, episode, prompt) and test that
   splitting, padding, micro-batching and sharding leave it alone.
3. When you add a feature that turns one episode into several rows, list every quantity that
   is a mean over a sequence. Those are the ones that change.

*Credits: SkyRL#1278 and yeto#602 describe this class first; slime#2560 and verl#9130 are the
reports we rediscovered.*
