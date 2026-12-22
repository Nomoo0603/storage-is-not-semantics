# 008: verl V1, multi-output sessions with GRPO: rejection-sampling a session's *final* output silently zeroes the policy-gradient credit of the session's other outputs

**Status (corrected 2026-12-17): publicly identified upstream before this write-up. A fix is
open, not merged. This is a rediscovery, not a new finding.**

Timeline, from primary sources (GitHub REST API fields and local `git log` of the PR
commits; transcribed in `raw_coderabbit_timeline.txt` (in this folder)):

| when (UTC) | what | source |
|---|---|---|
| 2026-12-15T01:47:24Z | verl PR #8754 head becomes `87f3499d` (authored 2026-11-26, committer date of the rebased push 2026-12-15T09:47:24+08:00) | `git log` of the fetched PR ref |
| **2026-12-15T02:05:39Z** | **An automated reviewer, `coderabbitai[bot]`, posts an inline review comment on #8754 at `87f3499d`, `verl/trainer/ppo/v1/utils.py` (original line 243), headed "Session scores are read through the rejection mask". It states that sequence-level rollout RS can mask a final turn, "the session score is read as zero, and the accepted earlier turns of that session receive zero advantage", with a worked example.** | review comment id 4923190037, review 6343077179 |
| 2026-12-15T16:34:19Z | This write-up (commit `2776acf`), from targeted code reading at verl main `91b5caeb`, also reproduced at the #8754 head `87f3499d`, the head the comment was posted on | `git log` of this file |
| 2026-12-16T02:30:00Z | PR author's commit `0d0c17b1` (author and committer date) adds the fix and the RLOO regression test; the comment body ends "Addressed in commit 0d0c17b" (comment `updated_at` 2026-12-16T02:12:11Z) | `git log`; comment fields |

Four separate things, kept separate:
1. **Prior public identification: upstream, not us.** The defect, the trigger (sequence-level
   RS on a final turn) and the effect on a session's earlier turns were stated publicly about
   14.5 hours before our write-up, on the exact PR head we tested.
2. **Our rediscovery: independent, but second.** We did not see that comment. Our
   2026-12-15 prior-art search covered issues and PR titles and bodies, and we did not read
   #8754's inline review threads. The original version of this file called upstream's fix an
   independent finding "within a day" of ours. That was wrong about the order: the public
   identification came first.
3. **What we add.**
   - A GRPO measurement with verl's real functions and real PPO loss. The comment gives a
     worked advantage example, not a gradient.
   - A check that our reproducer passes on `0d0c17b1`.
   - A check that the defect is live at main and at the four open PR heads that rework the
     same function.
   This is corroboration of a known, open issue.
4. **Upstream correction:** `0d0c17b1` (open PR #8754, not merged).

**How it was found, by us:** targeted, agent-assisted code reading of the V1 trainer's step
order (below). **It was not found by the automated UnitProbe harness.** The harness's
accounting relations were not run against verl's V1 trainer path and would not have reached
this interaction without a hand-written glue.

Other status facts:
- Our reproducer **passes on `0d0c17b1`** (`raw_pr8754_fix.txt`, section "Update" below).
- The bug is still live at verl main (`91b5caeb`, re-checked 2026-12-16T15:57Z).
- We contacted nobody and filed nothing. **Do not file an issue:** it is known and a fix is
  open.

Original status (2026-12-15): draft, not filed, nobody contacted. A live interaction at verl
HEAD and in all four open PRs that rework the same function. No upstream report was found
then (prior art below).
**Evidence level:** 2. verl's real functions, called in the trainer's order at the pinned
commit, on CPU. The gradient is measured with verl's real PPO loss.
**Training impact: not established.** How often a final output gets rejected in a real run
is unmeasured.
**Pinned:** verl `91b5caeb49f31fb8812c570b172879af8a19a403` (main, 2026-12-15).
It also reproduces at the `frameworks.lock` pin `6e278ed7` (`raw_pinned.txt`). The five
files involved are byte-identical between the two commits (`git diff --stat` is empty):
v1/utils.py, rollout_corr_helper.py, core_algos.py, trainer_utils.py and
v1/trainer_base.py.
**How it was found:**
- The live-bug hunt on verl's multi-trajectory path (history/NEXT.md item 4).
- I read the V1 trainer's step order and asked the accounting-unit question from finding 001:
  "what is the unit of this operation: a row (an output) or a session (an episode)?"
- Rejection sampling works per row; the advantage works per session. The handoff between
  them goes through `response_mask`.

## Objective (stated first)
Two documented behaviours meet here.
1. **Multi-trajectory GRPO** (`verl/trainer/ppo/v1/utils.py:150-218`, docstring). Each
   session's final output determines the advantage. "The result is broadcast to the other
   outputs in the same session."
2. **Rollout rejection sampling** (`docs/algo/rollout_corr.md:117-120`). It "modifies
   response_mask to exclude rejected samples from training". At sequence level
   (`seq_*` options), the unit is the row.

Neither document says that rejecting one output should change the advantage of a different,
non-rejected output.

- **Reading (a), per-output rejection:** this is what the code and docs say. A non-rejected
  output keeps its session's advantage. The bug is then the "final rejected" case below.
- **Reading (b), per-session rejection:** an off-distribution output invalidates the whole
  session. Then the "earlier rejected" case is wrong instead, and "final rejected" is only
  half right: the earlier output's tokens stay in the loss denominator and still receive KL
  and entropy terms.

**Under either reading, the current behaviour is inconsistent.** Whether the rest of a
session trains depends on *which* of its outputs was rejected.

## Claim
In the V1 trainer, `_compute_advantage` runs rollout correction (step 2,
`trainer_base.py:1806-1811`) before the advantage (step 3, `trainer_base.py:1814-1823`).
Rejection sampling writes the rejected row's `response_mask` to all zeros
(`rollout_corr_helper.py:411`, written back at `:1108`).

`compute_advantage_for_multi_trajectories` then does this:
1. It computes GRPO on the final rows. GRPO's per-token advantage is
   `score * response_mask` (`core_algos.py:329`), so it is 0 at every position of a rejected
   final row.
2. It reads each final row's scalar advantage at `response_mask.argmax(dim=1)`
   (`utils.py:210-211`). For an all-zero row, argmax is 0, and the value read there is 0.
3. It broadcasts that 0 to every output of the session (`utils.py:214-217`).

**Result:** when sequence-level RS rejects a session's final output, every *other* output of
that session gets advantage 0, so zero policy-gradient credit. Those outputs still have live
tokens, so they still count in the `token-mean` denominator. When RS rejects an *earlier*
output instead, the final output keeps its advantage.

**Exact, not approximate:**
- The affected credit is exactly 0, not reduced.
- The control advantage is +0.866024. The tolerance does not matter here; these are equal
  to the printed digits.

**Unit of effect:** the effect is per output (row), and every token of the affected rows is
hit. The group statistics still include the rejected session's reward, so the *other*
sessions' advantages are unchanged (+/−0.866024 in all three cases).

## Command and raw output
```
cd /home/user/unitprobe
.venv/bin/python experiments/verl_multitraj_rs/repro.py /home/user/fw_hist/verl@91b5caeb4   # main @91b5caeb
.venv/bin/python experiments/verl_multitraj_rs/repro.py                                     # frameworks.lock pin @6e278ed7
```
Full output: `experiments/verl_multitraj_rs/raw.txt`.

**Setup:** 1 prompt, 4 sessions × 2 outputs (index 0 = earlier, index 1 = final), final
rewards [1, 0, 1, 0]. `rollout_rs="seq_mean_k3"`, threshold 0.1. One chosen output gets
`rollout_log_probs = old_log_probs − 2`.

Excerpt (verbatim):
```
# verl 91b5caeb49f31fb8812c570b172879af8a19a403  torch 2.15.0+cu132
...
# session 0, the output that was NOT rejected:
   control           p0_0_0 adv = +0.866024, p0_0_1 adv = +0.866024
   final rejected    p0_0_0 adv = +0.000000   (earlier output, still live)
   earlier rejected  p0_0_1 adv = +0.866024   (final output, still live)
...
== credit final_rejected: sum of dL/dlogpi over live tokens per output
   p0_0_0   live=4  sum_credit=+0.000000e+00
   p0_0_1   live=0  sum_credit=+0.000000e+00
```
The gradient comes from verl's `compute_policy_loss_vanilla`:
- `token-mean`, on-policy point (log_prob = old_log_prob), float64;
- `batch_num_tokens` = live tokens after RS.

In the control, `p0_0_0` gets `sum_credit = -9.622488e-02` over its 4 tokens.

**The same output at every open PR that rewrote this function, at their heads on 2026-12-15**
(#8754 has since added a fix; see Update):
(`experiments/verl_multitraj_rs/raw_open_prs.txt`):
- #8742 (`fc5228c3`), #8754 (`87f3499d`), #8882 (`8775caf1`), #8984 (`bb27c9db`);
- each run is the same script with the PR worktree as its argument;
- none of them change the argmax read-out.

**Environment:**
- CPU, torch 2.15.0.
- verl imports needed ray 2.61.0, datasets 5.2.0, peft 0.22.0 and torchdata 0.11.0, plus
  cachetools, aiohttp, fastapi and uvicorn, installed into `.venv`.
- `transfer_queue` is loud-stubbed: it is imported, never called.

## What is not claimed
- **Reachability is shown only by reading the code.** No GPU run was done here. The
  combination needed is:
  - the V1 trainer;
  - an agent loop that emits more than one output per session;
  - `adv_estimator=grpo`;
  - rollout correction in decoupled mode (`bypass_mode: false`, the default) with
    `rollout_rs` set;
  - `rollout_log_probs` present.
- The docs restrict only *score centering* to single-turn agent loops
  (`docs/algo/rollout_corr.md:315, 706`). I found no restriction for RS.
- No claim about frequency: it depends on how often the final output trips the RS threshold.
  verl #8020 reports that the Geo-RS / Seq-MIS presets reject every sequence under top-p/top-k
  truncation. With multiple outputs per session, that would zero every session.
- No claim about training curves.
- Token-level RS (`token_k*`) triggers this only if it rejects *every* token of a final
  output. If the first live token survives, argmax finds it and the read-out is correct.

## Prior art (closest first)
- **verl #8754, CodeRabbit review comment 4923190037 (2026-12-15T02:05:39Z, before this
  finding was written), and the fix commit `0d0c17b1` (2026-12-16; open PR).** The comment is
  the first public identification that we know of (timeline above).
  - Title: "fix: preserve Pass@k config fallback and unmasked session scores".
  - It sets `final_data.batch["response_mask"]` to all ones before the estimator, so a
    fully masked final turn no longer yields a zero session score.
  - The code comment names our exact trigger: "a final turn that rollout rejection fully
    masked would yield a zero session score ... accepted earlier turns of that session get
    zero advantage".
  - Its new test is the RLOO analogue of our GRPO case.
  - **This makes the finding a rediscovery, not a new report.** The fix commit postdates our
    write-up, but the review comment that identified the defect predates it, and it was posted
    on the very head we tested (`87f3499d`).
- **Jackie2049/verl#7** (a fork PR, not upstream, open, 2026-07-14), "guard response_mask
  argmax in multi-trajectory GRPO".
  - It notices the same `argmax` on all-zero rows. It calls the value read there "garbage"
    and returns 0.0 for empty rows.
  - For GRPO that is the value the current code already produces, so the effect here is
    unchanged.
  - It does not mention rollout correction or sibling outputs.
  - **The mechanism is known in a fork. The trigger (RS in the V1 trainer) and the effect on
    a session's other outputs are not described there.**
- **verl #8741/#8742/#8754/#8882** (open): multi-trajectory reduction for non-GRPO
  estimators and `norm_adv_by_std_in_grpo`. Same function, different defect. Their heads
  reproduce this one (above).
- **verl #8984** (open): reward KL summed across linear GRPO session segments.
  - It uses a "move the cut" test, the gradient's relative L2 change, which is the same
    idea as our accounting relations R15-R18.
  - It is close prior art for the *method*; see LEDGER.md.
- **verl #8637** (open): minibatch-invariance and rejected-token isolation tests for the
  policy losses. It covers rejected tokens *inside* the loss, not across a session's
  advantage broadcast.
- **verl #8020** (open): Geo-RS / Seq-MIS reject every sequence under truncated sampling.
- Searches done (GitHub REST `search/issues`, issues and PRs):
  - "repo:verl-project/verl" with each of: "rollout_rs session", "rejection sampling
    multi-turn", "rollout correction multi-trajectory", "final output rejected",
    "compute_advantage_for_multi_trajectories", "argmax response_mask";
  - "guard response_mask argmax multi-trajectory".

  Raw result lists are in benchmark/LOG.md entry 22.

## Strongest counterargument
- "Dropping a session whose final, reward-bearing output is off-distribution is reasonable.
  Its reward came from a sample the trainer will not train on."
- That is a defensible *design*, but it is not the implemented one:
  - the earlier outputs stay in the denominator and keep their KL/entropy terms;
  - the session's reward still enters the group mean and std;
  - the symmetric case (an earlier output rejected) keeps the session training.
- If maintainers choose reading (b), the fix is to mask the whole session, not to keep the
  current code.

## What would falsify it
- A maintainer-documented intent that rejection of the final output should zero (not mask)
  the session's other outputs, *and* that rejection of an earlier output should not.
- Or a trainer step that drops sessions with a rejected final output before the actor
  update. **Checked; there is none at the pinned commit.**
  - Step 7 (advantage) is followed directly by step 9 (actor update)
    (`trainer_base.py:712-726`); step 8 is the optional critic.
  - `_compute_advantage` sets `loss_mask = ` the RS-filtered `response_mask`
    (`trainer_base.py:1837-1840`; comment: "Engines read the token-mean denominator from
    loss_mask").
  - So the zeroed outputs' live tokens are in the denominator.

## Fix sketch (draft, for discussion only)
Read the session's scalar advantage independently of the RS-modified mask. For example:
- read the advantage at the reward position;
- or compute the final-row GRPO scalar from `token_level_rewards.sum(-1)`, which
  `compute_grpo_outcome_advantage` already does before masking;
- or run the advantage on final rows with the pre-RS mask.

Then decide (a) or (b) explicitly, and add a test that rejects the final output and checks
the sibling outputs.

**Outreach:** none.
- verl's own contribution policy (`CLAUDE.md` in the repo) requires a duplicate check, a
  human submitter who can defend every line, and disclosure of AI assistance.
- No issue has been filed.
- As of 2026-12-16 a new issue would be a duplicate: see Update below. A short comment on
  #8754 confirming the fix with the GRPO case is the most a contribution could add. None
  has been posted.

## Update 2026-12-16: the open upstream fix, checked with our reproducers
**Found by:** the duplicate re-check before drafting an issue (`benchmark/LOG.md` 23).

**Command:**
```
git -C ../fw/verl fetch origin pull/8754/head:refs/remotes/pr/8754     # -> 0d0c17b1
git -C ../fw/verl worktree add --detach ../fw_hist/verl-pr8754-0d0c17b1 refs/remotes/pr/8754
.venv/bin/python experiments/verl_multitraj_rs/run_issue_snippet.py ../fw_hist/verl-pr8754-0d0c17b1
.venv/bin/python experiments/verl_multitraj_rs/repro.py ../fw_hist/verl-pr8754-0d0c17b1
```
Full output: `experiments/verl_multitraj_rs/raw_pr8754_fix.txt`.

Excerpt (verbatim):
```
# session 0, the output that was NOT rejected:
   control           p0_0_0 adv = +0.866024, p0_0_1 adv = +0.866024
   final rejected    p0_0_0 adv = +0.866024   (earlier output, still live)
   earlier rejected  p0_0_1 adv = +0.866024   (final output, still live)
== credit final_rejected: sum of dL/dlogpi over live tokens per output
   p0_0_0   live=4  sum_credit=-1.117450e-01
```
**Check by hand:**
- `-1.117450e-01 = -4 · 0.866024 / 31`.
- Token-mean over the 31 live tokens left after the 5-token final output is rejected; the
  control has 36.
- So the fixed code gives the sibling output its session's advantage. It keeps the
  rejected output masked: reading (a).
- The symmetric case is unchanged (+0.866024).

**Minimal snippet** (`issue_snippet.py`, 2 sessions × 2 outputs; output in
`issue_snippet_raw.txt`):
- at main: sibling advantage +0.000000;
- at `0d0c17b1`: +0.707106 (control +0.707106).

**Not checked:**
- whether #8754 will be merged in this form;
- the PR's other changes (Pass@k config fallback).
