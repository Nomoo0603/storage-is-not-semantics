"""Run verl PR #9130's minimal Dr.GRPO case through verl's own ppo_loss at a given commit.

    PYTHONPATH=<verl worktree> python check.py <verl worktree> <path to the PR's test file>

Uses the PR's test helper `_run_loss` (lengths 2 and 8, prompt 3, A = 1, on-policy) so the
case is exactly the PR's. Prints the loss and the per-token log-prob gradients for one
micro-batch [2, 8] and for two micro-batches [2] | [8], with and without the
`rollout_response_length` the PR introduces (ignored by code without the PR)."""
import importlib.util
import subprocess
import sys

root, test_file = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("drgrpo_t", test_file)
t = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t)
from verl.workers.config import ActorConfig  # noqa: E402
from verl.workers.utils.losses import ppo_loss  # noqa: E402

print("verl commit:", subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
ep = (ActorConfig, ppo_loss)
for horizon in (None, 8):
    for name, split in (("one micro-batch [2,8]", [(2, 8)]), ("split [2] | [8]", [(2,), (8,)])):
        loss, g = t._run_loss(ep, split, rollout_response_length=horizon)
        print(f"rollout_response_length={horizon!s:4} {name:22} loss={loss:+.6f}  "
              f"sample0 grads={[round(x, 6) for x in g[0]]}  sample1 grads={[round(x, 6) for x in g[1]]}")
