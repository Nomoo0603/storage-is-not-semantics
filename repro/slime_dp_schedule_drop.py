"""slime: when global_batch_size does not divide the number of rollouts, build_dp_schedule
drops the trailing rollouts silently (no log line), every rollout step.

Real code (pinned slime commit): slime/utils/dp_schedule.py build_dp_schedule, imported with
the heavy optional dependencies stubbed (unitprobe/adapters/slime.py HEAVY).

Config: --rollout-batch-size 5 --n-samples-per-prompt 2 (10 rollouts) --global-batch-size 4,
no --num-steps-per-rollout.  arguments.py:2174-2181 only checks global_batch_size when
--num-steps-per-rollout is given, so this configuration is accepted.
Rollout order = dataset index order (rollout/base_types.py:57 sorts groups by sample index).
"""
import logging
import sys
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from unitprobe.adapters.slime import HEAVY  # noqa: E402
from unitprobe.loader import FW_DIR, git_head, import_framework  # noqa: E402

ROOT = FW_DIR / "slime"
dps = import_framework(ROOT, "slime.utils.dp_schedule", stubs=HEAVY)

logs = []
handler = logging.Handler()
handler.emit = lambda rec: logs.append(rec.getMessage())
logging.getLogger().addHandler(handler)
logging.getLogger().setLevel(logging.DEBUG)

rollout_ids = list(range(10))                       # 5 prompts x 2 samples, one sample per rollout
lengths = [100, 120, 90, 300, 110, 95, 105, 400, 130, 115]
args = NS(micro_batch_size=1, use_dynamic_batch_size=False, max_tokens_per_gpu=None,
          balance_data=False, balance_by_flops=False)
tpc = {"dp_size": 2, "cp_size": 1, "vpp_size": 1, "microbatch_group_size_per_vp_stage": 1}
partitions, mbs, num_mbs, gbs = dps.build_dp_schedule(args, tpc, lengths, global_batch_size=4,
                                                      rollout_indices=rollout_ids)
kept = sorted(i for p in partitions for i in p)
print(f"slime @ {git_head(ROOT)[:8]}  slime/utils/dp_schedule.py")
print(f"rollouts: {len(rollout_ids)}, global_batch_size: 4 -> steps: {len(gbs)}")
print(f"trained rollouts: {kept}")
print(f"dropped rollouts: {sorted(set(rollout_ids) - set(kept))}  (prompt 4, both samples)")
print(f"log records emitted while scheduling: {len(logs)}")
