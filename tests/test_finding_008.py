"""Finding 008 pinned cell: verl V1 multi-output GRPO + sequence-level rollout RS.

Asserts the *current* (buggy) behaviour at the frameworks.lock verl pin, so a future pin
bump that fixes it makes this test fail loudly and the finding gets re-examined.
Needs verl's import-time deps (ray, datasets, ...); skipped if they are absent.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FW = Path(os.environ.get("FW_DIR", ROOT.parent / "fw")) / "verl"


def test_final_output_rejection_zeroes_sibling_advantage():
    if not FW.exists():
        pytest.skip(f"{FW} missing (run scripts/setup.sh)")
    pytest.importorskip("ray")
    out = subprocess.run(
        [sys.executable, str(ROOT / "experiments/verl_multitraj_rs/repro.py"), str(FW)],
        capture_output=True, text=True, timeout=600,
    ).stdout
    assert "control           p0_0_0 adv = +0.866024" in out
    assert "final rejected    p0_0_0 adv = +0.000000" in out  # sibling of the rejected final output
    assert "earlier rejected  p0_0_1 adv = +0.866024" in out  # symmetric case keeps its advantage
    assert "p0_0_0   live=4  sum_credit=+0.000000e+00" in out  # zero PG credit on live tokens
