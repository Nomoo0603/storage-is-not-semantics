"""Pinned behaviour of each framework's real code path (regression suite).

Each entry is one matrix cell with the status observed at the commit in frameworks.lock and
the reason.  Expected failures point at a finding or the documentation that explains them.
When an upstream fix lands and a pinned commit is bumped, a `fail` that turns into `pass` makes
this test fail on purpose: update the expectation and the finding's status.

Each adapter runs in its own subprocess (`python -m unitprobe <adapter> --cells ...`) because
adapters stub shared dependencies differently.  Skipped when the framework checkout is missing
(run scripts/setup.sh).
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FW = Path(os.environ.get("FW_DIR", ROOT.parent / "fw"))

F001 = "findings/001: GSPO/OPSM per segment (baseline; known class SkyRL#1278, yeto#602)"
F003 = "findings/003: SkyRL KL loss is a mean over step rows (extension of SkyRL#1278)"
F004 = "findings/004: fully masked rows (known: slime#2560)"
F005 = "findings/005: Dr.GRPO divisor = micro-batch width (known: verl#9130)"
DOC = "documented behaviour (see MATRIX.md notes)"
OK = "claimed objective holds"

EXPECT = {
    ("slime", "slime"): [
        ("gspo", "R15", "on", "pass", "on-policy blind spot: " + F001),
        ("gspo", "R15", "off", "fail", F001),
        ("grpo+opsm", "R17", "off", "fail", F001),
        ("grpo", "R16", "off_clip", "pass", OK),
        ("grpo", "R14", "off", "pass", OK),
        ("grpo", "R03", "on", "scale", F004),
        ("reinforce++", "R03", "on", "error", F004),
    ],
    ("verl", "verl"): [
        ("dr-grpo/seq-mean-token-sum-norm", "R12", "on", "fail", F005),
        ("dr-grpo/seq-mean-token-sum-norm+lsf", "R12", "on", "pass", "explicit loss_scale_factor: " + OK),
        ("grpo/token-mean", "R14", "off", "pass", OK),
    ],
    ("trl", "trl"): [
        ("bnpo", "R12", "on", "fail", DOC + " (grpo_config.py:255-257)"),
        ("dapo (default)", "R14", "off", "pass", OK),
    ],
    ("skyrl", "SkyRL"): [
        ("grpo/token_mean", "R16", "off_clip", "pass", OK),
        ("dppo/prompt_mean", "R17", "off", "pass", OK),
        ("default(dppo/prompt_mean+kl)", "R15", "on", "fail", F003),
        ("gspo/token_mean", "R15", "on", "pass", "known: SkyRL#1278"),
        ("gspo/token_mean", "R15", "off", "fail", "known: SkyRL#1278"),
    ],
    ("prime-rl", "prime-rl"): [
        ("grpo/ipo/token (default)", "R16", "off_clip", "pass", OK),
        ("grpo/ipo/token (default)", "R14", "off", "pass", OK),
        ("grpo/ipo/token (default)", "R10", "on", "fail", DOC + " (docs/algorithms.md:378)"),
    ],
    ("nemo-rl", "nemo-rl"): [
        ("grpo (default: loo+std, kl 0.01 k3)", "R09", "on", "fail", DOC + " (docs/guides/grpo.md:821-833)"),
        ("grpo-nokl/no-loo", "R14", "off", "pass", OK),
    ],
}


def _run(adapter, cells):
    env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    spec = json.dumps([[m, r, p] for m, r, p, *_ in cells])
    proc = subprocess.run([sys.executable, "-m", "unitprobe", adapter, "--cells", spec], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=900)
    line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("@@CELLS@@")), None)
    assert line, f"{adapter} produced no results\nSTDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-4000:]}"
    return json.loads(line[len("@@CELLS@@"):])


@pytest.mark.parametrize("key", list(EXPECT), ids=[k[0] for k in EXPECT])
def test_pinned_cells(key):
    adapter, repo_dir = key
    if not (FW / repo_dir).exists():
        pytest.skip(f"{FW / repo_dir} missing (run scripts/setup.sh)")
    cells = EXPECT[key]
    got = _run(adapter, cells)
    bad = []
    for (mode, rel, point, want, why), g in zip(cells, got):
        if g["status"] != want:
            bad.append(f"{adapter} {mode} {rel} {point}: expected {want} ({why}), got {g['status']} "
                       f"err={g['err']} {g['detail']}")
    assert not bad, "\n".join(bad)
