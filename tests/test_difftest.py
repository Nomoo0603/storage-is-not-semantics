"""Controls for the frozen differential search (difftest.py), on toy objectives only.

These are sanity controls I designed, not validation: the held-out validation is the
benchmark of real historical bugs (benchmark/).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_harness import ToyAdapter  # noqa: E402

from unitprobe.difftest import SUT, run_arm  # noqa: E402

TOY = ToyAdapter()
GRPO_VANILLA_TOKMEAN = dict(adv="grpo", std_unbiased=True, adv_eps=0.0, pg="vanilla", agg="token_mean")
GSPO_UNCLIPPED = dict(adv="grpo", std_unbiased=True, adv_eps=0.0, pg="gspo_seq", clip_low=1e9, clip_high=1e9)
LAYOUT_ALL = ("R01", "R02", "R03", "R04", "R05", "R12", "R13", "R14")


def toy_sut(mode, ref, multirow=False):
    m = TOY.modes[mode]
    applies = LAYOUT_ALL + ("R15", "R16", "R17", "R18")
    if mode.startswith("gspo"):  # the toy GSPO divides by episode tokens: undefined (0/0) for
        applies = tuple(r for r in applies if r != "R03")  # fully-masked episodes, so no R03 claim
    return SUT(f"toy:{mode}", lambda b, lps, rt: TOY.loss(m, b, lps, rt), ref,
               applies=applies, multirow=multirow)


def test_correct_objective_has_no_detections():
    sut = toy_sut("token_mean_global", GRPO_VANILLA_TOKMEAN)
    for arm in ("A0", "A1", "A2"):
        r = run_arm(sut, arm, n_trials=12)
        assert r["detections"] == 0 and r["errors"] == 0, (arm, r)


def test_per_microbatch_denominator_needs_layout_axis():
    sut = toy_sut("token_mean_per_microbatch", GRPO_VANILLA_TOKMEAN)
    assert run_arm(sut, "A1", n_trials=12)["detections"] == 0  # canonical layout hides it
    r = run_arm(sut, "A2", n_trials=12)
    assert r["detections"] > 0 and r["shrunk"]["tokens"] <= 6, r


def test_per_row_sequence_ratio_needs_accounting_axis_and_off_policy():
    sut = toy_sut("gspo_per_row", GSPO_UNCLIPPED, multirow=True)
    assert run_arm(sut, "A1", n_trials=12)["detections"] == 0
    assert run_arm(sut, "A3on", n_trials=12)["detections"] == 0  # the theorem in MATH.md
    r = run_arm(sut, "A3", n_trials=12)
    assert r["detections"] > 0 and r["shrunk"]["sigma"] > 0, r
    good = toy_sut("gspo_per_episode", GSPO_UNCLIPPED, multirow=True)
    assert run_arm(good, "A3", n_trials=12)["detections"] == 0
