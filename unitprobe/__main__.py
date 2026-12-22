"""CLI: ``python -m unitprobe [adapter ...] [--modes m1,m2] [--quiet]``.

Each adapter runs in its own subprocess: adapters install different loud stubs /
emulations of shared dependencies (``transformers``, ``ray``, ``megatron``), so running
two in one interpreter would let one framework see another's stubs.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from .adapters import _ADAPTERS

ROOT = Path(__file__).resolve().parent.parent


def main(argv=None):
    ap = argparse.ArgumentParser(prog="unitprobe")
    ap.add_argument("adapters", nargs="*", default=list(_ADAPTERS))
    ap.add_argument("--modes", default=None, help="comma-separated mode names")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--out-dir", default=str(ROOT / "results"))
    ap.add_argument("--_one", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--cells", default=None,
                    help="with exactly one adapter: JSON list of [mode, relation, point]; prints JSON results")
    a = ap.parse_args(argv)
    if a.cells:
        return _cells(a.adapters, a.cells)
    if a._one:
        from .adapters import get
        from .runner import run_matrix

        modes = a.modes.split(",") if a.modes else None
        run_matrix([get(a._one)], modes=modes, out=str(Path(a.out_dir) / f"{a._one}.json"), verbose=not a.quiet)
        return 0
    rc = 0
    env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    for name in a.adapters:
        try:
            __import__(_ADAPTERS[name][0])
        except ModuleNotFoundError as e:
            if _ADAPTERS[name][0] in str(e):
                print(f"[{name}] no adapter module yet -- skipped")
                continue
        cmd = [sys.executable, "-m", "unitprobe", "--_one", name, "--out-dir", a.out_dir]
        if a.modes:
            cmd += ["--modes", a.modes]
        if a.quiet:
            cmd += ["--quiet"]
        r = subprocess.run(cmd, env=env)
        rc |= r.returncode
    return rc


def _cells(adapters, spec):
    """Run selected cells for one adapter in this process and print them as JSON (used by tests/)."""
    import json
    from dataclasses import asdict

    from .adapters import get
    from .batch import DEFAULT_POINTS
    from .relations import REGISTRY
    from .runner import run_cell

    assert len(adapters) == 1, "--cells takes exactly one adapter (stubs must not mix)"
    ad = get(adapters[0])
    ad.ensure_loaded()
    points = {p.name: p for p in DEFAULT_POINTS}
    out = [asdict(run_cell(ad, ad.modes[m], REGISTRY[r], points[pt])) for m, r, pt in json.loads(spec)]
    print("@@CELLS@@" + json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
