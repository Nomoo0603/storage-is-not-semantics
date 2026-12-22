"""Run issue_snippet.py against a verl checkout from this repo's .venv.

The only difference from a real verl environment: TransferQueue (a declared verl
dependency, imported at package load but never called here) is loud-stubbed, as in
repro.py. The snippet itself is executed unchanged.

Usage: .venv/bin/python experiments/verl_multitraj_rs/run_issue_snippet.py [verl_root]
"""
import os
import runpy
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from unitprobe.loader import stub_modules  # noqa: E402

_FW = Path(os.environ.get("FW_DIR", HERE.parents[2] / "fw"))
ROOT = sys.argv[1] if len(sys.argv) > 1 else str(_FW / "verl")
stub_modules("transfer_queue")
sys.path.insert(0, ROOT)
sha = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
import torch  # noqa: E402

print(f"# verl {sha}  torch {torch.__version__}")
runpy.run_path(str(HERE / "issue_snippet.py"), run_name="__main__")
