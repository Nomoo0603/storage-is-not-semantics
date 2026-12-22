#!/usr/bin/env bash
# Clone every framework at the commit pinned in frameworks.lock into $FW_DIR (default ../fw)
# and create the Python venv. CPU only; no GPU, no framework dependencies are installed:
# adapters import the real framework source with heavy dependencies stubbed (see unitprobe/loader.py).
set -euo pipefail
cd "$(dirname "$0")/.."
FW_DIR="${FW_DIR:-$(cd .. && pwd)/fw}"
mkdir -p "$FW_DIR"
grep -v '^#' frameworks.lock | while read -r name url commit _; do
  [ -z "$name" ] && continue
  if [ ! -d "$FW_DIR/$name/.git" ]; then git clone -q --filter=blob:none "$url" "$FW_DIR/$name"; fi
  git -C "$FW_DIR/$name" fetch -q origin "$commit" 2>/dev/null || true
  git -C "$FW_DIR/$name" checkout -q "$commit"
  echo "$name @ $(git -C "$FW_DIR/$name" rev-parse --short HEAD)"
done
# prime-rl: the adapter needs three submodules at the gitlinks pinned by its commit (SSH URLs -> https)
if [ -d "$FW_DIR/prime-rl/.git" ]; then
  git -C "$FW_DIR/prime-rl" -c url."https://github.com/".insteadOf="git@github.com:" \
    submodule update -q --init deps/pydantic-config deps/verifiers deps/renderers
fi
# requirements.lock = the exact environment that produced results/ (adapters import real framework
# modules, which pull in e.g. tensordict and pandas); requirements.txt lists the direct deps only.
if [ ! -x .venv/bin/python ]; then
  if command -v uv >/dev/null; then uv venv -q -p 3.12 .venv; uv pip install -q -p .venv/bin/python -r requirements.lock
  else python3 -m venv .venv; .venv/bin/pip install -q -r requirements.lock; fi
fi
echo "FW_DIR=$FW_DIR"
