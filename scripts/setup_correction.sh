#!/usr/bin/env bash
# Create the patched verl worktree used by correction/ and tools/ tests:
# verl at the pinned commit 6e278ed7 + correction/verl-6e278ed7-gspo-episode-ratio.patch.
# Run scripts/setup.sh first (it clones verl into $FW_DIR).
set -euo pipefail
cd "$(dirname "$0")/.."
FW_DIR="${FW_DIR:-$(cd .. && pwd)/fw}"
OUT="${VERL_PATCHED:-$(cd .. && pwd)/fw_hist/verl-correction}"
[ -d "$FW_DIR/verl/.git" ] || { echo "no verl clone in $FW_DIR; run scripts/setup.sh first" >&2; exit 1; }
if [ ! -d "$OUT" ]; then
  mkdir -p "$(dirname "$OUT")"
  git -C "$FW_DIR/verl" worktree add -q --detach "$OUT" 6e278ed7
  git -C "$OUT" apply "$PWD/correction/verl-6e278ed7-gspo-episode-ratio.patch"
fi
echo "VERL_PATCHED=$OUT ($(git -C "$OUT" rev-parse --short HEAD) + $(git -C "$OUT" diff --stat | tail -1))"
