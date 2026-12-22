#!/bin/bash
# Build the public release as a tarball with no git history. It publishes nothing.
#   bash scripts/make_release.sh            -> dist/release/unitprobe-<commit>.tar.gz + MANIFEST
# What is left out, and why, is listed in RELEASE.md. The private repository and its history
# are not touched.
set -euo pipefail
cd "$(dirname "$0")/.."
EXCLUDE=(
  OUTREACH.md          # unsent drafts to named projects and authors; private until sent
)
c=$(git rev-parse --short HEAD)
dirty=$(git status --porcelain --untracked-files=no)
if [ -n "$dirty" ]; then  # git archive uses HEAD, so these changes are not in the tarball
  echo "note: uncommitted changes are NOT included (the tarball is HEAD = $c):" >&2; echo "$dirty" >&2
fi
out=dist/release; mkdir -p "$out"
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
git archive --format=tar --prefix="unitprobe/" HEAD | tar -x -C "$tmp"
for p in "${EXCLUDE[@]}"; do rm -rf "$tmp/unitprobe/$p"; done
# dangling links to excluded files are a release blocker
bad=$(grep -rln --include='*.md' --include='*.html' --include='*.tex' -E "$(IFS='|'; echo "${EXCLUDE[*]}")" "$tmp/unitprobe" \
      | sed "s|$tmp/unitprobe/||" | grep -v -x -E 'RESEARCH_LOG.md|RELEASE.md' || true)
if [ -n "$bad" ]; then echo "refusing: excluded files are still referenced in:" >&2; echo "$bad" >&2; exit 1; fi
tar -C "$tmp" -czf "$out/unitprobe-$c.tar.gz" unitprobe
( cd "$tmp/unitprobe" && find . -type f | sort ) > "$out/MANIFEST-$c.txt"
echo "built $out/unitprobe-$c.tar.gz ($(wc -l < "$out/MANIFEST-$c.txt") files, excluded: ${EXCLUDE[*]})"
