# Public release

The public copy of this project is
[github.com/Nomoo0603/storage-is-not-semantics](https://github.com/Nomoo0603/storage-is-not-semantics). It holds the files of one
commit of the private working repository, made with `scripts/make_release.sh`: no git history,
and no `OUTREACH.md`. The private repository keeps the full history. The project site,
unitprobe.vercel.app, is built from `main` of the private repository, and its GitHub links
point to the public copy. Nothing has been submitted or sent, and no upstream PR has been
opened.

Commit hashes of this project that appear in the files (the site footer, `RESEARCH_LOG.md`,
`reviews/`, this file) refer to the private history. Commit hashes of verl and the other
frameworks are upstream commits.

## How to build it
```bash
bash scripts/make_release.sh
```
The script writes `dist/release/unitprobe-<commit>.tar.gz` and a file manifest. It uses
`git archive`, so the tarball has no git history and no untracked or ignored files: no
checkpoints, no virtualenv, no bundle. Uncommitted changes are listed and left out. It
refuses if a public file still links to an excluded one.

## What is left out, and why
| path | why |
|---|---|
| `OUTREACH.md` | Unsent drafts addressed to named projects and paper authors. They stay private until the owner decides to send them. |

## What stays in, on purpose
- **`RESEARCH_LOG.md`, `reviews/`, `history/`, the `aborted_*` result folders and every
  protocol deviation.** They are the record of what was tried, withdrawn and changed after
  review. Without them a reader cannot check the preregistration claims.
  - `history/` holds superseded session notes. Their second-person phrases were neutralised
    when they were moved (`history/README.md` lists the edits).
  - `RESEARCH_LOG.md` mentions `OUTREACH.md` by name as a private file. That is the only
    reference to an excluded file that the script allows.
- **Raw logs, with this container's absolute paths** (`/home/user/...`). They are generic
  container paths, not personal ones. They are left unedited because they are raw output.
- **`scripts/chains/*.sh`** are the exact scheduling scripts that produced the results. Older
  chains `cd` to an absolute path; they are records, not entry points.

## Portability
- Model paths. `experiments/e4_gpt2_replay/game.py` reads GPT-2 from `E4_MODEL_DIR`, and
  `experiments/e6_qwen_replay/qgame.py` reads Qwen from `E6_MODEL_DIR`. Both default to
  `../models/<name>` next to the repository, which is where the recorded runs read them.
  Check a copy against the recorded hashes: `experiments/e4_gpt2_replay/MODEL_SHA256SUMS`, and
  the `model.safetensors` sha256 in `experiments/e6_qwen_replay/PROTOCOL.md`.
- The E4 override was added after E4 finished, in its own commit. The default resolves to
  the same path as before. Checked after the change: `test_resume.py` (arrays identical at
  k = 0, 1, 2; no checkpoint left behind), and `game.load()` loads the 124,439,808-parameter
  model.

## How the public copy is made
1. A fresh repository, not the private one made public: the private history contains
   `OUTREACH.md` and the pre-review framing.
2. `REPO_URL` in `site/build.py` points to the public copy, and every GitHub link on the site
   is built from it. The site is rebuilt from the release commit.
3. A scan of the private history (RESEARCH_LOG R14) found no names, emails or credentials
   apart from GitHub noreply addresses. The public copy carries none of that history.
4. Still not done: a run of the test suites from the tarball on a clean machine with the
   pinned framework clones (`scripts/setup.sh`, `scripts/setup_correction.sh`).

## Release check (2026-12-22, tarball from commit d6ca76f)
```
$ bash scripts/make_release.sh
built dist/release/unitprobe-d6ca76f.tar.gz (533 files, excluded: OUTREACH.md)
```
The public copy's first release commit holds exactly these files: every blob matches commit
d6ca76f, and only `OUTREACH.md` is missing. Checks run on the extracted tarball, with this
project's virtualenv and no framework clones:

| command (run inside the extracted tree) | raw result |
|---|---|
| `python -I minimal_repro.py` | `assertions passed` |
| `python -m pytest -q tests` | `19 passed, 11 skipped in 2.17s` |
| `python -m pytest -q tools` | `6 passed, 21 skipped in 0.08s` |

Every skip is a missing framework clone (`<fw>/<framework> missing (run scripts/setup.sh)`, or
`patched verl worktree not present`). In a checkout of the public copy's commit, with the
pinned verl clones supplied through `VERL_PATCHED` and `VERL_ORIGINAL`, `python reproduce.py`
exits 0: `127 passed` for the correction, every E7/E8 analysis recomputed with
`max rel. diff vs committed 0.0e+00`, and verdicts and paper tables `identical`. A scan of the
extracted files for credentials and email addresses found none.

## Earlier dry run (2026-12-18 ~00:20 UTC, tarball from commit 53df618; nothing published)
```
$ bash scripts/make_release.sh
built dist/release/unitprobe-53df618.tar.gz (426 files, excluded: OUTREACH.md)
```
The tarball was extracted to an empty directory and checked there, with this project's
virtualenv and no framework clones:

| command (run inside the extracted tree) | raw result |
|---|---|
| `python -I minimal_repro.py` | `assertions passed` |
| `python -m pytest -q tests` | `19 passed, 11 skipped in 2.54s` |
| `python -m pytest -q tools` | `6 passed, 21 skipped in 0.09s` |

The earlier dry run (2026-12-17 22:33 UTC, commit dce0eb5, 376 files) gave the same
pass/skip counts. In the full working tree, with the framework clones present, the same
suites give `30 passed` and `27 passed`.

Every skip reads `<fw>/<framework> missing (run scripts/setup.sh)`. The framework tests need
the pinned clones that `scripts/setup.sh` makes. A clean-machine run with those clones has
not been done from the tarball.
