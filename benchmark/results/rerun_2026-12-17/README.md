# Rerun of transformers_ga after the `datasets` guard (2026-12-17)

RESEARCH_LOG R10 left this reproduction unverified. `datasets` 5.2.0 had been installed
after the v4 run, and the bug module now hides it on both sides. That rerun was stopped
to free CPU for E4.

This is the rerun. It ran at `nice -n 19` while E4 used the other cores. Its JSONs are
here; the committed `transformers-ga_{pre,post}_v3.json` files were restored after the
comparison.

**Result** (`RESULT.txt`). Detections are identical on both sides for every arm: pre
A0 0/60, A1 0/60, A2 40/60, A3 42/60, A3on 48/60; post 0/60 everywhere. Every other field
is identical too, except the five per-arm wall-clock `seconds`. The reproduction is
verified.
