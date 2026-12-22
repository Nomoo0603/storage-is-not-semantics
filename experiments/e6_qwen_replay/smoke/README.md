# E6 pipeline checks (tiny random Qwen2, real tokenizer). Not results.

```bash
.venv/bin/python experiments/e6_qwen_replay/smoke/smoke.py /tmp/e6smoke/run
.venv/bin/python experiments/e6_qwen_replay/smoke/resume_test.py /tmp/e6smoke/run /tmp/e6smoke/resume
```

`smoke.py` runs equiv, traj and measure end to end on 32 synthetic-reward episodes. Its rewards
are forced (a random model never succeeds), so its numbers mean nothing beyond "the pipeline
runs and the exact identities hold".

Output on 2026-12-17 (nice 19, 1 thread):
```
0 D_turn 6.875833792399965e-07 N_mb 1.005345374008571 rep 0.0 succ -0.0 short None recon D_c 6.749295380359399e-07 mism(turn) 0.0
1 D_turn 0.7962395378240685 N_mb 0.9816882120425806 rep 0.0 succ -0.2472 short None recon D_c 5.010383006265329e-07 mism(turn) 0.375
2 D_turn 0.9729540428410621 N_mb 1.0193561116117669 rep 0.0 succ 0.1873 short None recon D_c 6.216014867277408e-07 mism(turn) 0.2750000059604645
3 D_turn 0.6434917147003528 N_mb 1.0107327489737812 rep None succ -0.2606 short None recon D_c 4.064853271756874e-07 mism(turn) 0.30000001192092896
```
At k = 0 every GSPO representation agrees to fp32 rounding (δ ≡ 0); `recon` agrees with
`episode` at every k. `short` is None because no episode in the smoke data has a shorter
successful counterpart. `rep` is None at k = 3 because pass 1 stops at θ3.

`resume_test.py` interrupts traj during k = 1 and measure during k = 2, resumes both, and
compares with the uninterrupted run:
```
traj_lr0.01.json identical
measure_lr0.01.json identical
theta k1 bitwise equal
theta k2 bitwise equal
theta k3 bitwise equal
arrays k0 bitwise equal
arrays k1 bitwise equal
arrays k2 bitwise equal
arrays k3 bitwise equal
leftover tmp/partial files: []
RESUME TEST PASS
```

## After the memory change (2026-12-17 ~18:20; hooks + sub-batches of 2 episodes)
`validate_accum.py tiny` (new vs reference accumulation, 8 episodes, 2 micro-batches):
```
"rel_ep": 1.2669608367066438e-07, "rel_turn": 1.235937887778366e-07,
"cos_ep": 0.9999999999999929, "sq_rel": 4.66442898566651e-09
```
`smoke.py` again (values move at the 1e-8 level; `rep` is now ~1e-9 instead of exactly 0
because pass 2 sums the episode gradient through a per-micro-batch buffer):
```
0 D_turn 6.913510033384506e-07 N_mb 1.0053453741291727 rep 2.5240660683740065e-09 succ -0.0 short None recon D_c 6.749295380359399e-07 mism(turn) 0.0
1 D_turn 0.7962395306462973 N_mb 0.9816882091729439 rep 1.1132213071120017e-10 succ -0.2472 short None recon D_c 5.155042686055822e-07 mism(turn) 0.375
2 D_turn 0.9729539937058376 N_mb 1.0193561518152467 rep 2.9092156082506146e-10 succ 0.1873 short None recon D_c 6.216014867277408e-07 mism(turn) 0.2750000059604645
3 D_turn 0.6434917085909133 N_mb 1.0107327036028002 rep None succ -0.2606 short None recon D_c 4.064853271756874e-07 mism(turn) 0.30000001192092896
```
`resume_test.py` again: RESUME TEST PASS (all nine comparisons identical or bitwise equal, no
leftover files).

## Memory probes on the real model that led to the ~18:30 change (fresh process each, alone, 4 threads)
`mem_probe.py 8` (sweep 1 as of 18:20, `E6_SUB=2`, first 8 episodes of minibatch 0):
```
{"episodes": 8, "SUB": 2, "threads": 4, "peak_after_load_GB": 3.73, "peak_after_nograd_fwd_GB": 3.73,
 "peak_after_sweep1_GB": 13.01, "g_ep_norm": 12.694545130059236, "sq_ep": 148.23051086747904}
```
`mem_act.py 3 2 <SUB>` with `E6_SUB=1` and `E6_SUB=2` (written for the 18:20 code; `E6_SUB` no longer exists):
```
{"minibatch": 3, "suffix_lens": [257, 203], "SUB": 1, "rss_before_GB": 2.74, "peak_GB": 8.94, "peak_minus_before_minus_one_accumulator_GB": 4.22}
{"minibatch": 3, "suffix_lens": [257, 203], "SUB": 2, "rss_before_GB": 2.74, "peak_GB": 9.75, "peak_minus_before_minus_one_accumulator_GB": 5.03}
```
The first version of `validate_accum.py real 8` was killed by the OOM killer at anon-rss 13,940,312 kB.

## After the ~18:30 change (Adam state on disk; separate ep/turn sweeps; token-budget sub-batches)
Smoke data regenerated (the /tmp copy was gone); the previous commit's `smoke.py` (365bdee, run
from a git worktree) reproduced the 18:20 numbers above exactly.

`compare_prev.py <365bdee smoke run> <out>` (current code, sub-batches forced to fixed pairs):
```
traj_lr0.01.json identical (ignoring secs, peak_rss_GB)
measure_lr0.01.json identical (ignoring secs, peak_rss_GB)
theta k1 bitwise equal
theta k2 bitwise equal
theta k3 bitwise equal
arrays k0 bitwise equal
arrays k1 bitwise equal
arrays k2 bitwise equal
arrays k3 bitwise equal
leftover scratch files: []
COMPARE WITH PREVIOUS CODE PASS
```
`E6_TOK=40 validate_accum.py tiny` (one episode per forward) and `E6_TOK=300` (groups of 3 + 1):
```
TOK 40:  "sq_rel": 7.3086272053638e-09,  "rel_ep": 1.5002450329015272e-07, "rel_turn": 1.4903499163183642e-07
TOK 300: "sq_rel": 7.1649348844975326e-09, "rel_ep": 1.1241401609751517e-07, "rel_turn": 1.1712910675754242e-07
```
`smoke.py` (default `E6_TOK=300`):
```
0 D_turn 6.904968342605986e-07 N_mb 1.005345378817598 rep 2.307670414985009e-09 succ -0.0 short None recon D_c 6.749295380359399e-07 mism(turn) 0.0
1 D_turn 0.7962395250065061 N_mb 0.9816882172347975 rep 5.518058504109538e-10 succ -0.2472 short None recon D_c 5.155042686055822e-07 mism(turn) 0.375
2 D_turn 0.9729540279443881 N_mb 1.019356133592381 rep 0.0 succ 0.1873 short None recon D_c 5.924800348111603e-07 mism(turn) 0.2750000059604645
3 D_turn 0.6434916950668317 N_mb 1.0107327057648885 rep None succ -0.2606 short None recon D_c 4.064853271756874e-07 mism(turn) 0.30000001192092896
```
`resume_test.py`: RESUME TEST PASS (traj interrupted during k = 1, measure during k = 2; traj and
measure JSON identical, θ1–θ3 and arrays k0–k3 bitwise equal, no leftover files).

Real model (alone, 4 threads): `validate_accum.py real 3` → `../results/validate_accum_real.txt`
(peak 10.95 GB, relative difference from the reference 2.2e-5); `determinism_real.py 8` →
`../results/determinism_real.txt` (amendment 2 in PROTOCOL.md).
