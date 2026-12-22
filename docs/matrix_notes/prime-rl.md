Notes (prime-rl; branches are native rows):
- **All four modes pass every relation except R09 (`sss`, no std: expected) and R10.** Negative result.
- **R10 `XXX` (k=0)**: reward + 3 makes every group "solved all" (reward >= 1), and the group is dropped.
  Documented (docs/algorithms.md:378). A sharp edge for rewards outside [0, 1], not a defect.
