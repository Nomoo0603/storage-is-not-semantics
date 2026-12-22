Notes (TRL GRPOTrainer `_compute_loss`; no native multi-row, so R15-R18 are informational):
- **bnpo R12/R13/R14/R16/R17 `XXX`**: per-micro-batch token mean. Documented (grpo_config.py:255-257).
  Positive control #1.
- **R11 `XXX` with err ~4.5e-5 and R09 `sss` with k=1**: `eps=1e-4` in the std denominator. This is
  approximate invariance at a tolerance just above RTOL, not a defect.
- **dapo+kl / R07/R08**: KL term (intended).
