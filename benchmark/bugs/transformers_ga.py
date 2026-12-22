"""transformers gradient-accumulation loss bug (Oct 2024).

Pinned to PyPI releases rather than git commits: pre = transformers 4.45.2, post = 4.46.0,
the release that introduced ``num_items_in_batch``. Both use accelerate 1.0.1.

Pre-fix behaviour:
- ``LlamaForCausalLM.forward`` takes the **mean** CE over the micro-batch's labelled tokens.
- ``Trainer.training_step`` / ``accelerator.backward`` then divide by
  ``gradient_accumulation_steps``.
- So the accumulated gradient is a mean of per-micro-batch means, which differs from
  full-batch training when micro-batches hold different token counts.
- Fix: a sum divided by ``num_items_in_batch``, counted over the whole accumulation window.
- Sources: HF blog "Fixing Gradient Accumulation" and the Unsloth blog (LEDGER.md B).

Intended objective (HF blog and the Trainer GA docs): gradient accumulation must reproduce
full-batch training, i.e. a token-mean CE over the global batch.

SUT: the **real** ``Trainer.train()`` loop of each release, end to end on CPU (max_steps=1),
with a real ``LlamaForCausalLM`` whose decoder is replaced by a leaf table. The replacement
and the leaf trick:
- The decoder ``model.model`` returns, at position j, hidden = [a, log(1 - e^a)] with
  a = table[id_{j+1}]. Input ids are table indices, one per (row, position), so repeated
  token ids never share a leaf.
- ``lm_head`` = identity (2x2, frozen) and vocab = 2. Every labelled token is class 0, so
  log_softmax(logits_j)[0] = a = log π(token_{j+1}) exactly.
- The table entries are therefore the per-token log-prob leaves, and ``table.grad`` captured
  at ``optimizer.step`` is the per-token credit.
- The SUT returns the linear surrogate Σ credit·logπ: same gradient, by construction.

Emulated or stubbed:
- The decoder (leaf table), the collator (right-pad, labels -100 outside the loss mask), and
  an optimizer that records the gradient (lr unused). max_grad_norm = 0 (no clipping), CPU.
- The Trainer shuffles rows (RandomSampler). Canonical layout = one micro-batch; R12 = one
  row per micro-batch, so order does not matter. DP is not emulated (R13/R14: n/a).
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch

from benchmark.common import declare
from unitprobe.difftest import SUT

HIST = Path(__file__).resolve().parents[3] / "fw_hist"
META = dict(
    id="transformers-ga", repo="transformers", fix="4.46.0", pre="4.45.2", post="4.46.0",
    url="https://huggingface.co/blog/gradient_accumulation",
    what="gradient accumulation averaged per-micro-batch means instead of a global token mean",
    objective_source="HF blog 'Fixing Gradient Accumulation'; Trainer GA docs (num_items_in_batch)",
    class_known_at_design="yes (it motivated R12)", test_added_by_fix="yes (tests/trainer GA equivalence)",
    reference="post hoc (spec pg='nll')",
)
SPEC = dict(adv="raw", pg="nll", agg="token_mean")


def resolve_root(side):
    v = META[side]
    return HIST / f"tf-{v}", f"transformers=={v}"


def make_sut(root, side):
    sys.path.insert(0, str(HIST / "tf-deps"))
    sys.path.insert(0, str(root))
    # Environment guard (2026-12-17, benchmark/LOG.md): `datasets` 5.2.0 was installed in the
    # venv on 2026-12-15 16:25, after the v4 run (15:52). transformers 4.45/4.46 Trainer imports
    # it when present, and it needs a newer huggingface_hub than the vendored one, so the SUT
    # stopped importing. The Trainer path under test does not use `datasets`; hide it (both sides).
    sys.modules.setdefault("datasets", None)
    import transformers
    from torch import nn
    from transformers import LlamaConfig, LlamaForCausalLM, Trainer, TrainingArguments
    from transformers.modeling_outputs import BaseModelOutputWithPast
    assert transformers.__version__ == META[side] and transformers.__file__.startswith(str(root))
    transformers.logging.set_verbosity_error()

    class LeafDecoder(nn.Module):
        def __init__(self, table):
            super().__init__()
            self.table = table

        def forward(self, input_ids=None, **kw):
            nxt = torch.roll(input_ids, -1, dims=1)
            a = self.table[nxt]
            h = torch.stack([a, torch.log1p(-a.exp().clamp(max=1 - 1e-12))], -1)
            return BaseModelOutputWithPast(last_hidden_state=h)

    class Recorder(torch.optim.Optimizer):
        def __init__(self, params):
            super().__init__(params, {"lr": 0.0})
            self.grad = None

        def step(self, closure=None):
            p = self.param_groups[0]["params"][0]
            self.grad = None if p.grad is None else p.grad.detach().clone()

    def credit_vector(batch, lps, runtime):
        if runtime.get("dp_size", 1) != 1:
            raise NotImplementedError("N/A: DP not emulated for the Trainer SUT")
        # POST HOC (LOG.md entry 15): the leaf decoder represents log pi = a through
        # hidden [a, log(1 - e^a)], valid only for a < 0. Off-policy probe points can push a
        # leaf above 0; such trials are outside this SUT's domain (same code at both sides).
        if any(float(lp.detach().max()) >= -1e-6 for lp in lps):
            raise NotImplementedError("N/A: a log-prob leaf >= 0 cannot be represented by the leaf decoder")
        n = len(batch.rows)
        m = runtime.get("micro_batch_size") or n
        ga = -(-n // m)
        # one table entry per (row, position): repeated token ids never share a leaf
        offs, o = [], 2
        for r in batch.rows:
            offs.append(o)
            o += r.T
        ntab = o + 1
        init = torch.zeros(ntab, dtype=torch.float64)
        feats = []
        for r, lp, off in zip(batch.rows, lps, offs):
            init[off:off + r.T] = lp.detach()
            ids = [0] + list(range(off, off + r.T))
            labels = [-100] + [0 if float(x) > 0 else -100 for x in r.mask]
            feats.append({"input_ids": ids, "labels": labels})
        cfg = LlamaConfig(vocab_size=2, hidden_size=2, intermediate_size=2, num_hidden_layers=1,
                          num_attention_heads=1, num_key_value_heads=1)
        model = LlamaForCausalLM(cfg)
        table = nn.Parameter(init)
        model.model = LeafDecoder(table)
        model.lm_head = nn.Linear(2, 2, bias=False, dtype=torch.float64)
        with torch.no_grad():
            model.lm_head.weight.copy_(torch.eye(2, dtype=torch.float64))
        model.lm_head.weight.requires_grad_(False)

        def collate(fs):
            W = max(len(f["input_ids"]) for f in fs)
            return {"input_ids": torch.tensor([f["input_ids"] + [1] * (W - len(f["input_ids"])) for f in fs]),
                    "labels": torch.tensor([f["labels"] + [-100] * (W - len(f["labels"])) for f in fs])}

        opt = Recorder([table])
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
        with tempfile.TemporaryDirectory() as td:
            args = TrainingArguments(output_dir=td, per_device_train_batch_size=m, gradient_accumulation_steps=ga,
                                     max_steps=1, max_grad_norm=0.0, report_to=[], use_cpu=True,
                                     save_strategy="no", logging_strategy="no", remove_unused_columns=False,
                                     dataloader_drop_last=False, seed=0, disable_tqdm=True)
            tr = Trainer(model=model, args=args, train_dataset=feats, data_collator=collate, optimizers=(opt, sched))
            tr.train()
        g = opt.grad if opt.grad is not None else torch.zeros(ntab, dtype=torch.float64)
        return [g[off:off + r.T] for r, off in zip(batch.rows, offs)]

    def loss(batch, lps, runtime):
        g = credit_vector(batch, lps, runtime)
        return sum((gi.to(torch.float64) * lp).sum() for gi, lp in zip(g, lps))

    def supports(rt):
        return "DP not emulated for the Trainer SUT" if rt.get("dp_size", 1) != 1 else None

    return SUT(f"transformers-ga@{side}", loss, SPEC, declare(SPEC, multirow=True, contiguous_groups=False),
               multirow=True, supports=supports)
