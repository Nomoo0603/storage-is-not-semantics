"""E6 environment: E4's secret-number game, played by Qwen2.5-0.5B-Instruct.

Prompts, rules, turn limits, temperature and reward are E4's (imported from
../e4_gpt2_replay/game.py). Two things differ:
- the model and its tokenizer;
- the turn stop test (PROTOCOL amendment 1). A turn ends when the decoded text of the last
  token contains a newline and the turn's text so far contains a "Guess: N" line, or at
  MAX_TURN_TOKENS. E4 stops at the first newline after *any* digit, which ends most turns
  before the model writes its "Guess:" line (E4 data: only 10.2% of `full` turns contain
  one), so its parsed guess is usually the first number mentioned. Decoded text is used
  because Qwen's BPE can merge a newline with neighbouring characters.
Sampling is exact: softmax(logits / T) with no top-k/top-p, and the recorded log-probs are
those of the sampler (its dtype is recorded with each episode).
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "experiments" / "e4_gpt2_replay"))
import game as g4  # noqa: E402

MODEL_DIR = os.environ.get("E6_MODEL_DIR", str(REPO.parent / "models" / "qwen2.5-0.5b-instruct"))
TEMPERATURE = g4.TEMPERATURE
MAX_TURNS = g4.MAX_TURNS
MAX_TURN_TOKENS = g4.MAX_TURN_TOKENS
SHOT, INSTR = g4.SHOT, g4.INSTR
Episode, Turn, summary, parse_guess = g4.Episode, g4.Turn, g4.summary, g4.parse_guess


class _Enc:
    def __init__(self, ids):
        self.ids = ids


class Tok:
    """The interface E4's code expects: encode(text).ids and decode(ids)."""

    def __init__(self, hf):
        self.hf = hf
        self.pad_id = hf.pad_token_id if hf.pad_token_id is not None else hf.eos_token_id

    def encode(self, text):
        return _Enc(self.hf.encode(text, add_special_tokens=False))

    def decode(self, ids):
        return self.hf.decode(ids)


def load(dtype=torch.float32):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = Tok(AutoTokenizer.from_pretrained(MODEL_DIR))
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=dtype)
    model.eval()
    return tok, model


@torch.no_grad()
def sample_turn(model, tok, ctx, gen, temperature=None):
    temperature = TEMPERATURE if temperature is None else temperature
    out = model(input_ids=torch.tensor([ctx]), use_cache=True)
    past = out.past_key_values
    logits = out.logits[0, -1].float()
    resp, lps, text = [], [], ""
    for _ in range(MAX_TURN_TOKENS):
        logp = torch.log_softmax(logits / temperature, -1)
        t = int(torch.multinomial(logp.exp(), 1, generator=gen))
        resp.append(t)
        lps.append(float(logp[t]))
        text = tok.decode(resp)
        if "\n" in tok.decode([t]) and re.search(r"Guess:\s*\d", text):
            break
        out = model(input_ids=torch.tensor([[t]]), past_key_values=past, use_cache=True)
        past = out.past_key_values
        logits = out.logits[0, -1].float()
    return resp, lps, text


def rollout(model, tok, secret, group, mode, gen):
    """E4's rollout logic (game.rollout) with this module's sampler."""
    ep = Episode(secret=secret, group=group, mode=mode)
    history = []
    ctx = tok.encode(SHOT + INSTR + "Thought:").ids
    for i in range(MAX_TURNS):
        if mode == "compact" and i > 0:
            ctx = tok.encode(SHOT + INSTR + summary(history) + "Thought:").ids
        resp, lps, text = sample_turn(model, tok, ctx, gen)
        g = parse_guess(text)
        if g is None:
            fb = "invalid guess"
        elif g == secret:
            fb = "correct!"
        else:
            fb = "higher" if secret > g else "lower"
        ep.turns.append(Turn(context=list(ctx), response=resp, logp_rollout=lps, guess=g, feedback=fb))
        history.append((g, fb))
        if fb == "correct!":
            ep.reward = 1.0
            break
        if mode == "full":
            tail = "" if text.endswith("\n") else "\n"
            ctx = ctx + resp + tok.encode(tail + f"Feedback: {fb}{'' if fb.endswith('!') else '.'}\nThought:").ids
    return ep
