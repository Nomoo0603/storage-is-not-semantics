"""Deterministic multi-turn environment with a verifiable reward, and GPT-2 rollouts.

Secret-number game: the secret is in 1..10. Each model turn is free text ending with a
"Guess: N" line. The environment answers "higher", "lower", "correct!" or "invalid guess".
The episode ends on a correct guess or after MAX_TURNS turns. Reward = 1 if solved, else 0.

Two context policies:
  * "full": each turn conditions on the whole history (one joined token sequence).
  * "compact": each turn conditions only on the instructions plus a deterministic summary
    of earlier guesses (environment-side compaction). Turns then have different
    conditioning histories, and there is no single joined sequence.

Rollouts are sampled from softmax(logits / TEMPERATURE) with no top-k/top-p, so the recorded
log-probs are the exact log-probs of the sampling policy. The trainer uses the same temperature. The sampler runs in ROLLOUT_DTYPE (bf16 by
default, like an inference engine); the trainer recomputes log-probs in fp32.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
# The E4 runs used /home/user/models/gpt2, which is this default when the repository sits at
# /home/user/unitprobe. Set E4_MODEL_DIR to use a copy elsewhere (check it against MODEL_SHA256SUMS).
MODEL_DIR = os.environ.get("E4_MODEL_DIR", str(REPO.parent / "models" / "gpt2"))
NL = 198
MAX_TURNS = 5
MAX_TURN_TOKENS = 48
TEMPERATURE = 0.7  # the policy is softmax(logits / TEMPERATURE); the trainer uses the same

INSTR = ("Secret number game. The secret number is between 1 and 10. After each guess you are "
         "told whether the secret number is higher or lower.\n")
SHOT = (INSTR +
        "Thought: I have no information yet, so I will start low.\nGuess: 3\nFeedback: higher.\n"
        "Thought: The number is above 3. I will try 6.\nGuess: 6\nFeedback: lower.\n"
        "Thought: The number is above 3 and below 6, so it is 4 or 5.\nGuess: 4\nFeedback: correct!\n\n"
        + INSTR +
        "Thought: I will start high.\nGuess: 9\nFeedback: lower.\n"
        "Thought: It is below 9. Let me try 2.\nGuess: 2\nFeedback: higher.\n"
        "Thought: Between 2 and 9. I guess 7.\nGuess: 7\nFeedback: higher.\n"
        "Thought: Above 7 and below 9 means 8.\nGuess: 8\nFeedback: correct!\n\n")


def load():
    from tokenizers import ByteLevelBPETokenizer
    from transformers import GPT2LMHeadModel
    tok = ByteLevelBPETokenizer(f"{MODEL_DIR}/vocab.json", f"{MODEL_DIR}/merges.txt")
    model = GPT2LMHeadModel.from_pretrained(MODEL_DIR, dtype=torch.float32)
    model.eval()
    return tok, model


@dataclass
class Turn:
    context: list[int]  # tokens the model conditioned on for this turn
    response: list[int]  # model-generated tokens
    logp_rollout: list[float]  # sampler log-probs of response tokens
    guess: int | None
    feedback: str


@dataclass
class Episode:
    secret: int
    group: int
    mode: str
    turns: list[Turn] = field(default_factory=list)
    reward: float = 0.0

    def joined(self):
        """For mode 'full': one sequence = context of turn 1 + all responses/feedback; mask marks model tokens."""
        assert self.mode == "full"
        seq = list(self.turns[0].context)
        mask = [0] * len(seq)
        turn_id = [-1] * len(seq)
        lpr = [0.0] * len(seq)
        for i, t in enumerate(self.turns):
            assert seq == t.context[: len(seq)] and len(t.context) == len(seq), "turn context must be the running history"
            seq += t.response
            mask += [1] * len(t.response)
            turn_id += [i] * len(t.response)
            lpr += t.logp_rollout
            if i + 1 < len(self.turns):
                fb = self.turns[i + 1].context[len(seq):]
                seq += fb
                mask += [0] * len(fb)
                turn_id += [-1] * len(fb)
                lpr += [0.0] * len(fb)
        return seq, mask, turn_id, lpr


def summary(history):
    if not history:
        return ""
    parts = [f"{g} ({fb})" if g is not None else f"invalid ({fb})" for g, fb in history]
    return "Earlier guesses: " + ", ".join(parts) + ".\n"


def parse_guess(text):
    """The first integer in the turn's text (after an optional 'Guess:')."""
    m = re.search(r"Guess:\s*(\d+)", text) or re.search(r"(\d+)", text)
    return int(m.group(1)) if m else None


@torch.no_grad()
def sample_turn(model, ctx, gen, temperature=None):
    """Sample until a newline follows text that contains a number, or MAX_TURN_TOKENS."""
    temperature = TEMPERATURE if temperature is None else temperature
    ids = torch.tensor([ctx])
    out = model(input_ids=ids, use_cache=True)
    past = out.past_key_values
    logits = out.logits[0, -1].float()
    resp, lps = [], []
    text_so_far = ""
    from_tok = load.tok  # set by rollout()
    for _ in range(MAX_TURN_TOKENS):
        logp = torch.log_softmax(logits / temperature, -1)
        t = int(torch.multinomial(logp.exp(), 1, generator=gen))
        resp.append(t)
        lps.append(float(logp[t]))
        text_so_far = from_tok.decode(resp)
        if t == NL and re.search(r"\d", text_so_far):
            break
        out = model(input_ids=torch.tensor([[t]]), past_key_values=past, use_cache=True)
        past = out.past_key_values
        logits = out.logits[0, -1].float()
    return resp, lps, text_so_far


def rollout(model, tok, secret, group, mode, gen):
    load.tok = tok
    ep = Episode(secret=secret, group=group, mode=mode)
    history = []
    ctx = tok.encode(SHOT + INSTR + "Thought:").ids
    for i in range(MAX_TURNS):
        if mode == "compact" and i > 0:
            ctx = tok.encode(SHOT + INSTR + summary(history) + "Thought:").ids
        resp, lps, text = sample_turn(model, ctx, gen)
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
