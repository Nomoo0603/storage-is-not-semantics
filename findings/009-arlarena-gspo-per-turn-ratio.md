# 009: ARLArena's GSPO runs on WebShop and ALFWorld compute the "sequence-level" ratio per turn

**Status: a design observation, not a bug.** Read from public code only. Nothing was run.
Nothing has been filed or sent, and the authors have not been contacted.

**Intended objective, as the paper states it** (arXiv 2602.21534v3, §4.1, quoted in
NOVELTY #18):
- the framework segments "each complete trajectory into multiple single-turn samples for
  policy optimization";
- it reports that "sequence-level clipping ensures stable improvement" (GSPO), while
  tolerant clipping (CISPO, SAPO) collapses.

**What the code does.** Repository `github.com/WillDreamer/ARL-Arena`, commit
`a25a2a229c85431b421ac785fa5f375a99b2072a` (2026-05-02), which vendors verl `0.5.0.dev`.
1. **The run.** `examples/shop_agent_trainer/Qwen3_4B/train_gspo.sh` sets:
   - `estimator="gspo"` (l. 36);
   - `recipe.shop_agent.main_shop_agent` (l. 61);
   - clip `3e-2` / `4e-2` (l. 81–82);
   - `loss_agg_mode="seq-mean-token-mean"` (l. 83);
   - `env.max_steps=15` (l. 105).

   The ALFWorld script (`examples/embody_agent_trainer/Qwen3-4B/train_gspo.sh`) uses
   `recipe.world_agent.main_world_agent` (l. 52) and clip `3e-3` / `4e-3` (l. 72–73).
2. **The loss.** `recipe/shop_agent/ppo/ray_trainer.py:361–363`: for the GSPO estimator,
   `policy_loss.loss_mode = "gspo"`.
   - The actor is the vendored `verl/workers/actor/dp_actor.py`, which calls
     `get_policy_loss_fn(loss_mode)` (l. 467–468).
   - That function resolves to `@register_policy_loss("gspo")` in
     `verl/trainer/ppo/core_algos.py:1014`.
3. **The ratio is per stored row.** `verl/trainer/ppo/core_algos.py:1052–1058`:
   `seq_lengths = response_mask.sum(-1)`, and the mean log-ratio is taken over each row's
   response tokens. This is the same per-row form as upstream verl (THEORY §2).
4. **A stored row is one environment step.** `agent_system/multi_turn_rollout/rollout_loop.py`:
   - the rollout loops `for _step in range(self.config.env.max_steps)` (l. 334);
   - it appends each environment's step dict, `total_batch_list[i].append(batch_list[i])`
     (l. 420);
   - `gather_rollout_data` turns every active step into its own row,
     `effective_batch.append(data)` (l. 271).

   Both `main_shop_agent.py` (l. 210) and `main_world_agent.py` (l. 212) use this
   `TrajectoryCollector`.

**So, in these two configurations,** GSPO's ratio and clip act on one turn's response,
not on the episode. This is consistent with the stated design: the "sequence" is the stored
single-turn sample. The finding is about the label. The paper's comparison of
"sequence-level" GSPO with tolerant-clip methods is, in these configurations, a comparison at
turn-level ratios.

**Not established:**
- that this commit is the code behind the paper's reported runs;
- the math/TIR pipeline was not part of the first read. **It has been read since: there the
  ratio is episode-level** (addendum below);
- whether episode-level ratios would change their ranking of GSPO against CISPO and SAPO.

The clip ranges (3e-2/4e-2 and 3e-3/4e-3) are 100× and 10× GSPO's published 3e-4/4e-4. That
is a tuning choice, recorded here only so the comparison is not misread.

**Commands and raw output** (2026-12-17, read-only):
```
$ gh search repos ARLArena --limit 5
WillDreamer/ARL-Arena	[ICML2026] ARLArena	public	2026-12-04T23:55:43Z
mandyyyyii/ARLArena_Async		public	2026-01-20T23:56:30Z
$ git clone --depth 1 https://github.com/WillDreamer/ARL-Arena.git && git log -1 --format="%H %cI"
a25a2a229c85431b421ac785fa5f375a99b2072a 2026-05-02T11:37:15-07:00
$ cat verl/version/version
0.5.0.dev
$ grep -n "estimator=\|clip_ratio\|loss_agg_mode\|max_steps\|main_shop_agent" examples/shop_agent_trainer/Qwen3_4B/train_gspo.sh
36:estimator="gspo" 
61:    python3 -m recipe.shop_agent.main_shop_agent \
62:        algorithm.adv_estimator=$estimator \
81:        actor_rollout_ref.actor.clip_ratio_low=3e-2 \
82:        actor_rollout_ref.actor.clip_ratio_high=4e-2 \
83:	    actor_rollout_ref.actor.loss_agg_mode="seq-mean-token-mean" \
105:        env.max_steps=15 \
$ grep -n "clip_ratio\|main_world_agent\|estimator=" examples/embody_agent_trainer/Qwen3-4B/train_gspo.sh
25:estimator="gspo"
52:    python3 -m recipe.world_agent.main_world_agent\
53:        algorithm.adv_estimator=$estimator \
72:        actor_rollout_ref.actor.clip_ratio_low=3e-3 \
73:        actor_rollout_ref.actor.clip_ratio_high=4e-3 \
$ sed -n 360,363p recipe/shop_agent/ppo/ray_trainer.py
                self.config.actor_rollout_ref.actor.policy_loss.loss_mode = "aepo"
        if self.config.algorithm.adv_estimator == AdvantageEstimator.GSPO:
            with open_dict(self.config):
                self.config.actor_rollout_ref.actor.policy_loss.loss_mode = "gspo"
$ sed -n 467,468p verl/workers/actor/dp_actor.py
                    loss_mode = self.config.policy_loss.get("loss_mode", "vanilla")
                    policy_loss_fn = get_policy_loss_fn(loss_mode)
$ sed -n 1014,1015p verl/trainer/ppo/core_algos.py; sed -n 1052,1058p verl/trainer/ppo/core_algos.py
@register_policy_loss("gspo")
def compute_policy_loss_gspo(
    seq_lengths = torch.sum(response_mask, dim=-1).clamp(min=1)
    negative_approx_kl_seq = torch.sum(negative_approx_kl * response_mask, dim=-1) / seq_lengths

    # Combined ratio at token level:
    # s_i,t(θ) = sg[s_i(θ)] · π_θ(y_i,t|x, y_i,<t) / sg[π_θ(y_i,t|x, y_i,<t)]
    # In log space: log(s_i,t(θ)) = sg[log(s_i(θ))] + log_prob - sg[log_prob]
    log_seq_importance_ratio = log_prob - log_prob.detach() + negative_approx_kl_seq.detach().unsqueeze(-1)
$ grep -n "total_batch_list\[i\].append\|effective_batch.append\|for _step in range" agent_system/multi_turn_rollout/rollout_loop.py
271:                    effective_batch.append(data)
334:        for _step in range(self.config.env.max_steps):
420:                total_batch_list[i].append(batch_list[i])
$ grep -n "TrajectoryCollector" recipe/shop_agent/main_shop_agent.py recipe/world_agent/main_world_agent.py
recipe/shop_agent/main_shop_agent.py:210:        from agent_system.multi_turn_rollout import TrajectoryCollector
recipe/world_agent/main_world_agent.py:212:        from agent_system.multi_turn_rollout import TrajectoryCollector
```

## Addendum (2026-12-17 ~22:50 UTC): the math/TIR pipeline stores one row per episode
Read from the same clone (a25a2a22), read-only, nothing run.
- **Rows.** `recipe/math_agent/agent_utils.py` runs up to `MAX_TURNS=5` turns. It appends each
  turn's response and tool observation to one right-hand side (l. 507,
  `_update_right_side`; `_info_masked_concatenate_with_padding`, l. 237). It returns one
  row per episode (l. 523 → `_compose_final_output`, l. 539: `input_ids` = prompt + all
  turns). `info_mask` covers the tool observations (l. 551).
- **Mask.** With `tool_use` on, `ray_trainer.py` l. 1498–1506 sets
  `loss_mask = info_mask · response_mask`. Because `REMOVE_EXTRA_VOID_TURN=True` in the
  script, it then sets `response_mask = loss_mask`. Tool-output tokens therefore drop out
  of the loss, and so out of GSPO's length-normalised mean.
- **Loss.** `algorithm.adv_estimator=gspo` (script l. 314) sets
  `policy_loss.loss_mode = "gspo"` (`ray_trainer.py` l. 542). That is the same vendored
  `compute_policy_loss_gspo`, with the ratio per row.

**So in this pipeline the GSPO ratio is over the whole episode's model tokens:
episode-level, as "sequence-level" suggests.** The clip range is GSPO's published 3e-4/4e-4.

**What this changes.** ARLArena's code is not uniformly turn-level. The same label,
"sequence-level clipping", means an episode-level ratio at ε = 3e-4/4e-4 for math/TIR. It
means a turn-level ratio at ε = 3e-3/4e-3 (ALFWorld) and 3e-2/4e-2 (WebShop) for the two
agent tasks. Storage, not the algorithm's name, sets the unit, and it differs across tasks
within one paper. Whether this affects any of their conclusions is still unknown, and the
caveat that this commit may not be the code behind the reported runs still applies. Why
the turn-level tasks use a wider ε is not stated in the code, and we do not guess.

Raw output:
```
$ grep -n "CLIP_RATIO_LOW=\|CLIP_RATIO_HIGH=\|MAX_TURNS=\|TOOL_USE=\|REMOVE_EXTRA_VOID_TURN=\|adv_estimator=\|recipe.math_agent" examples/math_trainer/4B/train_gspo.sh
16:CLIP_RATIO_LOW=3e-4
17:CLIP_RATIO_HIGH=4e-4
18:MAX_TURNS=5
32:TRAIN_DATASET=("$PATH_PREFIX/recipe/math_agent/dataset/simplelr_math_35/train_new")
33:VALID_DATASET=("$PATH_PREFIX/recipe/math_agent/dataset/simplelr_math_35/aime" "$PATH_PREFIX/recipe/math_agent/dataset/simplelr_math_35/aime25")
42:REMOVE_EXTRA_VOID_TURN=True
51:TOOL_USE=True
193:    --max_turns) MAX_TURNS="$2"; shift 2 ;;
199:    --tool_use) TOOL_USE="$2"; shift 2 ;;
312:PYTHONUNBUFFERED=1 python -m recipe.math_agent.main_math \
314:    algorithm.adv_estimator=gspo \
$ grep -n "policy_loss.loss_mode = \"gspo\"" recipe/math_agent/ray_trainer.py
542:                self.config.actor_rollout_ref.actor.policy_loss.loss_mode = "gspo"
$ sed -n "1497,1506p" recipe/math_agent/ray_trainer.py

                        loss_mask = batch.batch["info_mask"][:, -response_length:]
                        
                        batch.batch["loss_mask"] = loss_mask * response_mask
                        if self.config.trainer.remove_extra_void_turn:
                            batch.batch["loss_mask"] = batch.batch[
                                "loss_mask"
                            ] * batch.batch["void_turn_mask"].reshape(-1, 1)

                            batch.batch["response_mask"] = batch.batch["loss_mask"] # the response mask is the loss mask
$ grep -n "original_right_side = self._update_right_side\|return self._compose_final_output\|final_output\[\"input_ids\"\] = torch.cat\|final_output\[\"info_mask\"\] = torch.cat" recipe/math_agent/agent_utils.py
507:            original_right_side = self._update_right_side(
523:        return self._compose_final_output(
539:        final_output["input_ids"] = torch.cat(
551:        final_output["info_mask"] = torch.cat(
$ grep -n "def _info_masked_concatenate_with_padding" -A3 recipe/math_agent/agent_utils.py
237:    def _info_masked_concatenate_with_padding(
238-        self,
239-        prompt: torch.Tensor,
240-        prompt_with_mask: torch.Tensor,
241-        response: torch.Tensor,
242-        info: torch.Tensor = None,
243-        pad_to_left: bool = True,
244-    ) -> torch.Tensor:
245-        """Concatenate tensors and handle padding. Additionally, create a mask (info_mask) to cover the information block if it exists."""
```

