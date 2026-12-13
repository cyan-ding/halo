# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen4-35B-A3B
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal
- Team lead: @cyan-ding
- Branch of the public fork that holds the final code: work (https://github.com/cyan-ding/halo/tree/work)

## What changed and why

`bro_webarena/` makes [Bro](https://github.com/cyan-ding/bro), a local browser agent, a Halo environment on three self-hosted WebArena-Verified sites: each turn is one planner call, and WebArena-Verified's checkers score the episode. Nothing under `halo/` changes. Qwen4-35B-A3B is post-trained on it in two stages. First, three rounds of LoRA SFT on the model's own shortest solved episodes. Then online GRPO from the round-3 model, with LoRA on attention, the GatedDeltaNet projections and every routed expert, Muon, and a reward that charges a wrong answer and looping. Failed rollouts also take a self-distillation term (`bro_webarena/opd_trainer.py`) toward the frozen round-3 model, which is shown a route to the right page and never the answer. The submitted model is step 20 of that run.

## Result

Task success in percent of episodes solved, on held-out tasks that share no intent template with the training tasks. Under protocol A (the 146 held-out tasks, three greedy passes, sites re-created before each), the base model solves 22.8% and the submitted step-20 model 36.5%: +13.7 points paired by task, 95% bootstrap interval +8.2 to +19.2. The base was scored on one B200 and step 20 on one H200; SFT round 3, scored on both, gave 36.3 on each.

Nearly all of that gain comes from SFT. Step 20 over SFT round 3 is +0.2 points under protocol A (interval -3.2 to +3.4).

- Protocol A, every model: base 22.8, GRPO from base 21.2, SFT round 1 30.6, round 2 36.1, round 3 36.3, GRPO from round 3 (80 steps) 36.8, GRPO with self-distillation at step 20 (submitted) 36.5.
- Protocol B, the 75 read-only held-out tasks, 3 sampled episodes each: base 21.8, SFT round 3 36.0, step 20 40.4, step 50 39.1. Step 20 over round 3 is +4.4 points (interval -0.9 to +10.2).

`competition/results/held_out.csv` holds every episode behind these numbers.

## How to reproduce

```bash
python bro_webarena/held_out_eval.py --work /scratch/bro-eval --adapter sft3 --adapter grpo-step20
```

It scores the submitted model on the 146 held-out tasks: three greedy passes, the sites re-created from their images before each. With no `--adapter` it scores the base model the same way. It needs one GPU node with Docker and about 400 GB under `--work`: it starts the three WebArena-Verified sites and Bro's worker, folds the adapters from [blueplus/bro-webarena-qwen4-adapters](https://huggingface.co/blueplus/bro-webarena-qwen4-adapters) into the release in the Halo image, and serves the model with Halo's SGLang image. `bro_webarena/eval_table.py` rebuilds every number in the manifest from the stored episodes. Training ran on 3 B200: two train, one serves SGLang (`finetune.command`). The command was written after the measurements from the pieces they used and has not been run end to end itself.

## What it builds on

- [Bro](https://github.com/cyan-ding/bro): the browser agent whose planner this model is; `bro_webarena/` drives it as a Halo environment.
- [WebArena-Verified](https://github.com/ServiceNow/webarena-verified): the tasks and the evaluators that score every episode, built on [WebArena](https://github.com/web-arena-x/webarena).
- The `am1n3e/webarena-verified-*` site images for shopping, shopping admin and Reddit.
- [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF): the per-tensor types of its UD-Q2_K_XL build, copied for the 2-bit builds.

## Limits

The gain of step 20 over SFT round 3 is inside the noise of the eval. Thinking stayed off (`rollout_thinking: false`) to match Bro's low-latency action format, which gave GRPO no reasoning tokens to shape and may have capped RL gains. The base and the submitted model were scored under protocol A on different GPU types (B200, H200); the round-3 control scored the same on both. Protocol B leaves out tasks that change a site. GRPO from the base model lowered the score, and GRPO without distillation left it level. The 2-bit builds have no measured pass rate. The eval needs self-hosted sites.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @cyan-ding, 2026-12-02
