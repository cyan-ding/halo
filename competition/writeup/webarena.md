---
title: Teaching a Local Model to Use WebArena
date: 2026-12-12
summary: Post-training Qwen4-35B-A3B as Bro's planner, on self-hosted WebArena sites.
---

**Halo Competition (White Circle), fine-tuning track; Dec 2026**

Cyan Ding. Platforms used: Modal, RunPod, Lambda.

Post-training the model behind [Bro](https://github.com/cyan-ding/bro), my local browser agent, with [Halo](https://github.com/whitecircle/halo). It goes from 22.8% to 36.5% on held-out WebArena tasks.

<figure>
<img src="/webarena/held-out.png" alt="Bar chart of held-out pass rates: base 22.8%, RL from base 21.2%, SFT rounds 1 to 3 at 30.6%, 36.1% and 36.3%, and SFT round 3 plus RL at 36.5%." />
<figcaption>Pass rate on 146 held-out WebArena tasks, 3 greedy passes each, sites reset before every pass. Almost all of the gain comes from SFT.</figcaption>
</figure>

---

## Context

- Bro is a fast browser agent: the model reads a compact page and answers with one-line actions like `click 12`. It runs a 3B-active MoE locally.
- The model was never trained for this. It often wraps its actions in prose, or in a tool call Bro can't run.
- [WebArena-Verified](https://github.com/ServiceNow/webarena-verified) gives real websites (a shop, its admin panel, a Reddit clone) that run in Docker, and a checker for every task. So the reward is a real pass or fail, with no LLM judge.
- Task: make Qwen4-35B-A3B a better Bro planner on these sites, measured on tasks it never trained on.*

**473 tasks from three sites, split so that tasks built from the same template stay on one side: 327 for training, 146 held out.*

---

## Results

Each model ran the 146 held-out tasks three times, greedy, with the sites re-created from their images before each pass.

| | solved | per pass |
|---|---|---|
| Base Qwen4-35B-A3B | 22.8% | 32 / 31 / 37 |
| RL from base, 60 steps | 21.2% | 34 / 28 / 31 |
| SFT round 1 | 30.6% | 45 / 43 / 46 |
| SFT round 2 | 36.1% | 52 / 55 / 51 |
| SFT round 3 | 36.3% | 52 / 53 / 54 |
| **SFT round 3 + RL, step 20 (submitted)** | **36.5%** | 53 / 56 / 51 |

- Paired by task, the submitted model is +13.7 points over base (95% interval +8.2 to +19.2): 41 tasks got better, 9 got worse.
- RL on top of SFT added +0.2 points (interval −3.2 to +3.4), which is noise.
- On the 75 held-out tasks that don't change the site, sampled at temperature 1, RL looks a bit better: base 21.8%, SFT round 3 36.0%, step 20 40.4%. The +4.4 over SFT is still inside the noise (−0.9 to +10.2).

---

## How I did it

**SFT on its own wins.** Each round, the current model plays every training task a few times. I keep the shortest solved episodes and train on just the action lines Bro actually ran, dropping prose and broken calls. Three rounds took 926, then 2,508, then 3,528 rows. LoRA, trained with Halo on Modal B200s.

**RL from the SFT model.** Online GRPO in Halo, 8 episodes per task and 64 per step, on the 125 training tasks that don't change the site (eight copies of a task that edits the shop would step on each other). LoRA on attention, the linear-attention layers and all 256 experts, with the Muon optimizer. The reward charges wrong answers and loops. 50 steps on 3 B200s on RunPod took about 6 hours.

**Self-distillation on failures.** When every episode of a task fails, GRPO gets no gradient from it. So on failed episodes the model also learns from a frozen copy of the SFT model that is shown a hint about where the right page is. Hints are strong: a hint with the correct ending lifts the SFT model from 69 to 150 of 166 training tasks. That hint contains the answer, so the run used one that only names the route.

<figure>
<img src="/webarena/rl-curve.png" alt="Line chart of solve rate over 50 RL steps: training tasks noisy between 15% and 40%, held-out evals between 36% and 47%." />
<figcaption>Solve rate during RL. The training line moves a lot step to step because each step draws different tasks. The held-out line is one sampled pass every 10 steps.</figcaption>
</figure>

**Plumbing.** The sites and Bro's worker run on a separate Lambda machine, reached over SSH tunnels. The policy model is served by SGLang next to the trainer, and Halo pushes new weights into it every step. Expert routing is replayed between the scoring pass and the update pass so the two agree on which experts ran.

**2-bit builds.** For running it on a Mac, the merged models are quantized to 2-bit GGUFs (27.7 GB) using Unsloth's per-tensor recipe. Their pass rate is not measured yet.

---

## What failed or wasn't tried

- RL straight from the base model made it worse (22.8% → 21.2%). The base model never solved 98 of 166 training tasks in 8 tries, so most groups carried no signal.
- RL from SFT, with or without self-distillation, never beat SFT under greedy decoding. 80 steps without distillation got 36.8%; 20 steps with it got 36.5%.
- Earlier distillation runs used the hint with the answer in it, which teaches the student to guess an answer it can't see on the page. The route-only hint didn't add accuracy either.
- RL only trained on tasks that don't change the site. Running a copy of the sites per rollout would fix this, but I didn't build it.
- Only three of WebArena's sites, and only one benchmark.

---

## Links

- [Code (Halo fork, branch `work`)](https://github.com/cyan-ding/halo/tree/work/bro_webarena)
- [LoRA adapters](https://huggingface.co/blueplus/bro-webarena-qwen4-adapters)
- [2-bit GGUF builds](https://huggingface.co/blueplus/bro-webarena-qwen4-gguf)
- [Tasks and training data](https://huggingface.co/datasets/blueplus/bro-webarena-tasks)
- [Every eval episode and training log](https://huggingface.co/buckets/blueplus/bro-webarena-runs)
- [Bro](https://github.com/cyan-ding/bro)
- [WebArena-Verified](https://github.com/ServiceNow/webarena-verified)
