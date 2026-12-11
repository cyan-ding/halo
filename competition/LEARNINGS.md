# What the Bro on WebArena work has shown

State on Dec 9, 2026, 20:30 UTC. `HANDOFF.md` beside this file holds the launch commands and where every artifact lives. This file holds what each experiment showed, and what published work says about it (Dec 10).

## Where we stand

Supervised fine-tuning took Qwen4-35B-A3B from 22.8% to about 36% on the 146 held-out WebArena tasks, and nothing tried since has moved it. Three models sit level at that score: SFT round 2, SFT round 3, and GRPO from round 3.

- **SFT:** it works and has plateaued. Round 1 gave 30.6%, round 2 gave 36.1%, round 3 gave 36.3%.
- **GRPO:** no gain, from the base model or from the SFT model. The reward is all-or-nothing per episode, and the update was too small to matter.
- **Hinted teacher:** a strong one. Told the correct ending, the round-3 model solves 150 of 166 training tasks against 69 without the hint.
- **Online distillation:** the first run collapsed, answering `done` on the first page by step 13. A second run with a corrected mask and a lower learning rate held steady for the 8 steps the budget allowed. It has no held-out score.
- **Budget:** the participant reported $13 of Modal credits before the second distillation run, which used about $12.

With the credits gone, the submission is one of the three SFT-level models unless more credits arrive.

## Results

Each score is three greedy passes over the 146 held-out tasks, in bf16 on a Modal B200, with the sites reset before each pass. The spread between passes of one model is 3 to 6 tasks, so a difference under about one point is noise.

| Model | Pass rate | Solved per pass (of 146) |
|---|---|---|
| Base Qwen4-35B-A3B | 22.8% | 32, 31, 37 |
| GRPO from base, 60 steps | 21.2% | 34, 28, 31 |
| SFT round 1 | 30.6% | 45, 43, 46 |
| SFT round 2 | 36.1% | 52, 55, 51 |
| SFT round 3 | 36.3% | 52, 53, 54 |
| GRPO from SFT round 3, 80 steps | 36.8% | 56, 53, 52 |
| SFT round 3 with three added prompt rules | 37.2% | 57, 54, 52 |

Not measured on the held-out tasks: the on-policy distillation checkpoint (step 10, already degraded in training), and the 2-bit build of round 2 that runs on the Mac inside the 12 GB cap.

## What SFT taught us

SFT is the only method that has raised the score, and its gain stopped after round 2.

- **Gain per round:** 22.8% to 30.6% to 36.1%. Round 3 added 1 solved episode of 438.
- **Episode length:** tuned models try longer. Round 1 averages 14.5 steps a task against the base model's 9.8, because it keeps going to the 25-step cap on tasks it fails. Solved episodes take about 10 steps.
- **Room for later methods:** over eight sampled rollouts per training task, round 2 always solves 35 tasks and never solves 73. The base model always solves 14 and never solves 98.
- **Compression:** round 2 as a 2-bit build runs under Splash on the Mac inside 12 GB at 1.32 s per planner call, against 2.16 s for the base model at 2 bits. Its pass rate at 2 bits is unmeasured.

## What GRPO taught us

Eighty GRPO steps from round 3 left the score where it was: 161 solved episodes of 438 against 159. The run was configured too timidly and the reward gave it little to learn from.

The configuration: LoRA rank 32, score centering on (top 16), DAPO loss, no KL term, 4 tasks with 8 rollouts each per step, learning rate 1e-5 on a cosine, temperature 1.0, reward 1 minus 0.01 per step if solved and 0 otherwise.

| Finding | Evidence |
|---|---|
| The update was small | Adapter weight change 0.14, against 1.98 for the round-3 SFT adapter: 14 times smaller |
| Most groups carried no gradient | Of 320 task groups, 137 were all-fail and 67 all-pass. A step averaged 1.9 useful groups of 4 |
| Tasks were seen too rarely | Each task came up about twice. Solve rate on revisit went from 37.3% to 37.9% |
| The rising training reward was noise | Ten-step means of 0.29, 0.36, 0.41, 0.29, 0.34, 0.36, 0.39, 0.37, on a different draw of tasks each step |
| Failures are wrong answers, not timeouts | Of 1,594 failed episodes, 1,499 ended in `done` with a wrong result and 89 ran out of steps |
| Failed episodes loop | An action repeats four or more times in 43% of failed episodes, against 14% of solved ones |

The run had no errors and no clipping, and score centering was active on 99.5% of tokens. It was not broken. It was short, low-rate, and starved by a binary reward.

Partial credit would help only some of it. Scoring retrieval answers by item-level overlap with the reference would separate 42 of 86 all-fail retrieval groups, and none of the 36 all-fail navigation groups. Useful groups per step would rise from about 1.9 to about 2.4. This was estimated from the traces and never run.

A rerun worth its cost would train only on the 75 tasks with mixed outcomes, at a higher learning rate. That has not been tried.

## What the checker wants

Some tasks the model never solves are lost on the exact form the checker requires, not on browsing. All are winnable: the model never produces the specific page request or ending the checker looks for. These examples come from the training tasks.

| Task pattern | What the checker requires | What the model does |
|---|---|---|
| Open a product category | The canonical address, such as `/clothing-shoes-jewelry/men/shoes.html` | Lands on the same category through `?cat=145` |
| Admin order list by status | The grid's own filter request with `filters[status]` set, sent from the orders page | Edits the address by hand, or stops on the unfiltered list |
| Reviews at or below 3 stars, when none exist | The ending `not_found` | Ends with `done retrieve []` |
| Search for a phrase | The query with a leading space, as the task wrote it | Sends the trimmed query |

One possible confound on the admin tasks is unverified: Magento saves grid filters per admin account, and concurrent rollouts share one account.

The train and test sets are split by task template, so a pattern seen in training does not recur in the held-out set. Fixing these by rule helps training tasks only.

## Prompt rules and the hinted teacher

Two cheap measurements on the round-3 model, Dec 7. The prompt rules did nothing, and the hint more than doubled the solve count.

**Three added prompt rules** (answer `not_found` in place of an empty list, reach categories through the menus, filter admin tables with the Filters control) scored 37.2% on the held-out tasks against 36.3% without them. The difference is inside the noise. Tasks expecting `not_found` went from 5 to 6 solved of 27 episodes, so the model mostly ignored the rule. The rules were left out of `prompts.py`.

**A per-task hint** appended to every prompt: the correct final line from the task's reference check, plus the page request the checker looks for. One greedy pass over the 166 read-only training tasks:

| Task kind | Plain | Hinted | Tasks |
|---|---|---|---|
| Retrieve data | 49 | 108 | 110 |
| Navigate | 18 | 32 | 44 |
| Expects `not_found` | 2 | 9 | 10 |
| Expects `not_allowed` | 0 | 1 | 2 |
| Total | 69 | 150 | 166 |

- **Browsing:** the hinted model still browses. 15 of its episodes end within two steps, against 13 without the hint. It averages 6.5 steps against 12.4.
- **Navigation:** the cleaner test. There the hint names a destination and the model still has to find the route. It went from 18 to 32.
- **Retrieval:** partly a leak. The hint contains the answer, so the hinted model's final line comes from the hint, not the page.

## On-policy self-distillation

The one fully online run collapsed. By step 13 the model answered `done` on the first page with a made-up answer, and the solve rate of its episodes fell to zero. It was stopped at step 15.

### The design

Each training step, the model plays fresh episodes with no hint. For every step of every episode, the same model reads the same prompt a second time with the task's hint spliced in at the end. The loss is the reverse KL between the two next-token distributions, on the tokens of the model's own reply. No reward and no policy gradient enter it.

- **Why it fits the harness:** Bro rebuilds its prompt every step, so an episode is a set of independent prompt-and-reply rows. The multi-turn GRPO trainer already trains one row per step, the same shape Halo's single-turn SDPG trainer uses.
- **Where the code is:** `bro_webarena/opd_trainer.py`, about 180 lines, with no change to Halo. It reuses Halo's SDPG scoring functions on the environmental trainer.
- **Why it is denser than GRPO:** every row gives a signal, including the all-fail groups where GRPO learns nothing. The first steps measured about 0.19 nats of KL per token.
- **Settings of the run:** teacher is the live model, GRPO loss at weight 0, learning rate 5e-5 on a cosine with 3 warmup steps, 16 tasks with 2 rollouts each per step, all-fail tasks kept in the batch.
- **The done-line mask:** on the 122 tasks whose hint gives the ending away (retrieval, `not_found`, `not_allowed`), the whole `done` line got no training signal. Navigation tasks kept it.

Halo has two other variants that were considered and not run. Its offline self-distillation trains on a fixed dataset and always adds an SFT loss with no coefficient. Its online SDPG adds the KL term to GRPO, but supports only single-prompt tasks on vLLM.

### The run

| Steps | KL per token | Solve rate of the step's episodes | Steps per episode |
|---|---|---|---|
| 1 to 3 | 0.18 | 39% | 11.7 |
| 4 to 7 | 0.10 | 42% | 10.1 |
| 8 to 10 | 0.17 | 25% | 7.7 |
| 11 to 12 | 0.04 | 20% | 2.8 |
| 13 to 15 | 0.01 | 1% | 1.2 |

At step 14 the traces show replies such as `done retrieve ["Sarah Miller"]` on the admin dashboard, before any browsing. The KL reaching zero was not success: trained tokens per micro-batch had fallen from about 110 to about 3. The gradient norm rose from about 0.4 to about 1.5 once the learning rate reached its peak.

### Why the first run collapsed

Three causes are consistent with the evidence. No second run has separated them.

1. **The mask:** it removed the penalty for stopping. Masking the whole `done` line also hid the decision to stop, so stopping early cost nothing on 122 of 166 tasks. A reply that was only a `done` line left the loss entirely.
2. **The teacher:** it was the live model. It moved with the student, and with no GRPO term beside it nothing punished a failed episode.
3. **The learning rate:** a guess, and too high. It was the SFT rounds' 5e-5, chosen because the GRPO run's 1e-5 had moved the weights 14 times less than SFT.

### The second run

Dec 9, from round 3 again, with two changes: only the data after `done OPERATION` is untrained, so the decision to finish stays in the loss, and the learning rate is a constant 2e-5. The teacher was still the live model. Each step held 16 episodes, to fit 8 steps into a 31-minute cutoff.

| Step | KL per token | Solved of 16 | Steps per episode | Episodes ended within 2 steps |
|---|---|---|---|---|
| 1 | 0.23 | 2 | 16.6 | 0 |
| 2 | 0.24 | 2 | 12.0 | 0 |
| 3 | 0.31 | 9 | 9.1 | 2 |
| 4 | 0.11 | 5 | 12.5 | 2 |
| 5 | 0.06 | 6 | 10.4 | 2 |
| 6 | 0.11 | 6 | 9.9 | 0 |
| 7 | 0.17 | 2 | 13.2 | 0 |
| 8 | 0.10 | 9 | 8.9 | 1 |

- **No collapse in 8 steps:** episode length shows no trend, and episodes that end within two steps stay at 0 to 2 of 16.
- **No gain shown either:** 41 of 128 episodes solved, 32%, on a different draw of 8 tasks each step. The first run solved 39% over its first three steps of 32 episodes. Neither figure separates from the other at these counts.
- **Short of the first run's danger zone:** the learning rate summed over these 8 steps is 1.6e-4, about what the first run had applied by its step 5. Its episodes began to shrink at steps 6 and 7.
- **Not evaluated:** the step-5 checkpoint is at `runs/qwen4-webarena-opd2-sft3/checkpoint-5` on the volume. A merge and three held-out passes cost about $8.

### What a longer run should change

1. Keep the second run's mask and learning rate, and run past step 10 with a held-out eval at the end.
2. Score the teacher with the adapter switched off, so it stays the round-3 model that solved 150 of 166 with the hint.
3. Consider keeping a small GRPO weight, so a failed episode is punished directly.

## What the literature says

A second review on Dec 11, 2026, of web-agent RL papers from June to November 2026, is in the last section of `LAMBDA_PLAN.md`. It found smaller RL gains on fixed task sets than the papers below suggest, and no consistent advantage for self-distillation over plain GRPO.

A review of published work on Dec 10, 2026, read against the runs above. Two research agents read the arXiv abstracts or pages and the lab blogs cited here. They did not open the full text of every paper, and none of the claims below was rerun by us. Where a line is our own reading and not a paper's, it says so.

Each of the two methods was a reasonable choice. The way each was configured goes against what the papers report, and that accounts for both results.

### Why GRPO did not move

- **Task count:** every WebArena RL result we found that worked trained on at least 647 tasks, often with thousands of generated ones added. WebRL (Qi et al., arXiv 2411.02337) took Llama-3.1-8B from 20.6% after SFT to 42.4% on WebArena-Lite, adding 500 tasks per phase built from the policy's failures. WebAgent-R1 (Wei et al., arXiv 2505.16421) took the same model from 8.5% to 44.8%. None reports a real gain from RL on a fixed set near our 166.
- **The SFT plateau is expected:** in WebRL's own comparison, SFT on filtered successes adds 2.4 points over plain SFT. Self-training sharpens a policy on tasks it already solves (AdaSTaR, arXiv 2505.16322), so rounds of it stall after one or two.
- **Groups without signal:** the standard remedy is to keep tasks whose pass rate sits between about 0.05 and 0.8 (WebRL's band; RAGEN, arXiv 2504.20073), sample more rollouts for those, and fill the batch with groups that have mixed outcomes (DAPO's dynamic sampling, WebSailor's DUPO in arXiv 2507.02592). This matches the 75 mixed-outcome tasks a rerun would train on.
- **The reward does not punish a guess:** a wrong `done` scores 0, the same as running out of steps, so stopping with a guess costs nothing against browsing on. That fits 1,499 of 1,594 failures ending in a wrong `done`. LENS (arXiv 2510.08696) and arXiv 2605.07689 argue for a nonzero reward on a wrong answer. The step penalty applies to solved episodes only, so it is not the cause. The link to our failure count is our own reading.
- **The adapter skips the MLP and experts:** our LoRA covers the attention and linear-attention projections only. Thinking Machines' "LoRA Without Regret" (blog, 2025) found attention-only LoRA well below MLP LoRA, Qwen3-30B-A3B included, with more rank not closing the gap. That was measured on SFT, so it may cap our SFT rounds too. Adapting the experts would make the GGUF delta much larger.
- **The learning rate is less clearly at fault:** 1e-5 with LoRA is about 10 times WebAgent-R1's full fine-tune rate of 1e-6, which is the multiplier Thinking Machines recommends for LoRA. They suggest about 15 times for runs under 100 steps, so 2e-5 to 3e-5 is defensible. Our reading is that the small weight change comes more from the 1.9 useful groups per step than from the rate.

### Why on-policy self-distillation collapsed

- **The hint holds the answer:** a teacher acting on information the student cannot observe teaches the student to guess. ADVISOR (Weihs et al., arXiv 2007.12173) named this the imitation gap. Two 2026 papers report our symptom on agents and reasoning:
  - *Privileged Self-Practice* (Su et al., arXiv 2609.29051): with a live hinted teacher, a multi-turn agent declares the task done before doing it, and ends below the untrained model (AppWorld, Qwen3-8B: 12.3 base, 25.6 GRPO, 5.3 OPSD).
  - RLSD (Yang et al., arXiv 2604.03128): answer leakage rises through training, and validation peaks between steps 10 and 20, then falls. Our first run collapsed at step 13.

  Masking the answer's data, as the second run did, leaves the teacher's whole distribution leaning toward finishing at once. Our reading is that the second run would drift the same way over more steps.
- **The teacher moved with the student:** two papers ablated this directly. SDFT (Shenfeld et al., arXiv 2601.19897) reports that a live teacher makes training diverge. SDPO (Hübotter et al., arXiv 2601.20802) reports 36.1 for a live teacher, 48.8 for a frozen one and 49.3 to 50.6 for an averaged or trust-region one. OPSD (Zhao et al., arXiv 2601.18734) and Thinking Machines' on-policy distillation both use a frozen teacher.
- **No reward term:** the stable agent hybrids keep the outcome reward as the main signal. SDPO mixes its term with a GRPO advantage at weight 0.9; SDAR (arXiv 2605.15155) and RLSD let the outcome set the direction of each update. Reward-free self-distillation appears where nothing can score the output (SDFT's continual learning, context distillation), or where the student could derive what the teacher was told, as with a math reference solution. Our checker can score every episode, and the student cannot know a retrieval answer before it reaches the page.
- **Less information can teach more:** abstract hints beat full reference solutions in arXiv 2609.25623. Guide (Nath et al., arXiv 2506.13923) forbids its hints from giving the answer, and uses them only on tasks where every rollout failed; guiding every task scored 40.97 against 51.03.

### What the papers would have us run

1. Keep the outcome reward as the main loss, with a wrong `done` scoring below a timeout.
2. Train on tasks with mixed outcomes, with more rollouts each, and fill each batch with groups that vary.
3. Hint only with the target page and route, never the answer.
4. Use hinted rollouts only on tasks where every rollout failed, through GRPO with an importance correction as in Guide or PSP.
5. Score any distillation term against a frozen teacher (the adapter switched off), at a small weight.
6. Keep the learning rate constant at 1e-5 to 2e-5, and stop a run when first-page `done` lines or episode length jump.
7. Grow the task set: variants of the training templates with new entities and values, checked by the same checker, as WebRL and AutoSurfer (arXiv 2604.27253) do. This helps only where the checker can score the variant.

Step-level reward models (Web-Shepherd, arXiv 2505.15277; WebArbiter, arXiv 2601.21872) have shown gains only for search at test time on WebArena, not for RL training. GiGPO (arXiv 2505.10978) gets a per-step advantage from states that repeat across rollouts, without a judge, and is the better-supported step-level option.

Not checked by the agents: DUPO's exact mechanism, the learning rate and batch size of WebRL, the group size of WebAgent-R1, and SDPO's recipe beyond its abstract and ablation table.

## Engineering lessons

- **Trainer and server in one container:** Modal's network between containers is IPv6 only, and Halo's weight sync refuses IPv6. `modal_grpo.py` runs both on three B200s and syncs over loopback.
- **Every row must reach the backward:** with the GRPO loss dropped, rows with no trained token skipped their gradient exchanges on one rank, and the two ranks deadlocked on the first step. Keeping the GRPO loss at weight 0 fixed it.
- **A wait needs a stall check:** that deadlock sat for an hour until the NCCL watchdog fired, at about $28. Waits on a run now stop after 25 minutes with no step.
- **Pace estimates:** take them from the real run. GRPO ran at 2.7 minutes a step against an estimate of 4.2 to 4.6. Distillation ran at about 4.5 against a smoke-test guess near 3.
- **Live signals:** solve rate and episode length per step showed the collapse by step 10, before any held-out eval was paid for.
- **Checkpoints as a learning-rate sweep:** with few steps, an earlier checkpoint is close to a lower-rate run, and evaluating one costs $3 to $5 against about $45 for another run.
- **Chat template of a merged checkpoint:** the SFT run's template closes the reasoning block whatever `enable_thinking` says, and the trainer refuses that. The configs point at the release's own template.
- **Ray actors:** they inherit the Ray head's environment, so the worker address goes to `ray start` too.
- **Stopping:** a serving app bills for its full `--hours` unless stopped. Check `modal container list` after every run.

## Cost

All of the work has cost about $430: about $290 to $300 on Modal and about $135 on HuggingFace. The SFT rounds, about $100 to $130 of it, raised the score from 22.8% to 36.3%, which is the whole gain so far. The other $300 or so went to GRPO, prompt rules and distillation, which added nothing measurable on the held-out tasks.

Every figure is an estimate from run times written into the handoff notes, not a bill. Three B200s cost about $22.50 an hour on Modal. The dashboards hold the real totals.

| When | Work | Platform | Cost | What it gave |
|---|---|---|---|---|
| Before Dec 5 | SFT rounds 1 to 3, evals of the base model and rounds 1 and 2, harness setup | Modal | about $100 to $110 | 22.8% to 36.1%, the only score gain |
| Before Dec 5 | GRPO from the base model, 60 steps, and other early work | HuggingFace | about $135 of $150 | 21.2%, no gain |
| Dec 5 to 6 | Round 3 eval, three GRPO smoke attempts | Modal | about $20 | Round 3 at 36.3%, level with round 2; a working GRPO pipeline |
| Dec 6 | GRPO from round 3, 80 steps, with the site host, merge and eval | Modal | about $90 | 36.8%, inside the noise; the reasons GRPO stalled |
| Dec 7 | Prompt rules and hinted teacher | Modal | about $10 | Rules: no gain. Hint: 69 to 150 of 166 training tasks |
| Dec 8 | Distillation smoke run that hung | Modal | about $28 | Nothing: an NCCL deadlock ran an hour |
| Dec 8 | Distillation smoke run that passed, then 15 steps with the site host | Modal | about $32 | The first run, which collapsed |
| Dec 9 | 8 distillation steps and the site host | Modal | about $12 | Stable, too short to show a gain, not evaluated |

- **Unitemized:** the notes do not break down the work before Dec 5. That the HuggingFace spend went to the base-model GRPO run on HuggingFace Jobs is a guess from the handoff's mention of fixes that worked there.
- **The Modal cap:** a note from before Dec 6 gives about $120 to $130 spent of a $200 cap, and the next one says about $200 remained before the GRPO run. The credits were probably topped up in between, but nothing records it.
- **Pure waste:** about $28 to $35, mostly the smoke run that hung. Waits on a run now stop after 25 minutes with no step.
- **Left on Dec 10:** about $1 on Modal and about $15 on HuggingFace. Brev's $100 is not available until next week.

A three-pass held-out eval costs $3 to $5 on one B200, and GRPO about $1 a step on three.

## What is open

- **Distillation:** with more credits, evaluate the second run's step-5 checkpoint (about $8), or run it longer with an eval (about $30 for 15 full-size steps).
- **Which model to submit:** SFT round 2, SFT round 3 and GRPO from round 3 are level. Only round 2 has a 2-bit build.
- **The 2-bit eval on the Mac:** the held-out pass rate of the 2-bit build under Splash is unmeasured.
- **Submission:** the manifest's result and fine-tune fields are unfilled. Nothing is published until the participant says so.
- **The cutoff:** the competition page says Dec 13 with no hour, and the repository's rules said Dec 10, 11:59 PM CET. Confirm in Discord.
