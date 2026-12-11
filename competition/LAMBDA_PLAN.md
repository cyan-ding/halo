# Plan: GRPO with targeted self-distillation on Lambda

Written Dec 11, 2026. Nothing here has run yet. Every cost and pace below is an estimate, and each one says what it was estimated from. `LEARNINGS.md` holds what the earlier runs measured; this file is what we do next and why.

## The run in one paragraph

One 4× H100 machine on Lambda trains a fresh adapter on the merged round-3 model with GRPO, on the training tasks whose outcome still varies under the policy. The reward now costs something for a wrong answer and for looping. Rollouts that score nothing also get a small self-distillation term from the frozen round-3 model, which is told the route to the answer but never the answer. The adapter covers attention, the linear-attention projections and every routed expert, and Muon trains its matrices. A held-out pass runs inside training every 10 steps, and the best checkpoints get a full three-pass eval and a 2-bit build.

## Machine and layout

| Item | Choice |
|---|---|
| Instance | `gpu_4x_h100_sxm5`: 4× H100 SXM 80 GB, 104 vCPUs, 900 GiB RAM, $18.76 an hour |
| Trainer | GPUs 0 and 1, Halo's `halo:hopper` image, FSDP2 over 2 ranks, fully sharded (`fsdp_reshard_after_forward: true`) |
| Rollout server | GPUs 2 and 3, Halo's SGLang image at tensor-parallel 2 |
| Sites and browsers | WebArena's shopping, shopping-admin and reddit containers and Bro's workers, on the same VM's CPUs |
| Weight sync | NCCL over loopback after each step: the whole model with every adapter folded in |

On Dec 10 Lambda listed 4× H100 capacity in us-south-2 and us-southeast-1; on Dec 11 it listed none. The launch script polls the API until a machine is free. The only large machine free on Dec 11 was 8× A100 80 GB ($25.52 an hour, us-midwest-1). Halo's images target Hopper and Blackwell, so that is a fallback to try only if H100s stay unavailable.

Lambda offers no persistent volume in our account, and the HuggingFace bucket is at its private storage limit. Checkpoints come off the machine over `scp` to the SLURM node before the machine is terminated.

### Why the memory fits

The model has 40 layers, each with 256 routed experts (8 per token) and one shared expert. The part that lives on the GPU is about 71 GB in bf16, 64 GB of it experts. The rest of the 113.6 GB release is the n-gram table, about 41 GB, which Halo keeps in host RAM, and a vision tower.

The existing GRPO config gives each training GPU a whole copy of the model (ZeRO-2). That fit a 192 GB B200 and does not fit an 80 GB H100, so the trainer switches to full sharding, which Halo admits for online GRPO at expert-parallel size 1. Estimated per training GPU:

| Item | GB |
|---|---|
| Half of the frozen model | about 36 |
| Adapters at rank 16 with gradients and Muon momentum (about 0.95 B parameters, 8 bytes each), halved | about 4 |
| The layer being computed, gathered whole, with prefetch | about 4 |
| Activations under gradient checkpointing, one turn row at a time | a few |
| Total | about 45 to 55 of 80 |

The server holds about 36 GB of weights per GPU. Only the 10 full-attention layers keep a growing cache, about 20 KB per token, so 32 conversations of 3,000 tokens need about 2 GB, plus about 2 GB of fixed state for the 30 linear-attention layers. Both sides are estimates from the config and the parameter counts; the smoke run measures them.

### Concurrency

The server has room for far more than 32 conversations, so the GPUs do not limit concurrency. The browsers and the two Magento sites do: 89 of the 166 training tasks run on the shopping site and 73 on shopping-admin. A Chromium instance takes about one core, and the machine has 104. The smoke run starts at 24 concurrent episodes and moves to 32 if page loads hold their speed.

Each step trains 8 tasks with 8 rollouts each, 64 episodes, twice the earlier runs' 32. The published runs train 16 tasks a step; AsyncWebRL (arXiv 2606.05597) found a batch of 32 trajectories ended level with 128, so 64 is within the range that works.

## RunPod instead of Lambda

On Dec 11 RunPod's API priced the layouts below, on its community cloud (third-party data centres; its own secure cloud costs 35% to 65% more). Lambda had no H100, H200 or B200 machine with more than one GPU free that day.

| Layout | Price an hour | Stock | Fit |
|---|---|---|---|
| 3× B200: 2 train, 1 serves | $17.94 | low | The Modal run's exact layout, image and measured pace of 2.7 minutes for 32 episodes |
| 3× B300 | $20.82 | medium | Same Blackwell image, more memory |
| 3× H200 | $10.77 | high | 141 GB a GPU keeps Modal's layout; Hopper image untested on this model, about twice as slow by our estimate |
| 4× H100 | $10.76 | high | Needs the full sharding and 2-GPU server above; no cheaper than 3× H200 |
| 2× B300: 1 trains, 1 serves | $13.88 | medium | Half the training GPUs |

3× B200 costs about the same in total as 3× H200, about $145 to $215 with the 25% margin, and finishes in about half the time on the stack that already ran. The run uses it, falling back to B300 and then H200 (`bro_webarena/runpod_grpo.py`). On B200 the trainer keeps the existing config's full copy per GPU and the server one GPU, so the H100 changes in the machine section above do not apply.

A pod runs no Docker. The sites and Bro's worker run on a Lambda instance (`bro_webarena/lambda_host.py`, the cheapest type with 16 vCPUs and 64 GiB, $1.29 an hour on Dec 11), and the pod reaches the worker through an SSH tunnel. The pod starts from Halo's Blackwell image and takes SGLang's directories from its public image with `crane`, since nothing can build an image without Docker.

## The adapter

- **Targets:** `q_proj`, `k_proj`, `v_proj`, `o_proj`, the GatedDeltaNet projections (`in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj`) and `experts`. Halo puts the expert entries on its native grouped LoRA inside the MoE layers, one adapter on each layer's fused `gate_up_proj` and one on its `down_proj`. The shared expert has no supported LoRA route under Halo's MoE layers and stays frozen.
- **Rank 16** for both kinds; Halo builds the expert adapters from the same `lora_r`, which must be a multiple of 8. At rank 16 the expert adapters hold about 0.92 B parameters and the attention ones about 25 M. Rank 32 would double that, and rank 8 halve it.
- **Starting point:** the round-3 SFT adapter folded into the release with `bro_webarena/fold_adapters.py`, as the earlier GRPO run started.
- **Frozen teacher:** `install_ep_aware_disable_adapter` makes `disable_adapter()` switch the expert adapters off too, so the teacher pass is the round-3 model.

### Why rank 16

Engram's analysis of LoRA rank (a company blog post of Nov 24, 2026, read through two secondary write-ups; no paper or code found) gives an adapter's capacity as `C(r) ≈ r(√m + √n)² / (2 ln 2)` bits for an `m × n` matrix and measures a dataset's information as its token loss in bits under the frozen model. It was validated on SFT with Qwen3.5-0.8B only. One write-up quotes Engram saying that RL data compresses to so few bits that a rank-1 adapter or smaller is enough.

Our numbers agree. One rank-1 adapter on one 2048 × 512 expert matrix holds about 3,300 bits by that formula. A binary reward carries at most one bit per episode, so the main run's roughly 3,000 episodes carry at most about 3,000 bits. Even the distillation term, which carries more, stays far below the capacity of rank 8 spread over 20,480 expert matrices. Thinking Machines' "LoRA Without Regret" found the same for RL: rank 1 matched full fine-tuning.

So capacity does not set the rank here; memory and optimizer behaviour do. Rank 16 is the smallest multiple of 8 above the floor that still gives Muon a matrix to orthogonalize with more than one direction per expert. This is our reasoning, not a measured result.

## Optimizer

`optim: muon` sends every 2-D and 3-D adapter matrix through Newton-Schulz orthogonalization and the few 1-D parameters through Halo's bf16 AdamW. Two risks, neither measured on this setup:

- **Untested with LoRA in Halo.** The Muon page describes no adapter run. Muon orthogonalizes each LoRA factor's update separately, so the product's update is not orthogonal. Each expert's matrix is orthogonalized whole under FSDP2; a 2-D attention adapter sharded over two ranks is orthogonalized per shard, which Halo's page describes as an approximation.
- **Learning rate.** Halo scales Muon's update to about `lr` in RMS, the same scale as AdamW's, so the plan starts at a constant 1e-5. `max_grad_norm` no longer limits the matrix updates, because Newton-Schulz normalizes them.

The smoke run checks the first steps' update norms and loss against an AdamW smoke step. If Muon misbehaves, the run goes back to AdamWBF16 at 1.5e-5.

## Reward and task pool

- **Solved:** 1 minus 0.01 per step, as before.
- **Wrong answer:** a `done` that fails the checker scores −0.1, below running out of steps (0). Of 1,594 failed episodes in the 80-step run, 1,499 ended in a wrong `done`. The stop rules watch the timeout rate in case the policy learns to never answer.
- **Looping:** −0.02 for each repeat of an action beyond its third. An action repeats four or more times in 43% of failed episodes against 14% of solved ones.
- **Partial credit on retrieval:** 0.3 times the item overlap with the reference answer, on retrieval tasks only. From the traces, this would turn 42 of 86 all-fail retrieval groups into mixed ones. Our estimate, never run.
- **Task pool:** start from the 75 tasks with mixed outcomes. After every 10 steps, re-rate each task from its last two visits and keep the ones whose solve rate sits between 0.05 and 0.8 (WebRL's band). A task that leaves the band returns after the next re-rating if it re-enters it.

## Self-distillation on failed rollouts

The distillation term applies only to rollouts that scored 0 or less. That covers groups where all eight failed, which carry no GRPO signal, and the failed members of mixed groups.

- **Teacher:** the frozen round-3 model (adapters off), not the live policy. SDPO (arXiv 2601.20802) scored 36.1 with a live teacher and 48.8 with a frozen one.
- **Hint:** the target page and the route to it, never the answer. The 166 current hints hold the answer on 122 tasks; they get rewritten. HINT (arXiv 2606.11559) found that a teacher shown the answer or the demonstration fell below the untrained model, Qwen3-30B-A3B included, because it rewards copying.
- **Weight:** 0.1 against the GRPO loss, which stays the main signal. The reality check (arXiv 2610.19789) found no self-distillation method consistently beat plain GRPO over 132 runs, and GRPO with on-policy distillation collapsed on ALFWorld after step 20.
- **Mask:** as in the second distillation run, the `done` operation is trained and its data masked.

## Other settings

| Setting | Value | Why |
|---|---|---|
| `num_generations` | 8 | JHiMA (arXiv 2611.05263) found 7 rollouts as good as 21 |
| `drop_degenerate_groups` | `true` | a group with one outcome carries no GRPO gradient |
| `loss_type` | `dr_grpo` | normalizes by a constant rather than by each trajectory's length; AsyncWebRL reports that dividing by length shrinks the penalty on long failed episodes |
| `routing_replay` | `recompute` | replays the no-grad pass's expert choice in the update, so routing flips between the two passes do not add noise. It needs the importance-sampling correction, which is on by default |
| `score_centering_top_k` | 16 | as before; raise until `sampler_head_mass_mean` is near 1 |
| `isr_opsm_delta` | 0.5 | masks a stale failed trajectory whose mean log-ratio exceeds 0.5 nats; prefetch makes rollouts one step stale |
| `learning_rate` | 1e-5, constant | the published runs and both of ours stayed stable at a constant rate |
| `beta` | 0 | no KL term, as in the published web-agent runs |
| `rollout_temperature` | 1.0 | unchanged |
| `max_turns` | 25 | unchanged |

`epsilon_high` (DAPO's clip-higher) is left out: at one iteration per batch the clip never binds.

## Length and stopping

- **Ceiling:** 50 steps, 3,200 episodes, about 4 to 5 visits to each task in the pool. The 80-step run saw each task about twice and its revisit solve rate moved from 37.3% to 37.9%.
- **In-run eval:** one pass over the held-out tasks every 10 steps, inside training, on the live policy, with no merge. The reality check validated every 5 steps and kept the best checkpoint.
- **Stop at once** if, over a 3-step window:
  - the share of episodes ending with `done` on the first page doubles against steps 1 to 3
  - the share of episodes at the 25-step cap doubles; the collapsed runs in the reality check sat at the cap
  - the mean episode length falls by half
  - the timeout rate passes 25%
- **Stall guard:** if no step lands in 25 minutes, the run stops and the machine is terminated through the API.
- **Afterwards:** the two best checkpoints by in-run eval get three full held-out passes.

The published runs do not settle the length. WebRL and WebAgent-R1 state no step counts. JHiMA ran one pass over 647 tasks for a gain of 2.1 points, which its authors call within run-to-run variance. MiRA (arXiv 2611.39550) found plain RL levels off near 35% on WebArena-Lite and passed it with 1,573 generated tasks. The ceiling is our judgement, and the stop rules and in-run evals decide where the run actually ends.

## The 2-bit build

The expert adapters change every expert tensor, so the 2-bit build no longer swaps 130 attention tensors into Unsloth's file:

1. Extend `fold_adapters.py` to read Halo's expert adapter format and fold it into the fused expert tensors.
2. Convert the folded model with llama.cpp and quantize every changed expert tensor to the type Unsloth's `UD-Q2_K_XL` gives it, with an importance matrix. Whether Unsloth publishes theirs is unchecked; if not, we compute one on our own traces.
3. Check what survives: compare the bf16 and 2-bit builds' actions on the same recorded turns, and their pass rates on one held-out pass.

At about 2 bits the gap between neighbouring values is far larger than a LoRA change, so part of the expert training may be rounded away. Step 3 measures that before any Mac eval. The build needs about 250 GB of disk and a few hours of CPU: the SLURM node, or the Lambda machine for about an hour before it is terminated. This session's current machine has 101 GB free and 4 CPUs.

## Order of work

| # | Work | Where | Estimate |
|---|---|---|---|
| 1 | Reward changes, task-pool re-rating, distillation on failed rollouts with the frozen teacher, route-only hints, config (expert LoRA, Muon, full sharding, the table above) | here, no GPU | most of a day |
| 2 | Lambda launch script: poll for capacity, start the machine, pull images, fetch the release and the round-3 adapter, start sites, stall guard, terminate through the API | here | a few hours |
| 3 | Tiny-model weight-sync check for expert adapters at expert-parallel size 1 (`test_lora_weight_sync_exact.py`) | Lambda | minutes |
| 4 | Smoke: 3 steps, measures memory, pace, page-load speed at 24 and 32 concurrent, Muon against AdamW | Lambda | 1 to 1.5 hours |
| 5 | Main run, up to 50 steps, with in-run evals | Lambda | 4 to 7.5 hours |
| 6 | Three full held-out passes on the two best checkpoints | Lambda | about 2 hours |
| 7 | Copy adapters off, terminate | Lambda | minutes |
| 8 | Fold, quantize, check the 2-bit build | SLURM node | a few hours |
| 9 | Mac eval of the best 2-bit build under Splash | Mac | yours |

The pace in step 5 is our guess: the Modal run took 2.7 minutes for 32 episodes on B200s, and this run has twice the episodes on GPUs with about half a B200's throughput. The smoke run's measured pace replaces it.

## Cost on Lambda

At $18.76 an hour for the 4× H100 machine:

| Phase | Hours | Cost |
|---|---|---|
| Bring-up: images (about 40 GB), release download (114 GB), sites | 1 to 1.5 | $19 to $28 |
| Sync check and smoke run | 1 to 1.5 | $19 to $28 |
| Main run, 50 steps at 5 to 9 minutes, in-run evals included | 4.5 to 8 | $84 to $150 |
| Full evals of two checkpoints | 2 | about $38 |
| Margin for one failed launch or a restart, 25% | | $40 to $60 |
| **Total** | **about 9 to 13** | **about $200 to $300** |

The 2-bit build adds about $19 if it runs on the Lambda machine, and nothing on the SLURM node. On the 8× A100 fallback every line costs 36% more, before any loss of speed on older GPUs.

## What we expect

The recent web-agent papers report small RL gains on a fixed task set: JHiMA +2.1 points, a ScaleCUA-32B GRPO baseline none, MiRA's plain RL a plateau. Our 80-step run moved 159 to 161 of 438 solved episodes. The expected result of this run is a few points at best, within the spread between our eval passes. The one lever the papers show moving past that plateau is a growing set of generated tasks, which this plan leaves out for time. If there is budget beyond the run, it should go to variants of the training templates that our checker can score.

## Recent papers read for this plan

An agent read each paper's arXiv page on Dec 11, 2026; we did not rerun anything. ECOD's listed date does not match its arXiv number, so check it before citing.

| Paper | arXiv | What it adds |
|---|---|---|
| MiRA | 2611.39550 | WebArena-Lite: SFT 30.9, WebRL 35.1, MiRA 43.0 with subgoal shaping and 1,573 generated tasks; plain RL levels off near 35% |
| JHiMA-WebRL | 2611.05263 | LoRA r=32 RL over 647 tasks, one pass, 21 rollouts a task: SFT 35.1 to 37.2, within variance by the authors' reading; 7 rollouts as good as 21; a GRPO baseline gained nothing |
| Reality check on agentic self-distillation | 2610.19789 | 132 runs, ten methods against GRPO: none consistently better; GRPO with OPSD collapsed on ALFWorld after step 20; failed runs sat at the turn cap |
| HINT | 2606.11559 | teacher sees short per-turn feedback, never the demonstration: WebShop 76.3 to 79.9 on Qwen3-30B-A3B; a demonstration-conditioned teacher fell below the untrained model |
| AsyncWebRL | 2606.05597 | constant loss normalizer in place of trajectory length; batch 32 ended level with 128 |
| OpenWebRL | 2606.02031 | 2,200 RL tasks, 90 iterations; dynamic sampling needed for stability; more PPO epochs peaked early and declined |
| AgentOPSD | 2608.05987 | turn-level credit from teacher-student gaps; the reality check saw it collapse mid-run and recover |
| ECOD | 2611.18656 | distills only failed trajectories |
| Error-truncated hindsight distillation | 2610.23048 | distills up to the first error and leaves the rest to GRPO |
