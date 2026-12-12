# Handoff: state on Dec 10, 2026, 14:40 UTC

Work moved from the Mac to a server on Dec 5 and resumed there. Everything on Modal is stopped, so nothing is billing. This file says what has been measured, what is still open, and how to start each piece.

Submissions close on Dec 13, as the [competition page](https://whitecircle.com/halo/competition) read on Dec 5. The page gives no hour or timezone, and it still lists judging as Dec 11 to 17 and winners on Dec 18. The README, `AGENTS.md` and the manifest of the `competition` branch still say Dec 10, 11:59 PM CET, at the tip of Dec 5, 23:06 UTC. The hour assumed so far, 23:59 PT, has no source in the repository or on the page: confirm it in Discord. The plan document is at <https://claude.ai/artifact/PWkNUqqcE8ZmMhLVeCXw4L>.

## Results so far

Three greedy passes over the 146 held-out tasks, bf16 on a Modal B200, sites reset before each pass.

| Model | Pass rate | Solved per pass |
|---|---|---|
| Base Qwen4-35B-A3B | 22.8% | 32, 31, 37 |
| GRPO from base, 60 steps | 21.2% | 34, 28, 31 |
| SFT round 1 | 30.6% | 45, 43, 46 |
| SFT round 2 | 36.1% | 52, 55, 51 |
| SFT round 3 | 36.3% | 52, 53, 54 |
| GRPO from SFT round 3, 80 steps | 36.8% | 56, 53, 52 |

Round three is level with round two: 159 solved episodes of 438 against 158. It solves 46 tasks in all three passes and averages 13.4 steps per task, 9.2 on the tasks it solves. Its episodes are in `~/bro-results/sft3/` on the server (`qwen4-sft3-test-seed{1,2,3}.jsonl`), not yet in the bucket.

GRPO from round three is level with it too: 161 solved episodes of 438 against 159, inside the spread between passes. It solves 47 tasks in all three passes and averages 13.0 steps per task, 8.6 on the tasks it solves. Its episodes are in `~/bro-results/grpo-sft3/` on the server.

The tuned models take more steps than the base model (14.5 for round one against 9.8 on average), because they keep trying to the 25-step cap on tasks they fail. Solved episodes take about 10 steps.

The round-two model as a 2-bit build runs under Splash on the Mac inside the 12 GB cap at 1.32 s per planner call. Base Qwen4 at 2 bits takes 2.16 s. Its pass rate on the held-out tasks has not been measured.

## What is open

### 1. Round-three SFT eval (done)

Training is at `/mnt/halo/runs/qwen4-webarena-sft3/checkpoint-442` on the Modal volume `bro-webarena-halo`, and the merge at `/mnt/halo/merged/sft3`. The three passes ran on Dec 6 with seeds 1, 2 and 3, and the table above holds them.

To rerun an eval of any merged model:

```bash
modal run --detach bro_webarena/modal_serve.py --model /mnt/halo/merged/sft3 --hours 2   # prints "endpoint: <url>/v1"
python bro_webarena/modal_host.py up --hours 5                                           # prints "sandbox:" and "worker:"
# for each of seeds 1, 2, 3:
python bro_webarena/modal_host.py reset <sandbox>
python bro_webarena/drive.py --worker <worker> --base-url <endpoint> --model planner \
    --tasks bro_webarena/data/test.jsonl --out qwen4-sft3-test-seed<N>.jsonl \
    --concurrency 6 --seed <N> --keep-turns
```

The model path must be absolute. A relative `merged/sft3` is read as a Hub repository and the server exits. The server is healthy about five minutes after launch, and a pass takes about six minutes. Stop the server with `modal app stop -y <app id>` and the host with `modal_host.py down <sandbox>` when the passes end: the server otherwise bills for its full `--hours`.

### 2. Online GRPO on Modal (done: 80 steps from round three)

Modal's network between containers is IPv6 only, and Halo's weight sync refuses IPv6. `bro_webarena/modal_grpo.py` gets around that by running the trainer and the SGLang server in one container on three B200s, so they sync over loopback. No Halo code changes.

The smoke of Dec 6 ran to the end: the trainer's preflight accepted the server, the first weight push left the server 0.002 nats from the trainer, two optimizer steps trained (32 episodes each, loss 0.105 and 0.156), and `checkpoint-2` was saved. Two fixes got it there:

- The merged SFT checkpoint carries the SFT run's chat template, which closes the reasoning block whatever `enable_thinking` says, and `rollout_thinking: false` refuses a template that ignores the switch. The config now sets `chat_template` to the release's own file on the volume, which differs from the SFT one in that single line, and the launcher serves the same file.
- Ray's environment actors inherit the Ray head's environment, not the trainer's, so they never saw `BRO_WEBARENA_WORKER_URL`. The launcher now passes it to `ray start` too.

The run of Dec 6 trained 80 steps from `/mnt/halo/merged/sft3` in 3 hours 39 minutes, about 2.7 minutes a step and about $85 with the site host. The config's 120 steps would take about 5.5 hours at that rate. The mean training reward per ten steps was 0.29, 0.36, 0.41, 0.29, 0.34, 0.36, 0.39 and 0.37, on a different draw of tasks each step. Checkpoints 30 to 80 are at `/mnt/halo/runs/qwen4-webarena-grpo-sft3`, the step-80 adapter is merged at `/mnt/halo/merged/grpo-sft3`, and the log is `~/bro-results/grpo/logs/run.log` on the server. The held-out result is in the table above: no gain over round three that the three passes can tell from noise.

Why it did not move, from the run's log, its saved rollouts (`completions/` in the run directory, copied to `~/bro-results/grpo/traces/`) and the adapter:

- The update was small. The adapter's weight change (the norm of BA summed over the 190 modules) is 0.14, against 1.98 for the round-three SFT adapter. The peak learning rate was 1e-5 on a cosine to zero over 80 steps; SFT ran 442 steps at 5e-5.
- Few groups carried a gradient. Of 320 task groups, 137 were all-fail and 67 all-pass, and a step averaged 1.9 groups with a gradient out of 4. Of the 166 tasks, 61 were never solved in the run and 30 always.
- Each task came up about twice. On the 152 tasks seen at least twice, the solve rate was 37.3% on the first visit and 37.9% on the last; on the 57 whose first visit was mixed, 45.0% and 42.5%. The rise in training reward was the draw of tasks.
- Of the 1,594 failed episodes, 1,499 ended in `done` with a wrong result and 89 ran out of steps. An action line repeats four or more times in 43% of failed episodes, against 14% of solved ones.

A rerun worth its cost would train on the 75 tasks with mixed outcomes only and at a higher learning rate. That has not been tried.

Two follow-up measurements on the round-three model, Dec 7 (episodes in `~/bro-results/exp/` on the server):

- Three prompt rules added to the system prompt (answer `not_found` in place of an empty list, reach a category through the menus, filter admin tables with the Filters control) score 57, 54 and 52 on the held-out tasks, 37.2% against 36.3% without them: no gain the passes can tell from noise. The split is by task template, so the patterns the rules came from are all in the training set. The rules are in `~/bro-results/exp/system-rules.txt` and not in `prompts.py`.
- A hint built from each training task's reference check (the correct final line, and the request the checker looks for) and appended to every prompt lifts the greedy solve count on the 166 read-only training tasks from 69 to 150. Navigation tasks go from 18 to 32 of 44, and retrieval from 49 to 108 of 110, where the hint holds the answer. The hinted model still browses: 15 of its episodes end within two steps against 13 without the hint. That is the teacher on-policy self-distillation needs; no distillation run has been made.

`drive.py` takes `--system-file` and `--hints` for both.

To launch a run of N steps:

```bash
python bro_webarena/modal_host.py up --hours 8
modal volume rm -r bro-webarena-halo /runs/qwen4-webarena-grpo-sft3     # only to start over: the 80-step run is there
modal run --detach bro_webarena/modal_grpo.py \
    --config bro_webarena/configs/qwen4-35b-a3b-webarena-grpo-sft.yaml \
    --worker <worker> --max-steps <N>
```

`--max-steps` cuts the run short of the config's 120 steps, and the cosine schedule then ends at step N. The config saves every 10 steps. Use a site host of its own for GRPO: an eval on the same host resets the sites between passes and would break rollouts in progress. Watch the run, since a hung container bills until the function's 8-hour timeout, and check `modal app list` after it ends.

### 3. On-policy self-distillation on Modal (one run, collapsed at step 13)

`bro_webarena/opd_trainer.py` trains on the environment's fresh rollouts with one loss: the reverse KL of the policy from itself given the task's hint (`bro_webarena/data/read_only/hints.jsonl`), spliced into the end of each step's prompt. The teacher is the live model, the GRPO loss stays in the sum at weight 0, and no Halo file changes. Launch it as a GRPO run with `--config bro_webarena/configs/qwen4-35b-a3b-webarena-opd-sft.yaml --opd-hints bro_webarena/data/read_only/hints.jsonl`.

The run from round three on Dec 8 (learning rate 5e-5, two rollouts a task, 32 episodes a step) was stopped at step 15:

| Steps | KL per token | Solve rate of the step's episodes | Steps per episode |
|---|---|---|---|
| 1 to 3 | 0.18 | 39% | 11.7 |
| 4 to 7 | 0.10 | 42% | 10.1 |
| 8 to 10 | 0.17 | 25% | 7.7 |
| 11 to 12 | 0.04 | 20% | 2.8 |
| 13 to 15 | 0.01 | 1% | 1.2 |

By step 13 the policy answered `done` on the first page, with a made-up answer on retrieval tasks. Its checkpoint at step 10 is at `runs/qwen4-webarena-opd-sft3/checkpoint-10` on the volume and was not evaluated: the policy was already ending episodes in 4.9 steps at a 25% solve rate. Traces are in `~/bro-results/opd/traces/`.

What the design got wrong, not yet tested by a second run:

- The trainer gives no signal on the `done` line of a task whose hint holds the answer (122 of the 166 tasks). That also removes the decision to stop, so stopping early cost nothing there, and a reply that is only a `done` line leaves the loss. By step 13 a micro-batch held about 3 trained tokens, down from about 110.
- The teacher is the live model, so it moved with the student and nothing held either in place.
- The learning rate was the SFT rounds' 5e-5, and the gradient norm tripled once it reached that.

A second run on Dec 9 trained the first tokens of the `done` line, masked only its data and used a constant 2e-5. It ran 8 steps of 16 episodes under a 31-minute cutoff (`~/bro-results/opd/guard2.sh`) without the collapse: 41 of 128 episodes solved, no trend in episode length. That is short of where the first run began to shrink, and nothing was evaluated; `LEARNINGS.md` has the table. Its step-5 checkpoint is at `runs/qwen4-webarena-opd2-sft3/checkpoint-5`.

The advice written before that run: train the first tokens of the `done` line and mask only its data, score the teacher with the adapter off so it stays the round-three model, and lower the learning rate. The first smoke run of this trainer hung for an hour on its first step, until the NCCL watchdog fired, because rows with no trained token skipped their gradient collectives on one rank; the weight-0 GRPO loss is the fix. Put a stall check on any wait for a run.

### 5. GRPO with self-distillation on failed rollouts, RunPod (done: 50 steps from round three, no clear gain)

One run on Dec 11 on 3x B200 (secure cloud, $26.97/h; two train, one serves), with the Lambda site host from `bro_webarena/lambda_host.py`, as `LAMBDA_PLAN.md` lays out: config `bro_webarena/configs/qwen4-35b-a3b-webarena-grpo-opd.yaml`, launched by `bro_webarena/runpod_grpo.py run ... --opd-hints /checkout/bro_webarena/data/read_only/route_hints.jsonl --opd-beta 0.1`. LoRA r16 on attention, GatedDeltaNet and every routed expert; Muon; 64 episodes a step on the 125-task read-only pool; distillation only on failed rollouts, against the frozen round-three model with route hints. 50 steps took about 6 hours, at 6 to 9 minutes a step. No crash, stall or routing-replay flip.

The training solve rate rose from 18.4% (steps 1 to 10) to 30.2% (steps 21 to 32) and stayed there (28.0%, steps 33 to 47). The in-run eval on the 75 read-only held-out tasks, one pass each, read 41.0%, 43.6%, 42.6%, 36.0% and 47.0% at steps 10 to 50.

A separate eval after the run (`runpod_grpo.py evaluate`, Dec 12) scored the round-three model and the folded step-20 and step-50 checkpoints at once, on the same 75 tasks, 3 episodes each, with the run's sampling:

| Model | Solved, all 225 episodes | success@3 |
|---|---|---|
| SFT round 3 | 36.0% | 49.3% |
| GRPO+distillation, step 20 | 40.4% | 53.3% |
| GRPO+distillation, step 50 | 39.1% | 52.0% |

Paired by task, step 20 is +4.4 points over round three (95% bootstrap interval −0.9 to +9.8; 15 tasks better, 9 worse) and step 50 +3.1 (−4.0 to +9.8). Neither gain is outside the noise. The report's `success@1` counts only the first of the 3 episodes (42.7%, 38.7%, 37.3%) and should not be quoted. The in-run step-50 reading of 47% was one pass and is not borne out here. Results and trajectories are in `~/bro-results/runpod-eval/fetch/runs/evals/`; the run's checkpoints, `trainer_state.json` and per-step rollout parquet are in `~/bro-results/runpod/fetch/`. The run cost about $185 and the eval about $20 (the RunPod balance fell $17.59, plus the site host), plus about $22 for a first eval attempt that failed on a wrong flag.

### 6. One-protocol eval of base, round three and step 20 (done, Dec 12)

Base under protocol B, and round three (as a control for the new hardware) and step 20 under protocol A, in one session: one RunPod pod of 3 H200 serving the three models, three Lambda site hosts, about $45. Episodes are in `bro-webarena-runs/protocol-a-dec12/`; `competition/results/held_out.csv` holds every episode of every protocol, built by `bro_webarena/eval_table.py`.

| Model | A, solved per pass of 146 | A | B, solved per pass of 75 | B |
|---|---|---|---|---|
| Base Qwen4 | 32, 31, 37 (Modal B200) | 22.8% | 16, 19, 14 | 21.8% |
| SFT round 3 | 52, 53, 54 (Modal B200) | 36.3% | 32, 24, 25 | 36.0% |
| SFT round 3, rerun | 50, 53, 56 (H200) | 36.3% | | |
| GRPO+distillation, step 20 | 53, 56, 51 (H200) | 36.5% | 29, 29, 33 | 40.4% |

Paired by task (95% bootstrap intervals): under A, step 20 minus base is +13.7 (+8.2 to +19.2) and step 20 minus round three +0.2 (−3.2 to +3.4); the round-three rerun minus the Modal run is 0.0 (−3.9 to +3.9). Under B, step 20 minus base is +18.7 (+11.1 to +26.7). The gain over the base comes from SFT; GRPO adds nothing measurable under greedy decoding and about 4 points, inside the noise, under sampling.

`bro_webarena/held_out_eval.py` packages protocol A for one GPU node; it has not been run end to end.

### 4. Held-out eval of the 2-bit builds (builds ready, eval not started)

Every trained model now has a 2-bit build: SFT rounds 1, 2 and 3 (`sft1`, `sft2`, `sft3`), GRPO from round 3 at step 80 (`grpo-sft3`) and the second distillation run at step 5 (`opd2-sft3`). Each is Unsloth's `UD-Q2_K_XL` with the 130 tensors training changed put back in at Q8_0 (attention and SSM projections) or Q5_K (`attn_qkv_gate`); all 130 sit in Unsloth's shard 1, so shard 2 is Unsloth's unchanged.

The deltas, about 1.08 GB each, are in the private bucket at `gguf-deltas/<name>-delta.gguf`. The full spliced shard-1 files did not fit: the bucket refused them with "Private storage limit reached". Build each one on the Mac (the splice takes about 25 s):

```bash
pip install gguf
hf download unsloth/Qwen4-35B-A3B-GGUF --include '*UD-Q2_K_XL*' --local-dir ~/bro-models/unsloth
B=~/bro-models/unsloth/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL   # adjust if the download nests differently
mkdir -p ~/bro-models/deltas
for m in sft1 sft2 sft3 grpo-sft3 opd2-sft3; do
  hf buckets cp hf://buckets/blueplus/bro-webarena-runs/gguf-deltas/$m-delta.gguf ~/bro-models/deltas/$m-delta.gguf
  mkdir -p ~/bro-models/qwen4-$m-UD-Q2_K_XL
  python bro_webarena/gguf_splice.py $B-00001-of-00002.gguf ~/bro-models/deltas/$m-delta.gguf \
    ~/bro-models/qwen4-$m-UD-Q2_K_XL/qwen4-$m-UD-Q2_K_XL-00001-of-00002.gguf
  ln -sf $B-00002-of-00002.gguf ~/bro-models/qwen4-$m-UD-Q2_K_XL/qwen4-$m-UD-Q2_K_XL-00002-of-00002.gguf
done
```

llama.cpp finds shard 2 from shard 1's file name, so the two names must share their prefix. The older `sft2` build already on the Mac came from Modal's delta, which also carried four unused MTP tensors; the two agree to within one Q8_0 step.

Serve one with `splash serve --model local/qwen4-sft3 --model-dir ~/bro-models/qwen4-sft3-UD-Q2_K_XL --max-memory 12G --port 8011`, then run `drive.py` as above with `--base-url http://127.0.0.1:8011/v1 --model local/qwen4-sft3` and a low `--concurrency`. Run the same for Unsloth's base 2-bit build to get the comparison.

Before upload, every build passed a smoke check on the SLURM node's CPUs: llama.cpp b12977's `llama-server` replayed the first three planner turns of a solved round-three episode (task 4) at temperature 0. All five builds answered `click 8`, `click 3`, `click 58`, the recorded actions, as bare one-line replies. The base build picked the same targets but wrapped them in prose and a broken tool call. That shows the deltas load and change the model; it says nothing about the pass rate.

To rebuild on another machine without the merged checkpoints, fold the adapters into the release and convert only what changed:

```bash
python bro_webarena/fold_adapters.py <release> <out>/grpo-sft3 <sft3 adapter> <grpo adapter>
python bro_webarena/gguf_delta.py <out>/grpo-sft3 <release> grpo-sft3-delta.gguf --llama-cpp <llama.cpp checkout>
```

On the SLURM node this took about 5 s to fold and 16 minutes to convert and quantize on the CPU, in `/var/tmp/cyanding/bro` (the home directory writes at under 20 MB/s). The adapters used were checkpoints 128, 318 and 442 of the SFT rounds, 80 of GRPO and 5 of `opd2`.

## What GRPO from SFT has to work with

From eight sampled rollouts of each of the 166 read-only training tasks:

| Start | Mixed outcomes | Always solved | Never solved |
|---|---|---|---|
| Base Qwen4 | 54 | 14 | 98 |
| SFT round 2 | 58 | 35 | 73 |

Tasks that change the site stay out of GRPO: eight rollouts of one task share an account and would disturb each other.

## The server

The checkout is `~/halo-private` on branch `work`, with the `halo` remote added. The Modal client, `httpx` and `huggingface_hub` are in `~/.venvs/halo-comp` (`source ~/.venvs/halo-comp/bin/activate`); the Modal and HuggingFace sign-ins were already on the machine. The server lacks Docker, a GPU and `gh`, so Halo's own tests and `ruff` cannot run on it. Eval files and Modal logs of Dec 6 are in `~/bro-results/`. Launch anything long with `setsid nohup`, since a tool call's shell ends after ten minutes.

To set up another machine:

- **Repository:** clone `cyan-ding/halo-private`, branch `work`. Read `AGENTS.md` first, as in every session.
- **Bro:** clone `github.com/cyan-ding/bro` and put it on `PYTHONPATH` for `sft_rows.py` and the tests.
- **Modal:** install the client and sign in to the workspace that holds the credits (`blueplus-d`). Launch long runs with `modal run --detach` so they outlive the shell.
- **HuggingFace:** `hf auth login` as `blueplus` for the private dataset and bucket.
- **Driver:** `drive.py` needs only `httpx`. The tests need `webarena-verified pytest fastapi uvicorn patchright litellm openai pydantic`.
- **Results from the Mac:** eval files, rollouts, SFT rows, helper scripts and Modal logs are in the private bucket `blueplus/bro-webarena-runs` under `local-results-dec5/`. The helper scripts in `bin/` (`eval3.sh`, `compare.py`, `collect_round.sh`) carry the Mac's paths and need them changed.

## Where things live

| Thing | Place |
|---|---|
| Qwen4 release, SFT runs, merged checkpoints, GGUF deltas | Modal volume `bro-webarena-halo` (`models/`, `runs/`, `merged/sft1..3`, `gguf/`) |
| SFT rows, rounds 1 to 3 | Modal volume `data/`, and the bucket |
| 2-bit GGUF deltas of all five trained models | bucket `blueplus/bro-webarena-runs`, `gguf-deltas/`; built copies in `/var/tmp/cyanding/bro/` on the SLURM node |
| GRPO run 1 checkpoints (from base) | bucket `blueplus/bro-webarena-runs`, `qwen4-webarena-run1/` |
| Task split | private dataset `blueplus/bro-webarena-tasks`, and `bro_webarena/data/` |

## Budget

- **Modal, Dec 9:** the participant reported $13 left; the second distillation run used about $12 of it.
- **Modal, Dec 8:** about $60 by estimate: about $28 on the smoke run that hung, about $7 on the one that passed, about $23 on the 15 steps and about $2 on the site host. With about $10 on Dec 7, that leaves about $40 of the participant's figure. Check the dashboard.
- **Modal:** the Dec 6 session spent about $110 by estimate: about $20 on the round-three eval and three smoke attempts, about $85 on the 80-step GRPO run and about $5 on its merge and eval. The participant said about $200 of credits were left before the GRPO run, which would leave about $110. Check the dashboard for the real figure. Three B200s cost about $22.50 an hour, so GRPO costs about $1 a step, and a three-pass eval takes 20 to 37 minutes of one B200, $3 to $5.
- **HuggingFace:** about $135 of $150 is spent.
- **Brev:** $100, not available until next week.

## Still to do before submission

- Decide which model to submit: SFT round 2, SFT round 3 and GRPO from round 3 score the same on the held-out tasks within the spread between passes. Each of them has a 2-bit build now (item 4).
- Measure the 2-bit builds on the Mac (item 4).
- Fill the result fields and `finetune.*` in `competition/submission.yaml`.
- Publishing waits for the participant's word: datasets and model on HuggingFace, the writeup, the public fork, the X post.
