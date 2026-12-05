# Handoff: paused on Dec 5, 2026, 23:50 UTC

Work moved from the Mac to a server. Everything on Modal was stopped at the pause, so nothing is billing. This file says what was running, what state it was in, and how to start each piece again.

The deadline is Dec 13, 23:59 PT. The plan document is at <https://claude.ai/artifact/PWkNUqqcE8ZmMhLVeCXw4L>.

## Results so far

Three greedy passes over the 146 held-out tasks, bf16 on a Modal B200, sites reset before each pass.

| Model | Pass rate | Solved per pass |
|---|---|---|
| Base Qwen4-35B-A3B | 22.8% | 32, 31, 37 |
| GRPO from base, 60 steps | 21.2% | 34, 28, 31 |
| SFT round 1 | 30.6% | 45, 43, 46 |
| SFT round 2 | 36.1% | 52, 55, 51 |
| SFT round 3 | not measured | one partial pass, see below |

The tuned model takes more steps than the base model (14.5 against 9.8 on average), because it keeps trying to the 25-step cap on tasks it fails. Solved episodes take about 10 steps.

The round-two model as a 2-bit build runs under Splash on the Mac inside the 12 GB cap at 1.32 s per planner call. Base Qwen4 at 2 bits takes 2.16 s. Its pass rate on the held-out tasks has not been measured.

## What was paused

### 1. Round-three SFT eval (stopped mid-pass)

- Training finished: `/mnt/halo/runs/qwen4-webarena-sft3/checkpoint-442` on the Modal volume `bro-webarena-halo`.
- The merge finished: `/mnt/halo/merged/sft3`.
- The eval was stopped in its first pass at 141 of 146 episodes, with 53 solved. Round two solved 51 of the same 141 tasks in its first pass, so round three looks flat. The pass is incomplete and should be rerun.

To rerun it:

```bash
modal run --detach bro_webarena/modal_serve.py --model /mnt/halo/merged/sft3 --hours 2   # prints "endpoint: <url>/v1"
python bro_webarena/modal_host.py up --hours 5                                           # prints "sandbox:" and "worker:"
# for each of seeds 1, 2, 3:
python bro_webarena/modal_host.py reset <sandbox>
python bro_webarena/drive.py --worker <worker> --base-url <endpoint> --model planner \
    --tasks bro_webarena/data/test.jsonl --out qwen4-sft3-test-seed<N>.jsonl \
    --concurrency 6 --seed <N> --keep-turns
```

The model path must be absolute. A relative `merged/sft3` is read as a Hub repository and the server exits.

### 2. Online GRPO on Modal (smoke test failed at Ray; the fix is in, untested on GPUs)

Modal's network between containers is IPv6 only, and Halo's weight sync refuses IPv6. `bro_webarena/modal_grpo.py` gets around that by running the trainer and the SGLang server in one container on three B200s, so they sync over loopback. No Halo code changes.

What the smoke test showed:

- The combined image builds, and both stacks import in it.
- The SGLang server came up healthy inside the training container in about five minutes.
- `ray start` then failed, because Ray's temp directory was on the Modal volume and its dashboard does not start in Modal's sandbox. The launcher now passes `--temp-dir=/tmp/ray --include-dashboard=false`. That exact command starts a working Ray head in the same image on a CPU container.
- Not yet seen: the trainer's preflight against the server, the first weight push, and a training step.

To run the two-step smoke again (about $19 an hour for three B200s, roughly 20 minutes):

```bash
python bro_webarena/modal_host.py up --hours 8
modal run --detach bro_webarena/modal_grpo.py \
    --config bro_webarena/configs/qwen4-35b-a3b-webarena-grpo-sft.yaml \
    --worker <worker> --max-steps 2
```

If it passes, drop `--max-steps` for the full run (120 steps in the config). The config starts from `/mnt/halo/merged/sft3` and writes to `/mnt/halo/runs/qwen4-webarena-grpo-sft3`. Delete that directory before the full run if the smoke wrote to it.

Use a site host of its own for GRPO. An eval on the same host resets the sites between passes and would break rollouts in progress.

If the first weight push hangs, the fixes that worked on HuggingFace Jobs were the trainer environment `NCCL_NET=Socket NCCL_IB_DISABLE=1 NCCL_CUMEM_ENABLE=1` and `expert_parallel_size: 1`, which the config already has. Watch the run: a hung container bills until the function's 8-hour timeout.

### 3. Held-out eval of the 2-bit build (not started)

This one needs the Mac, since it measures Splash under the 12 GB cap. The build is at `~/bro-models/qwen4-sft2-UD-Q2_K_XL/` on the Mac. Serve it with `splash serve --model local/qwen4-sft2 --model-dir ~/bro-models/qwen4-sft2-UD-Q2_K_XL --max-memory 12G --port 8011`, then run `drive.py` as above with `--base-url http://127.0.0.1:8011/v1 --model local/qwen4-sft2` and a low `--concurrency`. Run the same for Unsloth's base 2-bit build to get the comparison.

## What GRPO from SFT has to work with

From eight sampled rollouts of each of the 166 read-only training tasks:

| Start | Mixed outcomes | Always solved | Never solved |
|---|---|---|---|
| Base Qwen4 | 54 | 14 | 98 |
| SFT round 2 | 58 | 35 | 73 |

Tasks that change the site stay out of GRPO: eight rollouts of one task share an account and would disturb each other.

## Setting up the server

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
| GRPO run 1 checkpoints (from base) | bucket `blueplus/bro-webarena-runs`, `qwen4-webarena-run1/` |
| Task split | private dataset `blueplus/bro-webarena-tasks`, and `bro_webarena/data/` |

## Budget

- **Modal:** about $100 to $110 of the $200 cap is spent. A full GRPO run of three hours on three B200s costs about $57, and each three-pass eval about $8.
- **HuggingFace:** about $135 of $150 is spent.
- **Brev:** $100, not available until next week.

## Still to do before submission

- Decide between SFT round 2 and round 3 once round three has three passes, and add GRPO on top if the run works.
- Fill the result fields and `finetune.*` in `competition/submission.yaml`.
- Publishing waits for the participant's word: datasets and model on HuggingFace, the writeup, the public fork, the X post.
