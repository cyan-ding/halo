# Handoff: state on Dec 6, 2026, 02:10 UTC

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

Round three is level with round two: 159 solved episodes of 438 against 158. It solves 46 tasks in all three passes and averages 13.4 steps per task, 9.2 on the tasks it solves. Its episodes are in `~/bro-results/sft3/` on the server (`qwen4-sft3-test-seed{1,2,3}.jsonl`), not yet in the bucket.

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

### 2. Online GRPO on Modal (the two-step smoke passes; the full run is not started)

Modal's network between containers is IPv6 only, and Halo's weight sync refuses IPv6. `bro_webarena/modal_grpo.py` gets around that by running the trainer and the SGLang server in one container on three B200s, so they sync over loopback. No Halo code changes.

The smoke of Dec 6 ran to the end: the trainer's preflight accepted the server, the first weight push left the server 0.002 nats from the trainer, two optimizer steps trained (32 episodes each, loss 0.105 and 0.156), and `checkpoint-2` was saved. Two fixes got it there:

- The merged SFT checkpoint carries the SFT run's chat template, which closes the reasoning block whatever `enable_thinking` says, and `rollout_thinking: false` refuses a template that ignores the switch. The config now sets `chat_template` to the release's own file on the volume, which differs from the SFT one in that single line, and the launcher serves the same file.
- Ray's environment actors inherit the Ray head's environment, not the trainer's, so they never saw `BRO_WEBARENA_WORKER_URL`. The launcher now passes it to `ray start` too.

The full run does not fit as configured. The two steps took 551 seconds, about 4.6 minutes a step with the first step's warm-up in it. At that rate the config's 120 steps take about 9 hours, past the function's 8-hour timeout, and cost about $205 on three B200s, against about $70 to $80 left on Modal. The earlier estimate of three hours and $57 was wrong. What the remaining credits buy is about 30 steps (2.3 hours, about $52) with one three-pass eval after it. The 60-step GRPO run from the base model did not move the score, so whether 30 steps from the SFT model are worth most of the remaining credits is the participant's call.

To launch a run of N steps:

```bash
python bro_webarena/modal_host.py up --hours 8
modal volume rm -r bro-webarena-halo /runs/qwen4-webarena-grpo-sft3     # the smoke's checkpoint-2 is there
modal run --detach bro_webarena/modal_grpo.py \
    --config bro_webarena/configs/qwen4-35b-a3b-webarena-grpo-sft.yaml \
    --worker <worker> --max-steps <N>
```

`--max-steps` cuts the run short of the config's 120 steps, and the cosine schedule then ends at step N. The config saves every 10 steps. Use a site host of its own for GRPO: an eval on the same host resets the sites between passes and would break rollouts in progress. Watch the run, since a hung container bills until the function's 8-hour timeout, and check `modal app list` after it ends.

### 3. Held-out eval of the 2-bit build (not started)

This one needs the Mac, since it measures Splash under the 12 GB cap. The build is at `~/bro-models/qwen4-sft2-UD-Q2_K_XL/` on the Mac. Serve it with `splash serve --model local/qwen4-sft2 --model-dir ~/bro-models/qwen4-sft2-UD-Q2_K_XL --max-memory 12G --port 8011`, then run `drive.py` as above with `--base-url http://127.0.0.1:8011/v1 --model local/qwen4-sft2` and a low `--concurrency`. Run the same for Unsloth's base 2-bit build to get the comparison.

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
| GRPO run 1 checkpoints (from base) | bucket `blueplus/bro-webarena-runs`, `qwen4-webarena-run1/` |
| Task split | private dataset `blueplus/bro-webarena-tasks`, and `bro_webarena/data/` |

## Budget

- **Modal:** about $120 to $130 of the $200 cap is spent, by estimate; the Dec 6 session added about $20 (one eval and three smoke attempts). Check the dashboard for the real figure. Three B200s cost about $22.50 an hour, so GRPO costs about $1.70 a step, and a three-pass eval took 37 minutes of one B200, about $5.
- **HuggingFace:** about $135 of $150 is spent.
- **Brev:** $100, not available until next week.

## Still to do before submission

- Decide between SFT round 2 and round 3, which score the same on the held-out tasks, and whether to spend the remaining Modal credits on a short GRPO run from round three.
- Measure the 2-bit build on the Mac (item 3).
- Fill the result fields and `finetune.*` in `competition/submission.yaml`.
- Publishing waits for the participant's word: datasets and model on HuggingFace, the writeup, the public fork, the X post.
