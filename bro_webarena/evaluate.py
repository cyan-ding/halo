"""Score a served model on WebArena tasks through Bro: Halo's environment eval with `bro_webarena` registered.

    python bro_webarena/evaluate.py --env_type bro_webarena --dataset bro_webarena/data --split test \
        --context_fields task_id --id_field task_id --group_by site --num_examples 0 \
        --env_kwargs '{"worker_url": "http://localhost:8010"}' \
        --base_url http://localhost:30000/v1 --model Qwen/Qwen3.6-35B-A3B
"""

from scripts.environments.inference.eval_env import main

import bro_webarena.environment  # noqa: F401

if __name__ == "__main__":
    main()
