"""Score a served model on WebArena tasks through Bro: Halo's environment eval with `bro_webarena` registered.

    python bro_webarena/evaluate.py --training_config bro_webarena/configs/qwen3.6-35b-a3b-webarena-lora.yaml \
        --dataset blueplus/bro-webarena-tasks --split test --context_fields task_id --id_field task_id --group_by site \
        --num_examples 0 --base_url http://localhost:30000/v1 --model Qwen/Qwen3.6-35B-A3B

`--training_config` gives the eval the run's environment settings and its sampling: thinking off, Bro's reply cap.
"""

from scripts.environments.inference.eval_env import main

import bro_webarena.environment  # noqa: F401

if __name__ == "__main__":
    main()
