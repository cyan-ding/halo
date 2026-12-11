"""GRPO on the `bro_webarena` environment with an on-policy self-distillation term on its failed rollouts: the
divergence of the policy from the frozen starting model (adapters off) given a per-task hint, on the tokens of the
policy's own failed episodes, added at `opd_beta` to the GRPO loss.
"""

import functools
import json
import re
from pathlib import Path

import torch

from bro_webarena.environment import OUTCOME_KEY, TASK_ID_KEY
from halo.configs.distillation import SDPGArguments
from halo.environments.episodes.episode_keys import CONTEXT_KEY
from halo.trainers.distillation.divergences import pooled_token_mean, require_divergence
from halo.trainers.distillation.opd_term import privileged_teacher_pass
from halo.trainers.distillation.sdpg import DistributedSDPGTrainer
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer
from halo.trainers.grpo.logprob_scoring import CompletionTerm, rows_forward_densely
from halo.trainers.metrics.token_metrics import effective_loss_mask

TEACHER_PROMPT_IDS_KEY = "teacher_prompt_ids"
TEACHER_PROMPT_MASK_KEY = "teacher_prompt_mask"
# [rows, completion] of 1 where the term may train a token: 0 on the data of a done line the hint gave away.
OPD_MASK_KEY = "opd_mask"
# The hint's final line of a task that only asks for a page: it tells the teacher nothing the page does not show.
_NAVIGATION_FINISH = "done navigate ok"
# A hint that states the final line gives its data away; a route hint states none.
_FINISH_IN_HINT = re.compile(r"\bdone (?:retrieve|mutate|navigate)\b")
# A done line up to its operation. What follows is the data or the outcome, which the hint states.
_FINISH_HEAD = re.compile(r"^\s*done\b(?:[ \t]+\w+)?", re.MULTILINE)
# Closes the user turn in the Qwen chat template: the hint goes in front of it, at the end of Bro's prompt.
_TURN_END = "<|im_end|>"


def load_hints(path: Path) -> dict[int, str]:
    """`{task_id: hint}` from a JSONL of `{"task_id", "hint"}` rows."""
    return {int(row["task_id"]): row["hint"] for row in map(json.loads, path.read_text().splitlines())}


def finish_data_start(pieces: list[str]) -> int | None:
    """Index of the first of `pieces`, a reply's tokens as text, that reaches past `done OPERATION` on its done line;
    None without a done line, or with nothing after its operation."""
    match = _FINISH_HEAD.search("".join(pieces))
    if match is None:
        return None
    end = 0
    for index, piece in enumerate(pieces):
        end += len(piece)
        if end > match.end():
            return index
    return None


class OnPolicyDistillationTrainer(DistributedAsyncEnvironmentalGRPOTrainer):
    """`hints` and `opd_beta` are set on a subclass by `build_trainer_class`, since Halo's script constructs the
    trainer. A task with no hint, and every solved or unjudged episode, takes no distillation term."""

    hints: dict[int, str]
    opd_beta: float

    _opd_scores = DistributedSDPGTrainer._opd_scores
    _teacher_hidden_states = DistributedSDPGTrainer._teacher_hidden_states

    def __init__(self, *args, **kwargs):
        self.sdpg = SDPGArguments(sdpg_beta_base=self.opd_beta)
        self.sdpg_loss_fn = require_divergence(self.sdpg.sdpg_loss, jsd_beta=self.sdpg.sdpg_jsd_beta)
        self._turns_per_trajectory: list[int] = []
        super().__init__(*args, **kwargs)
        if not self._use_chunked_grpo_logprobs or not self.async_config.train_on_sampled_tokens:
            raise ValueError(
                "On-policy distillation reads the policy's rows off the chunked scorer, one row per sampled turn: set "
                "use_chunked_grpo_logprobs and train_on_sampled_tokens."
            )
        if self.async_config.drop_degenerate_groups:
            raise ValueError(
                "drop_degenerate_groups takes a task every rollout failed out of the loss forward, and those are the "
                "rows the hinted teacher has most to say about: set it to false."
            )
        tasks = set(map(int, self.train_dataset[TASK_ID_KEY]))
        if not tasks & set(self.hints):
            raise ValueError("the hints file holds a hint for none of the training tasks")
        self._turn_end_id = self._tokenizer.convert_tokens_to_ids(_TURN_END)

    def _rows_for_step(self, rollout_results, num_padding, device):
        rows, turns_per_trajectory = super()._rows_for_step(rollout_results, num_padding, device)
        self._turns_per_trajectory = turns_per_trajectory
        return rows, turns_per_trajectory

    def _build_training_tensors(self, rollout_results, device, mode, num_padding, reasoning_tokens):
        result = super()._build_training_tensors(rollout_results, device, mode, num_padding, reasoning_tokens)
        if mode != "train":
            return result
        # Rows run trajectory by trajectory; the ones past the rollouts pad the round and belong to no task.
        # Only a failed episode's rows are distilled: the task's hint names the route, the teacher scores the turns.
        task_ids = [
            self._task_id(rollout) if self._failed(rollout) else None
            for rollout, turns in zip(rollout_results, self._turns_per_trajectory, strict=False)
            for _ in range(turns)
        ]
        row_count = result["prompt_ids"].size(0)
        if len(task_ids) > row_count:
            raise RuntimeError(f"{len(task_ids)} turn rows were tokenized and the batch holds {row_count}")
        task_ids += [None] * (row_count - len(task_ids))
        ids, mask = self._teacher_prompts(result["prompt_ids"], result["prompt_mask"], task_ids)
        result[TEACHER_PROMPT_IDS_KEY], result[TEACHER_PROMPT_MASK_KEY] = ids, mask
        result[OPD_MASK_KEY] = self._opd_mask(result["completion_ids"], task_ids)
        return result

    def _task_id(self, rollout) -> int | None:
        """The rollout's task when it has a hint, else None."""
        if rollout.trajectory is None:
            return None
        task_id = (rollout.trajectory.info.get(CONTEXT_KEY) or {}).get(TASK_ID_KEY)
        return int(task_id) if task_id is not None and int(task_id) in self.hints else None

    @staticmethod
    def _failed(rollout) -> bool:
        """A judged episode the checker did not pass; an errored or unjudged one is neither failed nor solved."""
        if rollout.error or rollout.trajectory is None or rollout.trajectory.episode_invalid:
            return False
        outcome = rollout.trajectory.info.get(OUTCOME_KEY)
        return outcome is not None and not outcome["success"]

    def _teacher_prompts(self, prompt_ids, prompt_mask, task_ids):
        """Left-padded prompt rows with the task's hint in front of the token that closes the user turn. A row of no
        task, or with no such token, keeps its prompt."""
        rows = []
        for row, real, task_id in zip(prompt_ids, prompt_mask.bool(), task_ids, strict=True):
            tokens = row[real].tolist()
            if task_id is not None and self._turn_end_id in tokens:
                turn_end = len(tokens) - 1 - tokens[::-1].index(self._turn_end_id)
                hint = self._tokenizer.encode(self.hints[task_id], add_special_tokens=False)
                tokens = tokens[:turn_end] + hint + tokens[turn_end:]
            rows.append(tokens)
        width = max(map(len, rows))
        ids = torch.full((len(rows), width), self.pad_token_id, dtype=prompt_ids.dtype, device=prompt_ids.device)
        mask = torch.zeros((len(rows), width), dtype=prompt_mask.dtype, device=prompt_mask.device)
        for index, tokens in enumerate(rows):
            ids[index, width - len(tokens) :] = torch.tensor(tokens, dtype=prompt_ids.dtype)
            mask[index, width - len(tokens) :] = 1
        return ids, mask

    def _opd_mask(self, completion_ids, task_ids) -> torch.Tensor:
        """0 on every row of no task. 0 past `done OPERATION`, in every reply of a task whose hint gives the rest of
        that line away: the teacher would state it on a page that does not show it. The decision to finish stays
        trained."""
        mask = torch.ones(completion_ids.shape, dtype=torch.float32, device=completion_ids.device)
        for index, task_id in enumerate(task_ids):
            if task_id is None:
                mask[index] = 0
                continue
            hint = self.hints[task_id]
            if _NAVIGATION_FINISH in hint or not _FINISH_IN_HINT.search(hint):
                continue
            start = finish_data_start([self._tokenizer.decode([token]) for token in completion_ids[index].tolist()])
            if start is not None:
                mask[index, start:] = 0
        return mask

    def _compute_loss(self, model, inputs):
        if not model.training:
            return super()._compute_loss(model, inputs)
        gate = effective_loss_mask(inputs).float() * inputs[OPD_MASK_KEY]
        completion = (inputs["completion_ids"], inputs["completion_mask"])
        unwrapped = self.accelerator.unwrap_model(model)
        # Resolved before the teacher pass switches the model to eval, as the policy's own scorer resolves it.
        dense = rows_forward_densely(unwrapped, self._scoring_batch_size())
        # The teacher is the starting model: the adapters, expert ones included, are off for its pass. It routes its
        # own tokens, so the replay the loss forward has armed stays paused for it.
        with privileged_teacher_pass(model), unwrapped.disable_adapter(), self._routing_replay_paused():
            teacher_hidden = self._chunked_forward_redirection(
                model,
                unwrapped,
                self._teacher_hidden_states,
                unwrapped,
                inputs[TEACHER_PROMPT_IDS_KEY],
                inputs[TEACHER_PROMPT_MASK_KEY],
                *completion,
                dense,
            )
        term = CompletionTerm(gate, functools.partial(self._opd_scores, teacher_hidden))
        with self._scoring_with_completion_term(term):
            grpo_loss = super()._compute_loss(model, inputs)
        if len(term.per_token) != 1 or term.per_token[0].shape != gate.shape:
            raise RuntimeError(
                f"the loss forward handed the distillation term {[tuple(part.shape) for part in term.per_token]} for "
                f"a {tuple(gate.shape)} completion batch: it no longer scores the policy once through the chunked scorer"
            )
        opd = pooled_token_mean(term.per_token[0], gate)
        self._metrics["train"]["opd/loss"].append(opd.item())
        self._metrics["train"]["opd/tokens"].append(gate.sum().item())
        self._metrics["train"]["opd/finish_masked_tokens"].append(
            (effective_loss_mask(inputs).float() * (1 - inputs[OPD_MASK_KEY])).sum().item()
        )
        # One optimizer step sums its micro-batches' gradients; the GRPO loss reaches every row, so every rank's
        # backward runs the same collectives whatever the gate keeps.
        return grpo_loss + self.opd_beta * opd / self.current_gradient_accumulation_steps


def build_trainer_class(hints_path: Path, opd_beta: float) -> type[OnPolicyDistillationTrainer]:
    return type(
        "ConfiguredOnPolicyDistillationTrainer",
        (OnPolicyDistillationTrainer,),
        {"hints": load_hints(hints_path), "opd_beta": opd_beta},
    )
