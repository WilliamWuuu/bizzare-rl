"""Reward manager for computing per-sample rewards from model outputs.

Combines NaiveRewardManager and DAPORewardManager into a single class.
Supports optional overlong response penalty (DAPO-style).
"""

from collections import defaultdict
from typing import Any, Callable, Dict, Optional

import torch

from .scoring import default_compute_score


class RewardManager:
    """Computes rewards for generated responses.

    Args:
        tokenizer: HuggingFace tokenizer for decoding token ids.
        num_examine: Number of samples to print per data source for debugging.
        compute_score: Scoring function (data_source, solution_str, ground_truth, extra_info) -> float|dict.
        reward_fn_key: Key in non_tensor_batch to look up the data source name.
        max_resp_len: Maximum response length (required if overlong penalty is enabled).
        overlong_buffer_cfg: Config for overlong response penalty. Expected attrs:
            enable (bool), len (int), penalty_factor (float), log (bool).
    """

    def __init__(
        self,
        tokenizer,
        num_examine: int = 1,
        compute_score: Optional[Callable] = None,
        reward_fn_key: str = "data_source",
        max_resp_len: Optional[int] = None,
        overlong_buffer_cfg=None,
    ) -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine
        self.compute_score = compute_score or default_compute_score
        self.reward_fn_key = reward_fn_key
        self.overlong_buffer_cfg = overlong_buffer_cfg
        self.max_resp_len = max_resp_len

        if self.overlong_buffer_cfg and self.overlong_buffer_cfg.enable:
            assert self.max_resp_len is not None, (
                f"max_resp_len must be provided when overlong_buffer_cfg is enabled, got None"
            )

    def __call__(
        self,
        prompts: torch.Tensor,
        responses: torch.Tensor,
        attention_mask: torch.Tensor,
        ground_truths: list,
        data_sources: list,
        extra_infos: Optional[list] = None,
        rm_scores: Optional[torch.Tensor] = None,
        return_dict: bool = False,
    ) -> Any:
        """Compute rewards for a batch of responses.

        Args:
            prompts: (batch_size, prompt_len) token ids.
            responses: (batch_size, response_len) token ids.
            attention_mask: (batch_size, prompt_len + response_len) mask.
            ground_truths: List of ground truth strings.
            data_sources: List of data source identifiers.
            extra_infos: Optional list of extra info dicts per sample.
            rm_scores: Pre-computed reward scores (skips computation if provided).
            return_dict: If True, return dict with reward_tensor and extra info.

        Returns:
            reward_tensor (batch_size, response_len) if return_dict=False,
            or dict with 'reward_tensor' and 'reward_extra_info' keys.
        """
        if rm_scores is not None:
            if return_dict:
                return {"reward_tensor": rm_scores}
            return rm_scores

        batch_size = responses.shape[0]
        prompt_len = prompts.shape[-1]
        reward_tensor = torch.zeros_like(responses, dtype=torch.float32)
        reward_extra_info: Dict[str, list] = defaultdict(list)

        already_print_data_sources: Dict[str, int] = {}

        for i in range(batch_size):
            prompt_ids = prompts[i]
            response_ids = responses[i]
            attn = attention_mask[i]

            valid_prompt_length = attn[:prompt_len].sum().item()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]

            valid_response_length = attn[prompt_len:].sum().item()
            valid_response_ids = response_ids[:valid_response_length]

            prompt_str = self.tokenizer.decode(valid_prompt_ids, skip_special_tokens=True)
            response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)

            if self.overlong_buffer_cfg and self.overlong_buffer_cfg.enable:
                eos_token = self.tokenizer.eos_token
                if eos_token and response_str.endswith(eos_token):
                    response_str = response_str[:-len(eos_token)]

            data_source = data_sources[i]
            ground_truth = ground_truths[i]
            extra_info = extra_infos[i] if extra_infos is not None else None

            result = self.compute_score(
                data_source=data_source,
                solution_str=response_str,
                ground_truth=ground_truth,
                extra_info=extra_info,
            )

            if isinstance(result, dict):
                score = result["score"]
                for key, value in result.items():
                    reward_extra_info[key].append(value)
            else:
                score = float(result)

            reward = score

            if self.overlong_buffer_cfg and self.overlong_buffer_cfg.enable:
                overlong_buffer_len = self.overlong_buffer_cfg.len
                expected_len = self.max_resp_len - overlong_buffer_len
                exceed_len = valid_response_length - expected_len
                overlong_penalty_factor = self.overlong_buffer_cfg.penalty_factor
                overlong_reward = min(-exceed_len / overlong_buffer_len * overlong_penalty_factor, 0)
                reward += overlong_reward
                if self.overlong_buffer_cfg.log:
                    reward_extra_info["overlong_reward"].append(overlong_reward)
                    reward_extra_info["overlong"].append(overlong_reward < 0)

            reward_tensor[i, valid_response_length - 1] = reward

            if data_source not in already_print_data_sources:
                already_print_data_sources[data_source] = 0

            if already_print_data_sources[data_source] < self.num_examine:
                already_print_data_sources[data_source] += 1
                print(f"[prompt] {prompt_str}")
                print(f"[response] {response_str}")
                print(f"[ground_truth] {ground_truth}")
                if isinstance(result, dict):
                    for key, value in result.items():
                        print(f"[{key}] {value}")
                else:
                    print(f"[score] {score}")

        if return_dict:
            return {
                "reward_tensor": reward_tensor,
                "reward_extra_info": dict(reward_extra_info),
            }
        return reward_tensor
