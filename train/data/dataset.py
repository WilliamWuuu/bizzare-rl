"""RLHF dataset for single-GPU training.

Loads Parquet files, applies chat templates, tokenises with left-padding,
and filters overlong prompts. No multimodal / vision support.
"""

import copy
import logging
import os
from typing import Dict, List, Optional, Union

import datasets
import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tokenisation helpers (inlined from verl.utils.torch_functional)
# ---------------------------------------------------------------------------

def _pad_sequence_to_length(tensors: torch.Tensor, max_seq_len: int, pad_token_id: int, left_pad: bool = False):
    if tensors.shape[-1] >= max_seq_len:
        return tensors
    pad = (max_seq_len - tensors.shape[-1], 0) if left_pad else (0, max_seq_len - tensors.shape[-1])
    return torch.nn.functional.pad(tensors, pad, "constant", pad_token_id)


def _postprocess_data(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    max_length: int,
    pad_token_id: int,
    left_pad: bool = True,
    truncation: str = "error",
):
    """Pad or truncate tokenised sequences to *max_length*."""
    assert truncation in ("left", "right", "middle", "error")
    assert input_ids.ndim == 2
    seq_len = input_ids.shape[-1]
    if seq_len < max_length:
        input_ids = _pad_sequence_to_length(input_ids, max_length, pad_token_id, left_pad)
        attention_mask = _pad_sequence_to_length(attention_mask, max_length, 0, left_pad)
    elif seq_len > max_length:
        if truncation == "left":
            input_ids, attention_mask = input_ids[:, -max_length:], attention_mask[:, -max_length:]
        elif truncation == "right":
            input_ids, attention_mask = input_ids[:, :max_length], attention_mask[:, :max_length]
        elif truncation == "middle":
            h = max_length // 2
            input_ids = torch.cat([input_ids[:, :h], input_ids[:, -(max_length - h):]], dim=-1)
            attention_mask = torch.cat([attention_mask[:, :h], attention_mask[:, -(max_length - h):]], dim=-1)
        else:
            raise RuntimeError(f"Sequence length {seq_len} exceeds max_length {max_length}")
    return input_ids, attention_mask


def _compute_position_id_with_mask(mask: torch.Tensor):
    return torch.clip(torch.cumsum(mask, dim=-1) - 1, min=0)


# ---------------------------------------------------------------------------
# Collate
# ---------------------------------------------------------------------------

def collate_fn(data_list: List[Dict]) -> Dict:
    """Stack tensors and collect non-tensors into object arrays."""
    tensors, non_tensors = {}, {}
    keys = list(data_list[0].keys())
    for key in keys:
        vals = [d[key] for d in data_list]
        if isinstance(vals[0], torch.Tensor):
            tensors[key] = torch.stack(vals, dim=0)
        else:
            non_tensors[key] = np.array(vals, dtype=object)
    return {**tensors, **non_tensors}


# ---------------------------------------------------------------------------
# RLHFDataset
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# WeightedConcatDataset
# ---------------------------------------------------------------------------

class WeightedConcatDataset(Dataset):
    """按比例采样的多数据集包装器。

    维护索引映射表，根据权重计算每个 epoch 各子数据集的采样数量，
    不做数据复制。DataLoader 的 shuffle 会打乱迭代顺序。
    """

    def __init__(self, datasets: List[Dataset], weights: List[float]):
        assert len(datasets) == len(weights)
        assert abs(sum(weights) - 1.0) < 1e-6, f"Weights must sum to 1.0, got {sum(weights)}"
        self.datasets = datasets
        self.weights = weights
        self._build_index_map()

    def _build_index_map(self):
        target_len = max(len(d) for d in self.datasets)
        self.index_map: List[tuple] = []  # (dataset_idx, sample_idx)
        for i, (ds, w) in enumerate(zip(self.datasets, self.weights)):
            n = int(round(target_len * w))
            indices = [j % len(ds) for j in range(n)]
            self.index_map.extend([(i, idx) for idx in indices])

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx):
        ds_idx, sample_idx = self.index_map[idx]
        return self.datasets[ds_idx][sample_idx]


class RLHFDataset(Dataset):
    """Load RLHF prompts from Parquet files and tokenise them.

    Args:
        data_files: Path(s) to Parquet file(s).
        tokenizer: HuggingFace tokenizer.
        prompt_key: Column name containing the chat messages.
        max_prompt_length: Maximum token length (longer prompts are filtered / truncated).
        truncation: ``"error"`` | ``"left"`` | ``"right"`` | ``"middle"``.
        filter_overlong_prompts: Drop prompts exceeding *max_prompt_length* at load time.
        use_boxed_suffix_prompt: Append "Please reason step by step…" suffix.
        return_raw_chat: Also store the raw message list in each sample.
        num_workers: Parallel workers for dataset map/filter.
    """

    def __init__(
        self,
        data_files: Union[str, List[str]],
        tokenizer: PreTrainedTokenizer,
        prompt_key: str = "prompt",
        max_prompt_length: int = 1024,
        truncation: str = "error",
        filter_overlong_prompts: bool = True,
        use_boxed_suffix_prompt: bool = False,
        return_raw_chat: bool = False,
        num_workers: Optional[int] = None,
    ):
        if isinstance(data_files, str):
            data_files = [data_files]
        self.data_files: List[str] = copy.deepcopy(data_files)
        self.tokenizer = tokenizer
        self.prompt_key = prompt_key
        self.max_prompt_length = max_prompt_length
        self.truncation = truncation
        self.filter_overlong_prompts = filter_overlong_prompts
        self.use_boxed_suffix_prompt = use_boxed_suffix_prompt
        self.return_raw_chat = return_raw_chat
        self.num_workers = num_workers if num_workers is not None else max(1, os.cpu_count() // 4)

        self._read_and_prepare()

    # -- data loading --------------------------------------------------------

    def _read_and_prepare(self):
        frames = [datasets.load_dataset("parquet", data_files=f, split="train") for f in self.data_files]
        self.dataframe: datasets.Dataset = datasets.concatenate_datasets(frames)
        logger.info("Loaded %d samples", len(self.dataframe))

        # optional suffix prompt
        if self.use_boxed_suffix_prompt:
            suffix = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
            pk = self.prompt_key
            self.dataframe = self.dataframe.map(
                lambda doc: {
                    pk: [{"role": "user", "content": doc[pk][0]["content"] + suffix}],
                    **{k: v for k, v in doc.items() if k != pk},
                },
                num_proc=self.num_workers,
                desc="Appending suffix prompt",
                keep_in_memory=True,
            )

        # filter overlong
        if self.filter_overlong_prompts:
            tok, pk, ml = self.tokenizer, self.prompt_key, self.max_prompt_length
            before = len(self.dataframe)
            self.dataframe = self.dataframe.filter(
                lambda doc: len(tok.apply_chat_template(doc[pk], add_generation_prompt=True, enable_thinking=False)) <= ml,
                num_proc=self.num_workers,
                desc=f"Filtering prompts > {ml} tokens",
            )
            logger.info("Filtered %d -> %d samples", before, len(self.dataframe))

    # -- dataset interface ---------------------------------------------------

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, item: int) -> Dict:
        row: Dict = self.dataframe[item]
        messages: list = row.pop(self.prompt_key)

        # tokenise via chat template
        raw_prompt = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        model_inputs = self.tokenizer(raw_prompt, return_tensors="pt", add_special_tokens=False)
        input_ids = model_inputs["input_ids"]
        attention_mask = model_inputs["attention_mask"]

        # pad / truncate
        input_ids, attention_mask = _postprocess_data(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=self.max_prompt_length,
            pad_token_id=self.tokenizer.pad_token_id,
            left_pad=True,
            truncation=self.truncation,
        )

        position_ids = _compute_position_id_with_mask(attention_mask)

        row["input_ids"] = input_ids[0]
        row["attention_mask"] = attention_mask[0]
        row["position_ids"] = position_ids[0]

        # raw prompt ids (without chat template padding)
        raw_ids = self.tokenizer.encode(raw_prompt, add_special_tokens=False)
        if len(raw_ids) > self.max_prompt_length:
            if self.truncation == "left":
                raw_ids = raw_ids[-self.max_prompt_length:]
            elif self.truncation == "right":
                raw_ids = raw_ids[: self.max_prompt_length]
            elif self.truncation == "middle":
                h = self.max_prompt_length // 2
                raw_ids = raw_ids[:h] + raw_ids[-(self.max_prompt_length - h):]
            else:
                raise RuntimeError(f"Prompt length {len(raw_ids)} exceeds {self.max_prompt_length}")
        row["raw_prompt_ids"] = raw_ids

        # Extract ground truth from reward_model if present
        if "reward_model" in row and isinstance(row["reward_model"], dict):
            rm = row["reward_model"]
            if "ground_truth" in rm:
                row["ground_truth"] = rm["ground_truth"]

        if self.return_raw_chat:
            row["raw_prompt"] = messages

        return row
