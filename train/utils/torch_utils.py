"""
Simplified torch utilities for single-GPU RL training.
Migrated from verl/utils/torch_functional.py with distributed/Ray/FSDP code removed.
"""

import math
from typing import List, Optional, Union

import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR
from transformers import PreTrainedTokenizer


# ──────────────────────────────────────────────
# Log probability utilities
# ──────────────────────────────────────────────

def gather_from_labels(data, label):
    """Gather values from data using label indices. Labels must be in [0, vocab_size).

    Args:
        data: (..., vocab_size)
        label: (...,) integer tensor of indices

    Returns:
        Gathered values of shape (...,)
    """
    return torch.gather(data, -1, label.unsqueeze(-1)).squeeze(-1)


def logprobs_from_logits(logits, labels):
    """Compute per-token log-probabilities for the given labels.

    Memory-efficient implementation using logsumexp for float32/64,
    falling back to log_softmax for lower precision.

    Args:
        logits: (..., vocab_size)
        labels: (...) integer tensor of target token ids

    Returns:
        Log-probabilities of shape (...)
    """
    if logits.dtype in [torch.float32, torch.float64]:
        logits_labels = torch.gather(logits, dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
        logsumexp_values = torch.stack([torch.logsumexp(logit, dim=-1) for logit in logits])
        return logits_labels - logsumexp_values
    else:
        # logsumexp is unstable with bfloat16, use log_softmax fallback
        logprobs_labels = []
        for row_logits, row_labels in zip(logits, labels):
            row_logprobs = F.log_softmax(row_logits, dim=-1)
            logprobs_labels.append(row_logprobs.gather(dim=-1, index=row_labels.unsqueeze(-1)).squeeze(-1))
        return torch.stack(logprobs_labels)


def log_probs_from_logits_response(input_ids, logits, response_length):
    """Extract response-only log probs from full sequence logits.

    Args:
        input_ids: [batch_size, seqlen]
        logits: [batch_size, seqlen, vocab_size]
        response_length: number of response tokens at the end

    Returns:
        response_log_prob: [batch_size, response_length]
    """
    response_logits = logits[:, -response_length - 1 : -1]
    response = input_ids[:, -response_length:]
    return logprobs_from_logits(logits=response_logits, labels=response)


# ──────────────────────────────────────────────
# Entropy
# ──────────────────────────────────────────────

def entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """Compute entropy from logits.

    Uses the identity: H(p) = logsumexp(logits) - <softmax(logits), logits>
    """
    pd = F.softmax(logits, dim=-1)
    return torch.logsumexp(logits, dim=-1) - torch.sum(pd * logits, dim=-1)


# ──────────────────────────────────────────────
# Masked statistics
# ──────────────────────────────────────────────

def masked_sum(values, mask, axis=None):
    """Sum of values selected by mask."""
    return (values * mask).sum(axis=axis)


def masked_mean(values, mask, axis=None):
    """Mean of values selected by mask."""
    return (values * mask).sum(axis=axis) / (mask.sum(axis=axis) + 1e-8)


def masked_var(values, mask, unbiased=True):
    """Variance of values selected by mask."""
    mean = masked_mean(values, mask)
    centered_values = values - mean
    variance = masked_mean(centered_values ** 2, mask)
    if unbiased:
        mask_sum = mask.sum()
        if mask_sum == 0:
            raise ValueError("At least one element in the mask has to be 1.")
        if mask_sum == 1:
            raise ValueError("The sum of the mask is one, which can cause a division by zero.")
        bessel_correction = mask_sum / (mask_sum - 1)
        variance = variance * bessel_correction
    return variance


def masked_whiten(values, mask, shift_mean=True):
    """Whiten values by normalizing with mean and variance computed over mask."""
    mean, var = masked_mean(values, mask), masked_var(values, mask)
    whitened = (values - mean) * torch.rsqrt(var + 1e-8)
    if not shift_mean:
        whitened += mean
    return whitened


# ──────────────────────────────────────────────
# Tensor clipping & logits post-processing
# ──────────────────────────────────────────────

def clip_by_value(x, tensor_min, tensor_max):
    """Clamp x between tensor_min and tensor_max (supports tensor bounds)."""
    return torch.max(torch.min(x, tensor_max), tensor_min)


def post_process_logits(input_ids, logits, temperature, top_k=None, top_p=None):
    """Apply temperature scaling (and optionally top-k/top-p) to logits."""
    if temperature != 1.0:
        logits = logits.div_(temperature)
    return logits


# ──────────────────────────────────────────────
# Mask & padding utilities
# ──────────────────────────────────────────────

def get_response_mask(response_id: torch.Tensor, eos_token: Union[int, List[int]] = 2, dtype=torch.int64):
    """Build a mask that is 1 up to (and including) the first EOS token, 0 after.

    Args:
        response_id: [batch_size, seq_len] token ids
        eos_token: int or list of ints for EOS tokens
        dtype: output dtype

    Returns:
        Binary mask of shape [batch_size, seq_len]
    """
    eos_mask = torch.isin(response_id, torch.tensor(eos_token, device=response_id.device)).int()
    return (eos_mask.cumsum(dim=1) - eos_mask).eq(0).to(dtype)


def pad_2d_list_to_length(response, pad_token_id, max_length=None):
    """Pad a ragged 2D list into a rectangular 2D tensor."""
    response_length = max(len(sub_list) for sub_list in response)
    target_length = max_length if max_length is not None and max_length > response_length else response_length
    padded_response = [tuple(sub_list) + (pad_token_id,) * (target_length - len(sub_list)) for sub_list in response]
    return torch.tensor(padded_response)


def pad_sequence_to_length(tensors, max_seq_len, pad_token_id, left_pad=False):
    """Pad a 2D tensor in the last dimension to max_seq_len.

    Args:
        tensors: [batch_size, seq_len]
        max_seq_len: target length
        pad_token_id: padding token id
        left_pad: if True, pad on the left side

    Returns:
        [batch_size, max_seq_len]
    """
    if tensors.shape[-1] >= max_seq_len:
        return tensors
    pad_tuple = (max_seq_len - tensors.shape[-1], 0) if left_pad else (0, max_seq_len - tensors.shape[-1])
    return F.pad(tensors, pad_tuple, "constant", pad_token_id)


def postprocess_data(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    max_length: int,
    pad_token_id: int,
    left_pad=True,
    truncation="error",
):
    """Pad or truncate token tensors to a fixed length.

    Args:
        input_ids: [batch_size, seq_len]
        attention_mask: [batch_size, seq_len]
        max_length: target sequence length
        pad_token_id: padding token id
        left_pad: pad on the left if True
        truncation: "left", "right", "middle", or "error"

    Returns:
        (input_ids, attention_mask) at max_length
    """
    assert truncation in ("left", "right", "middle", "error")
    assert input_ids.ndim == 2

    sequence_length = input_ids.shape[-1]
    if sequence_length < max_length:
        input_ids = pad_sequence_to_length(input_ids, max_seq_len=max_length, pad_token_id=pad_token_id, left_pad=left_pad)
        attention_mask = pad_sequence_to_length(attention_mask, max_seq_len=max_length, pad_token_id=0, left_pad=left_pad)
    elif sequence_length > max_length:
        if truncation == "left":
            input_ids = input_ids[:, -max_length:]
            attention_mask = attention_mask[:, -max_length:]
        elif truncation == "right":
            input_ids = input_ids[:, :max_length]
            attention_mask = attention_mask[:, :max_length]
        elif truncation == "middle":
            left_half = max_length // 2
            right_half = max_length - left_half
            input_ids = torch.cat([input_ids[:, :left_half], input_ids[:, -right_half:]], dim=-1)
            attention_mask = torch.cat([attention_mask[:, :left_half], attention_mask[:, -right_half:]], dim=-1)
        else:
            raise NotImplementedError(f"{sequence_length=} is larger than {max_length=}")

    return input_ids, attention_mask


def tokenize_and_postprocess_data(
    prompt: str,
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    pad_token_id: int,
    left_pad=True,
    truncation="error",
):
    """Tokenize text and pad/truncate to fixed length.

    Returns:
        (input_ids, attention_mask) at max_length
    """
    input_data = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    return postprocess_data(input_data["input_ids"], input_data["attention_mask"], max_length, pad_token_id, left_pad, truncation)


def remove_pad_token(input_ids: torch.Tensor, attention_mask: torch.Tensor):
    """Remove padding from token sequences, returning a ragged list of lists."""
    no_padding_batch = []
    for ids, mask in zip(input_ids, attention_mask):
        no_padding_batch.append(ids[len(ids) - mask.sum():].cpu().tolist())
    return no_padding_batch


# ──────────────────────────────────────────────
# Gradient utilities
# ──────────────────────────────────────────────

def compute_grad_norm(model: nn.Module) -> float:
    """Compute total squared gradient norm across all parameters."""
    total_grad_square = 0.0
    for param in model.parameters():
        if param.grad is not None:
            total_grad_square += torch.sum(torch.square(param.grad.detach())).item()
    return total_grad_square


# ──────────────────────────────────────────────
# Learning rate schedulers
# ──────────────────────────────────────────────

def get_cosine_schedule_with_warmup(
    optimizer: Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    min_lr_ratio: float = 0.0,
    num_cycles: float = 0.5,
    last_epoch: int = -1,
):
    """Cosine annealing LR schedule with linear warmup.

    Args:
        optimizer: wrapped optimizer
        num_warmup_steps: steps to linearly ramp LR from 0 to initial
        num_training_steps: total training steps
        min_lr_ratio: minimum LR as a fraction of initial LR
        num_cycles: number of cosine cycles (0.5 = half cosine, standard decay)
        last_epoch: step index for resuming

    Returns:
        LambdaLR scheduler
    """
    min_lr_ratio = 0.0 if min_lr_ratio is None else min_lr_ratio
    assert 0 <= min_lr_ratio <= 1.0
    coef = (1 - min_lr_ratio) * 0.5
    intercept = (1 + min_lr_ratio) * 0.5

    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return min_lr_ratio + (1.0 - min_lr_ratio) * (float(current_step) / float(max(1, num_warmup_steps)))
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        x = math.cos(math.pi * float(num_cycles) * 2.0 * progress)
        return max(min_lr_ratio, x * coef + intercept)

    return LambdaLR(optimizer, lr_lambda, last_epoch)


def get_constant_schedule_with_warmup(
    optimizer: Optimizer,
    num_warmup_steps: int,
    last_epoch: int = -1,
):
    """Constant LR schedule with linear warmup.

    Args:
        optimizer: wrapped optimizer
        num_warmup_steps: steps to linearly ramp LR from 0 to initial
        last_epoch: step index for resuming

    Returns:
        LambdaLR scheduler
    """

    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1.0, num_warmup_steps))
        return 1.0

    return LambdaLR(optimizer, lr_lambda, last_epoch)
