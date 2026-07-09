"""Actor model wrapper for HuggingFace causal LM models.

Provides compute_log_prob and update_policy methods required by SingleGPUTrainer.
"""

import inspect

import torch
import torch.nn.functional as F
from torch import nn
from typing import Dict, Optional


# ---------------------------------------------------------------------------
# Memory-efficient helpers (from TRL)
# ---------------------------------------------------------------------------

def selective_log_softmax(logits: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Memory-efficient log_softmax + gather.

    Equivalent to:
        logits.log_softmax(-1).gather(-1, index.unsqueeze(-1)).squeeze(-1)
    But avoids materializing the full (B, S, V) log_probs tensor.

    Args:
        logits: (B, S, V) raw logits
        index:  (B, S) target token indices
    Returns:
        (B, S) per-token log probabilities
    """
    if logits.dtype in (torch.float32, torch.float64):
        selected_logits = torch.gather(logits, dim=-1, index=index.unsqueeze(-1)).squeeze(-1)
        logsumexp_values = torch.stack([torch.logsumexp(lg, dim=-1) for lg in logits])
        return selected_logits - logsumexp_values
    else:
        # bfloat16/float16: loop row by row for numerical stability
        per_token_logps = []
        for row_logits, row_labels in zip(logits, index):
            row_logps = F.log_softmax(row_logits.float(), dim=-1)
            per_token_logps.append(row_logps.gather(-1, row_labels.unsqueeze(-1)).squeeze(-1))
        return torch.stack(per_token_logps)


def compute_entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """Compute per-token entropy row-by-row to avoid (B, S, V) intermediate.

    H = -sum(p * log(p)) where p = softmax(logits).
    """
    entropys = []
    for row_logits in logits:
        row_logits_f = row_logits.float()
        lse = torch.logsumexp(row_logits_f, dim=-1)
        log_p = row_logits_f - lse.unsqueeze(-1)
        p = torch.exp(log_p)
        entropys.append(-(p * log_p).sum(-1))
    return torch.stack(entropys)


def _supports_logits_to_keep(model: nn.Module) -> bool:
    """Check if the model's forward() accepts a logits_to_keep argument."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return "logits_to_keep" in inspect.signature(base.forward).parameters


# ---------------------------------------------------------------------------
# ActorModel
# ---------------------------------------------------------------------------

class ActorModel:
    """Wraps a HuggingFace causal LM for PPO/GRPO training."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer = None,
        grad_clip: float = 1.0,
        clip_ratio: float = 0.2,
        clip_ratio_low: float = 0.2,
        clip_ratio_high: float = 0.2,
        entropy_coeff: float = 0.0,
        use_kl_loss: bool = False,
        kl_loss_coef: float = 0.0,
        kl_loss_type: str = "kl",
        loss_agg_mode: str = "token-mean",
    ):
        self.model = model
        self.optimizer = optimizer
        self.grad_clip = grad_clip
        self.clip_ratio = clip_ratio
        self.clip_ratio_low = clip_ratio_low
        self.clip_ratio_high = clip_ratio_high
        self.entropy_coeff = entropy_coeff
        self.use_kl_loss = use_kl_loss
        self.kl_loss_coef = kl_loss_coef
        self.kl_loss_type = kl_loss_type
        self.loss_agg_mode = loss_agg_mode
        self._supports_logits_to_keep = _supports_logits_to_keep(model)

    def compute_log_prob(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        response_length: Optional[int] = None,
        micro_batch_size: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute log probabilities and entropy for response tokens.

        Args:
            response_length: if provided, only compute logits for the last
                response_length tokens (via logits_to_keep). Saves memory.
            micro_batch_size: if provided, split the batch into chunks of this
                size for the forward pass to reduce peak GPU memory.
        """
        device = next(self.model.parameters()).device
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        if position_ids is not None:
            position_ids = position_ids.to(device)

        B = input_ids.size(0)
        seq_len = input_ids.size(1)
        logits_to_keep = response_length if response_length is not None else seq_len

        # Determine micro-batch size
        if micro_batch_size is None or micro_batch_size >= B:
            micro_batch_size = B
        num_micro_batches = (B + micro_batch_size - 1) // micro_batch_size

        self.model.eval()
        all_log_probs = []
        all_entropy = []

        with torch.no_grad():
            for i in range(num_micro_batches):
                start = i * micro_batch_size
                end = min((i + 1) * micro_batch_size, B)

                mb_input_ids = input_ids[start:end]
                mb_attention_mask = attention_mask[start:end]
                mb_position_ids = position_ids[start:end] if position_ids is not None else None

                model_kwargs = {
                    "input_ids": mb_input_ids,
                    "attention_mask": mb_attention_mask,
                }
                if mb_position_ids is not None:
                    model_kwargs["position_ids"] = mb_position_ids
                if self._supports_logits_to_keep:
                    model_kwargs["logits_to_keep"] = logits_to_keep + 1  # +1 for shift

                outputs = self.model(**model_kwargs)
                logits = outputs.logits  # (mb_B, logits_to_keep+1, V) or (mb_B, seq_len, V)

                # Shift for next-token prediction
                shift_logits = logits[:, :-1, :]  # (mb_B, N, V)
                del logits

                num_logits = shift_logits.shape[1]
                shift_labels = mb_input_ids[:, -num_logits:]

                # Memory-efficient log probs
                token_log_probs = selective_log_softmax(shift_logits, shift_labels)
                all_log_probs.append(token_log_probs.cpu())

                # Memory-efficient entropy
                entropy = compute_entropy_from_logits(shift_logits)
                all_entropy.append(entropy.cpu())

                del shift_logits, shift_labels, token_log_probs, entropy

        return {
            "old_log_probs": torch.cat(all_log_probs, dim=0).to(device),
            "entropys": torch.cat(all_entropy, dim=0).to(device),
        }

    def update_policy(self, batch, micro_batch_size: Optional[int] = None) -> Dict[str, torch.Tensor]:
        """Run PPO/GRPO policy gradient update with micro-batch gradient accumulation."""
        from train.algorithms.core_algos import agg_loss, compute_policy_loss

        device = next(self.model.parameters()).device
        self.model.train()

        input_ids = batch.batch["input_ids"].to(device)
        attention_mask = batch.batch["attention_mask"].to(device)
        position_ids = batch.batch.get("position_ids")
        if position_ids is not None:
            position_ids = position_ids.to(device)
        response_mask = batch.batch["response_mask"].to(device)
        old_log_probs = batch.batch["old_log_probs"].to(device)
        advantages = batch.batch["advantages"].to(device)
        returns = batch.batch.get("returns")
        if returns is not None:
            returns = returns.to(device)

        B = input_ids.size(0)
        response_length = response_mask.size(1)

        # Determine micro-batch size
        if micro_batch_size is None or micro_batch_size >= B:
            micro_batch_size = B
        num_micro_batches = (B + micro_batch_size - 1) // micro_batch_size

        # Accumulate gradients
        self.optimizer.zero_grad()

        agg_metrics = {"pg_loss": 0.0, "pg_clipfrac": 0.0, "ppo_kl": 0.0, "pg_clipfrac_lower": 0.0}

        for i in range(num_micro_batches):
            start = i * micro_batch_size
            end = min((i + 1) * micro_batch_size, B)

            mb_input_ids = input_ids[start:end]
            mb_attention_mask = attention_mask[start:end]
            mb_position_ids = position_ids[start:end] if position_ids is not None else None
            mb_response_mask = response_mask[start:end]
            mb_old_log_probs = old_log_probs[start:end]
            mb_advantages = advantages[start:end]
            mb_returns = returns[start:end] if returns is not None else None

            # Forward pass — use logits_to_keep to only compute response logits
            model_kwargs = {
                "input_ids": mb_input_ids,
                "attention_mask": mb_attention_mask,
            }
            if mb_position_ids is not None:
                model_kwargs["position_ids"] = mb_position_ids
            if self._supports_logits_to_keep:
                model_kwargs["logits_to_keep"] = response_length + 1

            outputs = self.model(**model_kwargs)
            logits = outputs.logits  # (mb_B, response_length+1, V)

            # Shift
            shift_logits = logits[:, :-1, :]  # (mb_B, response_length, V)
            shift_labels = mb_input_ids[:, -response_length:]

            # Memory-efficient new log probs
            new_log_probs = selective_log_softmax(shift_logits, shift_labels)

            # Compute policy loss
            pg_loss, pg_clipfrac, ppo_kl, pg_clipfrac_lower = compute_policy_loss(
                old_log_prob=mb_old_log_probs,
                log_prob=new_log_probs,
                advantages=mb_advantages,
                response_mask=mb_response_mask,
                cliprange=self.clip_ratio,
                cliprange_low=self.clip_ratio_low,
                cliprange_high=self.clip_ratio_high,
                loss_agg_mode=self.loss_agg_mode,
            )

            # Entropy loss
            if self.entropy_coeff > 0:
                entropy = compute_entropy_from_logits(shift_logits)
                entropy_loss = agg_loss(loss_mat=entropy, loss_mask=mb_response_mask, loss_agg_mode=self.loss_agg_mode)
                pg_loss = pg_loss - self.entropy_coeff * entropy_loss

            # KL loss
            if self.use_kl_loss and "ref_log_prob" in batch.batch:
                from train.algorithms.core_algos import kl_penalty
                ref_log_prob = batch.batch["ref_log_prob"][start:end].to(device)
                kl = kl_penalty(mb_old_log_probs, ref_log_prob, kl_penalty_type=self.kl_loss_type)
                kl_loss = agg_loss(loss_mat=kl, loss_mask=mb_response_mask, loss_agg_mode=self.loss_agg_mode)
                pg_loss = pg_loss + self.kl_loss_coef * kl_loss

            # Backward — scale loss for gradient accumulation
            scaled_loss = pg_loss / num_micro_batches
            scaled_loss.backward()

            # Accumulate metrics (unscaled)
            agg_metrics["pg_loss"] += pg_loss.detach().item() / num_micro_batches
            agg_metrics["pg_clipfrac"] += pg_clipfrac.item() / num_micro_batches
            agg_metrics["ppo_kl"] += ppo_kl.item() / num_micro_batches
            agg_metrics["pg_clipfrac_lower"] += pg_clipfrac_lower.item() / num_micro_batches

        # Gradient clipping + optimizer step
        grad_norm = 0.0
        if self.grad_clip > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip).item()
        self.optimizer.step()

        # Add gradient norm and learning rate to metrics
        agg_metrics["grad_norm"] = grad_norm
        if self.optimizer.param_groups:
            agg_metrics["lr"] = self.optimizer.param_groups[0]["lr"]

        return agg_metrics

    def parameters(self):
        return self.model.parameters()

    def state_dict(self):
        return self.model.state_dict()

    def load_state_dict(self, state_dict):
        self.model.load_state_dict(state_dict)
