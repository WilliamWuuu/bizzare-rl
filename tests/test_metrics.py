"""Tests for enhanced metrics computation."""

import numpy as np
import torch
import pytest
from train.data.protocol import DataProto


def create_test_batch(
    batch_size=4,
    response_length=10,
    prompt_length=5,
    with_rewards=True,
    reward_names=None,
):
    """Create a test batch with realistic data."""
    total_length = prompt_length + response_length
    
    # Create input_ids and attention_mask
    input_ids = torch.randint(0, 1000, (batch_size, total_length))
    attention_mask = torch.ones(batch_size, total_length, dtype=torch.long)
    
    # Create responses (last response_length tokens)
    responses = input_ids[:, -response_length:]
    
    # Create response_mask
    response_mask = torch.ones(batch_size, response_length, dtype=torch.long)
    
    # Create token_level_scores (rewards)
    token_level_scores = torch.randn(batch_size, response_length)
    
    # Create advantages
    advantages = torch.randn(batch_size, response_length)
    
    # Create returns
    returns = torch.randn(batch_size, response_length)
    
    batch_dict = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "responses": responses,
        "response_mask": response_mask,
        "token_level_scores": token_level_scores,
        "advantages": advantages,
        "returns": returns,
    }
    
    non_tensor_batch = {}
    
    if with_rewards:
        if reward_names is None:
            reward_names = ["accuracy", "format"]
        
        # Create per-reward-function scores
        for name in reward_names:
            non_tensor_batch[f"reward_{name}"] = torch.randn(batch_size).numpy()
    
    return DataProto.from_dict(
        tensors=batch_dict,
        non_tensors=non_tensor_batch,
    )


def test_compute_data_metrics_basic():
    """Test basic metrics computation."""
    from train.trainer import compute_data_metrics
    
    batch = create_test_batch(with_rewards=False)
    metrics = compute_data_metrics(batch, use_critic=False)
    
    # Check that basic metrics exist
    assert "critic/scores/mean" in metrics
    assert "critic/scores/max" in metrics
    assert "critic/scores/min" in metrics
    assert "advantages/mean" in metrics
    assert "advantages/max" in metrics
    assert "advantages/min" in metrics
    assert "returns/mean" in metrics


def test_compute_data_metrics_completion_lengths():
    """Test completion length statistics."""
    from train.trainer import compute_data_metrics
    
    batch = create_test_batch(batch_size=4, response_length=10)
    metrics = compute_data_metrics(batch, use_critic=False)
    
    # Check completion length metrics
    assert "completions/mean_length" in metrics
    assert "completions/min_length" in metrics
    assert "completions/max_length" in metrics
    
    # Verify values are reasonable
    assert metrics["completions/mean_length"] > 0
    assert metrics["completions/min_length"] <= metrics["completions/mean_length"]
    assert metrics["completions/max_length"] >= metrics["completions/mean_length"]


def test_compute_data_metrics_clipped_ratio():
    """Test response clipping ratio."""
    from train.trainer import compute_data_metrics
    
    # Create a batch where some responses hit max length
    batch_size = 4
    response_length = 10
    
    # Create responses with some at max length
    responses = torch.randint(0, 1000, (batch_size, response_length))
    response_mask = torch.ones(batch_size, response_length, dtype=torch.long)
    
    # Mark some responses as clipped (last token is not EOS)
    # This is simulated by having response_mask end with 1 (not 0)
    
    batch = create_test_batch(batch_size=batch_size, response_length=response_length)
    metrics = compute_data_metrics(batch, use_critic=False)
    
    # Check clipped ratio metric
    assert "completions/clipped_ratio" in metrics
    assert 0 <= metrics["completions/clipped_ratio"] <= 1


def test_compute_data_metrics_per_reward_function():
    """Test per-reward-function metrics."""
    from train.trainer import compute_data_metrics
    
    reward_names = ["accuracy", "format", "length"]
    batch = create_test_batch(reward_names=reward_names)
    metrics = compute_data_metrics(batch, use_critic=False)
    
    # Check per-reward-function metrics
    for name in reward_names:
        assert f"rewards/{name}/mean" in metrics
        assert f"rewards/{name}/std" in metrics


def test_compute_data_metrics_aggregate_reward():
    """Test aggregate reward metrics."""
    from train.trainer import compute_data_metrics
    
    batch = create_test_batch()
    metrics = compute_data_metrics(batch, use_critic=False)
    
    # Check aggregate reward metrics
    assert "reward" in metrics
    assert "reward_std" in metrics
    assert "frac_reward_zero_std" in metrics


def test_compute_data_metrics_zero_std_fraction():
    """Test fraction of groups with zero std."""
    from train.trainer import compute_data_metrics
    
    # Create a batch where some groups have zero std
    batch = create_test_batch(batch_size=4, response_length=10)
    metrics = compute_data_metrics(batch, use_critic=False)
    
    # Check zero std fraction
    assert "frac_reward_zero_std" in metrics
    assert 0 <= metrics["frac_reward_zero_std"] <= 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
