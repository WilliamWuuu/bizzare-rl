"""
Config utilities for single-GPU RL training.
Migrated from verl/utils/config.py and adapted for Hydra-based config.
"""

from typing import Any, Dict

from omegaconf import DictConfig


def update_dict_with_config(dictionary: Dict[str, Any], config: DictConfig) -> Dict[str, Any]:
    """Update a dict's values from matching keys in an OmegaConf DictConfig.

    Args:
        dictionary: mutable dict to update
        config: OmegaConf DictConfig whose attributes override dict values

    Returns:
        The same dict, mutated in place.
    """
    for key in dictionary:
        if hasattr(config, key):
            dictionary[key] = getattr(config, key)
    return dictionary
