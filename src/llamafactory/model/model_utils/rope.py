# Copyright 2025 LMSYS and the LlamaFactory team.
# Copyright 2023 Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois, Xuechen Li
#
# This code is inspired by the LMSYS's FastChat library.
# https://github.com/lm-sys/FastChat/blob/v0.2.30/fastchat/train/train.py
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
from typing import TYPE_CHECKING, Any

from ...extras import logging
from ...extras.constants import RopeScaling


if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from ...hparams import ModelArguments


logger = logging.get_logger(__name__)


_ORIGINAL_VALIDATE_ROPE = None  # set by `patch_transformers_rope_parameters`


def _get_rope_parameter_keys(config: Any, rope_parameters: Any) -> list[str]:
    r"""Return the keys of global rope entries injected into per-layer-type rope parameters.

    Per-layer-type rope parameters are a ``{layer_type: {...}}`` mapping, while global rope parameters
    are a flat mapping. Only the former can carry the global entries injected by transformers.
    """
    layer_types = getattr(config, "_rope_type_labels", None) or getattr(config, "layer_types", None)
    if not isinstance(rope_parameters, dict) or layer_types is None:
        return []

    if set(rope_parameters.keys()).isdisjoint(layer_types):  # global rope parameters
        return []

    return [key for key, value in rope_parameters.items() if not isinstance(value, dict)]


def _validate_rope_without_global_entries(self: Any) -> None:
    r"""Validate per-layer-type rope parameters, ignoring the injected global entries."""
    rope_parameters = getattr(self, "rope_parameters", None)
    if not _get_rope_parameter_keys(self, rope_parameters):
        return _ORIGINAL_VALIDATE_ROPE(self)

    nested_rope_parameters = {key: value for key, value in rope_parameters.items() if isinstance(value, dict)}
    setattr(self, "rope_parameters", nested_rope_parameters)
    try:
        return _ORIGINAL_VALIDATE_ROPE(self)
    finally:
        setattr(self, "rope_parameters", rope_parameters)


def patch_transformers_rope_parameters() -> None:
    r"""Make transformers tolerate remote-code configs that store per-layer-type rope parameters.

    Some remote-code configs (e.g. Spark2.5) assign a ``{layer_type: {...}}`` mapping to
    ``rope_parameters`` before calling the ``PretrainedConfig`` initializer. Transformers>=5.9 then
    injects a global ``rope_theta`` into that mapping and ``validate_rope`` fails on the non-dict
    entries, although every per-layer-type entry itself is valid. Since transformers 5.9, configs are
    validated through the ``@strict`` dataclass decorator of huggingface_hub, which captures the
    validators of ``PretrainedConfig`` when the class is defined, so both the mixin and the captured
    validator list are patched here. Injected entries are removed in `sanitize_rope_parameters`.
    """
    from transformers import PretrainedConfig
    from transformers.modeling_rope_utils import RotaryEmbeddingConfigMixin

    if getattr(PretrainedConfig, "_llamafactory_rope_parameters_patched", False):
        return

    global _ORIGINAL_VALIDATE_ROPE
    if _ORIGINAL_VALIDATE_ROPE is None:
        _ORIGINAL_VALIDATE_ROPE = RotaryEmbeddingConfigMixin.validate_rope

    setattr(RotaryEmbeddingConfigMixin, "validate_rope", _validate_rope_without_global_entries)
    class_validators = list(getattr(PretrainedConfig, "__class_validators__", []))
    for index, validator in enumerate(class_validators):
        name = getattr(validator, "__func__", validator).__name__
        if name == "validate_rope":
            class_validators[index] = _validate_rope_without_global_entries

    setattr(PretrainedConfig, "__class_validators__", class_validators)
    setattr(PretrainedConfig, "_llamafactory_rope_parameters_patched", True)


def sanitize_rope_parameters(config: "PretrainedConfig") -> None:
    r"""Remove the global entries that transformers adds to per-layer-type rope parameters.

    For example, ``Spark2_5Config.rope_parameters`` carries one entry per layer type, so a global
    (non-dict) entry would resolve to the default rope type for every layer inside the model.
    """
    rope_parameters = getattr(config, "rope_parameters", None)
    if _get_rope_parameter_keys(config, rope_parameters):
        nested_rope_parameters = {key: value for key, value in rope_parameters.items() if isinstance(value, dict)}
        logger.info_rank0("Removed global entries from per-layer-type rope parameters.")
        setattr(config, "rope_parameters", nested_rope_parameters)


def configure_rope(config: "PretrainedConfig", model_args: "ModelArguments") -> None:
    if model_args.rope_scaling is None:
        return

    if not hasattr(config, "rope_scaling"):
        logger.warning_rank0("Current model does not support RoPE scaling.")
        return

    rope_scaling = getattr(config, "rope_scaling", None)
    if isinstance(rope_scaling, dict) and "original_max_position_embeddings" in rope_scaling:
        old_max_length = rope_scaling["original_max_position_embeddings"]
    elif hasattr(config, "max_position_embeddings"):
        old_max_length = getattr(config, "max_position_embeddings", None)
    else:
        logger.warning_rank0("Cannot find the max position embeddings in the config.")
        return

    if model_args.model_max_length is not None:  # training
        if model_args.model_max_length <= old_max_length:
            logger.warning_rank0("Input length is smaller than max length. Disabling rope scaling.")
            return

        if model_args.rope_scaling == RopeScaling.DYNAMIC:
            logger.warning_rank0(
                "Dynamic NTK scaling may not work well with fine-tuning. "
                "See: https://github.com/huggingface/transformers/pull/24653"
            )

        rope_factor = float(math.ceil(model_args.model_max_length / old_max_length))
    else:  # inference
        rope_factor = 2.0

    rope_kwargs = {
        "rope_type": getattr(model_args.rope_scaling, "value", model_args.rope_scaling),  # handle enum
        "factor": rope_factor,
    }
    setattr(config, "max_position_embeddings", old_max_length * rope_factor)
    logger.info_rank0(f"Enlarge max model length from {old_max_length} to {old_max_length * rope_factor}.")

    if model_args.rope_scaling in [RopeScaling.DYNAMIC, RopeScaling.YARN]:
        rope_kwargs["original_max_position_embeddings"] = old_max_length
    elif model_args.rope_scaling == RopeScaling.LLAMA3:
        rope_kwargs["original_max_position_embeddings"] = old_max_length
        rope_kwargs["low_freq_factor"] = 1.0
        rope_kwargs["high_freq_factor"] = 4.0

    setattr(config, "rope_scaling", rope_kwargs)
    logger.info_rank0(
        f"Using {rope_kwargs['rope_type']} scaling strategy and setting scaling factor to {rope_kwargs['factor']}."
    )
