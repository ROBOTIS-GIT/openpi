import logging
import os
import pathlib
from typing import Any

import jax.numpy as jnp

import openpi.models.model as _model
import openpi.models.tokenizer as _tokenizer
import openpi.policies.hierarchical_policy as _hierarchical_policy
import openpi.policies.policy as _policy
import openpi.shared.download as download
from openpi.training import checkpoints as _checkpoints
from openpi.training import config as _config
import openpi.transforms as transforms


def _extract_subtask_tokenizer(model_transforms: transforms.Group) -> _tokenizer.PaligemmaTokenizer | None:
    for transform in model_transforms.inputs:
        if isinstance(transform, transforms.TokenizePrompt):
            tokenizer = transform.tokenizer
            if isinstance(tokenizer, _tokenizer.PaligemmaTokenizer):
                return tokenizer
    return None


def _load_model_and_data_config(
    train_config: _config.TrainConfig,
    checkpoint_dir: pathlib.Path | str,
    *,
    norm_stats: dict[str, transforms.NormStats] | None = None,
    pytorch_device: str | None = None,
) -> tuple[_model.BaseModel, _config.DataConfig, dict[str, transforms.NormStats] | None, bool, str | None]:
    checkpoint_dir = download.maybe_download(str(checkpoint_dir))
    weight_path = os.path.join(checkpoint_dir, "model.safetensors")
    is_pytorch = os.path.exists(weight_path)

    logging.info("Loading model...")
    if is_pytorch:
        model = train_config.model.load_pytorch(train_config, weight_path)
        model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
    else:
        model = train_config.model.load(_model.restore_params(checkpoint_dir / "params", dtype=jnp.bfloat16))

    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
    if norm_stats is None:
        # We are loading the norm stats from the checkpoint instead of the config assets dir to make sure
        # that the policy is using the same normalization stats as the original training process.
        if data_config.asset_id is None:
            raise ValueError("Asset id is required to load norm stats.")
        norm_stats = _checkpoints.load_norm_stats(checkpoint_dir / "assets", data_config.asset_id)

    if is_pytorch and pytorch_device is None:
        try:
            import torch

            pytorch_device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            pytorch_device = "cpu"

    return model, data_config, norm_stats, is_pytorch, pytorch_device


def create_trained_policy(
    train_config: _config.TrainConfig,
    checkpoint_dir: pathlib.Path | str,
    *,
    repack_transforms: transforms.Group | None = None,
    sample_kwargs: dict[str, Any] | None = None,
    default_prompt: str | None = None,
    norm_stats: dict[str, transforms.NormStats] | None = None,
    pytorch_device: str | None = None,
) -> _policy.Policy:
    """Create a policy from a trained checkpoint."""
    repack_transforms = repack_transforms or transforms.Group()
    model, data_config, norm_stats, is_pytorch, pytorch_device = _load_model_and_data_config(
        train_config,
        checkpoint_dir,
        norm_stats=norm_stats,
        pytorch_device=pytorch_device,
    )

    return _policy.Policy(
        model,
        transforms=[
            *repack_transforms.inputs,
            transforms.InjectDefaultPrompt(default_prompt),
            *data_config.data_transforms.inputs,
            transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
        output_transforms=[
            *data_config.model_transforms.outputs,
            transforms.Unnormalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.data_transforms.outputs,
            *repack_transforms.outputs,
        ],
        sample_kwargs=sample_kwargs,
        metadata=train_config.policy_metadata,
        is_pytorch=is_pytorch,
        pytorch_device=pytorch_device if is_pytorch else None,
    )


def create_trained_hierarchical_policy(
    train_config: _config.TrainConfig,
    checkpoint_dir: pathlib.Path | str,
    *,
    repack_transforms: transforms.Group | None = None,
    sample_kwargs: dict[str, Any] | None = None,
    default_prompt: str | None = None,
    norm_stats: dict[str, transforms.NormStats] | None = None,
    action_chunk_horizon: int | None = None,
    hl_replan_interval_chunks: int = 4,
    max_subtask_len: int = 16,
    no_instruction_for_ll: bool = True,
) -> _hierarchical_policy.HierarchicalInferencePolicy:
    """Create a hierarchical policy from a trained checkpoint."""
    repack_transforms = repack_transforms or transforms.Group()
    model, data_config, norm_stats, is_pytorch, _ = _load_model_and_data_config(
        train_config,
        checkpoint_dir,
        norm_stats=norm_stats,
        pytorch_device=None,
    )
    if is_pytorch:
        raise NotImplementedError("Hierarchical policy adapter currently supports JAX models only.")

    input_transforms = [
        *repack_transforms.inputs,
        transforms.InjectDefaultPrompt(default_prompt),
        *data_config.data_transforms.inputs,
        transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
        *data_config.model_transforms.inputs,
    ]
    output_transforms = [
        *data_config.model_transforms.outputs,
        transforms.Unnormalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
        *data_config.data_transforms.outputs,
        *repack_transforms.outputs,
    ]

    return _hierarchical_policy.HierarchicalInferencePolicy(
        model,
        config=_hierarchical_policy.HierarchicalPolicyConfig(
            action_chunk_horizon=action_chunk_horizon or train_config.model.action_horizon,
            hl_replan_interval_chunks=hl_replan_interval_chunks,
            max_subtask_len=max_subtask_len,
            no_instruction_for_ll=no_instruction_for_ll,
        ),
        transforms=tuple(input_transforms),
        output_transforms=tuple(output_transforms),
        sample_kwargs=sample_kwargs,
        metadata=train_config.policy_metadata,
        subtask_tokenizer=_extract_subtask_tokenizer(data_config.model_transforms),
    )
