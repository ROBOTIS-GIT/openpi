import dataclasses
import os
import pathlib

os.environ["JAX_PLATFORMS"] = "cpu"

import jax
import jax.numpy as jnp
import pytest

from openpi.models import model as _model
from openpi.training import config as _config

from . import train


@pytest.mark.parametrize("config_name", ["debug"])
def test_train(tmp_path: pathlib.Path, config_name: str):
    config = dataclasses.replace(
        _config._CONFIGS_DICT[config_name],  # noqa: SLF001
        batch_size=2,
        checkpoint_base_dir=str(tmp_path / "checkpoint"),
        exp_name="test",
        overwrite=False,
        resume=False,
        num_train_steps=2,
        log_interval=1,
        num_workers=0,
    )
    train.main(config)

    # test resuming
    config = dataclasses.replace(config, resume=True, num_train_steps=4)
    train.main(config)


def _make_observation(
    *,
    tokenized_prompt: jax.Array | None,
    tokenized_prompt_mask: jax.Array | None,
    subtask_tokens: jax.Array | None,
    subtask_mask: jax.Array | None,
) -> _model.Observation:
    return _model.Observation(
        images={"base_0_rgb": jnp.zeros((2, 8, 8, 3), dtype=jnp.float32)},
        image_masks={"base_0_rgb": jnp.ones((2,), dtype=jnp.bool_)},
        state=jnp.zeros((2, 4), dtype=jnp.float32),
        tokenized_prompt=tokenized_prompt,
        tokenized_prompt_mask=tokenized_prompt_mask,
        subtask_tokens=subtask_tokens,
        subtask_mask=subtask_mask,
    )


def test_instruction_plus_subtask_prompt():
    instruction_tokens = jnp.array([[1, 2, 0, 0]], dtype=jnp.int32)
    instruction_mask = jnp.array([[True, True, False, False]], dtype=jnp.bool_)
    subtask_tokens = jnp.array([[3, 4, 0]], dtype=jnp.int32)
    subtask_mask = jnp.array([[True, True, False]], dtype=jnp.bool_)
    out_tokens, out_mask = train._instruction_plus_subtask_prompt(  # noqa: SLF001
        instruction_tokens,
        instruction_mask,
        subtask_tokens,
        subtask_mask,
        6,
    )
    assert out_tokens.tolist() == [[1, 2, 3, 4, 0, 0]]
    assert out_mask.tolist() == [[True, True, True, True, False, False]]


def test_build_ll_training_observation_subtask_only():
    obs = _make_observation(
        tokenized_prompt=jnp.array([[9, 8, 7, 0], [6, 5, 0, 0]], dtype=jnp.int32),
        tokenized_prompt_mask=jnp.array([[True, True, True, False], [True, True, False, False]], dtype=jnp.bool_),
        subtask_tokens=jnp.array([[3, 4], [2, 0]], dtype=jnp.int32),
        subtask_mask=jnp.array([[True, True], [True, False]], dtype=jnp.bool_),
    )
    cfg = dataclasses.replace(_config._CONFIGS_DICT["debug"], ll_conditioning_mode="subtask_only")  # noqa: SLF001
    ll_obs = train._build_ll_training_observation(cfg, obs, jax.random.key(0), max_token_len=4)  # noqa: SLF001
    assert ll_obs.tokenized_prompt.tolist() == [[3, 4, 0, 0], [2, 0, 0, 0]]
    assert ll_obs.tokenized_prompt_mask.tolist() == [[True, True, False, False], [True, False, False, False]]


def test_build_ll_training_observation_mixed():
    obs = _make_observation(
        tokenized_prompt=jnp.array([[9, 8, 0, 0], [6, 5, 0, 0]], dtype=jnp.int32),
        tokenized_prompt_mask=jnp.array([[True, True, False, False], [True, True, False, False]], dtype=jnp.bool_),
        subtask_tokens=jnp.array([[3, 4], [2, 1]], dtype=jnp.int32),
        subtask_mask=jnp.array([[True, True], [True, True]], dtype=jnp.bool_),
    )
    cfg = dataclasses.replace(_config._CONFIGS_DICT["debug"], ll_conditioning_mode="mixed")  # noqa: SLF001
    ll_obs = train._build_ll_training_observation(cfg, obs, jax.random.key(7), max_token_len=4)  # noqa: SLF001
    assert ll_obs.tokenized_prompt is not None
    instr_prompt = [[9, 8, 0, 0], [6, 5, 0, 0]]
    sub_prompt = [[3, 4, 0, 0], [2, 1, 0, 0]]
    for row_idx in range(2):
        row = ll_obs.tokenized_prompt[row_idx].tolist()
        assert row == instr_prompt[row_idx] or row == sub_prompt[row_idx]


def test_subtask_only_requires_subtask_targets():
    obs = _make_observation(
        tokenized_prompt=jnp.array([[9, 8], [6, 5]], dtype=jnp.int32),
        tokenized_prompt_mask=jnp.array([[True, True], [True, True]], dtype=jnp.bool_),
        subtask_tokens=None,
        subtask_mask=None,
    )
    cfg = dataclasses.replace(_config._CONFIGS_DICT["debug"], ll_conditioning_mode="subtask_only")  # noqa: SLF001
    with pytest.raises(ValueError, match="requires subtask_tokens/subtask_mask"):
        train._build_ll_training_observation(cfg, obs, jax.random.key(0), max_token_len=4)  # noqa: SLF001
