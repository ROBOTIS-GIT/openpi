import dataclasses
import functools
import logging
import platform
from typing import Any

import etils.epath as epath
import flax.nnx as nnx
from flax.training import common_utils
import flax.traverse_util as traverse_util
import jax
import jax.experimental
import jax.numpy as jnp
import numpy as np
import optax
import tqdm_loggable.auto as tqdm
import wandb

import openpi.models.model as _model
import openpi.policies.hierarchical_policy as _hierarchical_policy
import openpi.shared.array_typing as at
import openpi.shared.nnx_utils as nnx_utils
import openpi.training.checkpoints as _checkpoints
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
import openpi.training.optimizer as _optimizer
import openpi.training.sharding as sharding
import openpi.training.utils as training_utils
import openpi.training.weight_loaders as _weight_loaders


def _coerce_metric_value(value: Any) -> float | str:
    """Convert metric leaf values to Python scalars for stable logging."""
    if isinstance(value, (int, float, np.number)):
        return float(value)
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        arr = np.asarray(value)
        if arr.shape == () and np.issubdtype(arr.dtype, np.number):
            return float(arr)
    return str(value)


@at.typecheck
def _pad_or_truncate_prompt(
    tokens: at.Int[at.Array, "b l"],
    mask: at.Bool[at.Array, "b l"],
    max_len: int,
) -> tuple[at.Int[at.Array, "b m"], at.Bool[at.Array, "b m"]]:
    if max_len <= 0:
        raise ValueError(f"max_len must be > 0, got {max_len}.")

    seq_len = tokens.shape[1]
    if seq_len == max_len:
        return tokens, mask
    if seq_len > max_len:
        return tokens[:, :max_len], mask[:, :max_len]

    pad = max_len - seq_len
    padded_tokens = jnp.pad(tokens, ((0, 0), (0, pad)), mode="constant", constant_values=0)
    padded_mask = jnp.pad(mask, ((0, 0), (0, pad)), mode="constant", constant_values=False)
    return padded_tokens, padded_mask


@at.typecheck
def _subtask_prompt_only(
    subtask_tokens: at.Int[at.Array, "b l"],
    subtask_mask: at.Bool[at.Array, "b l"],
    max_len: int,
) -> tuple[at.Int[at.Array, "b m"], at.Bool[at.Array, "b m"]]:
    # Keep subtask tokens at the front of the sequence and pad with masked zeros.
    return _pad_or_truncate_prompt(jnp.where(subtask_mask, subtask_tokens, 0), subtask_mask, max_len)


@at.typecheck
def _instruction_plus_subtask_prompt(
    instruction_tokens: at.Int[at.Array, "b li"],
    instruction_mask: at.Bool[at.Array, "b li"],
    subtask_tokens: at.Int[at.Array, "b ls"],
    subtask_mask: at.Bool[at.Array, "b ls"],
    max_len: int,
) -> tuple[at.Int[at.Array, "b l"], at.Bool[at.Array, "b l"]]:
    # Pack instruction valid tokens first, then append subtask valid tokens into remaining budget.
    out_tokens, out_mask = _pad_or_truncate_prompt(
        jnp.where(instruction_mask, instruction_tokens, 0), instruction_mask, max_len
    )
    bsz = out_tokens.shape[0]
    instr_len = jnp.sum(out_mask, axis=1).astype(jnp.int32)
    subtask_rank = jnp.cumsum(subtask_mask.astype(jnp.int32), axis=1) - 1
    batch_ix = jnp.arange(bsz, dtype=jnp.int32)

    for j in range(subtask_tokens.shape[1]):
        pos = instr_len + subtask_rank[:, j]
        clipped = jnp.clip(pos, 0, max_len - 1)
        valid = jnp.logical_and(subtask_mask[:, j], pos < max_len)

        current_tokens = out_tokens[batch_ix, clipped]
        next_tokens = jnp.where(valid, subtask_tokens[:, j], current_tokens)
        out_tokens = out_tokens.at[batch_ix, clipped].set(next_tokens)

        current_mask = out_mask[batch_ix, clipped]
        next_mask = jnp.where(valid, jnp.ones_like(current_mask, dtype=jnp.bool_), current_mask)
        out_mask = out_mask.at[batch_ix, clipped].set(next_mask)

    return out_tokens, out_mask


def _build_ll_training_observation(
    config: _config.TrainConfig,
    observation: _model.Observation,
    cond_rng: at.KeyArrayLike,
    *,
    max_token_len: int,
) -> _model.Observation:
    mode = config.ll_conditioning_mode
    if mode == "instruction":
        return observation

    if observation.subtask_tokens is None or observation.subtask_mask is None:
        raise ValueError(
            f"ll_conditioning_mode={mode} requires subtask_tokens/subtask_mask in the batch. "
            "Enable pseudo-subtask targets in data config."
        )

    subtask_tokens, subtask_mask = _subtask_prompt_only(observation.subtask_tokens, observation.subtask_mask, max_token_len)

    if mode == "subtask_only":
        return dataclasses.replace(observation, tokenized_prompt=subtask_tokens, tokenized_prompt_mask=subtask_mask)

    if observation.tokenized_prompt is None or observation.tokenized_prompt_mask is None:
        return dataclasses.replace(observation, tokenized_prompt=subtask_tokens, tokenized_prompt_mask=subtask_mask)

    instruction_tokens, instruction_mask = _pad_or_truncate_prompt(
        observation.tokenized_prompt, observation.tokenized_prompt_mask, max_token_len
    )
    if mode == "instruction_plus_subtask":
        merged_tokens, merged_mask = _instruction_plus_subtask_prompt(
            instruction_tokens,
            instruction_mask,
            observation.subtask_tokens,
            observation.subtask_mask,
            max_token_len,
        )
        return dataclasses.replace(observation, tokenized_prompt=merged_tokens, tokenized_prompt_mask=merged_mask)

    if mode == "mixed":
        # Per-example random choice between instruction prompt and subtask-only prompt.
        use_subtask = jax.random.bernoulli(cond_rng, p=0.5, shape=(instruction_tokens.shape[0], 1))
        mixed_tokens = jnp.where(use_subtask, subtask_tokens, instruction_tokens)
        mixed_mask = jnp.where(use_subtask, subtask_mask, instruction_mask)
        return dataclasses.replace(observation, tokenized_prompt=mixed_tokens, tokenized_prompt_mask=mixed_mask)

    raise ValueError(f"Unknown ll_conditioning_mode: {mode}")


def init_logging():
    """Custom logging format for better readability."""
    level_mapping = {"DEBUG": "D", "INFO": "I", "WARNING": "W", "ERROR": "E", "CRITICAL": "C"}

    class CustomFormatter(logging.Formatter):
        def format(self, record):
            record.levelname = level_mapping.get(record.levelname, record.levelname)
            return super().format(record)

    formatter = CustomFormatter(
        fmt="%(asctime)s.%(msecs)03d [%(levelname)s] %(message)-80s (%(process)d:%(filename)s:%(lineno)s)",
        datefmt="%H:%M:%S",
    )

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers[0].setFormatter(formatter)


def init_wandb(config: _config.TrainConfig, *, resuming: bool, log_code: bool = False, enabled: bool = True):
    if not enabled:
        wandb.init(mode="disabled")
        return

    ckpt_dir = config.checkpoint_dir
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory {ckpt_dir} does not exist.")
    if resuming:
        run_id = (ckpt_dir / "wandb_id.txt").read_text().strip()
        wandb.init(id=run_id, resume="must", project=config.project_name)
    else:
        wandb.init(
            name=config.exp_name,
            config=dataclasses.asdict(config),
            project=config.project_name,
        )
        (ckpt_dir / "wandb_id.txt").write_text(wandb.run.id)

    if log_code:
        wandb.run.log_code(epath.Path(__file__).parent.parent)


def _load_weights_and_validate(loader: _weight_loaders.WeightLoader, params_shape: at.Params) -> at.Params:
    """Loads and validates the weights. Returns a loaded subset of the weights."""
    loaded_params = loader.load(params_shape)
    at.check_pytree_equality(expected=params_shape, got=loaded_params, check_shapes=True, check_dtypes=True)

    # Remove jax.ShapeDtypeStruct from the loaded params. This makes sure that only the loaded params are returned.
    return traverse_util.unflatten_dict(
        {k: v for k, v in traverse_util.flatten_dict(loaded_params).items() if not isinstance(v, jax.ShapeDtypeStruct)}
    )


@at.typecheck
def _compute_hl_subtask_loss(
    config: _config.TrainConfig,
    model: _model.BaseModel,
    rng: at.KeyArrayLike,
    observation: _model.Observation,
) -> at.Float[at.Array, ""]:
    """Optional HL pseudo-supervised CE loss. Returns 0 when disabled or targets missing."""
    if not config.enable_hl_subtask_loss:
        return jnp.asarray(0.0, dtype=jnp.float32)
    if (
        observation.tokenized_prompt is None
        or observation.tokenized_prompt_mask is None
        or observation.subtask_tokens is None
        or observation.subtask_mask is None
    ):
        return jnp.asarray(0.0, dtype=jnp.float32)
    if config.hl_loss_weight == 0:
        return jnp.asarray(0.0, dtype=jnp.float32)

    # Optional memory control: compute HL loss on a small slice of the batch.
    if config.hl_loss_subsample_batch is not None:
        hl_batch = min(config.hl_loss_subsample_batch, observation.state.shape[0])
        if hl_batch < observation.state.shape[0]:
            observation = _model.Observation(
                images={k: v[:hl_batch] for k, v in observation.images.items()},
                image_masks={k: v[:hl_batch] for k, v in observation.image_masks.items()},
                state=observation.state[:hl_batch],
                tokenized_prompt=observation.tokenized_prompt[:hl_batch],
                tokenized_prompt_mask=observation.tokenized_prompt_mask[:hl_batch],
                subtask_tokens=observation.subtask_tokens[:hl_batch],
                subtask_mask=observation.subtask_mask[:hl_batch],
                token_ar_mask=(
                    observation.token_ar_mask[:hl_batch] if observation.token_ar_mask is not None else None
                ),
                token_loss_mask=(
                    observation.token_loss_mask[:hl_batch] if observation.token_loss_mask is not None else None
                ),
            )

    decode_len = min(config.hl_max_subtask_len, observation.subtask_tokens.shape[1])
    target_tokens = observation.subtask_tokens[:, :decode_len]
    target_mask = observation.subtask_mask[:, :decode_len]

    hier_policy = _hierarchical_policy.PiHierarchicalPolicy(
        model,
        config=_hierarchical_policy.HierarchicalPolicyConfig(
            action_chunk_horizon=model.action_horizon,
            max_subtask_len=decode_len,
            no_instruction_for_ll=True,
        ),
    )
    logits = hier_policy.subtask_logits(
        rng,
        observation,
        observation.tokenized_prompt,
        observation.tokenized_prompt_mask,
        max_subtask_len=decode_len,
        teacher_forcing_tokens=target_tokens,
        teacher_forcing_mask=target_mask,
    )

    target_tokens = jnp.where(target_mask, target_tokens, 0)
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    token_logp = jnp.take_along_axis(log_probs, target_tokens[..., None], axis=-1)[..., 0]
    nll = -token_logp * target_mask.astype(logits.dtype)
    denom = jnp.clip(jnp.sum(target_mask.astype(logits.dtype)), 1.0)
    return jnp.sum(nll) / denom


@at.typecheck
def init_train_state(
    config: _config.TrainConfig, init_rng: at.KeyArrayLike, mesh: jax.sharding.Mesh, *, resume: bool
) -> tuple[training_utils.TrainState, Any]:
    tx = _optimizer.create_optimizer(config.optimizer, config.lr_schedule, weight_decay_mask=None)

    def init(rng: at.KeyArrayLike, partial_params: at.Params | None = None) -> training_utils.TrainState:
        rng, model_rng = jax.random.split(rng)
        # initialize the model (and its parameters).
        model = config.model.create(model_rng)

        # Merge the partial params into the model.
        if partial_params is not None:
            graphdef, state = nnx.split(model)
            # This will produce an error if the partial params are not a subset of the state.
            state.replace_by_pure_dict(partial_params)
            model = nnx.merge(graphdef, state)

        params = nnx.state(model)
        # Convert frozen params to bfloat16.
        params = nnx_utils.state_map(params, config.freeze_filter, lambda p: p.replace(p.value.astype(jnp.bfloat16)))

        return training_utils.TrainState(
            step=0,
            params=params,
            model_def=nnx.graphdef(model),
            tx=tx,
            opt_state=tx.init(params.filter(config.trainable_filter)),
            ema_decay=config.ema_decay,
            ema_params=None if config.ema_decay is None else params,
        )

    train_state_shape = jax.eval_shape(init, init_rng)
    state_sharding = sharding.fsdp_sharding(train_state_shape, mesh, log=True)

    if resume:
        return train_state_shape, state_sharding

    partial_params = _load_weights_and_validate(config.weight_loader, train_state_shape.params.to_pure_dict())
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    # Initialize the train state and mix in the partial params.
    train_state = jax.jit(
        init,
        donate_argnums=(1,),  # donate the partial params buffer.
        in_shardings=replicated_sharding,
        out_shardings=state_sharding,
    )(init_rng, partial_params)

    return train_state, state_sharding


@at.typecheck
def train_step(
    config: _config.TrainConfig,
    rng: at.KeyArrayLike,
    state: training_utils.TrainState,
    batch: tuple[_model.Observation, _model.Actions],
) -> tuple[training_utils.TrainState, dict[str, at.Array]]:
    model = nnx.merge(state.model_def, state.params)
    model.train()

    @at.typecheck
    def ll_loss_fn(
        model: _model.BaseModel, ll_rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions
    ) -> at.Float[at.Array, ""]:
        chunked_loss = model.compute_loss(ll_rng, observation, actions, train=True)
        return jnp.mean(chunked_loss)

    @at.typecheck
    def hl_loss_fn(
        model: _model.BaseModel, hl_rng: at.KeyArrayLike, observation: _model.Observation
    ) -> at.Float[at.Array, ""]:
        return _compute_hl_subtask_loss(config, model, hl_rng, observation)

    train_rng = jax.random.fold_in(rng, state.step)
    observation, actions = batch
    ll_rng, hl_rng, ll_cond_rng = jax.random.split(train_rng, 3)
    ll_observation = _build_ll_training_observation(
        config,
        observation,
        ll_cond_rng,
        max_token_len=model.max_token_len,
    )

    # Filter out frozen params.
    diff_state = nnx.DiffState(0, config.trainable_filter)
    ll_loss, ll_grads = nnx.value_and_grad(ll_loss_fn, argnums=diff_state)(model, ll_rng, ll_observation, actions)

    hl_loss = jnp.asarray(0.0, dtype=ll_loss.dtype)
    if config.enable_hl_subtask_loss and config.hl_loss_weight > 0:
        hl_loss, hl_grads = nnx.value_and_grad(hl_loss_fn, argnums=diff_state)(model, hl_rng, observation)
        grads = jax.tree.map(lambda g_ll, g_hl: g_ll + config.hl_loss_weight * g_hl, ll_grads, hl_grads)
    else:
        grads = ll_grads
    loss = ll_loss + config.hl_loss_weight * hl_loss

    params = state.params.filter(config.trainable_filter)
    updates, new_opt_state = state.tx.update(grads, state.opt_state, params)
    new_params = optax.apply_updates(params, updates)

    # Update the model in place and return the new full state.
    nnx.update(model, new_params)
    new_params = nnx.state(model)

    new_state = dataclasses.replace(state, step=state.step + 1, params=new_params, opt_state=new_opt_state)
    if state.ema_decay is not None:
        new_state = dataclasses.replace(
            new_state,
            ema_params=jax.tree.map(
                lambda old, new: state.ema_decay * old + (1 - state.ema_decay) * new, state.ema_params, new_params
            ),
        )

    # Filter out params that aren't kernels.
    kernel_params = nnx.state(
        model,
        nnx.All(
            nnx.Param,
            nnx.Not(nnx_utils.PathRegex(".*/(bias|scale|pos_embedding|input_embedding)")),
            lambda _, x: x.value.ndim > 1,
        ),
    )
    info = {
        "loss": loss,
        "ll_loss": ll_loss,
        "hl_loss": hl_loss,
        "grad_norm": optax.global_norm(grads),
        "param_norm": optax.global_norm(kernel_params),
    }
    return new_state, info


def main(config: _config.TrainConfig):
    init_logging()
    logging.info(f"Running on: {platform.node()}")

    if config.batch_size % jax.device_count() != 0:
        raise ValueError(
            f"Batch size {config.batch_size} must be divisible by the number of devices {jax.device_count()}."
        )

    jax.config.update("jax_compilation_cache_dir", str(epath.Path("~/.cache/jax").expanduser()))

    rng = jax.random.key(config.seed)
    train_rng, init_rng = jax.random.split(rng)

    mesh = sharding.make_mesh(config.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    checkpoint_manager, resuming = _checkpoints.initialize_checkpoint_dir(
        config.checkpoint_dir,
        keep_period=config.keep_period,
        overwrite=config.overwrite,
        resume=config.resume,
    )
    init_wandb(config, resuming=resuming, enabled=config.wandb_enabled)

    data_loader = _data_loader.create_data_loader(
        config,
        sharding=data_sharding,
        shuffle=True,
    )
    data_iter = iter(data_loader)
    batch = next(data_iter)
    logging.info(f"Initialized data loader:\n{training_utils.array_tree_to_info(batch)}")

    # Log images from first batch to sanity check.
    images_to_log = [
        wandb.Image(np.concatenate([np.array(img[i]) for img in batch[0].images.values()], axis=1))
        for i in range(min(5, len(next(iter(batch[0].images.values())))))
    ]
    wandb.log({"camera_views": images_to_log}, step=0)

    train_state, train_state_sharding = init_train_state(config, init_rng, mesh, resume=resuming)
    jax.block_until_ready(train_state)
    logging.info(f"Initialized train state:\n{training_utils.array_tree_to_info(train_state.params)}")

    if resuming:
        train_state = _checkpoints.restore_state(checkpoint_manager, train_state, data_loader)

    ptrain_step = jax.jit(
        functools.partial(train_step, config),
        in_shardings=(replicated_sharding, train_state_sharding, data_sharding),
        out_shardings=(train_state_sharding, replicated_sharding),
        # Donate state and batch buffers to reduce peak memory across steps.
        donate_argnums=(1, 2),
    )

    start_step = int(train_state.step)
    pbar = tqdm.tqdm(
        range(start_step, config.num_train_steps),
        initial=start_step,
        total=config.num_train_steps,
        dynamic_ncols=True,
    )

    infos = []
    for step in pbar:
        with sharding.set_mesh(mesh):
            train_state, info = ptrain_step(train_rng, train_state, batch)
        # Ensure previous step compute is finished before moving the next batch to device.
        # This avoids transient overlap peaks that can OOM on single-GPU runs.
        jax.block_until_ready(info["loss"])
        infos.append(info)
        if step % config.log_interval == 0:
            stacked_infos = common_utils.stack_forest(infos)
            reduced_info = jax.device_get(jax.tree.map(jnp.mean, stacked_infos))
            reduced_info = {k: _coerce_metric_value(v) for k, v in reduced_info.items()}
            info_str = ", ".join(
                f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in reduced_info.items()
            )
            pbar.write(f"Step {step}: {info_str}")
            wandb.log({k: v for k, v in reduced_info.items() if isinstance(v, float)}, step=step)
            infos = []
        batch = next(data_iter)

        if (step % config.save_interval == 0 and step > start_step) or step == config.num_train_steps - 1:
            _checkpoints.save_state(checkpoint_manager, train_state, data_loader, step)

    logging.info("Waiting for checkpoint manager to finish")
    checkpoint_manager.wait_until_finished()


if __name__ == "__main__":
    main(_config.cli())
