from collections.abc import Callable
import dataclasses
import time
from typing import Any, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import base_policy as _base_policy

from openpi.models import gemma as _gemma
from openpi.models import model as _model
from openpi.models import pi0 as _pi0
from openpi.models import tokenizer as _tokenizer
from openpi import transforms as _transforms
from openpi.shared import array_typing as at


@dataclasses.dataclass(frozen=True)
class HierarchicalPolicyConfig:
    """Configuration for hierarchical policy inference scaffolding."""

    # Number of low-level actions to execute from each predicted chunk.
    action_chunk_horizon: int
    # Re-plan high-level subtask every K action chunks.
    hl_replan_interval_chunks: int = 1
    # Maximum number of subtask tokens to generate.
    max_subtask_len: int = 16
    # Enforces paper-level constraint: LL conditioned on obs + subtask only.
    no_instruction_for_ll: bool = True
    # Tokenizer / vocab handling knobs.
    vocab_size: int = _gemma.PALIGEMMA_VOCAB_SIZE
    bos_token_id: int = 2
    eos_token_id: int = 1

    def __post_init__(self):
        if self.action_chunk_horizon <= 0:
            raise ValueError(f"action_chunk_horizon must be > 0, got {self.action_chunk_horizon}.")
        if self.hl_replan_interval_chunks <= 0:
            raise ValueError(
                f"hl_replan_interval_chunks must be > 0, got {self.hl_replan_interval_chunks}."
            )
        if self.max_subtask_len <= 0:
            raise ValueError(f"max_subtask_len must be > 0, got {self.max_subtask_len}.")
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be > 0, got {self.vocab_size}.")


@dataclasses.dataclass(frozen=True)
class SubtaskPrediction:
    tokens: at.Int[at.Array, "b l"]
    mask: at.Bool[at.Array, "b l"]
    logits: at.Float[at.Array, "b l v"]


@dataclasses.dataclass(frozen=True)
class RolloutResult:
    # Concatenated executed actions over all chunks: [B, num_chunks * H, action_dim].
    actions: at.Float[at.Array, "b t ad"]
    # Subtask currently used for each chunk.
    chunk_subtasks: list[SubtaskPrediction]


@runtime_checkable
class _ActionModel(Protocol):
    action_dim: int
    action_horizon: int
    max_token_len: int

    def sample_actions(self, rng: at.KeyArrayLike, observation: _model.Observation, **kwargs) -> _model.Actions: ...


_SubtaskLogitsFn = Callable[
    [
        at.KeyArrayLike,
        _model.Observation,
        at.Int[at.Array, "b l"],
        at.Bool[at.Array, "b l"],
        int,
        at.Int[at.Array, "b l"] | None,
        at.Bool[at.Array, "b l"] | None,
    ],
    at.Float[at.Array, "b l v"],
]


class PiHierarchicalPolicy:
    """Hierarchical policy scaffolding for pi0.5/pi0-style JAX models.

    Paper-level behavior:
      1) HL predicts subtask text tokens l_hat ~ pi(l_hat | o_t, instruction)
      2) LL predicts action chunk a_{t:t+H} ~ pi(a_{t:t+H} | o_t, l_hat)

    Notes:
    - openpi pi0/pi0.5 has no dedicated subtask decoder head in the released code.
      We therefore reuse existing language model modules for a minimal HL text path.
    - LL can be hard-constrained to ignore the instruction text via `no_instruction_for_ll`.
    """

    def __init__(
        self,
        model: _ActionModel,
        *,
        config: HierarchicalPolicyConfig,
        sample_kwargs: dict[str, Any] | None = None,
        subtask_logits_fn: _SubtaskLogitsFn | None = None,
    ):
        self._model = model
        self._config = config
        self._sample_kwargs = sample_kwargs or {}
        self._subtask_logits_fn = subtask_logits_fn

        if self._config.action_chunk_horizon > self._model.action_horizon:
            raise ValueError(
                "action_chunk_horizon cannot exceed model.action_horizon: "
                f"{self._config.action_chunk_horizon} > {self._model.action_horizon}."
            )

    @property
    def config(self) -> HierarchicalPolicyConfig:
        return self._config

    def subtask_logits(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        instruction_tokens: at.Int[at.Array, "b l"],
        instruction_mask: at.Bool[at.Array, "b l"],
        *,
        max_subtask_len: int | None = None,
        teacher_forcing_tokens: at.Int[at.Array, "b l"] | None = None,
        teacher_forcing_mask: at.Bool[at.Array, "b l"] | None = None,
    ) -> at.Float[at.Array, "b l v"]:
        """Returns HL token logits for subtask generation (training-friendly API)."""
        decode_len = max_subtask_len or self._config.max_subtask_len
        if decode_len <= 0:
            raise ValueError(f"decode_len must be > 0, got {decode_len}.")

        if self._subtask_logits_fn is not None:
            return self._subtask_logits_fn(
                rng,
                observation,
                instruction_tokens,
                instruction_mask,
                decode_len,
                teacher_forcing_tokens,
                teacher_forcing_mask,
            )

        _, _, logits = self._decode_subtask_tokens_pi0(
            rng,
            observation,
            instruction_tokens,
            instruction_mask,
            max_subtask_len=decode_len,
            teacher_forcing_tokens=teacher_forcing_tokens,
            teacher_forcing_mask=teacher_forcing_mask,
            temperature=0.0,
        )
        return logits

    def predict_subtask(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        instruction_tokens: at.Int[at.Array, "b l"],
        instruction_mask: at.Bool[at.Array, "b l"],
        *,
        max_subtask_len: int | None = None,
        temperature: float = 0.0,
    ) -> SubtaskPrediction:
        """Predicts subtask tokens from observation + instruction."""
        decode_len = max_subtask_len or self._config.max_subtask_len
        if decode_len <= 0:
            raise ValueError(f"decode_len must be > 0, got {decode_len}.")

        if self._subtask_logits_fn is not None:
            logits = self._subtask_logits_fn(
                rng,
                observation,
                instruction_tokens,
                instruction_mask,
                decode_len,
                None,
                None,
            )
            if temperature > 0:
                # If a custom logits function is used, we sample each position independently.
                # For autoregressive HL decoding, use the default pi0 HL path.
                token_rngs = jax.random.split(rng, decode_len)
                tokens = jnp.stack(
                    [
                        jax.random.categorical(r, logits[:, i, :] / temperature, axis=-1).astype(jnp.int32)
                        for i, r in enumerate(token_rngs)
                    ],
                    axis=1,
                )
            else:
                tokens = jnp.argmax(logits, axis=-1).astype(jnp.int32)
            finished = jnp.cumsum(tokens == self._config.eos_token_id, axis=1) > 0
            mask = jnp.logical_not(jnp.pad(finished[:, :-1], ((0, 0), (1, 0))))
            return SubtaskPrediction(tokens=tokens, mask=mask, logits=logits)

        tokens, mask, logits = self._decode_subtask_tokens_pi0(
            rng,
            observation,
            instruction_tokens,
            instruction_mask,
            max_subtask_len=decode_len,
            temperature=temperature,
        )
        return SubtaskPrediction(tokens=tokens, mask=mask, logits=logits)

    def predict_action_chunk(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        subtask_tokens: at.Int[at.Array, "b l"],
        subtask_mask: at.Bool[at.Array, "b l"],
        *,
        action_chunk_horizon: int | None = None,
    ) -> _model.Actions:
        """Predicts a LL action chunk conditioned on obs + subtask tokens."""
        chunk_horizon = action_chunk_horizon or self._config.action_chunk_horizon
        if chunk_horizon <= 0:
            raise ValueError(f"chunk_horizon must be > 0, got {chunk_horizon}.")
        if chunk_horizon > self._model.action_horizon:
            raise ValueError(
                "chunk_horizon cannot exceed model.action_horizon: "
                f"{chunk_horizon} > {self._model.action_horizon}."
            )

        ll_prompt, ll_prompt_mask = self._build_ll_prompt(observation, subtask_tokens, subtask_mask)
        ll_observation = dataclasses.replace(
            observation,
            tokenized_prompt=ll_prompt,
            tokenized_prompt_mask=ll_prompt_mask,
        )
        actions = self._model.sample_actions(rng, ll_observation, **self._sample_kwargs)
        return actions[:, :chunk_horizon, :]

    def _build_ll_prompt(
        self,
        observation: _model.Observation,
        subtask_tokens: at.Int[at.Array, "b l"],
        subtask_mask: at.Bool[at.Array, "b l"],
    ) -> tuple[at.Int[at.Array, "b l"], at.Bool[at.Array, "b l"]]:
        if self._config.no_instruction_for_ll:
            return subtask_tokens, subtask_mask

        # Paper-level behavior conditions LL on subtask, not instruction.
        # For compatibility with open-source defaults, we optionally allow retaining the
        # original instruction by concatenating [instruction || subtask].
        if observation.tokenized_prompt is None or observation.tokenized_prompt_mask is None:
            return subtask_tokens, subtask_mask

        ll_tokens = jnp.concatenate([observation.tokenized_prompt, subtask_tokens], axis=1)
        ll_mask = jnp.concatenate([observation.tokenized_prompt_mask, subtask_mask], axis=1)
        ll_tokens = ll_tokens[:, : self._model.max_token_len]
        ll_mask = ll_mask[:, : self._model.max_token_len]
        return ll_tokens, ll_mask

    def _decode_subtask_tokens_pi0(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        instruction_tokens: at.Int[at.Array, "b l"],
        instruction_mask: at.Bool[at.Array, "b l"],
        *,
        max_subtask_len: int,
        teacher_forcing_tokens: at.Int[at.Array, "b l"] | None = None,
        teacher_forcing_mask: at.Bool[at.Array, "b l"] | None = None,
        temperature: float = 0.0,
    ) -> tuple[at.Int[at.Array, "b l"], at.Bool[at.Array, "b l"], at.Float[at.Array, "b l v"]]:
        if not isinstance(self._model, _pi0.Pi0):
            raise TypeError(
                "Default HL decoder path requires a Pi0 model. "
                "Provide `subtask_logits_fn` for non-Pi0 models."
            )
        if teacher_forcing_tokens is not None and teacher_forcing_tokens.shape[1] < max_subtask_len:
            raise ValueError(
                "teacher_forcing_tokens must have length >= max_subtask_len, got "
                f"{teacher_forcing_tokens.shape[1]} < {max_subtask_len}."
            )
        if teacher_forcing_mask is not None and teacher_forcing_mask.shape[1] < max_subtask_len:
            raise ValueError(
                "teacher_forcing_mask must have length >= max_subtask_len, got "
                f"{teacher_forcing_mask.shape[1]} < {max_subtask_len}."
            )

        obs_with_instruction = dataclasses.replace(
            observation,
            tokenized_prompt=instruction_tokens,
            tokenized_prompt_mask=instruction_mask,
        )

        prefix_tokens, prefix_mask, prefix_ar_mask = self._model.embed_prefix(obs_with_instruction)
        prefix_attn_mask = _pi0.make_attn_mask(prefix_mask, prefix_ar_mask)
        prefix_positions = jnp.cumsum(prefix_mask, axis=1) - 1
        (prefix_out, _), kv_cache = self._model.PaliGemma.llm(
            [prefix_tokens, None],
            mask=prefix_attn_mask,
            positions=prefix_positions,
        )

        batch_size = instruction_tokens.shape[0]
        prefix_len = jnp.sum(prefix_mask, axis=-1).astype(jnp.int32)
        # Causal LM shift:
        # - First subtask token is predicted from the last prefix token representation.
        # - Subsequent tokens are predicted after feeding previously generated/teacher-forced tokens.
        last_prefix_idx = jnp.clip(prefix_len - 1, 0, prefix_out.shape[1] - 1)
        last_prefix_hidden = jnp.take_along_axis(prefix_out, last_prefix_idx[:, None, None], axis=1)
        step_logits = self._model.PaliGemma.llm(last_prefix_hidden, method="decode")[:, 0, :]

        logits_steps = []
        out_tokens = []
        out_masks = []
        finished = jnp.zeros((batch_size,), dtype=jnp.bool_)

        for step in range(max_subtask_len):
            logits_steps.append(step_logits)

            if teacher_forcing_tokens is not None:
                next_token = teacher_forcing_tokens[:, step]
            elif temperature > 0:
                rng, step_rng = jax.random.split(rng)
                next_token = jax.random.categorical(step_rng, step_logits / temperature, axis=-1).astype(jnp.int32)
            else:
                next_token = jnp.argmax(step_logits, axis=-1).astype(jnp.int32)

            step_mask = jnp.logical_not(finished)
            if teacher_forcing_mask is not None:
                step_mask = jnp.logical_and(step_mask, teacher_forcing_mask[:, step])
            out_masks.append(step_mask)
            out_tokens.append(jnp.where(step_mask, next_token, 0))
            finished = jnp.logical_or(finished, next_token == self._config.eos_token_id)

            if step == max_subtask_len - 1:
                continue

            context_token = next_token
            if teacher_forcing_tokens is not None:
                context_token = teacher_forcing_tokens[:, step]
                if teacher_forcing_mask is not None:
                    context_token = jnp.where(teacher_forcing_mask[:, step], context_token, 0)

            token_embedding = self._model.PaliGemma.llm(context_token[:, None], method="embed")
            # Autoregressive HL decoding with KV cache:
            # at step s, we feed generated token s and predict token s+1.
            # keys are [prefix tokens, generated tokens up to s], and query len is 1.
            generated_history_mask = jnp.ones((batch_size, step + 1), dtype=jnp.bool_)
            full_attn_mask = jnp.concatenate([prefix_mask, generated_history_mask], axis=-1)[:, None, :]
            positions = (prefix_len[:, None] + step).astype(jnp.int32)

            # Run HL decoding on expert 0 (language expert). For pi0.5, expert 1 uses adaRMS-only norms
            # and expects adarms_cond != None; using expert 0 here avoids parameter-path mismatch.
            (suffix_out, _), kv_cache = self._model.PaliGemma.llm(
                [token_embedding, None],
                mask=full_attn_mask,
                positions=positions,
                kv_cache=kv_cache,
                # HL text decoding uses language expert only; no adaRMS conditioning.
                adarms_cond=[None, None],
            )

            step_logits = self._model.PaliGemma.llm(suffix_out[:, -1:, :], method="decode")[:, 0, :]

        return (
            jnp.stack(out_tokens, axis=1),
            jnp.stack(out_masks, axis=1),
            jnp.stack(logits_steps, axis=1),
        )


class HierarchicalInferencePolicy(_base_policy.BasePolicy):
    """Policy adapter that exposes baseline-like `infer` plus subtask outputs."""

    def __init__(
        self,
        model: _ActionModel,
        *,
        config: HierarchicalPolicyConfig,
        rng: at.KeyArrayLike | None = None,
        transforms: tuple[_transforms.DataTransformFn, ...] = (),
        output_transforms: tuple[_transforms.DataTransformFn, ...] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        subtask_logits_fn: _SubtaskLogitsFn | None = None,
        subtask_tokenizer: _tokenizer.PaligemmaTokenizer | None = None,
    ):
        self._hier_policy = PiHierarchicalPolicy(
            model,
            config=config,
            sample_kwargs=sample_kwargs,
            subtask_logits_fn=subtask_logits_fn,
        )
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._rng = rng or jax.random.key(0)
        self._metadata = metadata or {}
        self._subtask_tokenizer = subtask_tokenizer

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata

    @property
    def hierarchical_policy(self) -> PiHierarchicalPolicy:
        return self._hier_policy

    def prepare_observation(self, obs: dict) -> tuple[_model.Observation, dict]:
        """Applies policy input transforms and returns batched model observation."""
        inputs = jax.tree.map(lambda x: x, obs)
        inputs = self._input_transform(inputs)
        inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
        return _model.Observation.from_dict(inputs), inputs

    def infer(self, obs: dict) -> dict:
        observation, inputs = self.prepare_observation(obs)
        if observation.tokenized_prompt is None or observation.tokenized_prompt_mask is None:
            raise ValueError("Hierarchical inference requires tokenized prompt fields in transformed observation.")

        self._rng, hl_rng = jax.random.split(self._rng)
        hl_start = time.monotonic()
        subtask = self._hier_policy.predict_subtask(
            hl_rng,
            observation,
            observation.tokenized_prompt,
            observation.tokenized_prompt_mask,
        )
        hl_time = time.monotonic() - hl_start

        self._rng, ll_rng = jax.random.split(self._rng)
        ll_start = time.monotonic()
        actions = self._hier_policy.predict_action_chunk(ll_rng, observation, subtask.tokens, subtask.mask)
        ll_time = time.monotonic() - ll_start

        outputs = {
            "state": np.asarray(inputs["state"][0, ...]),
            "actions": np.asarray(actions[0, ...]),
        }
        outputs = self._output_transform(outputs)

        subtask_tokens = np.asarray(subtask.tokens[0, ...])
        subtask_mask = np.asarray(subtask.mask[0, ...])
        outputs["subtask_tokens"] = subtask_tokens
        outputs["subtask_mask"] = subtask_mask
        outputs["subtask_text"] = self._decode_subtask_tokens(subtask_tokens, subtask_mask)
        outputs["policy_timing"] = {
            "infer_ms": (hl_time + ll_time) * 1000,
            "hl_ms": hl_time * 1000,
            "ll_ms": ll_time * 1000,
        }
        return outputs

    def _decode_subtask_tokens(self, tokens: np.ndarray, mask: np.ndarray) -> str:
        if self._subtask_tokenizer is not None:
            return self._subtask_tokenizer.decode(tokens, mask=mask)
        visible = tokens[mask.astype(bool)].tolist()
        return " ".join(str(t) for t in visible)


class HierarchicalPolicyRunner:
    """Runtime scheduler: HL low-frequency, LL high-frequency."""

    def __init__(self, policy: PiHierarchicalPolicy):
        self._policy = policy

    def run_rollout(
        self,
        rng: at.KeyArrayLike,
        *,
        observation: _model.Observation,
        instruction_tokens: at.Int[at.Array, "b l"],
        instruction_mask: at.Bool[at.Array, "b l"],
        num_chunks: int,
        hl_replan_interval_chunks: int | None = None,
        should_replan_fn: Callable[[int, _model.Observation], bool] | None = None,
        step_fn: Callable[[int, _model.Observation, at.Float[at.Array, "b ad"]], _model.Observation] | None = None,
    ) -> RolloutResult:
        if num_chunks <= 0:
            raise ValueError(f"num_chunks must be > 0, got {num_chunks}.")

        replan_every = hl_replan_interval_chunks or self._policy.config.hl_replan_interval_chunks
        if replan_every <= 0:
            raise ValueError(f"replan_every must be > 0, got {replan_every}.")

        chunk_actions = []
        chunk_subtasks = []
        current_subtask: SubtaskPrediction | None = None
        obs = observation
        global_step = 0

        for chunk_idx in range(num_chunks):
            needs_replan = chunk_idx == 0 or (chunk_idx % replan_every == 0)
            if should_replan_fn is not None and should_replan_fn(chunk_idx, obs):
                needs_replan = True

            if needs_replan:
                rng, hl_rng = jax.random.split(rng)
                current_subtask = self._policy.predict_subtask(
                    hl_rng,
                    obs,
                    instruction_tokens,
                    instruction_mask,
                )

            if current_subtask is None:
                raise RuntimeError("Internal error: subtask is not initialized.")

            rng, ll_rng = jax.random.split(rng)
            action_chunk = self._policy.predict_action_chunk(
                ll_rng,
                obs,
                current_subtask.tokens,
                current_subtask.mask,
            )
            chunk_actions.append(action_chunk)
            chunk_subtasks.append(current_subtask)

            if step_fn is not None:
                for t in range(action_chunk.shape[1]):
                    obs = step_fn(global_step, obs, action_chunk[:, t, :])
                    global_step += 1

        return RolloutResult(actions=jnp.concatenate(chunk_actions, axis=1), chunk_subtasks=chunk_subtasks)
