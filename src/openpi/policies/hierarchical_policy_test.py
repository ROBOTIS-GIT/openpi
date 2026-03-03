import jax
import jax.numpy as jnp

from openpi.models import model as _model
from openpi.policies import hierarchical_policy as _hierarchical_policy


class _PromptSensitiveActionModel:
    action_dim = 3
    action_horizon = 8
    max_token_len = 32

    def sample_actions(self, rng, observation: _model.Observation, **kwargs):
        del rng, kwargs
        prompt_sum = jnp.sum(observation.tokenized_prompt.astype(jnp.float32), axis=-1, keepdims=True)
        base = observation.state[:, : self.action_dim] + prompt_sum
        return jnp.repeat(base[:, None, :], self.action_horizon, axis=1)


def _fake_subtask_logits(
    rng,
    observation: _model.Observation,
    instruction_tokens,
    instruction_mask,
    max_subtask_len: int,
    teacher_forcing_tokens,
    teacher_forcing_mask,
):
    del rng, observation, teacher_forcing_tokens, teacher_forcing_mask
    vocab_size = 32
    batch_size = instruction_tokens.shape[0]
    base = jnp.sum(instruction_tokens * instruction_mask.astype(instruction_tokens.dtype), axis=-1)
    step_ids = jnp.arange(max_subtask_len, dtype=instruction_tokens.dtype)[None, :]
    token_ids = (base[:, None] + step_ids) % vocab_size
    logits = jnp.full((batch_size, max_subtask_len, vocab_size), -1e3, dtype=jnp.float32)
    batch_idx = jnp.arange(batch_size)[:, None]
    time_idx = jnp.arange(max_subtask_len)[None, :]
    return logits.at[batch_idx, time_idx, token_ids.astype(jnp.int32)].set(1e3)


def _make_observation(prompt_tokens: jax.Array) -> _model.Observation:
    batch_size = prompt_tokens.shape[0]
    images = {"base_0_rgb": jnp.zeros((batch_size, 4, 4, 3), dtype=jnp.float32)}
    image_masks = {"base_0_rgb": jnp.ones((batch_size,), dtype=jnp.bool_)}
    return _model.Observation(
        images=images,
        image_masks=image_masks,
        state=jnp.ones((batch_size, 3), dtype=jnp.float32),
        tokenized_prompt=prompt_tokens,
        tokenized_prompt_mask=jnp.ones(prompt_tokens.shape, dtype=jnp.bool_),
    )


def test_hierarchical_shapes():
    model = _PromptSensitiveActionModel()
    policy = _hierarchical_policy.PiHierarchicalPolicy(
        model,
        config=_hierarchical_policy.HierarchicalPolicyConfig(
            action_chunk_horizon=4,
            hl_replan_interval_chunks=2,
            max_subtask_len=6,
            no_instruction_for_ll=True,
            vocab_size=32,
        ),
        subtask_logits_fn=_fake_subtask_logits,
    )

    rng = jax.random.key(0)
    batch_size = 2
    instruction_tokens = jnp.arange(batch_size * 10, dtype=jnp.int32).reshape(batch_size, 10)
    instruction_mask = jnp.ones((batch_size, 10), dtype=jnp.bool_)
    observation = _make_observation(instruction_tokens)

    subtask = policy.predict_subtask(rng, observation, instruction_tokens, instruction_mask)
    assert subtask.tokens.shape == (batch_size, 6)
    assert subtask.mask.shape == (batch_size, 6)
    assert subtask.logits.shape == (batch_size, 6, 32)

    actions = policy.predict_action_chunk(rng, observation, subtask.tokens, subtask.mask)
    assert actions.shape == (batch_size, 4, model.action_dim)


def test_no_instruction_leak_for_ll_actions():
    model = _PromptSensitiveActionModel()
    policy = _hierarchical_policy.PiHierarchicalPolicy(
        model,
        config=_hierarchical_policy.HierarchicalPolicyConfig(
            action_chunk_horizon=4,
            hl_replan_interval_chunks=2,
            max_subtask_len=6,
            no_instruction_for_ll=True,
            vocab_size=32,
        ),
        subtask_logits_fn=_fake_subtask_logits,
    )

    rng = jax.random.key(42)
    subtask_tokens = jnp.array([[11, 12, 13, 1, 0, 0], [11, 12, 13, 1, 0, 0]], dtype=jnp.int32)
    subtask_mask = jnp.array(
        [[True, True, True, True, False, False], [True, True, True, True, False, False]],
        dtype=jnp.bool_,
    )

    obs_a = _make_observation(jnp.array([[1, 2, 3, 4, 5, 0], [6, 7, 8, 9, 10, 0]], dtype=jnp.int32))
    obs_b = _make_observation(jnp.array([[97, 98, 99, 100, 101, 0], [102, 103, 104, 105, 106, 0]], dtype=jnp.int32))

    actions_a = policy.predict_action_chunk(rng, obs_a, subtask_tokens, subtask_mask)
    actions_b = policy.predict_action_chunk(rng, obs_b, subtask_tokens, subtask_mask)

    assert jnp.allclose(actions_a, actions_b)


def test_runner_replans_at_chunk_interval():
    model = _PromptSensitiveActionModel()
    policy = _hierarchical_policy.PiHierarchicalPolicy(
        model,
        config=_hierarchical_policy.HierarchicalPolicyConfig(
            action_chunk_horizon=2,
            hl_replan_interval_chunks=2,
            max_subtask_len=4,
            no_instruction_for_ll=True,
            vocab_size=32,
        ),
        subtask_logits_fn=_fake_subtask_logits,
    )
    runner = _hierarchical_policy.HierarchicalPolicyRunner(policy)

    rng = jax.random.key(7)
    instruction_tokens = jnp.array([[3, 4, 5, 0]], dtype=jnp.int32)
    instruction_mask = jnp.array([[True, True, True, False]])
    observation = _make_observation(instruction_tokens)

    rollout = runner.run_rollout(
        rng,
        observation=observation,
        instruction_tokens=instruction_tokens,
        instruction_mask=instruction_mask,
        num_chunks=5,
    )
    assert rollout.actions.shape == (1, 10, model.action_dim)
    assert len(rollout.chunk_subtasks) == 5
    assert rollout.chunk_subtasks[0] is rollout.chunk_subtasks[1]
    assert rollout.chunk_subtasks[1] is not rollout.chunk_subtasks[2]
    assert rollout.chunk_subtasks[2] is rollout.chunk_subtasks[3]
    assert rollout.chunk_subtasks[3] is not rollout.chunk_subtasks[4]


def test_hierarchical_adapter_output_schema():
    model = _PromptSensitiveActionModel()
    adapter = _hierarchical_policy.HierarchicalInferencePolicy(
        model,
        config=_hierarchical_policy.HierarchicalPolicyConfig(
            action_chunk_horizon=4,
            hl_replan_interval_chunks=2,
            max_subtask_len=6,
            no_instruction_for_ll=True,
            vocab_size=32,
        ),
        subtask_logits_fn=_fake_subtask_logits,
    )
    obs = {
        "image": {"base_0_rgb": jnp.zeros((4, 4, 3), dtype=jnp.float32)},
        "image_mask": {"base_0_rgb": jnp.bool_(True)},
        "state": jnp.ones((3,), dtype=jnp.float32),
        "tokenized_prompt": jnp.array([1, 2, 3, 4, 0, 0], dtype=jnp.int32),
        "tokenized_prompt_mask": jnp.array([True, True, True, True, False, False], dtype=jnp.bool_),
    }
    out = adapter.infer(obs)
    assert set(("actions", "subtask_tokens", "subtask_text", "policy_timing")).issubset(out.keys())
    assert out["actions"].shape == (4, model.action_dim)
    assert out["subtask_tokens"].shape == (6,)
    assert isinstance(out["subtask_text"], str)
