import csv
import dataclasses
import json
import pathlib
import time
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
import tyro

from openpi.models import model as _model
from openpi.policies import policy_config as _policy_config
from openpi.policies import subtask_eval as _subtask_eval
from openpi.training import config as _config
from openpi.training import data_loader as _data_loader
import openpi.transforms as _transforms


@dataclasses.dataclass
class Args:
    config_name: str = "pi05_libero"
    checkpoint_dir: str = "gs://openpi-assets/checkpoints/pi05_libero"
    num_samples: int = 512

    output_dir: str = "eval/hierarchical_offline"
    # Hierarchical defaults.
    h: int | None = None
    k: int = 4
    max_subtask_len: int = 16
    no_instruction_for_ll: bool = True
    default_prompt: str | None = None
    max_pseudo_subtasks: int = 4

    # No-instruction-leak check config.
    leak_check_samples: int = 64
    leak_tol: float = 1e-6

    # Progress reporting.
    progress_every: int = 8
    progress_path: str | None = None

    # Sample selection strategy.
    sample_strategy: Literal["sequential", "random"] = "sequential"
    sample_seed: int = 0
    # Number of samples to evaluate per inference batch.
    batch_size: int = 1


def _to_prompt_str(prompt: Any) -> str:
    if isinstance(prompt, bytes):
        return prompt.decode("utf-8")
    if isinstance(prompt, np.ndarray):
        return _to_prompt_str(prompt.item())
    return str(prompt)


def _extract_episode_id(sample: dict, fallback: int) -> str:
    for key in ("episode_index", "episode_id", "episode_idx"):
        if key in sample:
            value = sample[key]
            if isinstance(value, np.ndarray):
                value = value.item()
            return str(value)
    return f"sample_{fallback}"


def _safe_input_copy(x: Any) -> Any:
    if isinstance(x, np.ndarray):
        return np.array(x)
    return x


def _save_csv(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({k for row in rows for k in row})
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _append_jsonl(path: pathlib.Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row))
        f.write("\n")


def _build_sample_indices(
    dataset_len: int,
    num_samples: int,
    *,
    strategy: Literal["sequential", "random"],
    seed: int,
) -> np.ndarray:
    max_items = min(num_samples, dataset_len)
    if max_items <= 0:
        return np.asarray([], dtype=np.int64)
    if strategy == "sequential":
        return np.arange(max_items, dtype=np.int64)
    if strategy == "random":
        rng = np.random.default_rng(seed)
        return rng.choice(dataset_len, size=max_items, replace=False).astype(np.int64)
    raise ValueError(f"Unknown sample strategy: {strategy}")


def _stack_transformed_batch(items: list[dict[str, Any]]) -> dict[str, Any]:
    if not items:
        raise ValueError("Cannot stack an empty batch.")
    return jax.tree.map(lambda *xs: np.stack([np.asarray(x) for x in xs], axis=0), *items)


def _supports_batched_baseline(policy: Any) -> bool:
    required = ("_input_transform", "_output_transform", "_sample_actions", "_sample_kwargs")
    return all(hasattr(policy, name) for name in required) and not getattr(policy, "_is_pytorch_model", False)


def _supports_batched_hierarchical(policy: Any) -> bool:
    required = ("_input_transform", "_output_transform", "_hier_policy", "_decode_subtask_tokens")
    return all(hasattr(policy, name) for name in required)


def _infer_baseline_batch(policy: Any, obs_batch: list[dict[str, Any]]) -> np.ndarray:
    if len(obs_batch) == 1 or not _supports_batched_baseline(policy):
        return np.stack([np.asarray(policy.infer(obs)["actions"], dtype=np.float32) for obs in obs_batch], axis=0)

    transformed = [policy._input_transform(jax.tree.map(lambda x: x, obs)) for obs in obs_batch]
    inputs = _stack_transformed_batch(transformed)
    obs_obj = _model.Observation.from_dict(jax.tree.map(jnp.asarray, inputs))
    policy._rng, sample_rng = jax.random.split(policy._rng)
    actions = policy._sample_actions(sample_rng, obs_obj, **policy._sample_kwargs)
    outputs = {
        "state": np.asarray(inputs["state"]),
        "actions": np.asarray(actions),
    }
    outputs = policy._output_transform(outputs)
    return np.asarray(outputs["actions"], dtype=np.float32)


def _infer_hierarchical_batch(policy: Any, obs_batch: list[dict[str, Any]]) -> tuple[np.ndarray, list[str]]:
    if len(obs_batch) == 1 or not _supports_batched_hierarchical(policy):
        outs = [policy.infer(obs) for obs in obs_batch]
        return (
            np.stack([np.asarray(out["actions"], dtype=np.float32) for out in outs], axis=0),
            [str(out.get("subtask_text", "")) for out in outs],
        )

    transformed = [policy._input_transform(jax.tree.map(lambda x: x, obs)) for obs in obs_batch]
    inputs = _stack_transformed_batch(transformed)
    obs_obj = _model.Observation.from_dict(jax.tree.map(jnp.asarray, inputs))
    if obs_obj.tokenized_prompt is None or obs_obj.tokenized_prompt_mask is None:
        raise ValueError("Hierarchical batched inference requires tokenized prompt fields.")

    policy._rng, hl_rng = jax.random.split(policy._rng)
    subtask = policy._hier_policy.predict_subtask(
        hl_rng,
        obs_obj,
        obs_obj.tokenized_prompt,
        obs_obj.tokenized_prompt_mask,
    )
    policy._rng, ll_rng = jax.random.split(policy._rng)
    actions = policy._hier_policy.predict_action_chunk(ll_rng, obs_obj, subtask.tokens, subtask.mask)
    outputs = {
        "state": np.asarray(inputs["state"]),
        "actions": np.asarray(actions),
    }
    outputs = policy._output_transform(outputs)

    subtask_tokens = np.asarray(subtask.tokens)
    subtask_masks = np.asarray(subtask.mask)
    subtask_texts = [policy._decode_subtask_tokens(subtask_tokens[i], subtask_masks[i]) for i in range(len(obs_batch))]
    return np.asarray(outputs["actions"], dtype=np.float32), subtask_texts


def main(args: Args) -> None:
    if args.batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {args.batch_size}.")

    output_dir = pathlib.Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    progress_path = pathlib.Path(args.progress_path) if args.progress_path else output_dir / "progress.jsonl"
    progress_path.write_text("")
    print(f"Writing incremental progress to: {progress_path}", flush=True)
    started = time.perf_counter()

    train_config = _config.get_config(args.config_name)
    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
    dataset = _data_loader.create_torch_dataset(data_config, train_config.model.action_horizon, train_config.model)
    repack_inputs = _transforms.compose(data_config.repack_transforms.inputs)

    baseline = _policy_config.create_trained_policy(
        train_config,
        args.checkpoint_dir,
        default_prompt=args.default_prompt,
    )
    hierarchical = _policy_config.create_trained_hierarchical_policy(
        train_config,
        args.checkpoint_dir,
        default_prompt=args.default_prompt,
        action_chunk_horizon=args.h,
        hl_replan_interval_chunks=args.k,
        max_subtask_len=args.max_subtask_len,
        no_instruction_for_ll=args.no_instruction_for_ll,
    )

    sample_indices = _build_sample_indices(
        len(dataset),
        args.num_samples,
        strategy=args.sample_strategy,
        seed=args.sample_seed,
    )
    max_items = int(sample_indices.shape[0])
    print(
        "Sampling "
        f"{max_items} items with strategy={args.sample_strategy} seed={args.sample_seed} "
        f"batch_size={args.batch_size}",
        flush=True,
    )
    mse_base_sum = 0.0
    mae_base_sum = 0.0
    mse_hier_sum = 0.0
    mae_hier_sum = 0.0
    action_count = 0

    by_episode_pred: dict[str, list[str]] = {}
    by_episode_instruction: dict[str, str] = {}

    leak_abs_diffs = []
    leak_checks = 0
    leak_passes = 0
    leak_rng = jax.random.key(0)

    prediction_rows: list[dict[str, Any]] = []
    processed = 0
    for batch_start in range(0, max_items, args.batch_size):
        batch_indices = sample_indices[batch_start : batch_start + args.batch_size]
        raw_batch = [dataset[int(dataset_idx)] for dataset_idx in batch_indices]
        obs_batch = [repack_inputs(jax.tree.map(_safe_input_copy, raw_sample)) for raw_sample in raw_batch]
        gt_batch = [np.asarray(raw_sample["actions"], dtype=np.float32) for raw_sample in raw_batch]
        pred_base_batch = _infer_baseline_batch(baseline, obs_batch)
        pred_hier_batch, subtask_texts = _infer_hierarchical_batch(hierarchical, obs_batch)

        for b, dataset_idx in enumerate(batch_indices):
            obs_for_runtime = obs_batch[b]
            gt_actions = gt_batch[b]
            pred_base = pred_base_batch[b]
            pred_hier = pred_hier_batch[b]

            horizon = min(gt_actions.shape[0], pred_base.shape[0], pred_hier.shape[0])
            dims = min(gt_actions.shape[1], pred_base.shape[1], pred_hier.shape[1])
            gt = gt_actions[:horizon, :dims]
            pb = pred_base[:horizon, :dims]
            ph = pred_hier[:horizon, :dims]

            mse_base_sum += float(np.sum((pb - gt) ** 2))
            mae_base_sum += float(np.sum(np.abs(pb - gt)))
            mse_hier_sum += float(np.sum((ph - gt) ** 2))
            mae_hier_sum += float(np.sum(np.abs(ph - gt)))
            action_count += int(gt.size)

            episode_id = _extract_episode_id(raw_batch[b], int(dataset_idx))
            instruction = _to_prompt_str(obs_for_runtime.get("prompt", ""))
            predicted_subtask = _subtask_eval.normalize_subtask_text(str(subtask_texts[b]))
            by_episode_pred.setdefault(episode_id, []).append(predicted_subtask)
            by_episode_instruction.setdefault(episode_id, instruction)

            chunk_idx = len(by_episode_pred[episode_id]) - 1
            prediction_rows.append(
                {
                    "episode_id": episode_id,
                    "chunk_id": chunk_idx,
                    "dataset_index": int(dataset_idx),
                    "instruction": instruction,
                    "pred_subtask_text": predicted_subtask,
                }
            )

            if args.no_instruction_for_ll and leak_checks < args.leak_check_samples:
                obs_obj, _ = hierarchical.prepare_observation(obs_for_runtime)
                if obs_obj.tokenized_prompt is not None and obs_obj.tokenized_prompt_mask is not None:
                    leak_rng, hl_rng = jax.random.split(leak_rng)
                    subtask = hierarchical.hierarchical_policy.predict_subtask(
                        hl_rng,
                        obs_obj,
                        obs_obj.tokenized_prompt,
                        obs_obj.tokenized_prompt_mask,
                    )
                    flipped = jnp.flip(obs_obj.tokenized_prompt, axis=-1)
                    perturbed = dataclasses.replace(obs_obj, tokenized_prompt=flipped)

                    leak_rng, ll_rng_1 = jax.random.split(leak_rng)
                    act_1 = hierarchical.hierarchical_policy.predict_action_chunk(
                        ll_rng_1,
                        obs_obj,
                        subtask.tokens,
                        subtask.mask,
                    )
                    # Use the exact same LL RNG for both calls to isolate instruction influence only.
                    ll_rng_2 = ll_rng_1
                    act_2 = hierarchical.hierarchical_policy.predict_action_chunk(
                        ll_rng_2,
                        perturbed,
                        subtask.tokens,
                        subtask.mask,
                    )
                    max_abs_diff = float(jnp.max(jnp.abs(act_1 - act_2)))
                    leak_abs_diffs.append(max_abs_diff)
                    leak_checks += 1
                    if max_abs_diff <= args.leak_tol:
                        leak_passes += 1

            processed += 1

        if (processed % max(args.progress_every, 1) == 0) or (processed == max_items):
            elapsed = max(time.perf_counter() - started, 1e-9)
            sample_count = processed
            sample_rate = sample_count / elapsed
            remaining = max_items - sample_count
            eta = remaining / max(sample_rate, 1e-9)
            progress = {
                "completed_samples": sample_count,
                "total_samples": max_items,
                "elapsed_sec": elapsed,
                "samples_per_sec": sample_rate,
                "eta_sec": eta,
                "running_ll_action_metrics": {
                    "baseline_mse": mse_base_sum / max(action_count, 1),
                    "baseline_mae": mae_base_sum / max(action_count, 1),
                    "hierarchical_mse": mse_hier_sum / max(action_count, 1),
                    "hierarchical_mae": mae_hier_sum / max(action_count, 1),
                },
                "running_no_instruction_leak": {
                    "num_checks": leak_checks,
                    "pass_rate": leak_passes / max(leak_checks, 1),
                },
            }
            _append_jsonl(progress_path, progress)
            print(
                "progress "
                f"{sample_count}/{max_items} "
                f"({100.0 * sample_count / max(max_items, 1):.1f}%) "
                f"latest_dataset_idx={int(batch_indices[-1])} "
                f"eta={eta:.1f}s "
                f"base_mse={progress['running_ll_action_metrics']['baseline_mse']:.6f} "
                f"hier_mse={progress['running_ll_action_metrics']['hierarchical_mse']:.6f}",
                flush=True,
            )

    sidecar_rows: list[dict[str, Any]] = []
    gt_vs_pred_rows: list[dict[str, Any]] = []
    exact_hits = 0
    edit_sim_sum = 0.0
    total_chunks = 0
    boundary_scores = []

    for episode_id, pred_labels in by_episode_pred.items():
        instruction = by_episode_instruction[episode_id]
        pseudo_rows = _subtask_eval.build_pseudo_subtask_sidecar(
            episode_id,
            instruction,
            len(pred_labels),
            max_subtasks=args.max_pseudo_subtasks,
        )
        sidecar_rows.extend(pseudo_rows)
        gt_labels = [row["subtask_text"] for row in pseudo_rows]
        boundary = _subtask_eval.boundary_f1(pred_labels, gt_labels)
        boundary_scores.append(boundary.f1)

        for chunk_id, (pred_text, gt_text) in enumerate(zip(pred_labels, gt_labels, strict=True)):
            exact = int(_subtask_eval.normalize_subtask_text(pred_text) == _subtask_eval.normalize_subtask_text(gt_text))
            sim = _subtask_eval.normalized_edit_similarity(pred_text, gt_text)
            exact_hits += exact
            edit_sim_sum += sim
            total_chunks += 1
            gt_vs_pred_rows.append(
                {
                    "episode_id": episode_id,
                    "chunk_id": chunk_id,
                    "instruction": instruction,
                    "pred_subtask_text": pred_text,
                    "gt_subtask_text": gt_text,
                    "exact_match": exact,
                    "edit_similarity": sim,
                }
            )

    _save_csv(output_dir / "pseudo_subtask_sidecar.csv", sidecar_rows)
    _save_csv(output_dir / "predicted_subtasks.csv", prediction_rows)
    _save_csv(output_dir / "subtask_gt_vs_pred.csv", gt_vs_pred_rows)
    _save_csv(
        output_dir / "sampled_indices.csv",
        [{"sample_id": i, "dataset_index": int(dataset_idx)} for i, dataset_idx in enumerate(sample_indices)],
    )

    metrics = {
        "num_samples": max_items,
        "num_action_values": action_count,
        "sampling": {
            "strategy": args.sample_strategy,
            "seed": args.sample_seed,
        },
        "ll_action_metrics": {
            "baseline_mse": mse_base_sum / max(action_count, 1),
            "baseline_mae": mae_base_sum / max(action_count, 1),
            "hierarchical_mse": mse_hier_sum / max(action_count, 1),
            "hierarchical_mae": mae_hier_sum / max(action_count, 1),
        },
        "hl_subtask_metrics": {
            "exact_match": exact_hits / max(total_chunks, 1),
            "normalized_edit_similarity": edit_sim_sum / max(total_chunks, 1),
            "boundary_f1_macro": float(np.mean(boundary_scores)) if boundary_scores else 1.0,
            "num_chunks": total_chunks,
            "num_episodes": len(by_episode_pred),
        },
        "no_instruction_leak": {
            "enabled": args.no_instruction_for_ll,
            "num_checks": leak_checks,
            "max_abs_diff": max(leak_abs_diffs) if leak_abs_diffs else 0.0,
            "mean_abs_diff": float(np.mean(leak_abs_diffs)) if leak_abs_diffs else 0.0,
            "pass_rate": leak_passes / max(leak_checks, 1),
            "tolerance": args.leak_tol,
        },
    }
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f"Progress log written to: {progress_path}")
    print(f"Wrote offline evaluation artifacts to: {output_dir}")


if __name__ == "__main__":
    main(tyro.cli(Args))
