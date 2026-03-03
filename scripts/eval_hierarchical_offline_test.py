import dataclasses
import json
import pathlib

import numpy as np

import openpi.transforms as _transforms

from . import eval_hierarchical_offline as _eval


class _FakeDataset:
    def __init__(self):
        self._items = []
        for i in range(6):
            self._items.append(
                {
                    "episode_index": i // 3,
                    "prompt": "pick cup then place cup",
                    "actions": np.ones((3, 2), dtype=np.float32) * (i + 1),
                }
            )

    def __len__(self):
        return len(self._items)

    def __getitem__(self, index):
        return self._items[index]


class _FakeBaselinePolicy:
    def infer(self, obs: dict) -> dict:
        return {"actions": np.asarray(obs["actions"], dtype=np.float32) + 0.5}


class _FakeHierarchicalPolicy:
    def infer(self, obs: dict) -> dict:
        return {
            "actions": np.asarray(obs["actions"], dtype=np.float32) + 1.0,
            "subtask_text": "pick cup",
            "subtask_tokens": np.array([1, 2, 3], dtype=np.int32),
        }

    # Needed by script, but not used when no_instruction_for_ll=False.
    def prepare_observation(self, obs: dict):
        return obs, obs

    @property
    def hierarchical_policy(self):
        return self


@dataclasses.dataclass(frozen=True)
class _FakeDataFactory:
    def create(self, assets_dirs, model):
        del assets_dirs, model
        return _FakeDataConfig()


@dataclasses.dataclass(frozen=True)
class _FakeDataConfig:
    repack_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)


@dataclasses.dataclass(frozen=True)
class _FakeModel:
    action_horizon: int = 3


@dataclasses.dataclass(frozen=True)
class _FakeTrainConfig:
    model: _FakeModel = dataclasses.field(default_factory=_FakeModel)
    data: _FakeDataFactory = dataclasses.field(default_factory=_FakeDataFactory)
    assets_dirs: pathlib.Path = pathlib.Path(".")


def test_eval_hierarchical_offline_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(_eval._config, "get_config", lambda _: _FakeTrainConfig())
    monkeypatch.setattr(_eval._data_loader, "create_torch_dataset", lambda *args, **kwargs: _FakeDataset())
    monkeypatch.setattr(_eval._policy_config, "create_trained_policy", lambda *args, **kwargs: _FakeBaselinePolicy())
    monkeypatch.setattr(
        _eval._policy_config,
        "create_trained_hierarchical_policy",
        lambda *args, **kwargs: _FakeHierarchicalPolicy(),
    )

    args = _eval.Args(
        output_dir=str(tmp_path / "offline_eval"),
        checkpoint_dir="unused",
        num_samples=5,
        no_instruction_for_ll=False,
    )
    _eval.main(args)

    out_dir = pathlib.Path(args.output_dir)
    assert (out_dir / "metrics.json").exists()
    assert (out_dir / "pseudo_subtask_sidecar.csv").exists()
    assert (out_dir / "predicted_subtasks.csv").exists()
    assert (out_dir / "subtask_gt_vs_pred.csv").exists()
    assert (out_dir / "sampled_indices.csv").exists()
    assert (out_dir / "progress.jsonl").exists()

    metrics = json.loads((out_dir / "metrics.json").read_text())
    assert metrics["num_samples"] == 5
    assert metrics["sampling"]["strategy"] == "sequential"
    assert "ll_action_metrics" in metrics
    assert "hl_subtask_metrics" in metrics

    progress_lines = (out_dir / "progress.jsonl").read_text().strip().splitlines()
    assert len(progress_lines) == 1
    progress = json.loads(progress_lines[0])
    assert progress["completed_samples"] == 5
    assert progress["total_samples"] == 5


def test_eval_hierarchical_offline_end_to_end_batched_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(_eval._config, "get_config", lambda _: _FakeTrainConfig())
    monkeypatch.setattr(_eval._data_loader, "create_torch_dataset", lambda *args, **kwargs: _FakeDataset())
    monkeypatch.setattr(_eval._policy_config, "create_trained_policy", lambda *args, **kwargs: _FakeBaselinePolicy())
    monkeypatch.setattr(
        _eval._policy_config,
        "create_trained_hierarchical_policy",
        lambda *args, **kwargs: _FakeHierarchicalPolicy(),
    )

    args = _eval.Args(
        output_dir=str(tmp_path / "offline_eval_batched"),
        checkpoint_dir="unused",
        num_samples=6,
        batch_size=3,
        no_instruction_for_ll=False,
    )
    _eval.main(args)

    out_dir = pathlib.Path(args.output_dir)
    assert (out_dir / "metrics.json").exists()
    metrics = json.loads((out_dir / "metrics.json").read_text())
    assert metrics["num_samples"] == 6
    assert metrics["sampling"]["strategy"] == "sequential"


def test_build_sample_indices_random_is_deterministic():
    idx_a = _eval._build_sample_indices(10, 5, strategy="random", seed=7)
    idx_b = _eval._build_sample_indices(10, 5, strategy="random", seed=7)
    idx_seq = _eval._build_sample_indices(10, 5, strategy="sequential", seed=0)

    assert np.array_equal(idx_a, idx_b)
    assert not np.array_equal(idx_a, idx_seq)
    assert len(np.unique(idx_a)) == 5
