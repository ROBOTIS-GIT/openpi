from __future__ import annotations

import dataclasses
import re
from typing import Any


_SPLIT_REGEX = re.compile(r"\s*(?:,|;|\band then\b|\bthen\b|\band\b)\s*", re.IGNORECASE)


def normalize_subtask_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def split_instruction_to_pseudo_subtasks(instruction: str, *, max_subtasks: int = 4) -> list[str]:
    """Deterministically split instruction text into weak pseudo-subtask labels."""
    if max_subtasks <= 0:
        raise ValueError(f"max_subtasks must be > 0, got {max_subtasks}.")

    normalized = normalize_subtask_text(instruction)
    if not normalized:
        return [""]

    parts = [normalize_subtask_text(p) for p in _SPLIT_REGEX.split(normalized)]
    parts = [p for p in parts if p]
    if not parts:
        parts = [normalized]

    deduped = []
    seen = set()
    for part in parts:
        if part not in seen:
            deduped.append(part)
            seen.add(part)
        if len(deduped) >= max_subtasks:
            break

    return deduped or [normalized]


def assign_chunk_to_subtask(chunk_idx: int, num_chunks: int, num_subtasks: int) -> int:
    """Assigns chunk c to floor(c * M / C)."""
    if num_chunks <= 0:
        raise ValueError(f"num_chunks must be > 0, got {num_chunks}.")
    if num_subtasks <= 0:
        raise ValueError(f"num_subtasks must be > 0, got {num_subtasks}.")
    if chunk_idx < 0 or chunk_idx >= num_chunks:
        raise ValueError(f"chunk_idx out of range: {chunk_idx} for num_chunks={num_chunks}.")
    idx = (chunk_idx * num_subtasks) // num_chunks
    return min(idx, num_subtasks - 1)


def normalized_edit_similarity(a: str, b: str) -> float:
    """Returns 1 - normalized Levenshtein distance in [0,1]."""
    a_norm = normalize_subtask_text(a)
    b_norm = normalize_subtask_text(b)
    if a_norm == b_norm:
        return 1.0
    if not a_norm and not b_norm:
        return 1.0
    if not a_norm or not b_norm:
        return 0.0

    m, n = len(a_norm), len(b_norm)
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        for j in range(1, n + 1):
            cost = 0 if a_norm[i - 1] == b_norm[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,
                curr[j - 1] + 1,
                prev[j - 1] + cost,
            )
        prev = curr
    dist = prev[n]
    return 1.0 - (dist / max(m, n))


def boundary_change_points(labels: list[str]) -> set[int]:
    """Returns boundary indices i where labels[i] != labels[i-1], i >= 1."""
    return {i for i in range(1, len(labels)) if normalize_subtask_text(labels[i]) != normalize_subtask_text(labels[i - 1])}


@dataclasses.dataclass(frozen=True)
class BoundaryF1:
    precision: float
    recall: float
    f1: float


def boundary_f1(pred_labels: list[str], gt_labels: list[str]) -> BoundaryF1:
    if len(pred_labels) != len(gt_labels):
        raise ValueError("pred_labels and gt_labels must have same length.")
    if not pred_labels:
        return BoundaryF1(precision=1.0, recall=1.0, f1=1.0)

    pred = boundary_change_points(pred_labels)
    gt = boundary_change_points(gt_labels)
    tp = len(pred & gt)
    precision = tp / len(pred) if pred else (1.0 if not gt else 0.0)
    recall = tp / len(gt) if gt else (1.0 if not pred else 0.0)
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return BoundaryF1(precision=precision, recall=recall, f1=f1)


def build_pseudo_subtask_sidecar(
    episode_id: Any,
    instruction: str,
    num_chunks: int,
    *,
    max_subtasks: int = 4,
) -> list[dict[str, Any]]:
    subtasks = split_instruction_to_pseudo_subtasks(instruction, max_subtasks=max_subtasks)
    rows = []
    for chunk_idx in range(num_chunks):
        subtask_idx = assign_chunk_to_subtask(chunk_idx, num_chunks, len(subtasks))
        rows.append(
            {
                "episode_id": episode_id,
                "chunk_id": chunk_idx,
                "subtask_index": subtask_idx,
                "subtask_text": subtasks[subtask_idx],
                "instruction": normalize_subtask_text(instruction),
                "num_subtasks": len(subtasks),
            }
        )
    return rows
