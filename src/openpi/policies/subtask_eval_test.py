from openpi.policies import subtask_eval as _subtask_eval


def test_split_instruction_to_pseudo_subtasks_deterministic():
    instruction = "Pick up cup, move to sink and then place it; then close drawer"
    subtasks_1 = _subtask_eval.split_instruction_to_pseudo_subtasks(instruction, max_subtasks=4)
    subtasks_2 = _subtask_eval.split_instruction_to_pseudo_subtasks(instruction, max_subtasks=4)
    assert subtasks_1 == subtasks_2
    assert 1 <= len(subtasks_1) <= 4
    assert all(s for s in subtasks_1)


def test_assign_chunk_to_subtask_rule():
    # C=10, M=3 => floor(c*M/C)
    got = [_subtask_eval.assign_chunk_to_subtask(c, 10, 3) for c in range(10)]
    assert got == [0, 0, 0, 0, 1, 1, 1, 2, 2, 2]


def test_build_pseudo_sidecar_and_boundary_f1():
    sidecar = _subtask_eval.build_pseudo_subtask_sidecar("ep0", "a then b then c", 6, max_subtasks=4)
    assert len(sidecar) == 6
    gt = [row["subtask_text"] for row in sidecar]
    pred_same = list(gt)
    pred_flat = [gt[0]] * len(gt)

    f1_same = _subtask_eval.boundary_f1(pred_same, gt)
    f1_flat = _subtask_eval.boundary_f1(pred_flat, gt)
    assert f1_same.f1 == 1.0
    assert 0.0 <= f1_flat.f1 <= 1.0


def test_normalized_edit_similarity():
    assert _subtask_eval.normalized_edit_similarity("pick cup", "pick cup") == 1.0
    assert _subtask_eval.normalized_edit_similarity("pick cup", "place cup") < 1.0
