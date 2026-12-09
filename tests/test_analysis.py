from src.statistics import confirmatory_decisions, holm_adjust, paired_subject_bootstrap


def _rows():
    return [
        {"left_subject_id": "a", "right_subject_id": "a", "label": 1},
        {"left_subject_id": "b", "right_subject_id": "b", "label": 1},
        {"left_subject_id": "a", "right_subject_id": "b", "label": 0},
        {"left_subject_id": "a", "right_subject_id": "c", "label": 0},
        {"left_subject_id": "b", "right_subject_id": "c", "label": 0},
    ]


def test_paired_bootstrap_is_deterministic():
    first = paired_subject_bootstrap(_rows(), [.9, .8, .2, .1, .3], _rows(), [.6, .5, .4, .5, .6], repetitions=30, seed=4)
    second = paired_subject_bootstrap(_rows(), [.9, .8, .2, .1, .3], _rows(), [.6, .5, .4, .5, .6], repetitions=30, seed=4)
    assert first == second
    assert first["definition"] == "comparison_eer_minus_reference_eer"


def test_holm_and_floor_gate_keep_h4_uninterpretable_when_h1_is_below_floor():
    effect = {"estimate": .001, "p_one_sided_increase": .001}
    decisions = confirmatory_decisions(effect, effect, {"estimate": .2, "p_one_sided_increase": .001}, delta=.01, floor_gate=.01)
    assert decisions["H4"] == "uninterpretable_floor_gate"
    assert holm_adjust({"a": .01, "b": .02})["a"] <= holm_adjust({"a": .01, "b": .02})["b"]
