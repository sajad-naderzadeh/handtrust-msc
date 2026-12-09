from src.statistics import subject_cluster_bootstrap


def test_subject_cluster_bootstrap_is_deterministic_and_reports_interval():
    pairs = [
        {"left_subject_id": "a", "right_subject_id": "a", "label": 1},
        {"left_subject_id": "b", "right_subject_id": "b", "label": 1},
        {"left_subject_id": "a", "right_subject_id": "b", "label": 0},
        {"left_subject_id": "b", "right_subject_id": "c", "label": 0},
        {"left_subject_id": "a", "right_subject_id": "c", "label": 0},
    ]
    first = subject_cluster_bootstrap(pairs, [.9, .8, .2, .3, .1], repetitions=30, seed=7)
    second = subject_cluster_bootstrap(pairs, [.9, .8, .2, .3, .1], repetitions=30, seed=7)
    assert first == second
    assert len(first["ci_95"]) == 2
    assert first["valid_repetitions"] > 0
