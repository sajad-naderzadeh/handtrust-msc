from src.failures import select_failures


def test_failure_selection_uses_locked_threshold_and_correct_error_direction():
    pairs = [{"label": 0}, {"label": 1}, {"label": 0}, {"label": 1}]
    assert select_failures(pairs, [.9, .1, .2, .8], .5, "false_accept")[0][0] == .9
    assert select_failures(pairs, [.9, .1, .2, .8], .5, "false_reject")[0][0] == .1
