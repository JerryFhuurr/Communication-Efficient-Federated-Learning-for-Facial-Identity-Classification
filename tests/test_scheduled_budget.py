"""Checks for the exploratory blockwise schedule, without training or data."""

import pytest

from experiments.scheduled_budget.run import validate_paths
from experiments.scheduled_budget.schedule import (
    INITIAL_BUDGET,
    check_choice,
    overrides,
    settings,
)


def test_schedule():
    schedule = overrides()
    assert len(schedule) == 60
    for start, end, lr, tau in [
        (1, 40, 0.03, INITIAL_BUDGET),
        (41, 50, 0.015, 0.03085),
        (51, 60, 0.0075, 0.03084),
    ]:
        for i in range(start, end + 1):
            assert schedule[str(i)] == {"learning-rate": lr, "llz-budget": tau}


@pytest.mark.parametrize("step", [0, 61])
def test_bad_round(step):
    with pytest.raises(ValueError):
        settings(step)


def test_choice_at_threshold():
    row = {
        "client": 0,
        "step": 41,
        "trial_ratios": {"0": 0.0, "1": 0.03085, "2": 0.09},
        "trial_bytes": {"0": 120, "1": 100, "2": 90},
        "up": 100,
        "selected": 1,
        "max_error": 1,
        "D_add": 0.03085,
    }
    check_choice(row, settings(41)[1])
    with pytest.raises(ValueError, match="Invalid choice"):
        check_choice(row, settings(51)[1])
    row.update(selected=0, up=120, max_error=0, D_add=0.0)
    check_choice(row, settings(51)[1])
    with pytest.raises(ValueError, match="Invalid choice"):
        check_choice(row, settings(41)[1])
    row["trial_bytes"]["1"] = 120
    check_choice(row, settings(41)[1])


def test_separate_branch_paths(tmp_path):
    control = tmp_path / "control"
    branch = tmp_path / "scheduled"
    mirror = tmp_path / "mirror"
    validate_paths(control, branch, mirror)
    for work, dest in [
        (control, mirror),
        (control / "sub", mirror),
        (branch, control),
        (branch, branch),
        (branch, branch / "sub"),
    ]:
        with pytest.raises(ValueError):
            validate_paths(control, work, dest)
