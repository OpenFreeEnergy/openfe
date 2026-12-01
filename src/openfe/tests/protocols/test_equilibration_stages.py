# This code is part of OpenFE and is licensed under the MIT license.
# For details, see https://github.com/OpenFreeEnergy/openfe
import pytest

from openfe.protocols.openmm_utils.equilibration_stages import (
    EquilibrationStage,
    get_stage_progress,
)


def _stage(name, steps):
    return EquilibrationStage(name=name, steps=steps, barostat=False, reinitialize_velocities=True)


@pytest.fixture
def three_stages():
    return [_stage("heat", 100), _stage("restrained", 50), _stage("free", 200)]


@pytest.mark.parametrize(
    "step, completed, remaining",
    [
        (0, (0, 0, 0), (100, 50, 200)),
        (40, (40, 0, 0), (60, 50, 200)),
        (100, (100, 0, 0), (0, 50, 200)),  # boundary: next stage has not started
        (120, (100, 20, 0), (0, 30, 200)),
        (150, (100, 50, 0), (0, 0, 200)),
        (349, (100, 50, 199), (0, 0, 1)),
        (350, (100, 50, 200), (0, 0, 0)),
    ],
)
def test_stage_progress(three_stages, step, completed, remaining):
    progress = get_stage_progress(stages=three_stages, current_step_count=step)
    assert [p.stage for p in progress] == three_stages
    assert tuple(p.steps_completed for p in progress) == completed
    assert tuple(p.steps_remaining for p in progress) == remaining


@pytest.mark.parametrize("step", [-1, 351])
def test_stage_progress_outside_schedule(three_stages, step):
    with pytest.raises(ValueError, match="outside the equilibration interval"):
        get_stage_progress(stages=three_stages, current_step_count=step)


def test_zero_step_stage_is_skipped():
    stages = [_stage("NVT", 0), _stage("NPT", 10)]
    progress = get_stage_progress(stages=stages, current_step_count=0)
    assert [(p.steps_completed, p.steps_remaining) for p in progress] == [(0, 0), (0, 10)]


def test_empty_schedule():
    assert get_stage_progress(stages=[], current_step_count=0) == []


def test_negative_steps_rejected():
    with pytest.raises(ValueError, match="negative number of steps"):
        _stage("NVT", -1)
