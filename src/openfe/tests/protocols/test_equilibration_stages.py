# This code is part of OpenFE and is licensed under the MIT license.
# For details, see https://github.com/OpenFreeEnergy/openfe
import pytest
import numpy as np
from openff.units import unit

from openfe.protocols.openmm_utils.equilibration_stages import (
    EquilibrationStage,
    get_max_restraint_spring_constant,
    get_positional_restraint_scale,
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


KCAL_A2 = unit.kilocalorie_per_mole / unit.angstrom**2


def _restrained_stage(name, spring_constant):
    return EquilibrationStage(
        name=name,
        steps=10,
        barostat=False,
        reinitialize_velocities=True,
        restraint_spring_constant=spring_constant,
    )


@pytest.mark.parametrize(
    "spring_constant, errmsg",
    [
        pytest.param(-1 * KCAL_A2, "cannot be negative", id="negative"),
        pytest.param(5.0, "compatible with", id="no units"),
        pytest.param(1 * unit.kilocalorie_per_mole, "compatible with", id="wrong units"),
        pytest.param(np.nan * KCAL_A2, "must be finite", id="nan"),
        pytest.param(np.inf * KCAL_A2, "must be finite", id="positive infinity"),
        pytest.param(-np.inf * KCAL_A2, "must be finite", id="negative infinity"),
        pytest.param(np.array([1.0, 2.0]) * KCAL_A2, "must be a scalar", id="array"),
        pytest.param(np.array([1.0]) * KCAL_A2, "must be a scalar", id="single-element array"),
    ],
)
def test_invalid_restraint_spring_constant(spring_constant, errmsg):
    with pytest.raises(ValueError, match=errmsg):
        _restrained_stage("NVT", spring_constant)



@pytest.mark.parametrize(
    "spring_constants, expected",
    [
        pytest.param([None, None], None, id="unrestrained"),
        pytest.param([0 * KCAL_A2, None], None, id="zero is unrestrained"),
        pytest.param([0.2 * KCAL_A2, None, 1 * KCAL_A2], 1 * KCAL_A2, id="largest"),
    ],
)
def test_get_max_restraint_spring_constant(spring_constants, expected):
    stages = [_restrained_stage(f"stage {i}", k) for i, k in enumerate(spring_constants)]
    assert get_max_restraint_spring_constant(stages) == expected


@pytest.mark.parametrize(
    "spring_constant, expected",
    [
        pytest.param(1 * KCAL_A2, 0.2, id="fraction"),
        pytest.param(None, 0.0, id="unrestrained"),
        # 500 kcal/mol/nm**2 is the same spring constant as 5 kcal/mol/A**2
        pytest.param(500 * unit.kilocalorie_per_mole / unit.nanometer**2, 1.0, id="units"),
    ],
)
def test_get_positional_restraint_scale(spring_constant, expected):
    restraint_scale = get_positional_restraint_scale(
        stage=_restrained_stage("NPT", spring_constant),
        max_spring_constant=5 * KCAL_A2,
    )
    assert restraint_scale == pytest.approx(expected)
