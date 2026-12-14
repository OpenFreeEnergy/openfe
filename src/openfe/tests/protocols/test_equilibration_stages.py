# This code is part of OpenFE and is licensed under the MIT license.
# For details, see https://github.com/OpenFreeEnergy/openfe
import numpy as np
import pytest
from openff.units import unit

from openfe.protocols.openmm_utils.equilibration_stages import (
    EquilibrationStage,
    StageChunk,
    get_max_restraint_spring_constant,
    get_positional_restraint_scale,
    get_stage_chunks,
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
        spring_constant=spring_constant,
        max_spring_constant=5 * KCAL_A2,
    )
    assert restraint_scale == pytest.approx(expected)


def _heating_stage(**kwargs):
    return EquilibrationStage(
        name="heat",
        steps=105,
        barostat=False,
        reinitialize_velocities=True,
        start_temperature=50 * unit.kelvin,
        **kwargs,
    )


@pytest.mark.parametrize(
    "kwargs, errmsg",
    [
        pytest.param({"start_temperature": 50.0}, "compatible with kelvin", id="no units"),
        pytest.param({"start_temperature": 0 * unit.kelvin}, "positive", id="zero"),
        pytest.param({"start_temperature": np.nan * unit.kelvin}, "finite", id="nan"),
        pytest.param(
            {"start_temperature": 50 * unit.kelvin, "n_increments": 1},
            "at least 2 n_increments",
            id="one increment",
        ),
        pytest.param(
            {"final_restraint_spring_constant": 1 * KCAL_A2},
            "no restraint_spring_constant to start from",
            id="ramp without a start",
        ),
        pytest.param(
            {
                "restraint_spring_constant": 5 * KCAL_A2,
                "final_restraint_spring_constant": -1 * KCAL_A2,
            },
            "final_restraint_spring_constant cannot be negative",
            id="negative final",
        ),
    ],
)
def test_invalid_chunked_stage(kwargs, errmsg):
    with pytest.raises(ValueError, match=errmsg):
        EquilibrationStage(
            name="heat", steps=10, barostat=False, reinitialize_velocities=True, **kwargs
        )


def _chunks(stage, current_step_count=0):
    progress = get_stage_progress(stages=[stage], current_step_count=current_step_count)[0]
    return get_stage_chunks(progress=progress, temperature=300 * unit.kelvin)


def test_stage_chunks_constant_stage():
    stage = EquilibrationStage(
        name="NPT",
        steps=100,
        barostat=True,
        reinitialize_velocities=False,
        restraint_spring_constant=1 * KCAL_A2,
    )
    assert _chunks(stage, current_step_count=40) == [
        StageChunk(steps=60, temperature=300 * unit.kelvin, restraint_spring_constant=1 * KCAL_A2)
    ]


def test_stage_chunks_heating():
    chunks = _chunks(_heating_stage())

    # 105 steps in 10 chunks of 10 or 11 steps, from 50 K to 300 K
    assert len(chunks) == 10
    assert sum(chunk.steps for chunk in chunks) == 105
    assert {chunk.steps for chunk in chunks} == {10, 11}
    temperatures = [chunk.temperature.m_as("kelvin") for chunk in chunks]
    assert temperatures[0] == pytest.approx(50)
    assert temperatures[-1] == pytest.approx(300)
    assert np.diff(temperatures) == pytest.approx([250 / 9] * 9)
    assert all(chunk.restraint_spring_constant is None for chunk in chunks)


def test_stage_chunks_restraint_ramp():
    """A restraint ramp, at constant temperature, in the units it was given in."""
    stage = EquilibrationStage(
        name="NPT",
        steps=100,
        barostat=True,
        reinitialize_velocities=False,
        restraint_spring_constant=0.5 * KCAL_A2,
        # given in other units: 0.2 kcal/mol/A**2
        final_restraint_spring_constant=20 * unit.kilocalorie_per_mole / unit.nanometer**2,
    )
    chunks = _chunks(stage)

    assert len(chunks) == 10
    assert all(chunk.temperature == 300 * unit.kelvin for chunk in chunks)
    spring_constants = [chunk.restraint_spring_constant for chunk in chunks]
    assert all(k.units == KCAL_A2 for k in spring_constants)
    assert spring_constants[0].m == pytest.approx(0.5)
    assert spring_constants[-1].m == pytest.approx(0.2)
    assert np.diff([k.m for k in spring_constants]) == pytest.approx([-0.3 / 9] * 9)


def test_stage_chunks_heating_and_ramp():
    chunks = _chunks(
        _heating_stage(
            restraint_spring_constant=5 * KCAL_A2,
            final_restraint_spring_constant=1 * KCAL_A2,
        )
    )
    # the first chunk is cold and stiff, the last at temperature and weak
    assert chunks[0].temperature.m_as("kelvin") == pytest.approx(50)
    assert chunks[0].restraint_spring_constant.m == pytest.approx(5)
    assert chunks[-1].temperature.m_as("kelvin") == pytest.approx(300)
    assert chunks[-1].restraint_spring_constant.m == pytest.approx(1)


def test_stage_chunks_resume():
    """Resuming part-way through a chunk continues with that chunk."""
    stage = _heating_stage(
        restraint_spring_constant=5 * KCAL_A2,
        final_restraint_spring_constant=1 * KCAL_A2,
    )
    full = _chunks(stage)
    # the fourth chunk covers steps 31 to 41, so step 37 leaves 5 of its steps
    resumed = _chunks(stage, current_step_count=37)
    assert resumed[0] == StageChunk(
        steps=42 - 37,
        temperature=full[3].temperature,
        restraint_spring_constant=full[3].restraint_spring_constant,
    )
    assert resumed[1:] == full[4:]


def test_stage_chunks_finished_stage():
    assert _chunks(_heating_stage(), current_step_count=105) == []


def test_max_restraint_spring_constant_counts_ramps():
    stage = EquilibrationStage(
        name="NPT",
        steps=10,
        barostat=True,
        reinitialize_velocities=False,
        restraint_spring_constant=1 * KCAL_A2,
        final_restraint_spring_constant=3 * KCAL_A2,
    )
    assert get_max_restraint_spring_constant(stages=[stage]) == 3 * KCAL_A2
