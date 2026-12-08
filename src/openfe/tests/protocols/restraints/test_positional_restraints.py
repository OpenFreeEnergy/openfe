# This code is part of OpenFE and is licensed under the MIT license.
# For details, see https://github.com/OpenFreeEnergy/openfe

import numpy as np
import openmm
import pytest
from openff.units import unit
from openmm import unit as omm_unit

from openfe.protocols.restraint_utils.openmm.positional_restraints import (
    get_positional_restraint_force,
    get_restrained_system,
    set_positional_restraint_scale,
)

SPRING_CONSTANT = 5 * unit.kilocalorie_per_mole / unit.angstrom**2
# the same spring constant in OpenMM's units, kJ/mol/nm**2
K = SPRING_CONSTANT.m_as(unit.kilojoule_per_mole / unit.nanometer**2)


def make_system(n_particles, box_edge=None):
    """
    Create a System of uncharged particles, periodic if a box edge (nm)
    is passed.

    Note: a System is only periodic if one of its Forces is, so the periodic
    System gets a NonbondedForce with periodic cutoffs (and zero energy).
    """
    system = openmm.System()
    for _ in range(n_particles):
        system.addParticle(12.0)

    if box_edge is not None:
        system.setDefaultPeriodicBoxVectors(
            openmm.Vec3(box_edge, 0, 0),
            openmm.Vec3(0, box_edge, 0),
            openmm.Vec3(0, 0, box_edge),
        )
        nonbonded = openmm.NonbondedForce()
        nonbonded.setNonbondedMethod(openmm.NonbondedForce.CutoffPeriodic)
        nonbonded.setCutoffDistance(1.0)
        for _ in range(n_particles):
            nonbonded.addParticle(0.0, 0.3, 0.0)
        system.addForce(nonbonded)

    return system


def get_context(system, positions):
    context = openmm.Context(
        system,
        openmm.VerletIntegrator(0.001),
        openmm.Platform.getPlatformByName("Reference"),
    )
    context.setPositions(positions)
    return context


def get_restraint_energy(context):
    """
    Get the energy in kJ/mol of the PositionalRestraints Force only.
    """
    system = context.getSystem()
    force = [f for f in system.getForces() if f.getName() == "PositionalRestraints"][0]
    state = context.getState(getEnergy=True, groups={force.getForceGroup()})
    return state.getPotentialEnergy().value_in_unit(omm_unit.kilojoule_per_mole)


def test_get_positional_restraint_force():
    positions = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]) * omm_unit.nanometer
    force = get_positional_restraint_force(
        reference_positions=positions,
        restrained_atoms=[1],
        spring_constant=SPRING_CONSTANT,
        periodic=False,
        controlling_parameter_name="foo",
    )

    # Check we have the right object
    assert isinstance(force, openmm.CustomExternalForce)
    assert force.getName() == "PositionalRestraints"

    # Check the controlling parameter starts fully on
    assert force.getNumGlobalParameters() == 1
    assert force.getGlobalParameterName(0) == "foo"
    assert force.getGlobalParameterDefaultValue(0) == 1.0

    # Check the restrained atom and its parameters (nm and kJ/mol/nm**2)
    assert force.getNumParticles() == 1
    idx, params = force.getParticleParameters(0)
    assert idx == 1
    assert params == pytest.approx([0.4, 0.5, 0.6, K])


@pytest.mark.parametrize("box_edge", [None, 3.0])
def test_restraint_energy(box_edge):
    """
    The restraint energy is (K/2) * d**2 summed over the restrained atoms.
    """
    reference = np.array([[0.5, 0.5, 0.5], [1.0, 1.0, 1.0], [1.5, 1.5, 1.5]])
    restrained_system = get_restrained_system(
        system=make_system(3, box_edge=box_edge),
        reference_positions=reference * omm_unit.nanometer,
        restrained_atoms=[0, 1],
        spring_constant=SPRING_CONSTANT,
    )
    displacement = np.array([[0.1, 0.0, 0.0], [0.0, 0.05, 0.05], [0.3, 0.3, 0.3]])
    context = get_context(restrained_system, (reference + displacement) * omm_unit.nanometer)

    # atom inx 2 is not restrained, so its displacement does not count
    expected = (K / 2) * (0.1**2 + 2 * 0.05**2)
    assert get_restraint_energy(context) == pytest.approx(expected)

    # the restraint must not make a vacuum System periodic
    assert restrained_system.usesPeriodicBoundaryConditions() == (box_edge is not None)


def test_restraint_minimum_image():
    reference = np.array([[0.1, 0.1, 0.1]])
    restrained_system = get_restrained_system(
        system=make_system(1, box_edge=3.0),
        reference_positions=reference * omm_unit.nanometer,
        restrained_atoms=[0],
        spring_constant=SPRING_CONSTANT,
    )
    # one box vector away is the same position under periodic boundaries
    context = get_context(restrained_system, (reference + [3.0, 0, 0]) * omm_unit.nanometer)
    assert get_restraint_energy(context) == pytest.approx(0.0, abs=1e-8)


@pytest.mark.parametrize("scale", [0.0, 0.2])
def test_set_positional_restraint_scale(scale):
    restrained_system = get_restrained_system(
        system=make_system(1),
        reference_positions=np.zeros((1, 3)) * omm_unit.nanometer,
        restrained_atoms=[0],
        spring_constant=SPRING_CONSTANT,
    )
    context = get_context(restrained_system, np.array([[0.1, 0.0, 0.0]]) * omm_unit.nanometer)

    set_positional_restraint_scale(context=context, scale=scale)
    # scales linearly
    assert get_restraint_energy(context) == pytest.approx(scale * (K / 2) * 0.1**2)


def test_get_restrained_system_copy():
    system = make_system(2, box_edge=3.0)
    restrained_system = get_restrained_system(
        system=system,
        reference_positions=np.zeros((2, 3)) * omm_unit.nanometer,
        restrained_atoms=[0, 1],
        spring_constant=SPRING_CONSTANT,
    )

    # the input System is not modified (e.g. we don't want restraints in production system)
    assert system.getNumForces() == 1

    # the restraint is added in a separate force group
    assert restrained_system.getNumForces() == 2
    assert [f.getForceGroup() for f in restrained_system.getForces()] == [0, 1]


@pytest.mark.parametrize(
    "restrained_atoms, errmsg",
    [
        pytest.param([], "No atoms were passed", id="empty"),
        pytest.param([0, 0], "must not contain duplicate idxs", id="duplicate"),
        pytest.param([0, 2], "must be between 0 and 1", id="too large"),
        pytest.param([-1], "must be between 0 and 1", id="negative"),
    ],
)
def test_invalid_restrained_atoms(restrained_atoms, errmsg):
    with pytest.raises(ValueError, match=errmsg):
        get_restrained_system(
            system=make_system(2),
            reference_positions=np.zeros((2, 3)) * omm_unit.nanometer,
            restrained_atoms=restrained_atoms,
            spring_constant=SPRING_CONSTANT,
        )


@pytest.mark.parametrize(
    "spring_constant, errmsg",
    [
        pytest.param(
            -1 * unit.kilocalorie_per_mole / unit.angstrom**2,
            "non-negative",
            id="negative",
        ),
        pytest.param(1 * unit.kilocalorie_per_mole, "units compatible with", id="wrong units"),
        pytest.param(5.0, "must be an openff.units.Quantity", id="no units"),
        pytest.param(np.nan * unit.kilocalorie_per_mole / unit.angstrom ** 2, "finite", id="nan"),
        pytest.param(np.inf * unit.kilocalorie_per_mole / unit.angstrom ** 2, "finite", id="inf"),
    ],
)
def test_invalid_spring_constant(spring_constant, errmsg):
    with pytest.raises(ValueError, match=errmsg):
        get_restrained_system(
            system=make_system(1),
            reference_positions=np.zeros((1, 3)) * omm_unit.nanometer,
            restrained_atoms=[0],
            spring_constant=spring_constant,
        )


def test_reference_positions_mismatch():
    with pytest.raises(ValueError, match="1 reference positions were passed for a System with 2"):
        get_restrained_system(
            system=make_system(2),
            reference_positions=np.zeros((1, 3)) * omm_unit.nanometer,
            restrained_atoms=[0],
            spring_constant=SPRING_CONSTANT,
        )


@pytest.mark.parametrize("scale_value", [-0.1, 1.1])
def test_invalid_scale(scale_value):
    restrained_system = get_restrained_system(
        system=make_system(1),
        reference_positions=np.zeros((1, 3)) * omm_unit.nanometer,
        restrained_atoms=[0],
        spring_constant=SPRING_CONSTANT,
    )
    context = get_context(restrained_system, np.zeros((1, 3)) * omm_unit.nanometer)
    with pytest.raises(ValueError, match="must be between 0.0 and 1.0"):
        set_positional_restraint_scale(context=context, scale=scale_value)
