# Copyright (c) 2026 NVIDIA CORPORATION
# SPDX-License-Identifier: MIT
"""CPU checks of the vendored cuPO pair-term fusion (no plugin required)."""

import numpy as np
import openmm as mm
import pytest
from openmm import unit

from openfe.protocols.openmm_utils._cupo_converter import fuse_pair_definition


def _alchemical_system(interaction_groups):
    """Small periodic PME system with a softened alchemical custom term."""
    n = 6
    system = mm.System()
    for _ in range(n):
        system.addParticle(12)
    system.setDefaultPeriodicBoxVectors(mm.Vec3(3, 0, 0), mm.Vec3(0, 3, 0), mm.Vec3(0, 0, 3))
    native = mm.NonbondedForce()
    native.setNonbondedMethod(native.PME)
    native.setCutoffDistance(0.9)
    native.setUseSwitchingFunction(True)
    native.setSwitchingDistance(0.8)
    native.setUseDispersionCorrection(False)
    native.addGlobalParameter("lambda_sterics_core", 0.3)
    for i in range(n):
        epsilon = 0.0 if i == 5 else 0.2 + 0.05 * i
        native.addParticle(0.1 * (-1) ** i, 0.3 + 0.01 * i, epsilon)
    # Interpolate one atom's LJ with a global, as hybrid topologies do.
    native.addParticleParameterOffset("lambda_sterics_core", 4, 0.0, 0.02, -0.1)
    native.addException(0, 1, 0.0, 0.3, 0.0)
    system.addForce(native)

    custom = mm.CustomNonbondedForce(
        "lambda_sterics*4*epsilon*x*(x-1); x=(sigma/reff)^6;"
        "reff=(0.5*sigma^6*(1-lambda_sterics)+r^6)^(1/6);"
        "sigma=0.5*(sigma1+sigma2); epsilon=sqrt(epsilon1*epsilon2)"
    )
    custom.setNonbondedMethod(custom.CutoffPeriodic)
    custom.setCutoffDistance(0.9)
    custom.setUseSwitchingFunction(True)
    custom.setSwitchingDistance(0.8)
    custom.addGlobalParameter("lambda_sterics", 0.4)
    custom.addPerParticleParameter("sigma")
    custom.addPerParticleParameter("epsilon")
    for i in range(n):
        custom.addParticle([0.32, 0.5 if i == 5 else 0.3])
    custom.addExclusion(0, 1)
    for left, right in interaction_groups:
        custom.addInteractionGroup(left, right)
    custom.setForceGroup(native.getForceGroup())
    system.addForce(custom)
    positions = np.array(
        [[0.1, 0.1, 0.1], [0.25, 0.1, 0.1], [0.7, 0.2, 0.3], [0.3, 0.8, 0.4], [1.0, 1.0, 0.9],
         [0.6, 0.6, 0.6]]
    ) * unit.nanometer
    return system, positions


def _energy(system, positions):
    context = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    context.setPositions(positions)
    return context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(
        unit.kilojoule_per_mole
    )


@pytest.mark.parametrize(
    "groups",
    [
        [],
        [([5], [0, 1, 2, 3, 4])],
        [([5], [0, 1, 2, 3, 4]), ([4], [0, 1, 2, 3]), ([4, 5], [4, 5])],
    ],
)
def test_fused_pair_expression_reproduces_stock_energy(groups):
    source, positions = _alchemical_system(groups)
    reference = _energy(source, positions)

    definition = fuse_pair_definition(source)
    assert definition.native_index == 0
    assert definition.custom_indices == (1,)
    assert definition.custom_tails == ()

    # The plugin keeps the native electrostatics and exceptions; emulate that by
    # removing native LJ (and its offsets) and replacing the custom force with
    # the fused pair expression.
    fused = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(source))
    native = fused.getForce(0)
    for i in range(native.getNumParticles()):
        charge, sigma, _ = native.getParticleParameters(i)
        native.setParticleParameters(i, charge, sigma, 0.0)
    for i in range(native.getNumParticleParameterOffsets()):
        parameter, atom, charge, sigma, _ = native.getParticleParameterOffset(i)
        native.setParticleParameterOffset(i, parameter, atom, charge, sigma, 0.0)
    fused.removeForce(1)
    fused.addForce(definition.expression)

    assert _energy(fused, positions) == pytest.approx(reference, rel=1e-9, abs=1e-9)


def test_fusion_requires_matching_exclusions():
    source, _ = _alchemical_system([])
    source.getForce(1).addExclusion(2, 3)
    with pytest.raises(ValueError, match="Custom exclusions must equal native exception pairs"):
        fuse_pair_definition(source)
