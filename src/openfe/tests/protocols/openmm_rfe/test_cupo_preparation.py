# Copyright (c) 2026 NVIDIA CORPORATION
# SPDX-License-Identifier: MIT
"""Opt-in fresh chemical preparation with the real plugin and no GPU contexts.

These checks cover preparation, conversion and dry sampler setup. They do not
exercise CUDA forces, minimization, dynamics or scientific convergence.
"""

import importlib.util
import os
from collections import Counter

import openmm as mm
import pytest
from openff.units.openmm import to_openmm

from openfe.protocols.openmm_rfe import RelativeHybridTopologyProtocol
from openfe.protocols.openmm_rfe._rfe_utils.cupo import (
    CuPOHybridRepexSampler,
    CuPOLangevinDynamicsMove,
)
from openfe.protocols.openmm_rfe.hybridtop_units import (
    HybridTopologyMultiStateSimulationUnit,
    HybridTopologySetupUnit,
)
from openfe.protocols.openmm_utils.cupo_backend import is_cupo_system
from openfe.protocols.openmm_utils.serialization import deserialize

pytestmark = pytest.mark.skipif(
    not os.environ.get("OPENFE_CUPO_SOURCE")
    or not os.environ.get("OPENFE_CUPO_CONVERTER_SHA256")
    or importlib.util.find_spec("nv_openmm_plugin") is None,
    reason="Set compatible external cuPO source/hash and expose the real plugin",
)


def test_fresh_solvent_preparation_preserves_source_and_selects_plugin(
    benzene_system, toluene_system, benzene_to_toluene_mapping, tmp_path
):
    import nv_openmm_plugin as nv

    settings = RelativeHybridTopologyProtocol.default_settings()
    settings.engine_settings.compute_platform = "CPU"
    settings.engine_settings.nonbonded_backend = "cupo"
    settings.engine_settings.cupo_method = "Prolate"
    settings.alchemical_settings.use_dispersion_correction = False
    settings.alchemical_settings.endstate_dispersion_correction = False
    settings.protocol_repeats = 1
    settings.output_settings.output_indices = "resname LIG"
    protocol = RelativeHybridTopologyProtocol(settings)
    dag = protocol.create(
        stateA=benzene_system, stateB=toluene_system, mapping=benzene_to_toluene_mapping
    )
    setup = next(unit for unit in dag.protocol_units if isinstance(unit, HybridTopologySetupUnit))
    simulation = next(
        unit
        for unit in dag.protocol_units
        if isinstance(unit, HybridTopologyMultiStateSimulationUnit)
    )
    prepared = setup.run(dry=True, scratch_basepath=tmp_path, shared_basepath=tmp_path)
    candidate = prepared["hybrid_system"]
    standard = deserialize(prepared["stock_system"])
    assert is_cupo_system(candidate)
    assert not is_cupo_system(standard)
    assert mm.XmlSerializer.serialize(standard) == mm.XmlSerializer.serialize(
        prepared["hybrid_factory"].hybrid_system
    )
    assert standard.getNumParticles() == candidate.getNumParticles()
    assert all(
        standard.getParticleMass(i) == candidate.getParticleMass(i)
        for i in range(standard.getNumParticles())
    )
    assert standard.getNumConstraints() == candidate.getNumConstraints()
    assert all(
        standard.getConstraintParameters(i) == candidate.getConstraintParameters(i)
        for i in range(standard.getNumConstraints())
    )
    assert standard.getDefaultPeriodicBoxVectors() == candidate.getDefaultPeriodicBoxVectors()
    assert sum(isinstance(force, nv.NonbondedForce) for force in candidate.getForces()) == 1
    assert not any(
        isinstance(force, (mm.NonbondedForce, mm.CustomNonbondedForce))
        for force in candidate.getForces()
    )
    source_force = next(
        force for force in standard.getForces() if isinstance(force, mm.NonbondedForce)
    )
    target_force = next(
        force for force in candidate.getForces() if isinstance(force, nv.NonbondedForce)
    )
    assert (
        source_force.getExceptionsUsePeriodicBoundaryConditions()
        == target_force.getExceptionsUsePeriodicBoundaryConditions()
    )
    assert source_force.getNumExceptions() == target_force.getNumExceptions()
    source_barostat = next(
        force for force in standard.getForces() if isinstance(force, mm.MonteCarloBarostat)
    )
    # The public plugin barostat is a unit-converting factory, not a Python type.
    barostat_type = type(
        nv.MonteCarloBarostat(
            source_barostat.getDefaultPressure(), source_barostat.getDefaultTemperature()
        )
    )
    # Physical bonds and original alchemical exception bonds remain byte-identical
    # XML definitions; the converter only replaces nonbonded terms and barostat.
    replaced_types = (mm.NonbondedForce, mm.CustomNonbondedForce, mm.MonteCarloBarostat)
    source_retained = Counter(
        mm.XmlSerializer.serialize(force)
        for force in standard.getForces()
        if not isinstance(force, replaced_types)
    )
    target_retained = Counter(
        mm.XmlSerializer.serialize(force)
        for force in candidate.getForces()
        if not isinstance(force, (nv.NonbondedForce, barostat_type))
    )
    assert source_retained == target_retained
    target_barostat = next(
        force for force in candidate.getForces() if isinstance(force, barostat_type)
    )
    assert source_barostat.getDefaultPressure() == target_barostat.getDefaultPressure()
    assert source_barostat.getDefaultTemperature() == target_barostat.getDefaultTemperature()
    assert source_barostat.getFrequency() == target_barostat.getFrequency()
    assert source_barostat.getForceGroup() == target_barostat.getForceGroup()
    output = simulation.run(
        system=candidate,
        stock_system=standard,
        positions=prepared["hybrid_positions"],
        selection_indices=prepared["selection_indices"],
        dry=True,
        scratch_basepath=tmp_path,
        shared_basepath=tmp_path,
    )
    sampler = output["sampler"]
    assert isinstance(sampler, CuPOHybridRepexSampler)
    assert isinstance(output["integrator"], CuPOLangevinDynamicsMove)
    assert len(sampler._cupo_standard_states) == settings.lambda_settings.lambda_windows
    assert all(not is_cupo_system(state.system) for state in sampler._cupo_standard_states)
    expected_pressure = to_openmm(settings.thermo_settings.pressure)
    assert expected_pressure is not None
    assert all(state.pressure == expected_pressure for state in sampler._thermodynamic_states)
