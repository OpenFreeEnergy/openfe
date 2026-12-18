# Copyright (c) 2026 NVIDIA CORPORATION
# SPDX-License-Identifier: MIT
"""Opt-in CUDA regressions on externally supplied prepared TYK2 fixtures."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import openmm as mm
import pytest
from openmm import unit

from openfe.protocols.openmm_rfe._rfe_utils.cupo import CuPOLangevinDynamicsMove
from openfe.protocols.openmm_rfe._rfe_utils.lambdaprotocol import (
    LambdaProtocol,
    RelativeAlchemicalState,
)
from openfe.protocols.openmm_utils.cupo_backend import convert_system, is_cupo_system
from openfe.protocols.openmm_utils.serialization import deserialize

pytestmark = pytest.mark.skipif(
    not os.environ.get("OPENFE_CUPO_TEST_SYSTEM"),
    reason="Set prepared TYK2 fixture paths for CUDA checks",
)


@pytest.fixture
def prepared():
    source = deserialize(Path(os.environ["OPENFE_CUPO_TEST_SYSTEM"]))
    data = np.load(os.environ["OPENFE_CUPO_TEST_STATES"])
    return source, data


def test_all_states_forces_energy_serialization_and_molecules(prepared):
    source, data = prepared
    original = mm.XmlSerializer.serialize(source)
    positions = data["positions"][5] * unit.nanometer
    candidate = convert_system(source, backend="cupo", positions=positions)
    assert is_cupo_system(candidate)
    import nv_openmm_plugin as nv

    assert sum(isinstance(force, nv.NonbondedForce) for force in candidate.getForces()) == 1
    assert not any(
        isinstance(force, (mm.NonbondedForce, mm.CustomNonbondedForce))
        for force in candidate.getForces()
    )
    source_native = next(f for f in source.getForces() if isinstance(f, mm.NonbondedForce))
    target_native = next(f for f in candidate.getForces() if isinstance(f, nv.NonbondedForce))
    assert (
        target_native.getExceptionsUsePeriodicBoundaryConditions()
        == source_native.getExceptionsUsePeriodicBoundaryConditions()
    )
    assert mm.XmlSerializer.serialize(source) == original
    xml = mm.XmlSerializer.serialize(candidate)
    assert mm.XmlSerializer.serialize(mm.XmlSerializer.deserialize(xml)) == xml
    contexts = []
    integrators = []
    for system in [source, candidate]:
        integrator = mm.LangevinMiddleIntegrator(298.15, 1, 0.004)
        context = mm.Context(
            system,
            integrator,
            mm.Platform.getPlatformByName("CUDA"),
            {"Precision": "mixed", "DeterministicForces": "true"},
        )
        context.setPositions(positions)
        context.setPeriodicBoxVectors(*data["boxes"][5])
        contexts.append(context)
        integrators.append(integrator)
    assert contexts[0].getMolecules() == contexts[1].getMolecules()
    alchemy = RelativeAlchemicalState.from_system(source)
    protocol = LambdaProtocol(windows=11)
    errors = []
    energies = []
    components = []
    vectors = []
    for lam in [*np.linspace(0, 1, 11), 0.5, 0.0]:
        alchemy.set_alchemical_parameters(lam, protocol)
        observed = []
        for context in contexts:
            alchemy.apply_to_context(context)
            state = context.getState(getEnergy=True, getForces=True)
            f = state.getForces(asNumpy=True).value_in_unit(
                unit.kilojoule_per_mole / unit.nanometer
            )
            e = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
            eonly = (
                context.getState(getEnergy=True)
                .getPotentialEnergy()
                .value_in_unit(unit.kilojoule_per_mole)
            )
            assert np.isfinite(f).all() and np.isfinite([e, eonly]).all()
            assert abs(e - eonly) / (0.00831446261815324 * 298.15) < 0.05
            observed.append((e, f))
        delta = observed[1][1] - observed[0][1]
        error = float(np.linalg.norm(delta) / max(np.linalg.norm(observed[0][1]), 1))
        assert error < 0.003
        errors.append(error)
        components.append(float(np.sqrt(np.mean(delta**2))))
        vectors.append(float(np.sqrt(np.mean(np.sum(delta**2, axis=1)))))
        energies.append(observed[1][0] - observed[0][0])
    cross = float(
        np.max(np.abs(np.asarray(energies) - energies[0])) / (0.00831446261815324 * 298.15)
    )
    assert cross < 0.05
    out = os.environ.get("OPENFE_CUPO_TEST_REPORT")
    if out:
        Path(out).write_text(
            json.dumps(
                {
                    "comparisons": 13,
                    "max_relative_force_L2": max(errors),
                    "max_component_RMSE_kjmol_nm": max(components),
                    "max_vector_RMSE_kjmol_nm": max(vectors),
                    "max_cross_state_kbt": cross,
                    "reference": "standard PME at production settings; this regression is not the expanded-cutoff qualification",
                    "absolute_energy_gate_claimed": False,
                },
                indent=2,
            )
            + "\n"
        )


def test_plugin_move_serialization_and_integrator(prepared):
    from openmmtools import states, utils

    source, data = prepared
    move = CuPOLangevinDynamicsMove(
        timestep=4 * unit.femtosecond,
        collision_rate=1 / unit.picosecond,
        n_steps=625,
        constraint_tolerance=1e-6,
    )
    restored = utils.deserialize(utils.serialize(move))
    assert type(restored) is CuPOLangevinDynamicsMove
    assert restored.n_steps == 625 and restored.constraint_tolerance == 1e-6
    integrator = restored._get_integrator(
        states.ThermodynamicState(source, temperature=298.15 * unit.kelvin)
    )
    assert "nv" in type(integrator).__module__.lower()
    assert integrator.getConstraintTolerance() == 1e-6


def test_protocol_hooks_select_plugin_and_standard_minimization(prepared, tmp_path, monkeypatch):
    from openmmtools.multistate import MultiStateReporter

    from openfe.protocols.openmm_rfe import RelativeHybridTopologyProtocol
    from openfe.protocols.openmm_rfe._rfe_utils.cupo import CuPOHybridRepexSampler
    from openfe.protocols.openmm_rfe.hybridtop_units import (
        HybridTopologyMultiStateSimulationUnit as Unit,
    )

    source, data = prepared
    positions = data["positions"][0] * unit.nanometer
    candidate = convert_system(source, backend="cupo", positions=positions)
    settings = RelativeHybridTopologyProtocol.default_settings()
    settings.simulation_settings.n_replicas = 11
    settings.alchemical_settings.endstate_dispersion_correction = False
    settings.alchemical_settings.use_dispersion_correction = False
    move = Unit._get_integrator(
        settings.integrator_settings, settings.simulation_settings, candidate
    )
    assert type(move) is CuPOLangevinDynamicsMove
    reporter = MultiStateReporter(
        tmp_path / "simulation.nc", checkpoint_storage="checkpoint.chk", checkpoint_interval=10
    )
    try:
        sampler = Unit._get_sampler(
            system=candidate,
            stock_system=source,
            positions=positions,
            lambdas=LambdaProtocol(windows=11),
            integrator=move,
            reporter=reporter,
            simulation_settings=settings.simulation_settings,
            thermo_settings=settings.thermo_settings,
            alchem_settings=settings.alchemical_settings,
            platform=mm.Platform.getPlatformByName("CUDA"),
            restart=False,
            dry=True,
        )
        assert type(sampler) is CuPOHybridRepexSampler
        assert len(sampler._cupo_standard_states) == 11
        for state in sampler._cupo_standard_states:
            assert not is_cupo_system(state.system)
        sampler.minimize(max_iterations=1)
    finally:
        reporter.close()

    # The normal protocol restarts iteration-zero storage through _get_sampler
    # and then automatically minimizes. Ensure its original states are rebuilt.
    reporter = MultiStateReporter(
        tmp_path / "simulation.nc", checkpoint_storage="checkpoint.chk", open_mode=None
    )
    try:
        restored = Unit._get_sampler(
            system=candidate,
            stock_system=source,
            positions=positions,
            lambdas=LambdaProtocol(windows=11),
            integrator=move,
            reporter=reporter,
            simulation_settings=settings.simulation_settings,
            thermo_settings=settings.thermo_settings,
            alchem_settings=settings.alchemical_settings,
            platform=mm.Platform.getPlatformByName("CUDA"),
            restart=True,
            dry=False,
        )
        assert restored.iteration == 0
        assert len(restored._cupo_standard_states) == 11
        calls = []
        monkeypatch.setattr(restored, "minimize", lambda **kwargs: calls.append("minimize"))
        monkeypatch.setattr(restored, "equilibrate", lambda *args: calls.append("equilibrate"))

        def record_production(n_iterations):
            assert isinstance(n_iterations, int) and n_iterations > 0
            calls.append("run")

        monkeypatch.setattr(restored, "run", record_production)
        from types import SimpleNamespace

        Unit._run_simulation(
            SimpleNamespace(verbose=False),
            restored,
            reporter,
            settings.simulation_settings,
            settings.integrator_settings,
            settings.output_settings,
            dry=False,
        )
        assert calls == ["minimize", "equilibrate", "run"]
    finally:
        reporter.close()

    # A same-process restore can pass accidentally because conversion registered
    # the plugin. Exercise the public sampler entry point with a cold registry.
    script = """
import sys
from openmmtools.multistate import MultiStateReporter
from openfe.protocols.openmm_rfe._rfe_utils.cupo import CuPOHybridRepexSampler
assert 'nv_openmm_plugin' not in sys.modules
reporter = MultiStateReporter(sys.argv[1], checkpoint_storage=sys.argv[2], open_mode=None)
try:
    sampler = CuPOHybridRepexSampler.from_storage(reporter)
    assert sampler.iteration == 0
    assert sampler.n_replicas == 11
finally:
    reporter.close()
"""
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(tmp_path / "simulation.nc"),
            str(tmp_path / "checkpoint.chk"),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr

    reporter = MultiStateReporter(tmp_path / "simulation.nc", checkpoint_storage="checkpoint.chk")
    try:
        restored = Unit._get_sampler(
            system=candidate,
            stock_system=source,
            positions=positions,
            lambdas=LambdaProtocol(windows=11),
            integrator=move,
            reporter=reporter,
            simulation_settings=settings.simulation_settings,
            thermo_settings=settings.thermo_settings,
            alchem_settings=settings.alchemical_settings,
            platform=mm.Platform.getPlatformByName("CUDA"),
            restart=True,
            dry=True,
        )
        assert type(restored) is CuPOHybridRepexSampler
        assert restored.iteration == 0
    finally:
        reporter.close()
