# Copyright (c) 2026 NVIDIA CORPORATION
# SPDX-License-Identifier: MIT
"""Exercise real shared setup and cuPO state selection without loading cuPO."""

import sys

import numpy as np
import openmm as mm
import pytest
from openmm import unit
from openmmtools.cache import ContextCache
from openmmtools.mcmc import LangevinDynamicsMove
from openmmtools.multistate import MultiStateReporter
from openmmtools.states import ThermodynamicState

from openfe.protocols.openmm_rfe._rfe_utils.cupo import CuPOHybridRepexSampler
from openfe.protocols.openmm_rfe._rfe_utils.lambdaprotocol import LambdaProtocol
from openfe.protocols.openmm_utils.cupo_backend import UnsupportedCuPOSystem


@pytest.mark.parametrize("failure", [None, RuntimeError, KeyboardInterrupt])
def test_real_setup_loop_without_plugin(tmp_path, monkeypatch, failure):
    """Retain source pressure at setup and remove it only on minimization copies."""
    from openfe.protocols.openmm_rfe._rfe_utils import multistate

    source = mm.System()
    source.addParticle(12)
    source.addParticle(12)
    protocol = LambdaProtocol(windows=3)
    force = mm.CustomBondForce("0")
    force.setUsesPeriodicBoundaryConditions(True)
    for name in protocol.functions:
        force.addGlobalParameter(name, 0)
    force.addBond(0, 1, [])
    source.addForce(force)
    expected_pressure = 1 * unit.bar
    temperature = 298.15 * unit.kelvin
    source.addForce(mm.MonteCarloBarostat(expected_pressure, temperature))
    source.setDefaultPeriodicBoxVectors(mm.Vec3(3, 0, 0), mm.Vec3(0, 3, 0), mm.Vec3(0, 0, 3))
    assert ThermodynamicState(source, temperature=temperature).pressure == expected_pressure
    original = mm.XmlSerializer.serialize(source)
    before_plugin = sys.modules.get("nv_openmm_plugin")
    sampler = CuPOHybridRepexSampler(
        hybrid_system=source,
        hybrid_positions=np.array([[0, 0, 0], [0.2, 0, 0]]) * unit.nanometer,
        mcmc_moves=LangevinDynamicsMove(n_steps=1),
        number_of_iterations=1,
        online_analysis_interval=None,
    )
    calls = []
    minimize = multistate.minimize

    def checked_minimize(state, sample, **kwargs):
        calls.append(state)
        assert state.pressure == expected_pressure
        if failure is not None and len(calls) == 2:
            raise failure("setup loop interrupted")
        return minimize(state, sample, **kwargs)

    monkeypatch.setattr(multistate, "minimize", checked_minimize)
    reporter = MultiStateReporter(tmp_path / "simulation.nc", checkpoint_interval=1)
    try:
        options = dict(
            reporter=reporter,
            lambda_protocol=protocol,
            endstates=False,
            minimization_steps=None,
            stock_system=source,
        )
        if failure is not None:
            with pytest.raises(failure, match="setup loop interrupted"):
                sampler.setup(**options)
            assert len(calls) == 2
            assert not hasattr(sampler, "_cupo_standard_states")
            with pytest.raises(RuntimeError, match="standard-force states"):
                sampler.minimize(max_iterations=1)
        else:
            sampler.setup(**options)
            assert len(sampler._cupo_standard_states) == len(protocol.lambda_schedule)
            assert calls == sampler._cupo_standard_states
            for value, state in zip(protocol.lambda_schedule, calls, strict=True):
                assert state.pressure == expected_pressure
                assert type(state.system.getForce(0)) is mm.CustomBondForce
                for name, function in protocol.functions.items():
                    assert getattr(state, name) == function(value)
            assert sampler.n_replicas == 3
            context_cache = ContextCache(platform=mm.Platform.getPlatformByName("CPU"))
            get_context = context_cache.get_context
            minimization_states = []

            def check_minimization_copy(state, integrator):
                minimization_states.append(state)
                assert state.pressure is None
                assert not any(
                    isinstance(force, mm.MonteCarloBarostat) for force in state.system.getForces()
                )
                return get_context(state, integrator)

            monkeypatch.setattr(context_cache, "get_context", check_minimization_copy)
            sampler.energy_context_cache = context_cache
            try:
                sampler._minimize_replica(
                    0, tolerance=1 * unit.kilojoule_per_mole / unit.nanometer, max_iterations=1
                )
                assert len(minimization_states) == 1
                assert all(minimization_states[0] is not state for state in calls)
                assert all(state.pressure == expected_pressure for state in calls)
            finally:
                context_cache.empty()
        assert not hasattr(sampler, "_cupo_stock_template")
        assert mm.XmlSerializer.serialize(source) == original
        assert sys.modules.get("nv_openmm_plugin") is before_plugin
    finally:
        reporter.close()


@pytest.mark.parametrize("endstates", [False, True])
def test_cupo_setup_validates_positional_endstates_and_cleans_template(monkeypatch, endstates):
    from openfe.protocols.openmm_rfe._rfe_utils import cupo
    from openfe.protocols.openmm_rfe._rfe_utils.multistate import HybridCompatibilityMixin

    sampler = object.__new__(cupo.CuPOHybridRepexSampler)
    source = object()
    protocol = object()
    template = object()
    monkeypatch.setattr(cupo, "ThermodynamicState", lambda *args, **kwargs: template)
    monkeypatch.setattr(cupo, "CompoundThermodynamicState", lambda *args, **kwargs: template)
    monkeypatch.setattr(cupo.RelativeAlchemicalState, "from_system", lambda system: None)
    seen = []

    def setup(self, *args):
        seen.append(args)
        assert self._cupo_stock_template is template
        return "configured"

    monkeypatch.setattr(HybridCompatibilityMixin, "setup", setup)
    if endstates:
        with pytest.raises(UnsupportedCuPOSystem, match="endpoint"):
            sampler.setup(None, protocol, 300 * unit.kelvin, 3, True, stock_system=source)
        assert seen == []
        assert not hasattr(sampler, "_cupo_standard_states")
    else:
        assert (
            sampler.setup(None, protocol, 300 * unit.kelvin, 3, False, stock_system=source)
            == "configured"
        )
        assert seen[0][4] is False
        assert sampler._cupo_standard_states == []
    assert not hasattr(sampler, "_cupo_stock_template")


def test_standard_sampler_minimization_hook_is_identity():
    from openfe.protocols.openmm_rfe._rfe_utils.multistate import HybridRepexSampler

    sampler = object.__new__(HybridRepexSampler)
    state = object()
    assert sampler._prepare_minimization_state(state, 0.5, None) is state
    assert not hasattr(sampler, "_cupo_standard_states")


@pytest.mark.parametrize(
    "constructor", ["ThermodynamicState", "CompoundThermodynamicState", "alchemical"]
)
def test_cupo_setup_constructor_failure_does_not_enable_minimization(monkeypatch, constructor):
    from openfe.protocols.openmm_rfe._rfe_utils import cupo

    sampler = object.__new__(cupo.CuPOHybridRepexSampler)
    monkeypatch.setattr(cupo, "ThermodynamicState", lambda *args, **kwargs: object())
    monkeypatch.setattr(cupo, "CompoundThermodynamicState", lambda *args, **kwargs: object())
    monkeypatch.setattr(cupo.RelativeAlchemicalState, "from_system", lambda source: object())

    def fail(*args, **kwargs):
        raise ValueError("template construction failed")

    if constructor == "alchemical":
        monkeypatch.setattr(cupo.RelativeAlchemicalState, "from_system", fail)
    else:
        monkeypatch.setattr(cupo, constructor, fail)
    with pytest.raises(ValueError, match="template construction failed"):
        sampler.setup(None, object(), endstates=False, stock_system=object())
    assert not hasattr(sampler, "_cupo_standard_states")
    assert not hasattr(sampler, "_cupo_stock_template")
    with pytest.raises(RuntimeError, match="standard-force states"):
        sampler.minimize(max_iterations=1)


@pytest.mark.parametrize("max_iterations", [0, 7])
@pytest.mark.parametrize("failure", ["Particle coordinate is NaN", "unrelated FIRE failure"])
def test_standard_force_minimization_recovers_only_coordinate_nan(
    monkeypatch, max_iterations, failure
):
    """Reset coordinates before the upstream L-BFGS fallback; preserve other errors."""
    from types import SimpleNamespace

    from openfe.protocols.openmm_rfe._rfe_utils import cupo

    events = []
    original_error = RuntimeError(failure)
    original_state = SimpleNamespace(pressure=1 * unit.bar)
    positions = np.zeros((1, 3)) * unit.nanometer
    context = object()
    tolerance = 1 * unit.kilojoule_per_mole / unit.nanometer

    def step(count):
        events.append(("fire", count))
        raise original_error

    fire = SimpleNamespace(step=step, getGlobalVariableByName=lambda name: 0)
    sample = SimpleNamespace(
        positions=positions,
        apply_to_context=lambda ctx: events.append(("reset", ctx)),
        update_from_context=lambda ctx: events.append(("update", ctx)),
    )

    def get_context(state, integrator):
        assert state is not original_state
        assert state.pressure is None
        return context, fire

    def fallback(ctx, tol, iterations):
        assert ctx is context
        assert tol == tolerance
        assert iterations == max_iterations
        assert events[-1] == ("reset", context)
        events.append(("fallback", iterations))

    monkeypatch.setattr(cupo, "FIREMinimizationIntegrator", lambda **kwargs: fire)
    monkeypatch.setattr(
        cupo, "LocalEnergyMinimizer", SimpleNamespace(minimize=fallback), raising=False
    )
    sampler = object.__new__(CuPOHybridRepexSampler)
    sampler._cupo_standard_states = [original_state]
    sampler._replica_thermodynamic_states = [0]
    sampler._sampler_states = [sample]
    sampler.energy_context_cache = SimpleNamespace(get_context=get_context)
    if "nan" in failure.lower():
        assert sampler._minimize_replica(0, tolerance, max_iterations) is positions
        assert [event[0] for event in events] == ["reset", "fire", "reset", "fallback", "update"]
    else:
        with pytest.raises(RuntimeError) as caught:
            sampler._minimize_replica(0, tolerance, max_iterations)
        assert caught.value is original_error
        assert [event[0] for event in events] == ["reset", "fire"]
    assert original_state.pressure == 1 * unit.bar


@pytest.mark.parametrize("selected_coordinates", [False, True])
def test_protocol_reporter_layout_for_structural_analysis(tmp_path, selected_coordinates):
    """Structural analysis needs selected coordinates in the analysis file."""
    from netCDF4 import Dataset
    from openmm import app
    from openmmtools.states import SamplerState

    from openfe.protocols.openmm_rfe import RelativeHybridTopologyProtocol
    from openfe.protocols.openmm_rfe.hybridtop_units import (
        HybridTopologyMultiStateAnalysisUnit,
        HybridTopologyMultiStateSimulationUnit,
    )

    settings = RelativeHybridTopologyProtocol.default_settings()
    interval = settings.simulation_settings.time_per_iteration
    settings.output_settings.checkpoint_interval = interval
    settings.output_settings.positions_write_frequency = interval
    positions = np.array([[0.0, 0.0, 0.0], [0.14, 0.0, 0.0], [0.14, 0.14, 0.0]])
    topology = app.Topology()
    residue = topology.addResidue("LIG", topology.addChain())
    atoms = [
        topology.addAtom(name, element, residue)
        for name, element in [
            ("C1", app.element.carbon),
            ("C2", app.element.carbon),
            ("O1", app.element.oxygen),
        ]
    ]
    topology.addBond(atoms[0], atoms[1])
    topology.addBond(atoms[1], atoms[2])
    pdb = tmp_path / "hybrid.pdb"
    with pdb.open("w") as stream:
        app.PDBFile.writeFile(topology, positions * unit.nanometer, stream)
    indices = np.arange(3) if selected_coordinates else np.array([], dtype=int)
    reporter = HybridTopologyMultiStateSimulationUnit._get_reporter(
        tmp_path, indices, settings.output_settings, settings.simulation_settings
    )
    reporter.open(mode="w")
    try:
        reporter.write_mcmc_moves(
            [LangevinDynamicsMove(timestep=4 * unit.femtosecond, n_steps=625)] * 2
        )
        for iteration in range(3):
            samples = [
                SamplerState(
                    (positions + [0.01 * iteration, 0, 0]) * unit.nanometer,
                    box_vectors=np.eye(3) * 3 * unit.nanometer,
                )
                for _ in range(2)
            ]
            reporter.write_sampler_states(samples, iteration)
            reporter.write_replica_thermodynamic_states([0, 1], iteration)
            reporter.write_energies(np.zeros((2, 2)), np.ones((2, 2)), np.empty((2, 0)), iteration)
            reporter.write_last_iteration(iteration)
    finally:
        reporter.close()
    trajectory = tmp_path / settings.output_settings.output_filename
    with Dataset(trajectory) as data:
        assert ("atom" in data.dimensions) == selected_coordinates
        assert ("positions" in data.variables) == selected_coordinates
    result = HybridTopologyMultiStateAnalysisUnit._structural_analysis(
        pdb_file=pdb,
        trj_file=trajectory,
        output_directory=tmp_path,
        dry=True,
        ligand_resnames=["LIG"],
    )
    if selected_coordinates:
        assert "structural_analysis_error" not in result
        with np.load(result["structural_analysis"]) as data:
            assert data["ligand_RMSD"].shape == (2, 3)
            assert np.isfinite(data["ligand_RMSD"]).all()
            assert np.isfinite(data["ligand_COM_drift"]).all()
    else:
        assert "atom" in result["structural_analysis_error"]
