# Copyright (c) 2026 NVIDIA CORPORATION
# SPDX-License-Identifier: MIT
"""Small CPU regressions; plugin and CUDA tests are a separate opt-in suite."""

import bz2
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import openmm as mm
import pytest
from openmm import unit

from openfe.protocols.openmm_utils._cupo_geometry import check_exception_geometry
from openfe.protocols.openmm_utils.cupo_backend import UnsupportedCuPOSystem, convert_system
from openfe.protocols.openmm_utils.omm_settings import OpenMMEngineSettings, RBFEEngineSettings
from openfe.protocols.openmm_utils.serialization import deserialize


def _make_periodic_system():
    """Build a fresh minimal periodic source system for each check."""
    source = mm.System()
    for _ in range(2):
        source.addParticle(12)
    source.setDefaultPeriodicBoxVectors(mm.Vec3(3, 0, 0), mm.Vec3(0, 3, 0), mm.Vec3(0, 0, 3))
    force = mm.NonbondedForce()
    force.setNonbondedMethod(force.PME)
    force.setCutoffDistance(0.9)
    for _ in range(2):
        force.addParticle(0, 0.3, 0.1)
    force.addException(0, 1, 0, 0.3, 0)
    source.addForce(force)
    return source


def test_standard_path_is_identity_without_plugin_import():
    s = _make_periodic_system()
    before = "nv_openmm_plugin" in sys.modules
    assert convert_system(s) is s
    assert ("nv_openmm_plugin" in sys.modules) == before
    assert RBFEEngineSettings().nonbonded_backend == "stock"


def test_geometry_detects_wrapped_exception_and_handles_empty_pairs():
    box = np.diag([3, 3, 3]) * unit.nanometer
    pairs = np.array([[0, 1]])
    check_exception_geometry(pairs, np.array([[0, 0, 0], [0.2, 0, 0]]) * unit.nanometer, box)
    with pytest.raises(ValueError, match="image shifts"):
        check_exception_geometry(pairs, np.array([[0, 0, 0], [2.9, 0, 0]]) * unit.nanometer, box)
    check_exception_geometry(np.empty((0, 2), dtype=int), np.zeros((2, 3)) * unit.nanometer, box)


def test_conversion_refuses_cross_molecule_exceptions_before_importing_plugin():
    s = _make_periodic_system()
    with pytest.raises(UnsupportedCuPOSystem, match="Cross-molecule"):
        convert_system(
            s, backend="cupo", positions=np.array([[0, 0, 0], [0.2, 0, 0]]) * unit.nanometer
        )


def test_alchemical_lrc_fails_explicitly():
    s = _make_periodic_system()
    f = mm.CustomNonbondedForce("0")
    f.setNonbondedMethod(f.CutoffPeriodic)
    f.setUseLongRangeCorrection(True)
    f.addParticle([])
    f.addParticle([])
    s.addForce(f)
    with pytest.raises(UnsupportedCuPOSystem, match="dispersion correction"):
        convert_system(s, backend="cupo", positions=np.zeros((2, 3)) * unit.nanometer)


def test_missing_positions_and_ljpme_are_rejected():
    s = _make_periodic_system()
    with pytest.raises(UnsupportedCuPOSystem, match="positions"):
        convert_system(s, backend="cupo")
    s.getForce(0).setNonbondedMethod(mm.NonbondedForce.LJPME)
    with pytest.raises(UnsupportedCuPOSystem, match="LJPME"):
        convert_system(s, backend="cupo", positions=np.zeros((2, 3)) * unit.nanometer)


@pytest.mark.parametrize("suffix", [".xml", ".xml.bz2"])
def test_standard_system_file_roundtrip(tmp_path, suffix):
    s = _make_periodic_system()
    xml = mm.XmlSerializer.serialize(s)
    path = tmp_path / ("system" + suffix)
    path.write_bytes(bz2.compress(xml.encode()) if suffix.endswith("bz2") else xml.encode())
    assert mm.XmlSerializer.serialize(deserialize(path)) == xml


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("change_policy", [False, True])
def test_converter_preserves_exception_distance_policy(monkeypatch, periodic, change_policy):
    from openfe.protocols.openmm_utils import cupo_backend

    source = _make_periodic_system()
    source.getForce(0).setExceptionsUsePeriodicBoundaryConditions(periodic)
    bond = mm.HarmonicBondForce()
    bond.addBond(0, 1, 0.2, 100)
    source.addForce(bond)
    original = mm.XmlSerializer.serialize(source)

    def convert(cloned, **kwargs):
        target = cloned.getForce(0)
        assert target.getExceptionsUsePeriodicBoundaryConditions() == periodic
        if change_policy:
            target.setExceptionsUsePeriodicBoundaryConditions(not periodic)
        return target

    monkeypatch.setitem(
        sys.modules,
        "nv_openmm_plugin",
        SimpleNamespace(
            NonbondedForce=SimpleNamespace(AutoBoxSafety=1.0),
            MonteCarloBarostat=mm.MonteCarloBarostat,
        ),
    )
    monkeypatch.setattr(
        cupo_backend, "load_converter", lambda: (SimpleNamespace(convert_to_plugin=convert), {})
    )
    positions = np.array([[0, 0, 0], [0.2, 0, 0]]) * unit.nanometer
    if change_policy:
        with pytest.raises(UnsupportedCuPOSystem, match="exception-distance policy"):
            convert_system(source, backend="cupo", positions=positions)
    else:
        result = convert_system(source, backend="cupo", positions=positions)
        assert result.getForce(0).getExceptionsUsePeriodicBoundaryConditions() == periodic
        with pytest.raises(UnsupportedCuPOSystem, match="does not expose"):
            convert_system(
                source, backend="cupo", positions=positions, force_quantization_step=0.001
            )
    assert mm.XmlSerializer.serialize(source) == original


def test_cupo_controls_are_rbfe_only():
    from openfe.protocols.openmm_rfe import RelativeHybridTopologyProtocol

    engine = RBFEEngineSettings(nonbonded_backend="cupo")
    assert engine.cupo_method == "Prolate"
    settings = RelativeHybridTopologyProtocol.default_settings()
    settings.engine_settings = engine
    assert settings.engine_settings.nonbonded_backend == "cupo"
    with pytest.raises(ValueError):
        OpenMMEngineSettings(nonbonded_backend="cupo")
    with pytest.raises(ValueError):
        OpenMMEngineSettings(cupo_method="PME")


@pytest.mark.parametrize("protocol", ["abfe", "afe", "septop", "md"])
def test_other_protocols_reject_rbfe_cupo_settings(protocol):
    from openfe.protocols.openmm_afe import AbsoluteBindingProtocol, AbsoluteSolvationProtocol
    from openfe.protocols.openmm_md import PlainMDProtocol
    from openfe.protocols.openmm_septop import SepTopProtocol

    cls = {
        "abfe": AbsoluteBindingProtocol,
        "afe": AbsoluteSolvationProtocol,
        "septop": SepTopProtocol,
        "md": PlainMDProtocol,
    }[protocol]
    settings = cls.default_settings()
    field = "solvent_engine_settings" if protocol == "afe" else "engine_settings"
    with pytest.raises(ValueError):
        setattr(settings, field, RBFEEngineSettings(nonbonded_backend="cupo"))
    if protocol == "afe":
        with pytest.raises(ValueError):
            settings.vacuum_engine_settings = RBFEEngineSettings(nonbonded_backend="cupo")
    with pytest.raises(ValueError):
        getattr(settings, field).nonbonded_backend = "cupo"


def test_rbfe_accepts_original_standard_engine_settings():
    from openfe.protocols.openmm_rfe import RelativeHybridTopologyProtocol

    settings = RelativeHybridTopologyProtocol.default_settings()
    settings.engine_settings = OpenMMEngineSettings(compute_platform="cpu")
    assert settings.engine_settings.nonbonded_backend == "stock"
    assert settings.engine_settings.compute_platform == "cpu"


@pytest.mark.parametrize("shift", [[0, 0, 0], [0, 1, 0], [1, 0, -1]])
def test_geometry_handles_reduced_triclinic_box(shift):
    box = np.array([[3.0, 0, 0], [1.2, 2.8, 0], [-0.9, 1.1, 2.6]])
    positions = np.array([[0.0, 0, 0], [0.2, 0.1, 0.15] + np.asarray(shift) @ box])
    if any(shift):
        with pytest.raises(ValueError, match="image shifts"):
            check_exception_geometry(
                np.array([[0, 1]]), positions * unit.nanometer, box * unit.nanometer
            )
    else:
        check_exception_geometry(
            np.array([[0, 1]]), positions * unit.nanometer, box * unit.nanometer
        )


@pytest.mark.parametrize(
    "box",
    [
        [[3.0, 0, 0], [1.6, 2.8, 0], [0, 0, 2.6]],
        [[3.0, 0, 0], [0, 2.8, 0], [1.6, 0, 2.6]],
        [[3.0, 0, 0], [0, 2.8, 0], [0, 1.5, 2.6]],
        [[3.0, 0.1, 0], [0, 2.8, 0], [0, 0, 2.6]],
        [[3.0, 0, 0], [0, 0, 0], [0, 0, 2.6]],
        [[3.0, 0, 0], [0, 2.8, 0], [0, 0, float("nan")]],
        [[3.0, 0], [0, 3.0]],
    ],
)
def test_geometry_rejects_unsupported_box_even_without_exceptions(box):
    with pytest.raises(ValueError, match="reduced OpenMM box"):
        check_exception_geometry(
            np.empty((0, 2), dtype=int),
            np.zeros((2, 3)) * unit.nanometer,
            np.asarray(box) * unit.nanometer,
        )


def test_plugin_detection_uses_forces_not_loaded_modules(monkeypatch):
    from openfe.protocols.openmm_utils.cupo_backend import is_cupo_system

    monkeypatch.setitem(
        sys.modules, "nv_openmm_plugin", SimpleNamespace(NonbondedForce=mm.CustomBondForce)
    )
    stock = mm.System()
    stock.addForce(mm.CustomBondForce("0"))
    assert not is_cupo_system(stock)


def test_plugin_force_detected_without_loaded_wrapper(monkeypatch):
    import builtins

    from openfe.protocols.openmm_utils.cupo_backend import is_cupo_system

    force_type = type("NonbondedForce", (), {"__module__": "nvplugin"})
    plugin = SimpleNamespace(NonbondedForce=force_type)
    original = builtins.__import__

    def importing(name, *args, **kwargs):
        return plugin if name == "nv_openmm_plugin" else original(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "nv_openmm_plugin", raising=False)
    monkeypatch.setattr(builtins, "__import__", importing)
    assert is_cupo_system(SimpleNamespace(getForces=lambda: [force_type()]))


def test_restart_minimization_fails_before_collective_work(monkeypatch):
    from openfe.protocols.openmm_rfe._rfe_utils.cupo import CuPOHybridRepexSampler
    from openfe.protocols.openmm_rfe._rfe_utils.multistate import HybridRepexSampler

    restored = CuPOHybridRepexSampler()
    monkeypatch.setattr(
        HybridRepexSampler, "from_storage", classmethod(lambda cls, storage: restored)
    )
    monkeypatch.setitem(sys.modules, "nv_openmm_plugin", SimpleNamespace())
    assert CuPOHybridRepexSampler.from_storage(object()) is restored
    with pytest.raises(RuntimeError, match="Post-restart minimization.*setup"):
        restored.minimize()


def test_geometry_failure_is_collected_before_raising(monkeypatch):
    from openfe.protocols.openmm_rfe._rfe_utils import cupo
    from openfe.protocols.openmm_rfe._rfe_utils.multistate import HybridRepexSampler

    sampler = cupo.CuPOHybridRepexSampler()
    sampler._sampler_states = [None, None]
    monkeypatch.setattr(HybridRepexSampler, "_propagate_replicas", lambda self: None)

    def check(replica):
        if replica == 1:
            raise ValueError("injected image shift")

    def distribute(task, replicas, **kwargs):
        assert kwargs == {"send_results_to": "all", "propagate_exceptions_to": "all"}
        return [task(i) for i in replicas]

    monkeypatch.setattr(sampler, "_check_replica_geometry", check)
    monkeypatch.setattr(cupo.mpiplus, "distribute", distribute)
    with pytest.raises(ValueError, match="replica 1.*injected image shift"):
        sampler._propagate_replicas()


@pytest.mark.parametrize("phase", ["_propagate_replicas", "_compute_energies"])
def test_geometry_failure_reaches_both_mpi_ranks(phase):
    launcher = shutil.which("mpiexec") or str(Path(sys.executable).parent / "mpiexec")
    if not Path(launcher).is_file():
        pytest.skip("MPI launcher not installed")
    code = """
import sys
from mpi4py import MPI
from openfe.protocols.openmm_rfe._rfe_utils.cupo import CuPOHybridRepexSampler
from openfe.protocols.openmm_rfe._rfe_utils.multistate import HybridRepexSampler
HybridRepexSampler._propagate_replicas = lambda self: None
HybridRepexSampler._compute_energies = lambda self: None
sampler = CuPOHybridRepexSampler()
sampler._sampler_states = [None, None]
def check(replica):
    if replica == 1:
        raise ValueError("injected image shift on nonzero rank")
sampler._check_replica_geometry = check
try:
    getattr(sampler, sys.argv[1])()
except ValueError as error:
    assert "replica 1" in str(error)
    print("SAFE_FAILURE", MPI.COMM_WORLD.rank, flush=True)
else:
    raise AssertionError("failure was not propagated")
MPI.COMM_WORLD.Barrier()
"""
    env = os.environ.copy()
    env.update(
        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", HYDRA_LAUNCHER="fork"
    )
    result = subprocess.run(
        [launcher, "-n", "2", sys.executable, "-c", code, phase],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=45,
    )
    assert result.returncode == 0, result.stdout
    assert "SAFE_FAILURE 0" in result.stdout and "SAFE_FAILURE 1" in result.stdout


@pytest.mark.parametrize(
    "options, message",
    [
        ({"endstates": True}, "LJPME"),
        ({"sampler_method": "sams"}, "replica exchange"),
        ({"sampler_method": "independent"}, "replica exchange"),
        (
            {
                "alchemical_settings": SimpleNamespace(
                    endstate_dispersion_correction=True, use_dispersion_correction=False
                )
            },
            "LJPME",
        ),
        (
            {
                "alchemical_settings": SimpleNamespace(
                    endstate_dispersion_correction=False, use_dispersion_correction=True
                )
            },
            "dispersion correction",
        ),
    ],
)
def test_shared_validation_rejects_unsupported_options(options, message):
    from openfe.protocols.openmm_utils.cupo_backend import validate_cupo_configuration

    with pytest.raises(UnsupportedCuPOSystem, match=message):
        validate_cupo_configuration(**options)


def test_shared_validation_accepts_original_rbfe_configuration():
    from openfe.protocols.openmm_utils.cupo_backend import validate_cupo_configuration

    assert (
        validate_cupo_configuration(
            alchemical_settings=SimpleNamespace(
                endstate_dispersion_correction=False, use_dispersion_correction=False
            )
        )
        is None
    )


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_refactored_increment_rejects_invalid_values(value):
    from openfe.protocols.openmm_utils.cupo_backend import _apply_force_increment

    with pytest.raises(ValueError, match="finite and positive"):
        _apply_force_increment(object(), value)


def test_force_increment_and_barostat_preserve_settings():
    from openfe.protocols.openmm_utils.cupo_backend import _apply_force_increment, _replace_barostat

    calls = []
    _apply_force_increment(SimpleNamespace(setForceQuantizationStep=calls.append), 0.001)
    assert calls == [0.001]
    _apply_force_increment(object(), None)
    source = _make_periodic_system()
    barostat = mm.MonteCarloBarostat(1 * unit.bar, 298.15 * unit.kelvin, 25)
    barostat.setRandomNumberSeed(123)
    barostat.setForceGroup(4)
    barostat.setName("original pressure control")
    source.addForce(barostat)

    def replacement(pressure, temperature, *, frequency, seed):
        result = mm.MonteCarloBarostat(pressure, temperature, frequency)
        result.setRandomNumberSeed(seed)
        return result

    _replace_barostat(source, SimpleNamespace(MonteCarloBarostat=replacement))
    observed = source.getForce(source.getNumForces() - 1)
    assert observed.getFrequency() == 25
    assert observed.getRandomNumberSeed() == 123
    assert observed.getForceGroup() == 4
    assert observed.getName() == "original pressure control"
    assert observed.getDefaultPressure() == 1 * unit.bar
    assert observed.getDefaultTemperature() == 298.15 * unit.kelvin


@pytest.fixture
def example_runner_path():
    path = Path(__file__).parents[5] / "examples/cupo_rbfe/run.py"
    if not path.is_file():
        pytest.skip("Source-checkout example is not installed in the wheel")
    return path


@pytest.fixture
def example_runner(example_runner_path):
    path = example_runner_path
    spec = importlib.util.spec_from_file_location("_cupo_example_regression", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_rbfe_engine_rejects_invalid_increment(value):
    with pytest.raises(ValueError, match="finite and positive"):
        RBFEEngineSettings(nonbonded_backend="cupo", cupo_force_quantization_step=value)


def test_example_fresh_requires_all_inputs(example_runner, tmp_path):
    with pytest.raises(SystemExit) as error:
        example_runner.parse_arguments(["fresh", "--output", str(tmp_path / "run")])
    assert error.value.code == 2


def test_example_creates_same_standard_protocol_on_cpu(example_runner, tmp_path, monkeypatch):
    runner = example_runner
    source = _make_periodic_system()
    globals_force = mm.CustomBondForce("0")
    for name in runner.LambdaProtocol().functions:
        globals_force.addGlobalParameter(name, 0)
    globals_force.addBond(0, 1, [])
    source.addForce(globals_force)
    source_path = tmp_path / "system.xml"
    source_path.write_text(mm.XmlSerializer.serialize(source))
    states_path = tmp_path / "states.npz"
    positions = np.array([[[0, 0, 0], [0.2, 0, 0]]] * 2)
    np.savez(
        states_path,
        positions=positions,
        velocities=np.zeros_like(positions),
        boxes=np.array([np.diag([3.0, 3, 3])] * 2),
    )
    schedule = tmp_path / "lambda.json"
    schedule.write_text("[0, 1]")
    args = runner.parse_arguments(
        [
            "fresh",
            "--backend",
            "standard",
            "--output",
            str(tmp_path / "run"),
            "--prepared-system",
            str(source_path),
            "--prepared-states",
            str(states_path),
            "--lambda-schedule",
            str(schedule),
        ]
    )
    calls = {}
    reporter = SimpleNamespace(close=lambda: calls.update(closed=True))
    monkeypatch.setattr(runner, "MultiStateReporter", lambda *a, **kw: reporter)

    class Sampler:
        def __init__(self, **kwargs):
            calls.update(kwargs)

        def create(self, **kwargs):
            calls.update(kwargs)

    monkeypatch.setattr(runner, "HybridRepexSampler", Sampler)
    original_rng = np.random.get_state()
    try:
        sampler, result, observed_reporter = runner.create_fresh_run(args, None, 0)
    finally:
        np.random.set_state(original_rng)
    assert isinstance(sampler, Sampler) and observed_reporter is reporter
    assert len(calls["thermodynamic_states"]) == 2
    assert calls["replica_mixing_scheme"] == "swap-all"
    move = calls["mcmc_moves"]
    assert move.n_steps == 625 and move.timestep == 4 * unit.femtosecond
    assert move.constraint_tolerance == 1e-6
    assert result["backend"] == "standard" and result["lambda_schedule"] == [0, 1]
    assert result["converter"] is None and result["convergence_claim"] is False


@pytest.mark.parametrize("mismatch", ["iteration", "assignments", "process_count"])
def test_restart_metadata_rejection_closes_reporter(
    example_runner, tmp_path, monkeypatch, mismatch
):
    runner = example_runner
    result = {
        "backend": "standard",
        "iteration": 50,
        "replica_assignments": [0, 1],
        "mpi_processes": 1,
        "restarts": [],
    }
    (tmp_path / "run.json").write_text(json.dumps(result))
    args = runner.parse_arguments(["restart", "--output", str(tmp_path)])
    closed = []
    reporter = SimpleNamespace(close=lambda: closed.append(True))
    sampler = SimpleNamespace(
        iteration=49 if mismatch == "iteration" else 50,
        _replica_thermodynamic_states=np.array([1, 0] if mismatch == "assignments" else [0, 1]),
    )
    monkeypatch.setattr(runner, "MultiStateReporter", lambda *a, **kw: reporter)
    monkeypatch.setattr(
        runner, "HybridRepexSampler", SimpleNamespace(from_storage=lambda r: sampler)
    )
    comm = SimpleNamespace(size=2) if mismatch == "process_count" else None
    with pytest.raises((RuntimeError, ValueError)):
        runner.restart_run(args, comm, 0)
    assert closed == [True]


@pytest.mark.parametrize(
    "token", ["NvNonbondedForce", "NvMonteCarloBarostat", "NvLangevinMiddleIntegrator"]
)
def test_xml_plugin_registration_tokens(token, monkeypatch):
    import builtins

    from openfe.protocols.openmm_utils.serialization import _deserialize_xml

    imported = []
    original = builtins.__import__

    def importing(name, *args, **kwargs):
        if name == "nv_openmm_plugin":
            imported.append(name)
            return SimpleNamespace()
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", importing)
    sentinel = object()
    monkeypatch.setattr(mm.XmlSerializer, "deserialize", lambda value: sentinel)
    assert _deserialize_xml(f'<Force type="{token}"/>') is sentinel
    assert imported == ["nv_openmm_plugin"]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_geometry_rejects_nonfinite_coordinates(value):
    positions = np.zeros((2, 3))
    positions[1, 0] = value
    with pytest.raises(ValueError, match="finite.*positions"):
        check_exception_geometry(
            np.array([[0, 1]]), positions * unit.nanometer, np.eye(3) * 3 * unit.nanometer
        )


@pytest.mark.parametrize("shape", [(3,), (2, 2), (2, 4)])
def test_geometry_rejects_invalid_coordinate_shape(shape):
    with pytest.raises(ValueError, match="finite.*positions"):
        check_exception_geometry(
            np.empty((0, 2), dtype=int),
            np.zeros(shape) * unit.nanometer,
            np.eye(3) * 3 * unit.nanometer,
        )


def test_serial_restart_rejects_checkpoint_created_with_multiple_processes(
    example_runner, tmp_path, monkeypatch
):
    runner = example_runner
    result = {
        "backend": "standard",
        "iteration": 50,
        "replica_assignments": [0, 1],
        "mpi_processes": 4,
        "restarts": [],
    }
    (tmp_path / "run.json").write_text(json.dumps(result))
    args = runner.parse_arguments(["restart", "--output", str(tmp_path)])
    closed = []
    reporter = SimpleNamespace(close=lambda: closed.append(True))
    sampler = SimpleNamespace(iteration=50, _replica_thermodynamic_states=np.array([0, 1]))
    monkeypatch.setattr(runner, "MultiStateReporter", lambda *a, **kw: reporter)
    monkeypatch.setattr(
        runner, "HybridRepexSampler", SimpleNamespace(from_storage=lambda r: sampler)
    )
    with pytest.raises(ValueError, match="same process count"):
        runner.restart_run(args, None, 0)
    assert closed == [True]


def test_existing_output_directory_rejected_before_loading_inputs(example_runner, tmp_path):
    with pytest.raises(RuntimeError, match="output directory.*FileExistsError"):
        example_runner.create_fresh_run(SimpleNamespace(output=tmp_path), None, 0)


def test_output_directory_failure_reaches_both_mpi_ranks(tmp_path, example_runner_path):
    launcher = shutil.which("mpiexec") or str(Path(sys.executable).parent / "mpiexec")
    if not Path(launcher).is_file():
        pytest.skip("MPI launcher not installed")
    code = """
import importlib.util, sys
from pathlib import Path
from types import SimpleNamespace
from mpi4py import MPI
spec = importlib.util.spec_from_file_location("example", sys.argv[1])
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
try:
    runner.create_fresh_run(SimpleNamespace(output=Path(sys.argv[2])), MPI.COMM_WORLD, MPI.COMM_WORLD.rank)
except RuntimeError as error:
    assert "FileExistsError" in str(error)
    print("SAFE_DIRECTORY_FAILURE", MPI.COMM_WORLD.rank, flush=True)
else:
    raise AssertionError("Existing output directory accepted")
MPI.COMM_WORLD.Barrier()
"""
    env = os.environ.copy()
    env.update(
        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", HYDRA_LAUNCHER="fork"
    )
    result = subprocess.run(
        [
            launcher,
            "-n",
            "2",
            sys.executable,
            "-c",
            code,
            str(example_runner_path),
            str(tmp_path),
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=45,
    )
    assert result.returncode == 0, result.stdout
    assert (
        "SAFE_DIRECTORY_FAILURE 0" in result.stdout and "SAFE_DIRECTORY_FAILURE 1" in result.stdout
    )


@pytest.mark.parametrize("phase", ["_compute_energies", "_propagate_replicas"])
def test_initial_geometry_is_checked_before_evaluation(monkeypatch, phase):
    from openfe.protocols.openmm_rfe._rfe_utils.cupo import CuPOHybridRepexSampler
    from openfe.protocols.openmm_rfe._rfe_utils.multistate import HybridRepexSampler

    sampler = CuPOHybridRepexSampler()
    sampler._sampler_states = [None]

    def invalid_geometry(replica):
        raise ValueError("invalid initial or restored box")

    def should_not_compute(self):
        pytest.fail("Energy evaluation started before geometry validation")

    monkeypatch.setattr(sampler, "_check_replica_geometry", invalid_geometry)
    monkeypatch.setattr(HybridRepexSampler, phase, should_not_compute)
    with pytest.raises(ValueError, match="invalid initial or restored box"):
        getattr(sampler, phase)()


def test_geometry_is_checked_again_after_propagation(monkeypatch):
    from openfe.protocols.openmm_rfe._rfe_utils.cupo import CuPOHybridRepexSampler
    from openfe.protocols.openmm_rfe._rfe_utils.multistate import HybridRepexSampler

    sampler = CuPOHybridRepexSampler()
    sampler._sampler_states = [None]
    propagated = []

    def check(replica):
        if propagated:
            raise ValueError("new image shift after propagation")

    monkeypatch.setattr(sampler, "_check_replica_geometry", check)
    monkeypatch.setattr(
        HybridRepexSampler, "_propagate_replicas", lambda self: propagated.append(True)
    )
    with pytest.raises(ValueError, match="new image shift after propagation"):
        sampler._propagate_replicas()


@pytest.mark.parametrize("kind", ["membrane", "flexible", "anisotropic"])
def test_unsupported_pressure_control_is_rejected_before_conversion(kind):
    from openfe.protocols.openmm_utils.cupo_backend import validate_cupo_configuration

    barostat = {
        "membrane": lambda: mm.MonteCarloMembraneBarostat(
            1,
            0,
            298.15,
            mm.MonteCarloMembraneBarostat.XYIsotropic,
            mm.MonteCarloMembraneBarostat.ZFree,
        ),
        "flexible": lambda: mm.MonteCarloFlexibleBarostat(1, 298.15),
        "anisotropic": lambda: mm.MonteCarloAnisotropicBarostat(mm.Vec3(1, 1, 1), 298.15),
    }[kind]()
    source = _make_periodic_system()
    source.addForce(barostat)
    original = mm.XmlSerializer.serialize(source)
    with pytest.raises(UnsupportedCuPOSystem, match="isotropic MonteCarloBarostat"):
        validate_cupo_configuration(system=source)
    assert mm.XmlSerializer.serialize(source) == original


@pytest.mark.parametrize("native_group,custom_group", [(0, 0), (3, 3), (0, 3)])
def test_fusion_requires_matching_source_pair_force_groups(native_group, custom_group):
    from openfe.protocols.openmm_utils.cupo_backend import validate_cupo_configuration

    source = _make_periodic_system()
    source.getForce(0).setForceGroup(native_group)
    custom = mm.CustomNonbondedForce("0")
    custom.addParticle([])
    custom.addParticle([])
    custom.setForceGroup(custom_group)
    source.addForce(custom)
    if native_group != custom_group:
        with pytest.raises(UnsupportedCuPOSystem, match="one source force group"):
            validate_cupo_configuration(system=source)
    else:
        assert validate_cupo_configuration(system=source).getForceGroup() == native_group


def test_example_restart_rejects_changed_converter_helper(example_runner, tmp_path, monkeypatch):
    import json

    example = example_runner
    recorded = {"sha256": "same-converter", "helpers": {"data/datasets.py": "old"}}
    (tmp_path / "run.json").write_text(json.dumps({"backend": "cupo", "converter": recorded}))
    monkeypatch.setitem(sys.modules, "nv_openmm_plugin", SimpleNamespace())
    changed = {"sha256": "same-converter", "helpers": {"data/datasets.py": "changed"}}
    monkeypatch.setattr(example, "load_converter", lambda: (None, changed))
    with pytest.raises(RuntimeError, match="Converter changed"):
        example._load_run_metadata(SimpleNamespace(output=tmp_path))
    monkeypatch.setattr(example, "load_converter", lambda: (None, recorded))
    assert example._load_run_metadata(SimpleNamespace(output=tmp_path))["converter"] == recorded


@pytest.mark.parametrize("group", [-1, 0, 2])
def test_native_reciprocal_group_matches_primary_or_default(group):
    from openfe.protocols.openmm_utils.cupo_backend import validate_cupo_configuration

    source = _make_periodic_system()
    source.getForce(0).setForceGroup(2 if group == 2 else 0)
    source.getForce(0).setReciprocalSpaceForceGroup(group)
    assert validate_cupo_configuration(system=source) is not None


def test_native_split_reciprocal_group_rejected_before_plugin_import(monkeypatch):
    source = _make_periodic_system()
    source.getForce(0).setReciprocalSpaceForceGroup(1)
    monkeypatch.setenv("OPENFE_CUPO_SOURCE", "/definitely-unavailable-converter")
    with pytest.raises(UnsupportedCuPOSystem, match="reciprocal-space force group"):
        convert_system(source, backend="cupo", positions=np.zeros((2, 3)) * unit.nanometer)


def test_reciprocal_only_source_rejected_before_plugin_import(monkeypatch):
    source = _make_periodic_system()
    source.getForce(0).setIncludeDirectSpace(False)
    monkeypatch.setenv("OPENFE_CUPO_SOURCE", "/definitely-unavailable-converter")
    with pytest.raises(UnsupportedCuPOSystem, match="IncludeDirectSpace=False"):
        convert_system(source, backend="cupo", positions=np.zeros((2, 3)) * unit.nanometer)


@pytest.mark.parametrize("start_iteration, fail_at, committed", [(0, 11, 10), (50, 61, 60)])
def test_example_interruption_keeps_committed_checkpoint_metadata(
    example_runner, tmp_path, monkeypatch, start_iteration, fail_at, committed
):
    runner = example_runner
    monkeypatch.setattr(runner.mm.Platform, "getPlatformByName", lambda name: object())
    monkeypatch.setattr(runner.cache, "ContextCache", lambda **kwargs: object())

    class Sampler:
        iteration = start_iteration
        n_replicas = 2
        _replica_thermodynamic_states = np.array([0, 1])
        _energy_thermodynamic_states = np.zeros((2, 2))

        def run(self, n_iterations):
            self.iteration += n_iterations
            if self.iteration == fail_at:
                raise RuntimeError("injected interruption")

    args = SimpleNamespace(
        mode="fresh" if start_iteration == 0 else "restart",
        equilibrate=0,
        stop_after=100,
        output=tmp_path,
    )
    with pytest.raises(RuntimeError, match="injected interruption"):
        runner._advance_run(args, Sampler(), {"iterations": 100}, None, 0)
    saved = json.loads((tmp_path / "run.json").read_text())
    assert saved["iteration"] == committed
    assert saved["replica_assignments"] == [0, 1]
    assert saved["status"] == "checkpointed"
    assert len(saved["exchange_rng_by_rank"]) == 1
    assert saved["exchange_rng_by_rank"][0][0] == np.random.get_state()[0]
    assert saved["exchange_rng_by_rank"][0][1] == np.random.get_state()[1].tolist()


def test_example_receives_remote_nonfinite_failure_collectively(example_runner):
    class Comm:
        def allgather(self, error):
            assert error is None
            return ["Non-finite cross-state energy", error]

    sampler = SimpleNamespace(
        _energy_thermodynamic_states=np.zeros((2, 2)),
        _replica_thermodynamic_states=np.array([0, 1]),
        n_replicas=2,
    )
    with pytest.raises(RuntimeError, match="Non-finite cross-state energy"):
        example_runner._check_iteration_health(sampler, Comm())


def test_example_checkpoint_write_failure_reaches_nonroot(example_runner, tmp_path):
    class Comm:
        def allgather(self, packet):
            return [packet, packet]

        def bcast(self, error, root):
            assert error is None and root == 0
            return "Cannot commit checkpoint metadata: simulated root disk error"

    sampler = SimpleNamespace(iteration=10, _replica_thermodynamic_states=np.array([0, 1]))
    with pytest.raises(RuntimeError, match="root disk error"):
        example_runner._save_checkpoint_metadata(
            SimpleNamespace(output=tmp_path), sampler, {"iterations": 100}, Comm(), 1, 0
        )
    assert not (tmp_path / "run.json").exists()


def test_rebuild_original_minimization_states_uses_restored_schedule():
    from openfe.protocols.openmm_rfe._rfe_utils.cupo import CuPOHybridRepexSampler
    from openfe.protocols.openmm_rfe._rfe_utils.lambdaprotocol import LambdaProtocol
    from openfe.protocols.openmm_utils.cupo_backend import is_cupo_system

    source = _make_periodic_system()
    force = mm.CustomBondForce("0")
    protocol = LambdaProtocol(windows=3)
    for name in protocol.functions:
        force.addGlobalParameter(name, 0)
    force.addBond(0, 1, [])
    source.addForce(force)
    sampler = object.__new__(CuPOHybridRepexSampler)
    sampler._thermodynamic_states = [SimpleNamespace(temperature=298.15 * unit.kelvin)] * 3
    original = mm.XmlSerializer.serialize(source)
    sampler._rebuild_standard_minimization_states(source, protocol)
    assert len(sampler._cupo_standard_states) == 3
    for value, state in zip(protocol.lambda_schedule, sampler._cupo_standard_states):
        assert not is_cupo_system(state.system)
        for name, function in protocol.functions.items():
            assert getattr(state, name) == function(value)
    assert mm.XmlSerializer.serialize(source) == original


@pytest.mark.parametrize("protocol_name", ["rbfe", "abfe", "afe", "septop", "md"])
def test_engine_assignment_retains_identity_and_subsequent_edits(protocol_name):
    """Assigning an accepted settings object keeps later caller edits live."""
    from openfe.protocols.openmm_afe import AbsoluteBindingProtocol, AbsoluteSolvationProtocol
    from openfe.protocols.openmm_md import PlainMDProtocol
    from openfe.protocols.openmm_rfe import RelativeHybridTopologyProtocol
    from openfe.protocols.openmm_septop import SepTopProtocol

    protocol = {
        "rbfe": RelativeHybridTopologyProtocol,
        "abfe": AbsoluteBindingProtocol,
        "afe": AbsoluteSolvationProtocol,
        "septop": SepTopProtocol,
        "md": PlainMDProtocol,
    }[protocol_name]
    settings = protocol.default_settings()
    field = "solvent_engine_settings" if protocol_name == "afe" else "engine_settings"
    engine = getattr(settings, field)
    setattr(settings, field, engine)
    assert getattr(settings, field) is engine
    engine.compute_platform = "cpu"
    assert getattr(settings, field).compute_platform == "cpu"


@pytest.mark.parametrize("cupo", [False, True])
def test_analysis_only_process_registers_plugin_only_for_cupo(tmp_path, cupo):
    """Cached setup/simulation must not leave analysis without XML registration."""
    # A fresh process models resume after the earlier protocol units were cached.
    # The fake plugin records registration; the analysis boundary checks its order.
    plugin_dir = tmp_path / "plugin"
    plugin_dir.mkdir()
    (plugin_dir / "nv_openmm_plugin.py").write_text("registered = True\n")
    code = r"""
import sys
from pathlib import Path
from types import SimpleNamespace
from openfe.protocols.openmm_rfe.hybridtop_units import HybridTopologyMultiStateAnalysisUnit

assert "nv_openmm_plugin" not in sys.modules
cupo = sys.argv[1] == "True"
outputs = {"pdb_structure": Path("hybrid.pdb"), "selection_indices": [0],
           "alchemical_resnames": ["LIG"]}
if cupo:
    outputs["stock_system"] = Path("stock.xml.bz2")

def analyze(**kwargs):
    assert ("nv_openmm_plugin" in sys.modules) == cupo
    if cupo:
        assert sys.modules["nv_openmm_plugin"].registered
    return {"analysis_complete": True}

unit = SimpleNamespace(_verify_execution_environment=lambda outputs: None,
                       run=analyze, _inputs={"repeat_id": 0, "generation": 0})
ctx = SimpleNamespace(scratch=Path(sys.argv[2]), shared=Path(sys.argv[2]))
result = HybridTopologyMultiStateAnalysisUnit._execute(
    unit, ctx, setup_results=SimpleNamespace(outputs=outputs),
    simulation_results=SimpleNamespace(outputs={"nc": Path("simulation.nc"),
                                               "checkpoint": Path("checkpoint.chk")}))
assert result["analysis_complete"]
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(plugin_dir) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "-c", code, str(cupo), str(tmp_path)],
        cwd=tmp_path,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout
