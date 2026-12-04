#!/usr/bin/env python
# Copyright (c) 2026 NVIDIA CORPORATION
# SPDX-License-Identifier: MIT
"""Fresh/restart/analyze an RBFE sampler from an existing prepared hybrid System.

No force-field assignment or fixture download occurs here. Provide already
minimized positions, velocities and boxes plus the original lambda schedule.
"""

import argparse
import copy
import hashlib
import json
import time
import warnings
from pathlib import Path

import mpiplus
import numpy as np
import openmm as mm
from openmm import unit
from openmmtools import cache, states
from openmmtools.mcmc import LangevinDynamicsMove
from openmmtools.multistate import MultiStateReporter, ReplicaExchangeAnalyzer

from openfe.protocols.openmm_rfe._rfe_utils.cupo import (
    CuPOHybridRepexSampler,
    CuPOLangevinDynamicsMove,
)
from openfe.protocols.openmm_rfe._rfe_utils.lambdaprotocol import (
    LambdaProtocol,
    RelativeAlchemicalState,
)
from openfe.protocols.openmm_rfe._rfe_utils.multistate import HybridRepexSampler
from openfe.protocols.openmm_utils import _cupo_converter
from openfe.protocols.openmm_utils.cupo_backend import convert_system
from openfe.protocols.openmm_utils.serialization import deserialize

CHECKPOINT_INTERVAL = 10
DEFAULT_CONSTRAINT_TOLERANCE = 1e-6
DEFAULT_EXCHANGE_SEED = 20261028
DEFAULT_STEPS_PER_ITERATION = 625
DEFAULT_TIMESTEP_FS = 4
DEFAULT_TEMPERATURE_K = 298.15
DEFAULT_PRESSURE_BAR = 1
DEFAULT_ITERATIONS = 100
DEFAULT_WARMUP_ITERATIONS = 20
COLLISION_RATE_PER_PS = 1


def converter_metadata():
    """Identify the vendored converter source used for this run."""
    path = Path(_cupo_converter.__file__)
    return {"module": _cupo_converter.__name__, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["fresh", "restart", "analyze"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=["standard", "cupo"], default="cupo")
    parser.add_argument("--prepared-system", type=Path)
    parser.add_argument("--prepared-states", type=Path)
    parser.add_argument("--lambda-schedule", type=Path)
    parser.add_argument("--lambda-functions", default="default")
    parser.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS_PER_ITERATION)
    parser.add_argument("--timestep-fs", type=float, default=DEFAULT_TIMESTEP_FS)
    parser.add_argument("--temperature-K", type=float, default=DEFAULT_TEMPERATURE_K)
    parser.add_argument("--pressure-bar", type=float, default=DEFAULT_PRESSURE_BAR)
    parser.add_argument("--equilibrate", type=int, default=DEFAULT_WARMUP_ITERATIONS)
    parser.add_argument("--seed", type=int, default=DEFAULT_EXCHANGE_SEED)
    parser.add_argument("--force-increment", type=float)
    args = parser.parse_args(argv)
    if args.mode == "fresh":
        if any(
            p is None for p in (args.prepared_system, args.prepared_states, args.lambda_schedule)
        ):
            parser.error(
                "fresh requires --prepared-system, --prepared-states and --lambda-schedule"
            )
        if args.iterations <= 0:
            parser.error("--iterations must be positive")
    return args


def save_result(path, result, rank):
    if rank != 0:
        return
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(path)


def create_fresh_run(args, comm, rank):
    directory_error = None
    if rank == 0:
        try:
            args.output.mkdir(parents=True, exist_ok=False)
        except OSError as error:
            directory_error = f"{type(error).__name__}: {error}"
    if comm is not None:
        directory_error = comm.bcast(directory_error, root=0)
    if directory_error is not None:
        raise RuntimeError(f"Cannot create fresh-run output directory: {directory_error}")
    source = deserialize(args.prepared_system)
    data = np.load(args.prepared_states, allow_pickle=False)
    schedule = json.loads(args.lambda_schedule.read_text())
    n = len(schedule)
    if data["positions"].shape != (n, source.getNumParticles(), 3):
        raise ValueError("Prepared states must provide one full coordinate set per lambda")
    backend = "stock" if args.backend == "standard" else "cupo"
    system = convert_system(
        source,
        backend=backend,
        positions=data["positions"][0] * unit.nanometer,
        force_quantization_step=args.force_increment,
    )
    lambdas = LambdaProtocol(functions=args.lambda_functions, windows=n, lambda_schedule=schedule)
    base = states.CompoundThermodynamicState(
        states.ThermodynamicState(
            system,
            temperature=args.temperature_K * unit.kelvin,
            pressure=args.pressure_bar * unit.bar,
        ),
        composable_states=[RelativeAlchemicalState.from_system(system)],
    )
    thermodynamic_states = []
    for lam in schedule:
        state = copy.deepcopy(base)
        state.set_alchemical_parameters(lam, lambdas)
        thermodynamic_states.append(state)
    samples = [
        states.SamplerState(
            data["positions"][i] * unit.nanometer,
            velocities=data["velocities"][i] * unit.nanometer / unit.picosecond,
            box_vectors=data["boxes"][i] * unit.nanometer,
        )
        for i in range(n)
    ]
    move_class = CuPOLangevinDynamicsMove if backend == "cupo" else LangevinDynamicsMove
    move = move_class(
        timestep=args.timestep_fs * unit.femtosecond,
        collision_rate=COLLISION_RATE_PER_PS / unit.picosecond,
        n_steps=args.steps,
        constraint_tolerance=DEFAULT_CONSTRAINT_TOLERANCE,
        n_restart_attempts=0,
    )
    reporter = MultiStateReporter(
        args.output / "simulation.nc",
        checkpoint_storage="checkpoint.chk",
        checkpoint_interval=CHECKPOINT_INTERVAL,
        position_interval=CHECKPOINT_INTERVAL,
        velocity_interval=0,
    )
    try:
        cls = CuPOHybridRepexSampler if backend == "cupo" else HybridRepexSampler
        np.random.seed(args.seed)
        sampler = cls(
            mcmc_moves=move,
            number_of_iterations=args.iterations,
            replica_mixing_scheme="swap-all",
            online_analysis_interval=None,
        )
        sampler.create(
            thermodynamic_states=thermodynamic_states, sampler_states=samples, storage=reporter
        )
        result = {
            "backend": args.backend,
            "iterations": args.iterations,
            "replicas": n,
            "lambda_schedule": schedule,
            "lambda_functions": args.lambda_functions,
            "mpi_processes": 1 if comm is None else comm.size,
            "timestep_fs": args.timestep_fs,
            "steps_per_iteration": args.steps,
            "temperature_K": args.temperature_K,
            "pressure_bar": args.pressure_bar,
            "force_increment_kjmol_nm": args.force_increment,
            "lambda_dependent_dispersion_correction": False,
            "seed_exchange": args.seed,
            "device_rng_policy": "automatic independent per-context seeds",
            "input_hashes": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in [args.prepared_system, args.prepared_states, args.lambda_schedule]
            },
            "converter": converter_metadata() if backend == "cupo" else None,
            "status": "created",
            "restarts": [],
            "convergence_claim": False,
        }
        return sampler, result, reporter
    except BaseException:
        reporter.close()
        raise


def _load_run_metadata(args):
    result = json.loads((args.output / "run.json").read_text())
    if result["backend"] == "cupo":
        import nv_openmm_plugin  # Register XML types before checkpoint/analysis reads.

        if converter_metadata()["sha256"] != result["converter"]["sha256"]:
            raise RuntimeError("Converter changed since the run was created")
    return result


def restart_run(args, comm, rank):
    result = _load_run_metadata(args)
    reporter = MultiStateReporter(
        args.output / "simulation.nc", checkpoint_storage="checkpoint.chk"
    )
    try:
        cls = CuPOHybridRepexSampler if result["backend"] == "cupo" else HybridRepexSampler
        sampler = cls.from_storage(reporter)
        if sampler.iteration != result["iteration"]:
            raise RuntimeError("Checkpoint iteration differs from recorded metadata")
        if not np.array_equal(sampler._replica_thermodynamic_states, result["replica_assignments"]):
            raise RuntimeError("Checkpoint replica assignments differ from recorded metadata")
        process_count = 1 if comm is None else comm.size
        if process_count != result["mpi_processes"]:
            raise ValueError("This example requires the same process count after restart")
        if "exchange_rng_by_rank" in result:
            state = result["exchange_rng_by_rank"][rank]
            np.random.set_state(
                (state[0], np.asarray(state[1], dtype=np.uint32), state[2], state[3], state[4])
            )
        result["restarts"].append(
            {"iteration": int(sampler.iteration), "bitwise_device_rng_continuation": False}
        )
        return sampler, result, reporter
    except BaseException:
        reporter.close()
        raise


def analyze_run(args, comm, rank):
    result = _load_run_metadata(args)
    if rank != 0:
        return
    reporter = MultiStateReporter(
        args.output / "simulation.nc",
        checkpoint_storage="checkpoint.chk",
        open_mode="r",
    )
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            analyzer = ReplicaExchangeAnalyzer(reporter)
            delta, error = analyzer.get_free_energy()
            mixing = analyzer.generate_mixing_statistics()
        result["analysis"] = {
            "endpoint_delta_kbt": float(delta[0, -1]),
            "mbar_standard_error_kbt": float(error[0, -1]),
            "equilibration_iterations": int(analyzer.n_equilibration_iterations),
            "mixing_transition_matrix": mixing.transition_matrix.tolist(),
            "warnings": list(dict.fromkeys(str(w.message) for w in caught)),
            "scope": "complex leg only; analysis does not establish convergence",
        }
        save_result(args.output / "run.json", result, rank)
    finally:
        reporter.close()


def _check_iteration_health(sampler, comm):
    """Collect rank-local failures before any rank enters the next collective."""
    error = None
    if not np.isfinite(sampler._energy_thermodynamic_states).all():
        error = "Non-finite cross-state energy"
    elif sorted(sampler._replica_thermodynamic_states) != list(range(sampler.n_replicas)):
        error = "Invalid replica assignments"
    errors = [error] if comm is None else comm.allgather(error)
    failures = [value for value in errors if value is not None]
    if failures:
        raise RuntimeError("; ".join(dict.fromkeys(failures)))


def _save_checkpoint_metadata(args, sampler, result, comm, rank, segment_start):
    """Commit matching restart metadata after the reporter's full checkpoint.

    NetCDF and JSON are not a single transaction. Restart continues to reject a
    torn checkpoint/metadata pair instead of inventing an exchange RNG state.
    """
    result.update(
        iteration=int(sampler.iteration),
        status="checkpointed" if sampler.iteration < result["iterations"] else "completed",
        replica_assignments=sampler._replica_thermodynamic_states.tolist(),
        last_segment_wall_s=time.perf_counter() - segment_start,
    )
    rng = np.random.get_state()
    packet = [rng[0], rng[1].tolist(), int(rng[2]), int(rng[3]), float(rng[4])]
    result["exchange_rng_by_rank"] = [packet] if comm is None else comm.allgather(packet)
    error = None
    if rank == 0:
        try:
            save_result(args.output / "run.json", result, rank)
        except Exception as exc:
            error = f"Cannot commit checkpoint metadata: {type(exc).__name__}: {exc}"
    if comm is not None:
        error = comm.bcast(error, root=0)
    if error is not None:
        raise RuntimeError(error)


def _advance_run(args, sampler, result, comm, rank):
    platform = mm.Platform.getPlatformByName("CUDA")
    properties = {"Precision": "mixed", "DeterministicForces": "true"}
    sampler.energy_context_cache = cache.ContextCache(
        platform=platform, platform_properties=properties
    )
    sampler.sampler_context_cache = cache.ContextCache(
        platform=platform, platform_properties=properties
    )
    if args.mode == "fresh" and args.equilibrate:
        sampler.equilibrate(args.equilibrate)
    until = args.stop_after if args.stop_after is not None else result["iterations"]
    if not sampler.iteration < until <= result["iterations"] or until % CHECKPOINT_INTERVAL:
        raise ValueError(
            "Stop iteration must advance the run, be a checkpoint multiple of 10 and not exceed the target"
        )
    start = time.perf_counter()
    while sampler.iteration < until:
        sampler.run(n_iterations=1)
        _check_iteration_health(sampler, comm)
        if sampler.iteration % CHECKPOINT_INTERVAL == 0:
            _save_checkpoint_metadata(args, sampler, result, comm, rank, start)


def main():
    args = parse_arguments()
    comm = mpiplus.get_mpicomm()
    rank = 0 if comm is None else comm.rank
    if args.mode == "analyze":
        analyze_run(args, comm, rank)
        return
    reporter = None
    try:
        create = {"fresh": create_fresh_run, "restart": restart_run}[args.mode]
        sampler, result, reporter = create(args, comm, rank)
        _advance_run(args, sampler, result, comm, rank)
    finally:
        if reporter is not None:
            reporter.close()


if __name__ == "__main__":
    main()
