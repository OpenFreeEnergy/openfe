# Portable prepared-input RBFE guide

Use this guide from the repository root in a separate OpenFE development
environment. It exercises an existing prepared hybrid System; it does not
prepare a complete chemical transformation or download fixtures. See [validation and limitations](validation.md) for the distinction between
local code checks and earlier scientific measurements.

## Install and select the dependency

Install the scientific dependencies using the repository's `environment.yml`,
then install this checkout without replacing those dependencies:

```bash
python -m pip install --no-deps -e .
```

Follow the [recorded public build/runtime guide](building-public-cupo.md) for
the pinned external plugin/core layout. The core is an official binary and
only the plugin is rebuilt locally. Set `CUPO_SOURCE` to that compatible source checkout and
`CUPO_PLUGIN_DIR` to the isolated selected-platform directory described in
that guide, containing only CPU/CUDA/PME symlinks to the original libraries, then:

```bash
export OPENFE_CUPO_SOURCE="$CUPO_SOURCE"
export OPENMM_PLUGIN_DIR="$CUPO_PLUGIN_DIR"
export OPENFE_CUPO_CONVERTER_SHA256=2bc0dc4652e8961eac10776848e2225958579195a29120f42916df4223293cb3
export OPENFE_CUPO_HELPERS_SHA256="$(cat examples/cupo_rbfe/converter-helpers.json)"
```

Ensure the plugin Python package and its linked libraries are discoverable.
[Source pins](dependencies.md) distinguish the source under review from the
historical build. Verify the actual loaded libraries as well as the converter;
the loader requires the converter fingerprint and the trusted helper manifest
shown above (run these commands from the OpenFE checkout root). It verifies all
three source files before executing any of them, bypasses timestamp bytecode
caches, and blocks normal discovery of additional private-package modules.
Restart also compares helper fingerprints. These hashes cover only the converter and its two declared helpers; they do not
verify the `nv_openmm_plugin` Python package, shared libraries or data files.
The helper manifest must exactly match the selected converter
([verification boundary](dependencies.md#source-verification-boundary)). The current public cuPO pin is
version 0.3.5 at `fbfc4cb6282cd52d33f7adbbcbaeaa5c19b47d74`, not a moving branch tip. The converter is executable
Python and must come from a trusted, authorized source.

## Supported protocol settings

```python
from openfe.protocols.openmm_rfe import RelativeHybridTopologyProtocol

settings = RelativeHybridTopologyProtocol.default_settings()
settings.engine_settings.nonbonded_backend = "cupo"
settings.engine_settings.cupo_method = "Prolate"
settings.alchemical_settings.use_dispersion_correction = False
settings.alchemical_settings.endstate_dispersion_correction = False
protocol = RelativeHybridTopologyProtocol(settings)
```

The cuPO options belong to `RBFEEngineSettings`; standard protocol settings
retain their stock behavior. Replica exchange is the supported sampler.
The protocol retains standard OpenMM forces for fresh minimization and uses
plugin dynamics afterwards. The example below instead requires already
minimized inputs. Check [implementation restrictions](integration.md) first.

Do not alter the mapping, lambda functions, constraints, masses, COM policy or
sampling settings when comparing backends. Ordinary LJ tail and the two
alchemical dispersion options are different controls: the measured source
retains its ordinary LJ tail, while both alchemical options above are disabled.

## Supply inputs and run

Place your authorized prepared inputs in `inputs/`:

| File | Contents |
|---|---|
| `stock_hybrid_system.xml.bz2` | Original standard OpenMM hybrid System, with source masses, constraints, force settings and box |
| `shared-states.npz` | Finite `positions` and `velocities` arrays `(K, N, 3)`, in nm and nm/ps; `boxes` `(K, 3, 3)` in nm; one minimized state per lambda |
| `lambda-schedule.json` | Original ordered list of K lambda values from 0 to 1; match the original lambda-functions definition |

The tested complex uses K=11. The default lambda-functions name in these
commands must match preparation; configure custom function dictionaries through
the protocol API instead. No redistributable measured input set is supplied.

Select one available GPU in `CUDA_VISIBLE_DEVICES` using your scheduler, then:

```bash
python examples/cupo_rbfe/run.py fresh --backend cupo --output runs/cupo \
  --prepared-system inputs/stock_hybrid_system.xml.bz2 \
  --prepared-states inputs/shared-states.npz \
  --lambda-schedule inputs/lambda-schedule.json \
  --lambda-functions default --iterations 100 --stop-after 50
python examples/cupo_rbfe/run.py restart --output runs/cupo
python examples/cupo_rbfe/run.py analyze --output runs/cupo
```

The fresh output directory must not exist. For a matched stock reference repeat
the fresh command with `--backend standard --output runs/standard`, followed by
restart and analysis for that directory. The standard backend needs no cuPO
converter/plugin. Use the same inputs, process count, MPS state and sampling.

Defaults are 625 steps at 4 fs per exchange, 298.15 K, 1 bar, collision rate
1/ps, constraint tolerance 1e-6, mixed precision and deterministic force
accumulation requested through OpenMM. The source System supplies its cutoff
(0.9 nm in the measured complex), masses, constraints, COM force and barostat
frequency (25 in that source). These are recorded experiment settings, not
recommendations for other systems. The example equilibrates for 20 iterations,
uses full checkpoints every 10, attempts swap-all exchange and disables MCMC
retries after an integration error. Stop points must advance the run, be
multiples of 10 and not exceed the saved target.

Inspect `run.json`, `simulation.nc` and `checkpoint.chk`. Restart checks the
stored iteration, replica assignments, process count, converter identity and
declared helper fingerprints.
Use the same environment and plugin build in each new process. Plugin XML types
are registered before checkpoint reads. NumPy RNG state is restored; bitwise
device or accelerated-mixer RNG continuation is unproven. Post-restart protocol
minimization requires rebuilding the setup-only standard-force states; normal
continuation does not repeat minimization. Version-2 plugin force XML does not
provide migration from older plugin checkpoints.

Analysis records endpoint estimates, errors, mixing and captured warnings in
`run.json` under `analysis`, not in a separate analysis.json file. Check that
endpoint/error values and the mixing matrix are finite; a zero process exit
alone is insufficient. The qualification harness performs these checks, while
this prepared-input example leaves interpretation to the caller.
Inspect solver diagnostics and logs explicitly: finite output alone establishes
neither a successful solver fit nor adequate sampling. This example produces a
complex-leg estimate, not a complete binding free energy.

## Structural analysis requires coordinate output

The prepared-input runner records energies and full checkpoint states; it does
not request selected-atom coordinates in the analysis NetCDF file. Its analysis
command performs thermodynamic analysis. Passing that analysis file to the
protocol's structural analyzer can fail because it has no `atom` dimension or
`positions` variable, even though the separate checkpoint contains coordinates.

Use the full protocol entry point for integrated structural analysis. Its
reporter writes the selected atoms into the analysis file using
`output_settings.output_indices` and `positions_write_frequency`, alongside the
matching subsampled PDB. Supply enough recorded frames for structural analysis.
Do not relabel checkpoint-only storage as a compatible structural trajectory or
infer a force/backend failure from a missing-coordinate storage schema.

## MPI and checks

For four ranks on one GPU, prefix fresh and restart with `mpiexec -n 4` and use
the same GPU visibility on every rank. Use an independently provisioned,
task-specific MPS instance for MPS-on comparisons; do not alter another job's
MPS service. Eleven replicas distribute as 3/3/3/2. This uses one GPU and eleven
replicas, not four GPUs. Run analysis with one process. Keep process count fixed
across restart. Changing MPI, MPS and cache policy together cannot isolate MPS.

For the reviewed source layout, CPU checks are:

```bash
CUDA_VISIBLE_DEVICES='' python -m pytest -q src/openfe/tests/protocols/openmm_rfe/test_cupo_backend.py
CUDA_VISIBLE_DEVICES='' python -m pytest -q src/openfe/tests/protocols/test_openmmutils_serialization.py src/openfe/tests/protocols/test_openmm_settings.py
```

The optional real-plugin preparation test creates no CUDA context:

```bash
CUDA_VISIBLE_DEVICES='' python -m pytest -q src/openfe/tests/protocols/openmm_rfe/test_cupo_preparation.py
```

The assembled test-collection cleanup places the backend and preparation tests
under `src/openfe/tests/protocols/openmm_rfe/` as `test_cupo_backend.py` and
`test_cupo_preparation.py`, as used in the commands above.
CUDA checks remain opt-in at `examples/cupo_rbfe/tests/test_cuda.py`. Set
`OPENFE_CUPO_TEST_SYSTEM` and `OPENFE_CUPO_TEST_STATES` to the corresponding
prepared inputs before running them on an allocated GPU. An absent fixture or
plugin can cause skips; report skips separately from passes. These instructions
are distinct from evidence that the hardened source passed CUDA qualification.

Leave `cupo_force_quantization_step` and `--force-increment` unset for the pinned
public 0.3.5 build. It lacks the configurable setter; explicit requests are rejected.
The older stock-PME arithmetic patch is not used for Prolate.


## Validation records

See [validation and limitations](validation.md). Scientific reports and raw timing
tables are supplied separately from the proposed source contribution. The prepared
fixture set and historical performance harness are not distributed with this runner.
