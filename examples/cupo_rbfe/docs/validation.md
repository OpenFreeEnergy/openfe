# Validation and supported scope

The optional adapter supports restricted, prepared RBFE replica exchange.
Standard OpenMM remains the default. cuPO Prolate and plugin dynamics are an
intentional change from the standard PME/dynamics reference, so workflow success
does not by itself establish numerical equivalence or sampling convergence.

## Behavioral checks

From an OpenFE development checkout with its scientific dependencies installed:

```bash
CUDA_VISIBLE_DEVICES='' python -m pytest -q \
  src/openfe/tests/protocols/openmm_rfe/test_cupo_backend.py \
  src/openfe/tests/protocols/openmm_rfe/test_cupo_converter.py \
  src/openfe/tests/protocols/openmm_rfe/test_cupo_sampler_contract.py \
  src/openfe/tests/protocols/openmm_rfe/test_cupo_setup.py \
  src/openfe/tests/protocols/test_openmm_settings.py \
  src/openfe/tests/protocols/test_openmmutils_serialization.py
```

These cover optional imports, unsupported configurations, source fingerprints,
exception geometry, settings assignment, retained standard-force minimization,
NaN recovery, collective errors, fresh-process analysis registration and
selected-coordinate reporter compatibility with structural analysis. Mocked
boundaries check control flow; they do not establish real-plugin force accuracy.

The preparation test uses the real pinned plugin and converter without creating
a CUDA context:

```bash
CUDA_VISIBLE_DEVICES='' python -m pytest -q \
  src/openfe/tests/protocols/openmm_rfe/test_cupo_preparation.py
```

For an allocated GPU, set OPENFE_CUPO_TEST_SYSTEM and OPENFE_CUPO_TEST_STATES to
licensed prepared inputs in the [runner format](running.md), then run:

```bash
python -m pytest -q examples/cupo_rbfe/tests/test_cuda.py
```

Report passed, failed and skipped counts separately. An absent fixture/plugin
can skip optional checks. Exercise fresh preparation, initial minimization,
propagation, energy-only foreign-state evaluation, fresh-process checkpoint
restart and analysis on the exact build before scientific use. Also exercise
protocol analysis when setup/simulation results are cached; a prepared-runner
check alone does not cover the full protocol lifecycle.

## Numerical checks and retained diagnostics

The TYK2 studies compare occupied-state forces and fixed-coordinate energies
across all eleven lambda states. Forces are needed only at occupied states.
Normalized L2 force error is the norm of the force difference divided by the
reference force norm; report atom selection and absolute component/vector RMSE
in kJ/mol/nm as well. A zero reference norm makes this normalization undefined.
A refined PME reference changes cutoff/grid only for diagnostics, not production.
Separate the full extended-LJ reference from a matched-LJ control.

Historical complex relative total-energy error (about 2.06e-5 versus 1e-6) and
full-LJ ligand normalized L2 (about 0.00573 versus 0.003) remain failed diagnostics.
The solvent relative-energy diagnostic also fails (about 4.08e-5 versus 1e-6).
The 0.003, 0.05 kBT and 1e-6 values are inherited study criteria, not universal
accepted tolerances. Reference-sensitivity and force-channel controls do not
turn these failures into passes. Scientific reports and raw tables are supplied
as a separate review attachment rather than package data.

## Interpretation and reproduction limits

The complete TYK2 study used three 10 ns-per-replica repeats per backend per leg,
eleven replicas and one RTX PRO 6000. Both solvent backends used the same explicit
2.8 nm padding. Its complete binding backend difference was 0.852 kJ/mol with a
95% independent-repeat interval of -1.005 to 2.709 kJ/mol. This is compatible with
zero; it establishes neither equivalence nor convergence. Correlated trajectory
prefixes and individual replicas are not independent repeat experiments.

Restart success does not establish bitwise device-RNG continuation. Finite
analysis output alone does not prove a successful statistical fit or adequate
sampling. Short runs, round trips and overlapping intervals do not establish
converged binding estimates or experimental accuracy. Historical controlled
timings belong to their recorded source/runtime, not every later adapter build.

Measured inputs, the historical benchmark harness and external binaries are not
redistributed here. See [public reproduction requirements](public-reproducer.md)
and [dependency boundaries](dependencies.md). ABFE, SepTop, LJPME endpoints,
alchemical LRC, charged transformations and other targets remain unqualified.
Local checks are not project CI or general scientific acceptance.
