# Implementation guide

The OpenFE wrapper selects a backend, converts a prepared hybrid system, and
uses the existing replica-exchange machinery. The external cuPO converter and
plugin supply the accelerated force and dynamics implementations.

## Execution flow

1. OpenFE prepares the original hybrid system and retains a standard OpenMM copy.
2. For `nonbonded_backend="cupo"`, the adapter checks supported force types,
   alchemical dispersion settings and exception geometry before conversion.
3. The explicitly selected external converter fuses the nonbonded pair terms.
   Original physical bonded forces stay in the system.
4. Protocol minimization uses standard OpenMM states; propagation selects the
   plugin integrator and barostat. The prepared-input example instead starts
   from externally minimized coordinates.
5. OpenMMTools/mpiplus distributes replicas and energy rows, attempts exchanges
   and records results. cuPO does not introduce a separate MPI implementation.
6. The sampler restore path and example restart/analysis paths explicitly register
   plugin types before OpenMMTools checkpoint deserialization, including in a
   fresh process.

Fresh minimization uses the retained standard-force states. Those setup-only
states are not restored from a checkpoint: requesting minimization after restore
raises an explicit error. Normal restart continues dynamics without repeating
minimization. Rebuild the standard-force states before requesting a new minimization.

## Force and workflow ownership

| Category | Execution path |
|---|---|
| Ordinary and alchemical nonbonded pair terms | One fused cuPO force, produced by the external converter |
| Native nonbonded exceptions and exclusion handling | Converted cuPO force, subject to the adapter's geometry checks |
| Original physical bonded forces | Force objects retained; supported nonperiodic-distance `HarmonicBondForce`, `HarmonicAngleForce` and `PeriodicTorsionForce` terms may use plugin grouped kernels; see [dispatch conditions](dependencies.md#force-backend-dispatch) |
| Original alchemical exception bond forces | OpenMM |
| Added fallback exception correction bonds | None in the supported native path |
| Protocol minimization | Standard OpenMM forces |
| Dynamics integrator and pressure control | cuPO plugin |
| Replica assignment, energy matrix and swaps | Existing OpenFE/OpenMMTools/mpiplus machinery |

Converter loading requires both the selected source and a matching
`OPENFE_CUPO_CONVERTER_SHA256` fingerprint plus the trusted
`OPENFE_CUPO_HELPERS_SHA256` JSON object for the two imported helpers. All
three files are verified before execution; normal discovery of extra
private-package modules is disabled. This is verification of trusted code,
not sandboxing or verification of the `nv_openmm_plugin` Python package,
installed binary dependencies or data files. Backend selection is restricted to
`RBFEEngineSettings`, with standard-engine compatibility retained for existing
RBFE callers. Other protocol engine settings cannot select cuPO.

Native exceptions must be intramolecular and use the same image under periodic
and nonperiodic distance evaluation. The source exception-distance flag is
preserved and a converter that changes it is rejected. Conversion checks the prepared geometry;
the sampler checks geometry after propagation. Only finite, reduced OpenMM
triclinic boxes are supported; non-reduced boxes fail explicitly. Geometry
results are collected on all MPI ranks before any rank raises an error. The
sampler also checks initial/restored geometry before cross-state energies and
before propagation, since equilibration can propagate before its first energy
evaluation. Nonfinite positions fail
explicitly. This restricted path avoids
introducing correction bonds that might change molecule grouping. It does not
claim support for arbitrary wrapped or cross-molecule exceptions.

## Code entry points

| File | Responsibility |
|---|---|
| [cupo_backend.py](../../../src/openfe/protocols/openmm_utils/cupo_backend.py) | Backend selection, converter loading/hash check, conversion and barostat replacement |
| [_cupo_geometry.py](../../../src/openfe/protocols/openmm_utils/_cupo_geometry.py) | Molecule connectivity and exception image checks |
| [cupo.py](../../../src/openfe/protocols/openmm_rfe/_rfe_utils/cupo.py) | Serializable plugin move, standard-force minimization and sampler geometry checks |
| [hybridtop_units.py](../../../src/openfe/protocols/openmm_rfe/hybridtop_units.py) | RBFE setup, move/sampler selection and retained standard-system handling |
| [multistate.py](../../../src/openfe/protocols/openmm_rfe/_rfe_utils/multistate.py) | Shared sampler setup and an identity-by-default minimization-state hook |
| [serialization.py](../../../src/openfe/protocols/openmm_utils/serialization.py) | Plugin type registration before XML restore |
| [omm_settings.py](../../../src/openfe/protocols/openmm_utils/omm_settings.py) | Optional backend, electrostatics method and accumulation setting |
| [run.py](../run.py) | Prepared-input fresh run, restart and analysis commands |

The standard backend does not require the plugin. Unsupported combinations fail
explicitly instead of being silently converted. The current restrictions include
source PME mesh/tolerance settings, lambda-dependent custom LRC, LJPME endpoints,
cross-molecule exceptions, SAMS and independent sampling.

## Boundaries of the contribution

Plugin serialization implementations, converter logic and kernels live in cuPO.
This wrapper registers and uses those capabilities; it does not implement or
vendor them. See the [dependency map](dependencies.md).

Existing COM removal forces remain in the system and the plugin integrator adds
no extra COM removal. Source constraints and masses are retained. The optional
force-increment setting is a legacy capability: cuPO 0.3.4 at
`4607c0dffd66c13e0a34c8a50f30082092fa6602` and public 0.3.5 at
`fbfc4cb6282cd52d33f7adbbcbaeaa5c19b47d74` do not expose its setter. Explicit requests are rejected on that build, and the plugin default is
retained. Historical larger-step diagnostics are not production requirements.

See [validation](validation.md) for tested paths, restart limitations and the
distinction between occupied-state force checks and foreign-state energy checks.


## Compatibility boundaries

`RBFEEngineSettings` extends the previous engine-settings schema. Consequently,
a default RBFE protocol has a different gufe key from unmodified OpenFE, including
when its backend is standard OpenMM. Existing standard-engine settings objects
are accepted and converted into the RBFE settings type. This does not promise
identical historical protocol keys. Loading an existing serialized RBFE result
is covered separately from key identity.

The stock-force minimization template and saved states belong to the cuPO
subclass. Shared sampler setup selects its own state by default and has no
cuPO-specific state. The subclass retains one standard-force state per lambda
for subsequent minimization, but does not create a second retained copy during
setup. No memory or timing improvement is claimed without measurement.

The adapter uses protected OpenMMTools hooks. CPU contract tests check their
signatures; real-plugin preparation, CUDA minimization and cold checkpoint
restore test behavior. Repeat these checks when upgrading OpenMMTools. A
fingerprinted checkout script remains an experimental external dependency.
