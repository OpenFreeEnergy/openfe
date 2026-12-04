# External dependency contract

The tested public cuPO revision is 0.3.5 at
`fbfc4cb6282cd52d33f7adbbcbaeaa5c19b47d74`. The core runtime is an official release
binary; only the OpenMM plugin was rebuilt locally. The converter, plugin and
kernels are not part of this MIT-licensed OpenFE contribution.

| Required selection | Identity |
|---|---|
| Converter | `data/tyk2_alchemical.py` |
| `OPENFE_CUPO_CONVERTER_SHA256` | `2bc0dc4652e8961eac10776848e2225958579195a29120f42916df4223293cb3` |
| Helper manifest | [converter-helpers.json](../converter-helpers.json) |
| Source selection | `OPENFE_CUPO_SOURCE` |
| Helper selection | `OPENFE_CUPO_HELPERS_SHA256`, the exact manifest JSON |

The loader verifies the converter and its declared helpers before executing
those exact bytes. The checkout remains trusted executable code, not sandboxed
code. This does not verify the separately imported plugin package, compiled
libraries, data files or full dependency closure. Record their identities
separately. A supported, packaged converter API and its maintenance ownership
remain unresolved; the pinned script is not a general conversion API.

The recorded environment used Python 3.12.16, OpenMM distribution 8.4.0
(runtime `8.4.0.dev-4768436`), OpenMMTools 0.26.0, NumPy 2.5.4, gufe 1.13.1,
PyMBAR 4.2.0, mpi4py 4.1.2, netCDF4 1.7.4 and pydantic 2.13.5. This is a measured
configuration, not a platform-independent lock. The [build guide](building-public-cupo.md)
records compiler/runtime details; rebuilt libraries require revalidation.

## Source-verification boundary

The helper manifest must exactly match the selected converter's declared helper
set. Alternative relative-import layouts are not a supported API. Conversion
mutates a cloned System; per-particle parameters are fixed by conversion while
global lambda updates remain live. A different converter requires new checks.
Start fresh runs after incompatible converter/plugin changes; checkpoint migration
and bitwise device-RNG continuation are not promised.

Use default force accumulation. The public pin lacks the legacy increment setter;
explicit `cupo_force_quantization_step` requests are rejected. Whether to retain
that exposed legacy setting is an open API decision.

## Force-backend dispatch

The converter fuses ordinary and alchemical nonbonded pair terms in one cuPO force.
Native exceptions use that force subject to intramolecular and image checks.
Original alchemical exception bond forces execute in OpenMM. No fallback
correction bonds are added on this supported native path. Original physical
bonded force objects remain: plugin grouped kernels may handle supported
nonperiodic-distance harmonic bonds/angles and periodic torsions; unsupported
terms retain their OpenMM execution path. This conditional dispatch is not a
claim that every bonded term is accelerated. Minimization uses standard OpenMM;
production dynamics uses the plugin integrator and isotropic barostat.

LJPME endpoints, lambda-dependent alchemical LRC and arbitrary wrapped or
cross-molecule exceptions remain outside qualification. See [validation](validation.md).
