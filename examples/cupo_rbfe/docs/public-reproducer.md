# Requirements for a public reproducer

The example accepts caller-supplied inputs; the measured complex fixture and
its preparation are not distributed. It is therefore a portable runner, not a
self-contained public reproduction of the historical numbers. A distributable
reproducer remains required before claiming independent public reproducibility.

1. Provide an explicitly licensed small transformation with attributable
   starting structures, mapping, ligand/protein preparation and force-field
   inputs. Include redistribution terms for every input and parameter source.
   Use public or synthetic fixtures; exclude customer inputs and private logs.
2. Supply a runnable preparation script with source pins, settings and seeds.
   Export the original standard hybrid System, minimized per-lambda states and
   exact lambda functions/schedule in the [documented format](running.md).
   Record hashes, N/K, units, atom-index selections, masses, constraints, COM,
   pressure controls, source PME settings and cutoff/tail policies.
3. Provide the authorized external converter/plugin through an agreed API or
   explicit installation source and terms. Include resolved environment/build
   locks and actual loaded-library hashes as described in [source pins](dependencies.md).
   A converter hash does not fingerprint its compiled dependencies.
4. Freeze the assembled OpenFE source, diff and test paths. Run targeted CPU
   and optional-plugin checks, then real CUDA checks with the fixture present.
   Report passed/failed/skipped counts, commands, versions and source identity.
   A test skipped for missing inputs is an uncovered gate. Obtain project CI
   separately on the exact submission SHA when external execution is authorized.
5. Exercise fresh preparation, standard-force minimization, plugin propagation,
   exception geometry, live updates, serialization and a new-process restart
   followed by analysis. Check restored positions, velocities, box and replica
   assignments against stored checkpoints; distinguish workflow continuation
   from bitwise RNG continuation. Retain solver warnings, missing fits and failures.
6. Evaluate occupied-state forces and fixed-coordinate foreign-state energies
   on declared snapshots/atom selections. Report absolute component/vector
   RMSE, normalized L2 and the exact denominator, references, units, numeric
   limits and their authority. Publish the enlarged-cutoff/grid reference and
   matched-LJ control separately. Retain failures against original criteria.
7. For performance, use the same GPU count, MPI/MPS settings, residents, mature
   starting snapshot and cache policy for each arm. Record stock PME/standard
   dynamics versus Prolate/plugin dynamics as an intentional method difference.
   Exclude and list setup, equilibration, warmup and any cache rebuilds. Retain
   raw full-exchange wall samples, block ordering, medians, variation, phases
   and memory scope. Sequential blocks are not independent replicates.

This reproducer should initially make an engineering workflow claim for its
named RBFE system. A small fixture cannot qualify other systems, full binding
free energies or convergence. Complete binding and convergence claims require
the missing legs and a separately justified sampling/uncertainty analysis.

Before submission, inspect the source archive, full proposed commit range and
document links for credentials, workstation locations, private fixtures/history
and experiment dumps. Preserve MIT/OpenFreeEnergy/NVIDIA notices, the attributed
OpenMMTools minimization license and existing Perses attribution. Do not bundle
cuPO binaries/converter or assume this integration's MIT license covers them.
Company clearance, human line-by-line accountability and project contribution
policy remain separate requirements. Nothing in this document attests those
decisions or authorizes publication.
