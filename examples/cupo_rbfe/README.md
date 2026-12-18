# Experimental optional cuPO RBFE integration

Standard OpenMM remains the default. This opt-in adapter uses a separately
installed cuPO plugin and a fingerprinted external converter. It does not vendor
cuPO source or binaries and is not a stable converter API.

```python
from openfe.protocols.openmm_rfe import RelativeHybridTopologyProtocol

settings = RelativeHybridTopologyProtocol.default_settings()
settings.engine_settings.nonbonded_backend = "cupo"
settings.engine_settings.cupo_method = "Prolate"
settings.alchemical_settings.use_dispersion_correction = False
settings.alchemical_settings.endstate_dispersion_correction = False
```

The protocol retains standard OpenMM forces for minimization and selects the
plugin integrator/barostat for dynamics. The prepared-input runner requires
already minimized inputs. Replica exchange uses OpenFE/OpenMMTools/mpiplus;
multiple MPI ranks may share one GPU without changing the replica count.

- [Installation and dependency contract](docs/dependencies.md)
- [Recorded public plugin build](docs/building-public-cupo.md)
- [Run, cold restart and analysis](docs/running.md)
- [Architecture and supported systems](docs/integration.md)
- [Validation and unresolved limitations](docs/validation.md)
- [Independent reproduction requirements](docs/public-reproducer.md)
- [Licensing](docs/licensing.md)

ABFE, SepTop, plain MD, alchemical dispersion correction and LJPME endpoints are
outside this adapter's validated scope. Default stock-RBFE keys differ from the
upstream baseline; compatibility policy remains a maintainer decision.
See the validation guide for reference definitions and unqualified configurations.

Scientific study archives, figures and raw timing tables are separate review
attachments, not installed package content. No convergence, equivalence or
experimental-accuracy claim follows from successful workflow execution.
