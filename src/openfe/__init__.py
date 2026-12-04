# Before we do anything else, we want to disable JAX
# acceleration by default but if a user has set
# PYMBAR_DISABLE_JAX to some value, we want to keep
# it

import logging
import os

logger = logging.getLogger(__name__)

if "PYMBAR_DISABLE_JAX" in os.environ:
    logger.info(
        f"PYMBAR_DISABLE_JAX set to {os.environ.get('PYMBAR_DISABLE_JAX')}. See https://docs.openfree.energy/en/latest/guide/troubleshooting.html#pymbar-disable-jax for more details"
    )

# setdefault will only set PYMBAR_DISABLE_JAX if it is unset
os.environ.setdefault("PYMBAR_DISABLE_JAX", "TRUE")


# We need to do this first so that we can set up our
# log control since some modules have warnings on import
from openfe.utils import logging_control

logging_control._silence_message(
    msg=[
        "****** PyMBAR will use 64-bit JAX! *******",
    ],
    logger_names=[
        "pymbar.mbar_solvers",
    ],
)

logging_control._silence_message(
    msg=[
        "Warning on use of the timeseries module:",
    ],
    logger_names=[
        "pymbar.timeseries",
    ],
)

logging_control._append_logger(
    suffix="\n \n[OPENFE]: The simulation is still using the compute platform specified in the settings \n See this URL for more information: https://docs.openfree.energy/en/latest/guide/troubleshooting.html#jax-warnings \n\n",
    logger_names="jax._src.xla_bridge",
)


from importlib.metadata import version

from exorcist import TaskStatusDB
from gufe import (
    AlchemicalNetwork,
    ChemicalSystem,
    Component,
    LigandAtomMapping,
    NonTransformation,
    ProteinComponent,
    ProteinMembraneComponent,
    SmallMoleculeComponent,
    SolvatedPDBComponent,
    SolventComponent,
    Transformation,
)
from gufe.protocols import (
    Protocol,
    ProtocolDAG,
    ProtocolDAGResult,
    ProtocolResult,
    ProtocolUnit,
    ProtocolUnitFailure,
    ProtocolUnitResult,
    execute_DAG,
)

from . import analysis, orchestration, setup, storage, utils
from .orchestration import get_dependency_df, get_task_df, setup_task_campaign, update_max_tries
from .orchestration.worker import Worker
from .setup import (
    KartografAtomMapper,
    LigandAtomMapper,
    LigandNetwork,
    LomapAtomMapper,
    ligand_network_planning,
    lomap_scorers,
)
from .storage import FileSystemWarehouse

__version__ = version("openfe-pypi")
