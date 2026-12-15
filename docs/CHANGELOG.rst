=========
Changelog
=========

.. current developments

v1.13.2
====================

**Added:**

* Added the helper method ``MultistateEquilFEAnalysis.get_free_energy`` to extract the free energy difference and uncertainty from an MBAR object (`PR #2383 <https://github.com/OpenFreeEnergy/openfe/pull/2383>`_).

**Changed:**

* ``MultistateEquilFEAnalysis`` now uses the same MBAR solve for both the free energy estimate and the overlap matrix (`PR #2383 <https://github.com/OpenFreeEnergy/openfe/pull/2383>`_).
* SepTop and ABFE ligand RMSD is now computed over heavy atoms only, avoiding very long analysis times for ligands with many methyl groups (`PR #2379 <https://github.com/OpenFreeEnergy/openfe/pull/2379>`_).

**Removed:**

* Temporarily removed: DG reporting ``openfe gather-abfe`` and DG and DDG reporting ``openfe gather-septop`` are disabled due to a bug found in uncertainty reporting (https://github.com/OpenFreeEnergy/openfe/issues/2396). Please note that free energy estimates were not affected.
  ``--report=raw`` remains enabled for both ``gather-abfe`` and ``gather-septop``.
  Full functionality will be restored in v1.14.0 (`PR # 2415 <https://github.com/OpenFreeEnergy/openfe/pull/2415/>`_).
* Removed ``MultistateEquilFEAnalysis.get_equil_free_energy`` (`PR #2383 <https://github.com/OpenFreeEnergy/openfe/pull/2383>`_).

**Fixed:**

* The SepTop complex setup unit now correctly passes the pre-equilibrated box vectors to the simulation unit, this should reduce the number of random simulation crashes due to mismatched box vectors (`PR #2409 <https://github.com/OpenFreeEnergy/openfe/pull/2409>`_).
* The intended co-alchemical water is now made alchemical in the ``RelativeHybridTopologyProtocol``, this was previously off by one in the residue index resulting in the wrong water being chosen which could be closer than the cutoff  (`PR #2408 <https://github.com/OpenFreeEnergy/openfe/pull/2408>`_).
* The co-alchemical water selection method now correctly uses periodic distances to select candidate water molecules (`PR #2401 <https://github.com/OpenFreeEnergy/openfe/pull/2401>`_).



v1.13.1
====================

This release includes several improvements and bugfixes for the experimental feature `task-based execution <https://docs.openfe.org/en/v1.13.0/guide/execution/task_based_execution.html>`_, which was introduced in v1.13.0.
It also improves usability for ABFE and SepTop protocols, and enables the OpenEye backend to be used with the NAGL partial charge backend.

**Added:**

* The CLI commands ``gather-abfe`` and ``gather-septop`` now show progress bars for loading results files, to be consistent with ``openfe gather`` behavior (`PR #2360 <https://github.com/OpenFreeEnergy/openfe/pull/2360>`_).
* (**Experimental Feature**) Additions relating to task-based execution:

  * Added ``openfe.orchestration.get_status_summary_df()`` method to the Python API  (analogous to the CLI command ``openfe status --summary``) which returns a pandas DataFrame of all possible statuses and the number of tasks with each status (`PR #2366 <https://github.com/OpenFreeEnergy/openfe/pull/2366/>`_).
  * Added progress bars and up-front input validation to ``openfe to-legacy-json`` (`PR #2374 <https://github.com/OpenFreeEnergy/openfe/pull/2374/>`_).
  * Added a progress bar to ``openfe setup-task-campaign``, as well as an option to show a progress bar in the corresponding Python API ``openfe.setup_task_campaign`` (`PR #2362 <https://github.com/OpenFreeEnergy/openfe/pull/2362>`_).
  * Added additional stdout messaging to the CLI command ``openfe update-task-db`` for improved clarity (`PR #2373 <https://github.com/OpenFreeEnergy/openfe/pull/2373/>`_).


**Changed:**

* The OpenEye backend can now be used with the NAGL partial charge backend (`PR #2393 <https://github.com/OpenFreeEnergy/openfe/pull/2393>`_).
* ``RelativeHybridTopologyProtocol`` will now raise a ``ProtocolValidationError`` during validation if the atom mapping maps a single to triple bond, which leads to unstable simulations, preventing execution of the simulation (`PR #2270 <https://github.com/OpenFreeEnergy/openfe/pull/2270>`_).
* (**Experimental Feature**) Changes relating to task-based execution:

  * ``openfe.Worker`` now validates the input warehouse upon initialization (`PR #2355 <https://github.com/OpenFreeEnergy/openfe/pull/2355>`_).

**Fixed:**

* Fixed ``get_aromatic_rings()`` to correctly merge fused aromatic systems, preventing failures during automatic Boresch restraint selection (`PR #2259 <https://github.com/OpenFreeEnergy/openfe/pull/2259/>`_).
* Fixed error where some test data downloads would fail when using ``openfe test --download-only`` (`PR #2268 <https://github.com/OpenFreeEnergy/openfe/pull/2268>`_).
* Fixed structural analysis for ABFE and SepTop protocols to support fragment-based alignment, preventing failures due to missing host bonds and improving performance by applying trajectory alignment only once per frame (`PR #2257 <https://github.com/OpenFreeEnergy/openfe/pull/2257>`_)
* The output column name for the CLI command ``gather-septop`` has been renamed from ``DG (kcal/mol)`` to ``DG(MLE) (kcal/mol)`` to be consistent with the standard ``gather`` command (`PR #2364 <https://github.com/OpenFreeEnergy/openfe/pull/2364>`_).
* Addressed `pandas deprecation warnings <https://pandas.pydata.org/docs/dev/whatsnew/v3.1.0.html#deprecation-inplace>`_ related to ``inplace`` operations that had been showing in openfe CLI calls (`PR #2360 <https://github.com/OpenFreeEnergy/openfe/pull/2360>`_).
* (**Experimental Feature**) Fixes relating to task-based execution:

  * Sped up ``openfe to-legacy-json`` and ``openfe.Warehouse.gather_all_results()`` from taking on the order of minutes down to on the order of seconds (`PR #2382 <https://github.com/OpenFreeEnergy/openfe/pull/2382/>`_).
  * Improved ``openfe.Worker.execute_unit()`` and ``openfe run-task`` behavior to handle more error and exception types (`PR #2303 <https://github.com/OpenFreeEnergy/openfe/pull/2303>`_).
  * More failure modes (such as errors while loading protocol units) will occur before a task is marked as ``IN_PROGRESS`` (`PR #2303 <https://github.com/OpenFreeEnergy/openfe/pull/2303>`_).
  * Addressed several common error cases in ``openfe.Worker.execute_unit()`` and ``openfe run-task`` where tasks would be left as ``IN_PROGRESS``, which are now appropriately handled as failed (`PR #2303 <https://github.com/OpenFreeEnergy/openfe/pull/2303>`_).


v1.13.0
====================

**Added:**

* Added support for user-defined Boresch restraints in the SepTop and ABFE Protocols (`PR #2019 <https://github.com/OpenFreeEnergy/openfe/pull/2019>`_ and `PR #2128 <https://github.com/OpenFreeEnergy/openfe/pull/2128>`_).
* Added support for Python 3.14 (`PR #2058 <https://github.com/OpenFreeEnergy/openfe/pull/2058>`_).
* Added support for Pydantic 2.13 (`PR #2058 <https://github.com/OpenFreeEnergy/openfe/pull/2058>`_).
* The ``AbsoluteBindingProtocol`` and ``AbsoluteSolvationProtocol`` now carry out structural analyses at the end of the simulation.
  For all legs, except vacuum, a symmetry-corrected ligand RMSD is calculated.
  For complex transformations, a ligand COM drift and protein 2D RMSD is also calculated.
  All results are written to a numpy NPZ file named ``structural_analysis.npz``, alongside PNGs for the plots for each analysis type (`PR #2220 <https://github.com/OpenFreeEnergy/openfe/pull/2220>`_).
* A new ``analysis_settings`` field has been added to ``AbsoluteBindingSettings`` and ``AbsoluteSolvationSettings`` to control post-simulation analysis (`PR #2220 <https://github.com/OpenFreeEnergy/openfe/pull/2220>`_).
* ``raise_errors`` argument added to ``bulk_assign_partial_charges`` method to allow to skip raising an ``ExceptionGroup`` with the details of any molecules which fail to have partial charges assigned, by default this is set to ``True`` to maintain the previous behavior (`PR #2180 <https://github.com/OpenFreeEnergy/openfe/pull/2180>`_).
* The ``assign_offmol_partial_charges`` and ``bulk_assign_partial_charges`` functions can assign charges from a list of OpenFF SMIRNOFF style force fields.
  Set ``method=forcefield`` and provide a list of force field files via the new keyword argument ``forcefields``.
  This is also supported in the  ``charge-molecules`` CLI command and is set by using a yaml settings file (`PR #2152 <https://github.com/OpenFreeEnergy/openfe/pull/2152>`_).

* (**Experimental Feature**) Added CLI commands for task-based execution, including:

  * CLI commands ``setup-task-campaign`` and ``run-task`` for running task-based execution (`PR #2174 <https://github.com/OpenFreeEnergy/openfe/pull/2174>`_).
  * ``--networks-only`` option to ``plan-rbfe-network`` and ``plan-rhfe-network`` CLI commands to only output the AlchemicalNetwork JSON file and LigandNetwork graphml file, but construct none of the Transformation JSON files.
    This option is useful for preparing inputs for task-based execution (`PR #2174 <https://github.com/OpenFreeEnergy/openfe/pull/2174>`_).
  * ``to-legacy-json`` CLI command that writes out task-based execution results as legacy quickrun-style results that can be passed to ``gather`` (`PR #2174 <https://github.com/OpenFreeEnergy/openfe/pull/2174>`_).
  * ``openfe status`` command (`PR #2156 <https://github.com/OpenFreeEnergy/openfe/pull/2156>`_) that shows the status of all tasks in a worker task database.
  * ``--summary`` flag to the ``openfe status`` command that shows the each task status type and the number of tasks with that status (`PR #2201 <https://github.com/OpenFreeEnergy/openfe/pull/2201>`_).

* (**Experimental Feature**) Added Python API functionality for task-based execution, including:

  * ``openfe.setup_task_campaign()``, which creates a task-based campaign from an AlchemicalNetwork (`PR #2174 <https://github.com/OpenFreeEnergy/openfe/pull/2174>`_)
  * ``openfe.Worker``, which is used to execute the task-based campaign (`PR #2172 <https://github.com/OpenFreeEnergy/openfe/pull/2172>`_).
  * ``openfe.storage.FileSystemWarehouse`` and its parent class ``openfe.storage.WarehouseBaseClass`` (`PR #1864 <https://github.com/OpenFreeEnergy/openfe/pull/1864>`_).
  * ``openfe.TaskStatusDB`` and the helper functions ``openfe.get_task_df``, ``openfe.get_dependency_df`` (`PR #2155 <https://github.com/OpenFreeEnergy/openfe/pull/2155>`_).
  * ``openfe.update_max_tries()`` for updating a ``TaskStatusDB`` (`PR #2227 <https://github.com/OpenFreeEnergy/openfe/pull/2227/>`_).

**Changed:**

* The default lambda schedule for VdW decoupling in the vacuum leg of ``AbsoluteSolvationProtocol`` has been amended to remove redundant windows where the LJ interactions were being scaled even though there are no nonbonded interactions in vacuum (`PR #2241 <https://github.com/OpenFreeEnergy/openfe/pull/2241>`_).
* ``AbsoluteSolvationProtocol`` now has separate lambda settings for the solvent and vacuum legs (`PR #2241 <https://github.com/OpenFreeEnergy/openfe/pull/2241>`_).
* The ``AbsoluteSolvationSettings`` class will now raise a ``ValueError`` if initialized with nonidentical solvent and vacuum force field settings after excluding the ``nonbonded_method`` field (`PR #2185 <https://github.com/OpenFreeEnergy/openfe/pull/2185>`_).
* The ``AbsoluteSolvationProtocol`` will now raise a ``ValueError`` during validation if the solvent and vacuum force field settings do not match exactly after excluding the ``nonbonded_method`` field (`PR #2185 <https://github.com/OpenFreeEnergy/openfe/pull/2185>`_).
* ``RelativeHybridTopologyProtocol`` will now raise a ``ValueError`` during validation if the atom mapping would result in breaking a chemical bond, which is not supported by the protocol, preventing execution of the simulation ((`PR #2121 <https://github.com/OpenFreeEnergy/openfe/pull/2121>`_).
* The ``bulk_assign_partial_charges`` method now raises an ``ExceptionGroup`` with the details of any molecules which fail
  to have partial charges assigned (`PR #2171 <https://github.com/OpenFreeEnergy/openfe/pull/2171>`_).
* Changed CLI help sections from "Network Planning", "Quickrun Executor" and "Miscellaneous" to "Planning & Setup", "Execution", "Results Gathering", and "Miscellaneous" (`PR #2171 <https://github.com/OpenFreeEnergy/openfe/pull/2171>`_).
* The forward and reverse convergence analysis now retains and plots the free energy estimates at the fractions MBAR could evaluate, instead of discarding the whole analysis, when MBAR fails to converge at low fractions of uncorrelated samples.
  Individual MBAR failures are recorded as NaN (`PR #1984 <https://github.com/OpenFreeEnergy/openfe/pull/1984>`_).
* The ``RelativeHybridTopologyProtocol`` will now raise a ``ValueError`` during validation if the atom mapping is empty preventing execution of the simulation (`PR #2120 <https://github.com/OpenFreeEnergy/openfe/pull/2120>`_).
* Small molecules in ``RelativeHybridTopologyProtocol``, ``SepTopProtocol``, and ``AbsoluteBindingProtocol`` topologies (including the output PDB) are now named LIG (alchemical ligand) and COF (cofactors) instead of UNK.
  If a residue name was already assigned, the assigned one is kept (`PR #2042 <https://github.com/OpenFreeEnergy/openfe/pull/2042>`_ and `PR #2118 <https://github.com/OpenFreeEnergy/openfe/pull/2118>`_).
* The ``PlainMDProtocol`` now assigns the residue name ``"LIG"`` (or ``"LG?"`` where ``?`` is a number between 1 and 9 to yield a unique residue name) and a unique residue number to all SmallMoleculeComponents.
  Previously, these would have been assigned the residue name ``"UNK"`` (`PR #2178 <https://github.com/OpenFreeEnergy/openfe/pull/2178>`_).
* The ``RelativeHybridTopologyProtocol`` will now raise a ValueError during validation if the number of heavy atoms in the atom mapping is less than 4 and the components have more than 6 heavy atoms preventing execution of the simulation (`PR #2122 <https://github.com/OpenFreeEnergy/openfe/pull/2122>`_).

**Removed:**

* Dropped support for Python 3.11 (`PR #2058 <https://github.com/OpenFreeEnergy/openfe/pull/2058>`_).
* Removed the unused methods ``metadatastore``, ``resultclient``, and ``resultserver`` from ``openfe.storage`` (`PR #1864 <https://github.com/OpenFreeEnergy/openfe/pull/1864>`_).

**Fixed:**

* Ligands are now returned in the input order by ``bulk_assign_partial_charges`` and the CLI when using more than one processor to assign charges (`PR #2151 <https://github.com/OpenFreeEnergy/openfe/pull/2151>`_).
* Fixed inflated ligand RMSD in the RelativeHybridTopology protocol's structural analysis for systems containing cofactors; the ligand RMSD is now computed for the alchemical ligand alone rather than conflating it with cofactors that shared the UNK residue name (`PR #2042 <https://github.com/OpenFreeEnergy/openfe/pull/2042>`_).
* The forward and reverse analysis has been fixed to now correctly subsamples the timeseries.
  Before, the analysis would incorrectly subsample across replicas (`PR #2059 <https://github.com/OpenFreeEnergy/openfe/pull/2059>`_ and `PR #2128 <https://github.com/OpenFreeEnergy/openfe/pull/2128>`_).



v1.12.0
====================

This release incorporates changes made to the OpenFE Ecosystem with the following releases:
  * `cinnabar v0.6.0 <https://cinnabar.openfree.energy/en/latest/CHANGELOG.html#v0-6-0>`_
  * `konnektor v0.4.0 <https://konnektor.openfree.energy/en/latest/CHANGELOG.html#v0-4-0>`_
  * `kartograf v2.0 <https://kartograf.openfree.energy/en/latest/CHANGELOG.html#v2-0>`_
  * `Lomap v3.3.0 <https://lomap.openfree.energy/en/latest/CHANGELOG.html#v3-3-0>`_
  * `openfe_analysis v0.5.0 <https://openfe-analysis.readthedocs.io/en/latest/CHANGELOG.html#v0-5-0>`_

**Added:**

* Added CLI reference documentation for ``openfe test`` and ``openfe view-ligand-network`` (`PR #2017 <https://github.com/OpenFreeEnergy/openfe/pull/2017>`_).
* Added structural analysis to the SepTop protocol. Results are saved as NPZ files and plots are generated automatically.
  Analysis settings for SepTop are configurable via ``MultiStateAnalysisSettings`` (`PR #1982 <https://github.com/OpenFreeEnergy/openfe/pull/1982>`_).

**Changed:**

* AFE Protocols (``AbsoluteBindingProtocol`` and ``AbsoluteSolvationProtocol``) now assign a single uuid for all ``ProtocolUnits`` in a repeat rather than separating the uuid by legs of the transformation (`PR #1948 <https://github.com/OpenFreeEnergy/openfe/pull/1948>`_).
* Absolute free energy predictions generated using the gather CLI command are now sorted by ligand name (`PR #1989 <https://github.com/OpenFreeEnergy/openfe/pull/1989>`_).
* Improved alchemical charge correction to support explicitly solvated systems (``SolvatedPDBComponent`` and ``ProteinMembraneComponent``) by determining ion parameters from the forcefield if not present in the topology (`PR #1978 <https://github.com/OpenFreeEnergy/openfe/pull/1978>`_).
* A warning is no longer raised by Hybrid Topology Protocols for mappings with element changes in core atoms (`Issue #1961 <https://github.com/OpenFreeEnergy/openfe/issues/1961>`_).
* The ``RelativeHybridTopologyProtocol``, ``AbsoluteBindingProtocol``, ``AbsoluteSolvationProtocol``, and ``SepTopProtocol`` now return an unbiased estimate of the standard deviation via the ``get_uncertainty`` method, reported uncertainties are expected to be larger than before (`PR #2000 <https://github.com/OpenFreeEnergy/openfe/pull/2000>`_).

**Deprecated:**

* ``LigandNetwork.to_rbfe_alchemical_network()`` has been deprecated and will be removed in gufe v1.13.0 (`PR #793 <https://github.com/OpenFreeEnergy/gufe/pull/793>`_).

**Removed:**

* Removed ``openfe.setup.atom_mapping.PersesAtomMapper`` and ``openfe.setup.atom_mapping.default_perses_scorer`` (`PR #1943 <https://github.com/OpenFreeEnergy/openfe/pull/1943>`_).



v1.11.1
====================

**Fixed:**

* Fixed slow response time of CLI commands (`PR #1972 <https://github.com/OpenFreeEnergy/openfe/pull/1972>`_).




v1.11.0
====================

* **openfe v1.11.0** introduces support for protein-membrane systems both with the Python API and the CLI. See our tutorial `RBFE calculations of a Protein-Membrane System <https://docs.openfree.energy/en/latest/tutorials/rbfe_membrane_protein.html>`_ for details.

The `ability to resume execution of incomplete transformations <https://docs.openfree.energy/en/v1.10.0/guide/execution/quickrun_execution.html>`_ that was introduced in ``openfe v1.10.0`` is now available for the plain MD and SepTop protocols.

See below for the full changelog for this release:

**Added:**

* Added support for systems with membranes to the following protocols:
  PlainMDProtocol, RelativeHybridTopologyProtocol, SepTopProtocol, and AbsoluteBindingProtocol (`PR #1561 <https://github.com/OpenFreeEnergy/openfe/pull/1561>`_).
* Added support for membrane systems to ``openfe plan-rbfe-network``.
  Use ``--protein-membrane`` instead of the ``--protein`` argument, and see the tutorial on preparing membrane systems (`PR #1896 <https://github.com/OpenFreeEnergy/openfe/pull/1896>`_).
* Added API support for resuming the PlainMDProtocol (`PR #1884 <https://github.com/OpenFreeEnergy/openfe/pull/1884>`_).
* Added API support for resuming the SepTopProtocol. (`PR #1949 <https://github.com/OpenFreeEnergy/openfe/pull/1949>`_).
* The ``validate`` method for the SepTopProtocol has been implemented.
  This means that settings and system validation can mostly be done prior to Protocol execuation by calling ``SepTopProtocol.validate(stateA, stateB, mapping=None)`` (`PR #1946 <https://github.com/OpenFreeEnergy/openfe/pull/1946>`_).

**Changed:**

* The SepTopProtocol now has a dedicated Analysis unit.
  At the top level API, this does not change behavior, but if you are directly interfacing with th ProtocolUnits, you will have to account for this change.
  The SepTopProtocolResult now solely uses the Analysis units (`PR #1937 <https://github.com/OpenFreeEnergy/openfe/pull/1937>`_).
* Updated the chemical systems user guide and the defining protocols user guide to reflect recent protocol updates, including adding membrane support (`PR #1933 <https://github.com/OpenFreeEnergy/openfe/pull/1933>`_).
* The default value for the Hybrid TopologyProtocol setting ``turn_off_core_unique_exceptions`` has been changed to ``True``.
  This means 1-4 interactions involving the unique alchemical atoms and core regions will now be interpolated on/off accordingly by default (`PR #1856 <https://github.com/OpenFreeEnergy/openfe/pull/1856>`_).

**Deprecated:**

* Perses atom mapper and scorer functionality is deprecated, now slated to be removed in ``openfe v1.12``.
  This includes ``PersesAtomMapper`` and ``default_perses_scorer`` (`PR #1857 <https://github.com/OpenFreeEnergy/openfe/pull/1857>`_).

**Fixed:**

* Fix erroneous logging information message which would mention setting up the alchemical system when running simulation or analysis units with the hybrid topology, AHFE or ABFE Protocols (`PR #1915 <https://github.com/OpenFreeEnergy/openfe/pull/1915>`_).
* System equality checks on resuming no longer expect complete equality in the force parameters.
  This fixes a scenario where small changes in precision due to running on different machines would prevent users from restarting their simulations (`PR #1914 <https://github.com/OpenFreeEnergy/openfe/pull/1914>`_).



v1.10.0
====================

This release introduces the ability to resume execution of an incomplete transformation using ``openfe quickrun`` with the ``--resume`` flag.
See the `quickrun documentation <https://docs.openfree.energy/en/v1.10.0/guide/execution/quickrun_execution.html>`_ details.

**Added:**

* Added ``--resume`` flag to ``openfe quickrun``.
  Quickrun now temporarily caches ``protocolDAG`` information and, when used with the ``--resume`` flag, quickrun will attempt to resume execution of an incomplete transformation (`PR #1848 <https://github.com/OpenFreeEnergy/openfe/pull/1848>`_).
* Added API support to resume ``RelativeHybridTopologyProtocol`` simulations (`PR #1774 <https://github.com/OpenFreeEnergy/openfe/pull/1774>`_).
* Added API support to resume ``AbsoluteBindingProtocol`` and ``AbsoluteSolvationProtocol`` simulations (`PR #1808 <https://github.com/OpenFreeEnergy/openfe/pull/1808>`_).

**Deprecated:**

* Perses atom mapper and scorer functionality is deprecated, slated to be removed in ``openfe v2.0``.
  This includes ``PersesAtomMapper`` and ``default_perses_scorer`` (`PR #1857 <https://github.com/OpenFreeEnergy/openfe/pull/1857>`_).

**Fixed:**

* Fixed bug introduced in v1.9.0 to ``openfe gather-abfe --report=raw`` where additional unit results for Setup and Simulation units would be shown.
  This fix restores the behavior prior to v1.9.0 (`PR #1876 <https://github.com/OpenFreeEnergy/openfe/pull/1876>`_).



v1.9.1
====================

**Fixed:**

* Fixed a bug in Protocol termination for the HybridTop and AFE Protocols which would unnecessarily declare an ``UnboundLocalError``.
* Updated ``openfe_analysis`` dependency  to fix issue with RMSD analysis (`Issue #1834 <https://github.com/OpenFreeEnergy/openfe/issues/1834>`_).



v1.9.0
====================

**Added:**

* The ``validate`` method for the RelativeHybridTopologyProtocol has been implemented.
  This means that settings and system validation can mostly be done prior to Protocol execution by calling ``RelativeHybridTopologyProtocol.validate(stateA, stateB, mapping)`` (`PR #1740 <https://github.com/OpenFreeEnergy/openfe/pull/1740>`_).

* Added ``openfe test --download-only`` flag, which downloads all test data stored remotely to the local cache (`PR #1814 <https://github.com/OpenFreeEnergy/openfe/pull/1814>`_).

**Changed:**

* The absolute free energy protocols (AbsoluteBindingProtocol and AbsoluteSolvationProtocol) have been broken into multiple
  protocol units, allowing for setup, run, and analysis to happen
  separately in the future when relevant changes to protocol execution are
  made (`PR #1776 <https://github.com/OpenFreeEnergy/openfe/pull/1776>`_).
* The relative free energy protocol (RelativeHybridTopologyProtocol) has been
  broken into multiple protocol units, allowing for the setup, run, analysis to happen
  separately (`PR #1773 <https://github.com/OpenFreeEnergy/openfe/pull/1773>`_).

**Fixed:**

* Fixed bug in ligand network visualization (such as with ``openfe view-ligand-network``) so that ligand names are no longer cut off by the plot border (`PR #1822 <https://github.com/OpenFreeEnergy/openfe/pull/1822>`_).
* Endstates in the RelativeHybridTopologyProtocol are now being created
  in a manner that allows for isomorphic molecules that differ between
  endstates to have different parameters (`PR #1772 <https://github.com/OpenFreeEnergy/openfe/pull/1772>`_).



v1.8.1
====================

**Added:**

* Added a progress bar for ``openfe gather`` JSON loading (`PR #1786 <https://github.com/OpenFreeEnergy/openfe/pull/1786>`_).

**Fixed:**

* Due to issues with OpenFF's handling of toolkit registries
  with NAGL, the use of NAGL models (e.g. AshGC) when OpenEye
  is installed but not requested as the charge backend has been
  disabled (Issue #1760, `PR #1762 <https://github.com/OpenFreeEnergy/openfe/pull/1762>`_).
* Fixed bug in ligand network visualization (such as with ``openfe view-ligand-network``) so that ligand names are no longer cut off by the plot border (`PR #1822 <https://github.com/OpenFreeEnergy/openfe/pull/1822>`_).



v1.8.0
====================

**Added:**

* The ``HybridTopologyFactory`` supports building hybrid OpenMM systems which contain ``CMAPTorsionForces`` on non-alchemical atoms.
  This should allow for simulations using Amber ff19SB (`PR #1695 <https://github.com/OpenFreeEnergy/openfe/pull/1695>`_).
* Added experimental features ``openfe gather-septop`` and ``openfe gather-abfe``, which are analogous to ``openfe gather`` and allow for gathering results generated by the Separated Topologies and Absolute Binding Free Energy protocols, respectively.  These commands are experimental and are liable to be changed in a future release.
* Emit a clarifying log message when a user gets a warning from JAX (`PR #1585 <https://github.com/OpenFreeEnergy/openfe/pull/1585>`_, fixes `Issue #1499 <https://github.com/OpenFreeEnergy/openfe/issues/1499>`_).
* Disable JAX acceleration by default, see https://docs.openfree.energy/en/latest/guide/troubleshooting.html#pymbar-disable-jax for more information (`PR #1694 <https://github.com/OpenFreeEnergy/openfe/pull/1692>`_).
* New options have been added to the ``AlchemicalSettings`` of the ``SepTopProtocol``, ``AbsoluteSolvationProtocol`` and ``AbsoluteBindingProtocol``. Notably, these options allow users to control the softcore parameters as well as the use of long range dispersion corrections (`PR #1742 <https://github.com/OpenFreeEnergy/openfe/pull/1742>`_).

**Changed:**

* ``openfe gather`` is now more rigorous in extracting ligand names and run types. These are now determined directly from component attributes, rather than relying on naming conventions. (`PR #1691 <https://github.com/OpenFreeEnergy/openfe/pull/1702>`_).
* Updated installation docs to recommend ``miniconda`` with ``conda-lock`` as the preferred installation method (`PR #1692 <https://github.com/OpenFreeEnergy/openfe/pull/1692>`_).



v1.7.0
====================

This release brings several long awaited features to OpenFE, including the SepTop and ABFE Protocols, as well as the adoption of more computationally efficient settings in the CLI and across the Python API.

The v1.7.0 release also comes with some API changes and breaks, including:
  * "CUDA" is now the default platform in the settings, you will need to change this if you run on a non-NVIDIA-powered platform.
  * The default solvation cutoff is now 1.5 nm, to avoid issues with small boxes when dealing with ligands in solvent. When calculating complexes using the MD or HybridTopology Protocols with the API, you will need to reduce this value to ~ 1 nm to avoid excessively large water boxes.
  * The API has fully migrated to Pydantic V2 and the ``GufeQuantity`` scheme. This only affects Protocol developers. If needed, please see the `gufe typing documentation <https://gufe.openfree.energy/en/latest/generated/gufe.settings.typing.html>`_ for more details.

Note that if you want to use NAGL to assign partial charges, you must use ``python >= 3.11``.
Python 3.10 support is no longer maintained according to `SPEC 0 <https://scientific-python.org/specs/spec-0000/>`_ guidelines.
The openfe lock file and docker and apptainer images use Python 3.12, and so charge assignment with NAGL will work without intervention.

**Added:**

* Addition of an Absolute Binding Free Energy Protocol (`PR #1045 <https://github.com/OpenFreeEnergy/openfe/pull/1045>`_).
* Added `a cookbook for using jq to inspect JSON files <https://docs.openfree.energy/en/v1.7.0/cookbook/jq_inspection.html>`_.
* The AbsoluteSolvationProtocol now properly implements the ``validate`` method,
  allowing users to verify inputs by calling the method directly (`PR #1572 <https://github.com/OpenFreeEnergy/openfe/pull/1572>`_).
* Added a new RBFE protocol based on Separated Topologies (`PR #1057 <https://github.com/OpenFreeEnergy/openfe/pull/1057>`_).

**Changed:**

* The default atom mapper used in the CLI has been changed from ``LomapAtomMapper`` to ``KartografAtomMapper`` in line with the recommended defaults from the industry benchmarking paper. Users who wish to continue to use ``LomapAtomMapper`` can do so via the YAML configuration file. See the `documentation <https://docs.openfree.energy/en/latest/tutorials/rbfe_cli_tutorial.html#customize-your-campaign-setup>`_ for details (`PR #1530 <https://github.com/OpenFreeEnergy/openfe/pull/1530>`_).
* An improved error message is now shown when a mapping involving a changing constraint length cannot be fixed (`PR #1529 <https://github.com/OpenFreeEnergy/openfe/pull/1529>`_).
* The default platform for OpenMM-based Protocols is now CUDA and will fail by default on a non-Nvidia GPU enabled system (`PR #1576 <https://github.com/OpenFreeEnergy/openfe/pull/1576>`_).
* Remove unnecessary limit on residues ids (``resids``) when getting mappings from topology in ``topology_helpers.py`` utility module (`PR #1539 <https://github.com/OpenFreeEnergy/openfe/pull/1539>`_).
* The relative hybrid topology protocol no longer runs the FIRE minimizer when ``dry=True`` (`PR #1468 <https://github.com/OpenFreeEnergy/openfe/pull/1468>`_).
* Units must be explicitly assigned when defining ``Settings`` parameters, and values will be converted to match the default units for a given field. For example, use ``1.0 * units.bar`` or ``"1 bar"`` for pressure, and ``300 * unit.kelvin`` or ``"300 kelvin"`` for temperature.
* For protocol developers: ``FloatQuantity`` is no longer supported. Instead, use ``GufeQuantity`` and ``specify_quantity_units()`` to make a ``TypeAlias``. See the `gufe typing documentation <https://gufe.openfree.energy/en/latest/generated/gufe.settings.typing.html>`_ for more details.
* The default ``time_per_iteration`` setting of the ``MultiStateSimulationSettings`` class has been increased from 1.0 ps to 2.5 ps as part of the fast settings update (`PR #1523 <https://github.com/OpenFreeEnergy/openfe/pull/1523>`_).

* The default ``box_shape`` setting of the ``OpenMMSolvationSettings`` class has been changed from ``cubic`` to ``dodecahedron`` to improve simulation efficiency as part of the fast settings update (`PR #1523 <https://github.com/OpenFreeEnergy/openfe/pull/1523>`_).

* The default ``solvent_padding`` settings of the ``OpenMMSolvationSettings`` class has been increased from 1.2 nm to 1.5 nm to be compatible with the new ``box_shape`` default as part of the fast settings update (`PR #1523 <https://github.com/OpenFreeEnergy/openfe/pull/1523>`_).

* The default ``nonbonded_cutoff`` setting of the ``OpenMMSystemGeneratorFFSettings`` class has been decreased to 0.9 nm from 1.0 nm, in line with current force fields best practices and our newly validated fast settings (`PR #1523 <https://github.com/OpenFreeEnergy/openfe/pull/1523>`_).

* When calling the CLI ``openfe plan_rbfe_network``, the ``RelativeHybridTopologyProtocol`` settings now reflects the above "fast" settings updates. This includes;

  * Dodecahedron box solvation
  * Solvation cutoff of 1.5 nm in solvent-only legs, and 1.0 nm in complex legs
  * A replica exchange rate of 2.5 ps
  * A 0.9 nm nonbonded cutoff

**Deprecated:**

* Deprecated ``openfe.utils.visualization_3D.view_mapping_3d()``. Use the method ``LigandAtomMapping.view_3d()`` instead (`PR #1592 <https://github.com/OpenFreeEnergy/openfe/pull/1592>`_).
* Deprecated ``openfe.utils.ligand_utils.get_alchemical_charge_difference()``, which is replaced by ``LigandAtomMapping.get_alchemical_charge_difference()`` in ``gufe`` (`PR #1479 <https://github.com/OpenFreeEnergy/openfe/pull/1479>`_).

**Fixed:**

* Charged molecules are now explicitly disallowed in the
  AbsoluteSolvationProtocol(`PR #1572 <https://github.com/OpenFreeEnergy/openfe/pull/1572>`_).



v1.6.1
====================
This release includes minor fixes and updates to tests.

**Added:**

* Added a cookbook for using ``jq`` to inspect JSON files.

**Changed:**

* Remove unnecessary limit on residues ids (``resids``) when getting mappings from topology in ``topology_helpers.py`` utility module.
* The relative hybrid topology protocol no longer runs the FIRE minimizer when ``dry=True``.

**Fixed:**

* Updated tests to expect to find NAGL, now that it is supported.



v1.6.0
====================
This release adds support for OpenMM 8.3.0 and Python 3.13.

**Added:**

* Added support for openmm 8.3.0 (benchmarking results at `Issue #1377 <https://github.com/OpenFreeEnergy/openfe/issues/1377>`_.
* Added support for ``python 3.13`` (we no longer guarantee support for ``python 3.10``).
* Adds a new internal API for defining alchemical restraints (`PR #1043 <https://github.com/OpenFreeEnergy/openfe/pull/1043>`_).



v1.5.0
====================
This release includes support for openmm 8.2 and numpy v2. Checkpoint interval default frequency has changed, resulting in much smaller file sizes. There are also a few minor changes as a result of migrating to use **konnektor** as the backend for many network generators.


**Added:**

* Added support for openmm 8.2 (`PR #1366 <https://github.com/OpenFreeEnergy/openfe/pull/1366>`_)
* Added optional ``n_processes`` (number of parallel processes to use when generating the network) arguments for network planners (`PR #927 <https://github.com/OpenFreeEnergy/openfe/pull/927>`_).
* Added optional ``progress`` (whether to show progress bar) for ``openfe.setup.ligand_network_planning.generate_radial_network`` (default= ``False``, such that there is no default behavior change)(`PR #927 <https://github.com/OpenFreeEnergy/openfe/pull/927>`_).
* Added compatibility for numpy v2 (`PR #1260 <https://github.com/OpenFreeEnergy/openfe/pull/1260>`_).

**Changed:**

* The checkpoint interval default frequency has been increased to every
  nanosecond. ``real_time_analysis_interval`` no longer needs to be divisible
  by the checkpoint interval, allowing users of the ``HybridTopologyProtocol``
  and ``AbsoluteSolvationProtocol`` to write checkpoints less frequently and
  yielding smaller file sizes.
* `konnektor <https://konnektor.openfree.energy/en/latest/>`_ is now used as the backend for all network generation (`PR #927 <https://github.com/OpenFreeEnergy/openfe/pull/927>`_).
* ``openfe.setup.ligand_network_planning.generate_maximal_network`` now returns the *best* mapping for each edge, rather than *all possible* mappings for each edge. If multiple mappers are passed but no scorer, the first mapper passed will be used, and a warning will be raised (`PR #927 <https://github.com/OpenFreeEnergy/openfe/pull/927>`_).

**Fixed:**

* Absolute free energy calculations (e.g. ``AbsoluteSolvationProtocol``) now
  correctly pass the equilibrated box vectors to the alchemical simulation.
  In the past default vectors were used, which in some cases led to random
  crashes due to an abrupt volume change. We do not believe that this
  significantly affected free energy results (`PR #1275 <https://github.com/OpenFreeEnergy/openfe/pull/1275>`_).



v1.4.0
====================

This release includes significant quality of life improvements for the CLI's ``openfe gather`` command.

**Added:**

* ``openfe gather`` now accepts any number of filepaths and/or directories containing results JSON files, instead of only accepting one results directory (`PR #1212 <https://github.com/OpenFreeEnergy/openfe/pull/1212>`_).
* When running ``openfe gather --report=dg`` and result edges have fewer than 2 replicates, an error will be thrown up-front instead of failing downstream with a ``numpy.linalg.LinAlgError: SVD did not converge`` error (`PR #1243 <https://github.com/OpenFreeEnergy/openfe/pull/1243>`_).
* ``openfe gather`` includes failed simulations in its output, with ``Error`` listed in place of a computed value, instead of simply omitting those results from the output table (`PR #1227 <https://github.com/OpenFreeEnergy/openfe/pull/1227>`_).
* ``openfe gather --report=dg`` (the default) checks for connectivity of the results network and throws an error if the network is disconnected or has fewer than 3 edges (`PR #1227 <https://github.com/OpenFreeEnergy/openfe/pull/1227>`_).
* ``openfe gather`` prints warnings for all results JSONs whose simulations have failed or are otherwise invalid  (`PR #1227 <https://github.com/OpenFreeEnergy/openfe/pull/1227>`_ ).
* ``openfe gather`` now throws an error up-front if no valid results are provided, instead of returning an empty table (`PR #1245 <https://github.com/OpenFreeEnergy/openfe/pull/1245>`_).

**Changed:**

* Improved formatting of ``openfe gather`` output tables. Use ``--tsv`` to instead view the raw tsv formatted output (this was the default behavior as of v1.3.x) (`PR #1246 <https://github.com/OpenFreeEnergy/openfe/pull/1246>`_).
* Improved responsiveness of several CLI commands (`PR #1254 <https://github.com/OpenFreeEnergy/openfe/pull/1254>`_).


v1.3.1
====================
Bugfix release - Improved error handling and code cleanup.

We are also dropping official support for MacOSX-x86_64.
Any platform-specific bugs will be addressed when possible, but as a low priority.

**Added:**

* ``openfe gather`` now detects failed simulations up-front and prints warnings to stdout (`PR #1207 <https://github.com/OpenFreeEnergy/openfe/pull/1207>`_).

**Changed:**

* Temporarily disabled bootstrap uncertainties in forward/reverse analysis due to solver loop issues when dealing with too small a set of samples (`PR #1174 <https://github.com/OpenFreeEnergy/openfe/pull/1174>`_).

**Removed:**

* Dropped official support for MacOSX-x86_64. Any platform-specific bugs will be addressed when possible, but as a low priority.
* Unused trajectory handling code was removed from ``openfe.utils``, please use ``openfe-analysis`` instead (`PR #1182 <https://github.com/OpenFreeEnergy/openfe/pull/1182>`_).

**Fixed:**

* Fixed `issue #1178 <https://github.com/OpenFreeEnergy/openfe/issues/1178>`_ -- The GPU system probe is now more robust to different ways the ``nvidia-smi`` command can fail (`PR #1186 <https://github.com/OpenFreeEnergy/openfe/pull/1186>`_)
* Fixed bug where openmm protocols using default settings would re-load from JSON as a different gufe key due to unit name string representation discrepancies (`PR #1210 <https://github.com/OpenFreeEnergy/openfe/pull/1210>`_)


v1.3.0
====================

**Added:**

* Added CLI support for ``generate_lomap_network``. This option can be specified as a `YAML-defined setting <https://docs.openfree.energy/en/stable/guide/cli/cli_yaml.html>`_
* Added ``--n-protocol-repeats`` CLI option to allow user-defined number of repeats per quickrun execution. This allows for parallelizing execution of repeats by setting ``--n-protocol-repeats=1`` and calling ``quickrun`` on the same input file multiple times.
* Added a new CLI command (``charge-molecules``) to bulk assign partial charges to molecules `PR#1068 <https://github.com/OpenFreeEnergy/openfe/pull/1068>`_
* CLI setup will raise warnings for unsupported top-level YAML fields.
* OpenMMEngineSettings now has a `gpu_device_index` attribute allowing users to pass through a list of ``ints`` to select the GPU devices to run their simulations on.
* Add support for variable position/velocity trajectory writing.
* ``openfe gather`` now supports replicates that have been submitted in parallel across separate directories.

**Changed:**

* Networks planned using the CLI will now automatically use an extended protocol for transformations involving a net charge change `PR#1053 <https://github.com/OpenFreeEnergy/openfe/pull/1053>`_
* The ``plan-rhfe-network`` and ``plan-rbfe-network`` CLI commands will now assign partial charges before planning the network if charges are not present, the charge assignment method can be controlled via the yaml settings file `PR#1068 <https://github.com/OpenFreeEnergy/openfe/pull/1068>`_
* `openfe.protocols.openmm_rfe._rfe_utils.compute` has been moved to `openfe.protocols.openmm_utils.omm_compute`.
* ``openfe gather`` now includes *all* edges with missing runs (instead of just the first failing edge) when raising a "missing runs" error.
* ``openfe quickrun`` now creates the parent directory as-needed for user-defined output json paths (``-o``).
* The MBAR bootstrap (1000 iterations) error is used to estimate protocol uncertainty instead of the statistical uncertainty (one standard deviation) and pymbar3 is no longer supported `PR#1077 <https://github.com/OpenFreeEnergy/openfe/pull/1077>`_
* CLI network planners' default names use prefixes `rbfe_` or `rhfe_` , instead of `easy_rbfe` or `easy_rhfe`, to simplify default transformation names.

**Removed:**

* openfe is no longer tested against macos-12. macos support is, for now, limited to osx-arm64 (macos-14+).

**Fixed:**

* ``openfe quickrun`` now creates the parent directory as-needed for user-defined output json paths (``-o``).
* OpenMM CPU vacuum calculations now enforce the use of a single CPU to avoid large performance losses.



v1.2.0
====================

**Added:**

* New `cookbook featuring bespokefit <https://docs.openfree.energy/en/stable/cookbook/bespoke_parameters.html>`_

**Fixed:**

* Improved responsiveness of CLI calls
* Fixed bug where `openfe gather --report raw` was only including first replicates.



v1.1.0
====================

**Added:**

* Extended system solvation tooling, including support for; non-cubic boxes,
  explicitly defining the number of waters added, the box vectors, and box size
  as supported by `Modeller.addSolvent` in OpenMM 8.0 and above.

**Changed:**

* Improved documentation of the OpenMMSolvationSettings.
* The `PersesAtomMapper` now uses openff.units inline with the rest of the package.
* Structural analysis data is no longer written to `structural_analysis.json`
  but rather a 32bit numpy compressed file named `structural_analysis.npz`
  (`PR #937 <https://github.com/OpenFreeEnergy/openfe/pull/937>`_).
* Structural analysis array data is no longer directly returned in the
  RelativeHybridTopologyProtocol result dictionary. Instead it should
  be accessed from the serialized NPZ file `structural_analysis.npz`.
  The `structural_analysis` key now contains a path to the NPZ file,
  if the structural analysis did not fail (the `structural_analysis_error`
  key will instead be present on failure) (`PR #937 <https://github.com/OpenFreeEnergy/openfe/pull/937>`_).
* Add duecredit citations for pymbar when calling
  `openfe.protocols.openmm_utils.multistate_analysis`.

**Fixed:**

* 2D RMSD plotting now allows for fewer than 5 states (`PR #896 <https://github.com/OpenFreeEnergy/openfe/pull/896>`_).
* 2D RMSD plotting no longer draws empty axes when
  the number of states - 1 is not divisible by 4 (`PR #896 <https://github.com/OpenFreeEnergy/openfe/pull/896>`_).
* The RelativeHybridTopologyProtocol result unit is now much smaller,
  due to the removal of structural analysis data (`PR #937 <https://github.com/OpenFreeEnergy/openfe/pull/937>`_).



v1.0.1
====================

**Added:**

* Debug script in devtools to test OpenMM installation.
* Use rever to manage changelog.

**Changed:**

* Updated docs to reference miniforge instead of mambaforge since they are the same now, see https://github.com/conda-forge/miniforge?tab=readme-ov-file#whats-the-difference-between-mambaforge-and-miniforge.
* The LomapAtomMapper defaults have now changed to better reflect real-life usage. Key kwarg changes include; `max3d=1.0` and `shift=False`.

**Fixed:**

* Calling `get_forward_and_reverse_energy_analysis` in the RFE and AFE protocols now results a warning if any results are ``None`` due to MBAR convergence issues.
* Checkpoint interval default value has been set to 250 ps instead of 1 ps.
  This better matches the previous default for openfe versions < 1.0rc
  (See `issue #772 <https://github.com/OpenFreeEnergy/openfe/issues/772>`_ ).


