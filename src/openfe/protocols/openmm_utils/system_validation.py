# This code is part of OpenFE and is licensed under the MIT license.
# For details, see https://github.com/OpenFreeEnergy/openfe
"""
Reusable utility methods to validate input systems to OpenMM-based alchemical
Protocols.
"""

import logging
import warnings
from typing import Optional

import numpy as np
import openmm
from gufe import (
    BaseSolventComponent,
    ChemicalSystem,
    Component,
    ProteinComponent,
    ProteinMembraneComponent,
    SmallMoleculeComponent,
    SolvatedPDBComponent,
    SolventComponent,
)
from gufe.components.errors import ComponentValidationError
from gufe.protocols.errors import ProtocolValidationError
from openff.toolkit import ForceField
from openff.units import unit as offunit
from openmmforcefields.generators import EspalomaTemplateGenerator, GAFFTemplateGenerator

from openfe.protocols.openmm_utils.omm_settings import OpenFFPartialChargeSettings

logger = logging.getLogger(__name__)


def get_alchemical_components(
    stateA: ChemicalSystem,
    stateB: ChemicalSystem,
) -> dict[str, list[Component]]:
    """
    Checks the equality between Components of two end state ChemicalSystems
    and identify which components do not match.

    Parameters
    ----------
    stateA : ChemicalSystem
      The chemical system of end state A.
    stateB : ChemicalSystem
      The chemical system of end state B.

    Returns
    -------
    alchemical_components : dict[str, list[Component]]
      Dictionary containing a list of alchemical components for each state.

    Raises
    ------
    ValueError
      If there are any duplicate components in states A or B.
    """
    matched_components: dict[Component, Component] = {}
    alchemical_components: dict[str, list[Component]] = {
        "stateA": [],
        "stateB": [],
    }

    for keyA, valA in stateA.components.items():
        for keyB, valB in stateB.components.items():
            if valA == valB:
                if valA not in matched_components.keys():
                    matched_components[valA] = valB
                else:
                    # Could be that either we have a duplicate component
                    # in stateA or in stateB
                    errmsg = (
                        f"state A components {keyA}: {valA} matches "
                        "multiple components in stateA or stateB"
                    )
                    raise ValueError(errmsg)

    # populate stateA alchemical components
    for valA in stateA.components.values():
        if valA not in matched_components.keys():
            alchemical_components["stateA"].append(valA)

    # populate stateB alchemical components
    for valB in stateB.components.values():
        if valB not in matched_components.values():
            alchemical_components["stateB"].append(valB)

    return alchemical_components


def validate_solvent(state: ChemicalSystem, nonbonded_method: str):
    """
    Checks that the ChemicalSystem component has the right solvent
    composition for an input nonbonded_methtod.

    Supported configurations are:
      * Vacuum (no BaseSolventComponent)
      * One BaseSolventComponent
      * One SolventComponent paired with one SolvatedPDBComponent

    Parameters
    ----------
    state : ChemicalSystem
      The chemical system to inspect.
    nonbonded_method : str
      The nonbonded method to be applied for the simulation.

    Raises
    ------
    ValueError
      * If there are more than two BaseSolventComponents in the ChemicalSystem.
      * If there are multiple SolventComponents or SolvatedPDBComponents in the ChemicalSystem.
      * If `nocutoff` is requested with any BaseSolventComponent present.
      * If there is no BaseSolventComponent and the `nonbonded_method` is `pme`.
      * If the SolventComponent solvent is not water.
    """
    nb_method = nonbonded_method.lower()
    base_solv_comps = state.get_components_of_type(BaseSolventComponent)
    solvation_comps = state.get_components_of_type(SolventComponent)
    solvated_comps = state.get_components_of_type(SolvatedPDBComponent)

    if len(solvated_comps) > 1:
        raise ValueError("Multiple SolvatedPDBComponent found, only one is supported")

    if len(solvation_comps) > 1:
        raise ValueError("Multiple SolventComponent found, only one is supported")

    # Any BaseSolventComponent present → nocutoff is invalid
    if base_solv_comps and nb_method == "nocutoff":
        raise ValueError("nocutoff cannot be used for solvent transformations")

    # Vacuum transform
    if not base_solv_comps:
        if nb_method == "pme":
            raise ValueError("PME cannot be used for vacuum transform")
        return

    # Solvent-specific checks
    if solvation_comps:
        solvent = solvation_comps[0]

        if solvent.smiles != "O":
            raise ValueError("Non water solvent is not currently supported")


def validate_protein(state: ChemicalSystem):
    """
    Checks that the ChemicalSystem's ProteinComponent are suitable for the
    alchemical protocol.

    Parameters
    ----------
    state : ChemicalSystem
      The chemical system to inspect.

    Raises
    ------
    ValueError
      If there are multiple ProteinComponent in the ChemicalSystem.
    """
    prot_comps = state.get_components_of_type(ProteinComponent)

    if len(prot_comps) > 1:
        errmsg = "Multiple ProteinComponent found, only one is supported"
        raise ValueError(errmsg)


def validate_barostat(state: ChemicalSystem, barostat: str):
    """
    Warn if there is a mismatch between the protein component type and barostat.

    A ProteinMembraneComponent should generally be simulated with a
    MonteCarloMembraneBarostat, while non-membrane protein systems should
    use a MonteCarloBarostat.

    Parameters
    ----------
    state : ChemicalSystem
      The chemical system to inspect.
    barostat: str
      The barostat to be applied to the simulation
    """
    prot_comps = state.get_components_of_type(ProteinComponent)
    protein_membrane = state.get_components_of_type(ProteinMembraneComponent)

    if not prot_comps:
        return

    if protein_membrane:
        if barostat != "MonteCarloMembraneBarostat":
            wmsg = (
                "A ProteinMembraneComponent is present, but a membrane-specific "
                "barostat (MonteCarloMembraneBarostat) is not specified. If you "
                "are simulating a system with a membrane, consider using "
                "integrator_settings.barostat='MonteCarloMembraneBarostat'."
            )
            warnings.warn(wmsg)
            logger.warning(wmsg)

    elif barostat == "MonteCarloMembraneBarostat":
        wmsg = (
            "A MonteCarloMembraneBarostat is specified, but no "
            "ProteinMembraneComponent is present. If you are not simulating a "
            "membrane system, consider using "
            "integrator_settings.barostat='MonteCarloBarostat'."
        )
        warnings.warn(wmsg)
        logger.warning(wmsg)


def get_components(
    state: ChemicalSystem,
) -> tuple[
    SolventComponent | None,
    ProteinComponent | None,
    list[SmallMoleculeComponent],
]:
    """
    Establish all necessary Components for the transformation.

    Parameters
    ----------
    state : ChemicalSystem
      ChemicalSystem to get all necessary components from.

    Returns
    -------
    solvent_comp : SolventComponent | None
      If it exists, the SolventComponent for the state, otherwise None.
    protein_comp : ProteinComponent | None
      If it exists, the ProteinComponent for the state, otherwise None.
    small_mols : list[SmallMoleculeComponent]
      List of SmallMoleculeComponent, if none exists, returns an empty list.
    """

    def _get_single_comps(state, comptype):
        comps = state.get_components_of_type(comptype)

        if len(comps) > 0:
            return comps[0]
        else:
            return None

    solvent_comp: Optional[SolventComponent] = _get_single_comps(state, SolventComponent)

    protein_comp: Optional[ProteinComponent] = _get_single_comps(state, ProteinComponent)

    small_mols = state.get_components_of_type(SmallMoleculeComponent)

    return solvent_comp, protein_comp, small_mols


def assert_multistate_system_equality(
    ref_system: openmm.System,
    stored_system: openmm.System,
):
    """
    Verify the equality of a MultiStateReporter
    stored system, with that of a pre-exisiting
    standard system.


    Raises
    ------
    ValueError
      * If the particles in the two System don't match.
      * If the constraints in the two System don't match.
      * If the forces in the two systems don't match.
    """

    # Assert particle equality
    def _get_masses(system):
        return np.array(
            [
                system.getParticleMass(i).value_in_unit(openmm.unit.dalton)
                for i in range(system.getNumParticles())
            ]
        )

    ref_masses = _get_masses(ref_system)
    stored_masses = _get_masses(stored_system)

    if not ((ref_masses.shape == stored_masses.shape) and (np.allclose(ref_masses, stored_masses))):
        errmsg = "Stored checkpoint System particles do not match those of the simulated System"
        raise ValueError(errmsg)

    # Assert constraint equality
    def _get_constraints(system):
        constraints = []
        for index in range(system.getNumConstraints()):
            i, j, d = system.getConstraintParameters(index)
            constraints.append([i, j, d.value_in_unit(openmm.unit.nanometer)])

        return np.array(constraints)

    ref_constraints = _get_constraints(ref_system)
    stored_constraints = _get_constraints(stored_system)

    if not (
        (ref_constraints.shape == stored_constraints.shape)
        and (np.allclose(ref_constraints, stored_constraints))
    ):
        errmsg = "Stored checkpoint System constraints do not match those of the simulation System"
        raise ValueError(errmsg)

    # Assert force equality
    # Notes:
    # * Store forces are in different order
    # * The barostat doesn't exactly match because seeds have changed

    # Create dictionaries of forces keyed by their hash
    # Note: we can't rely on names because they may clash
    ref_force_dict = {hash(openmm.XmlSerializer.serialize(f)): f for f in ref_system.getForces()}
    stored_force_dict = {
        hash(openmm.XmlSerializer.serialize(f)): f for f in stored_system.getForces()
    }

    # Assert the number of forces is equal
    if len(ref_force_dict) != len(stored_force_dict):
        errmsg = "Number of forces stored in checkpoint System does not match simulation System"
        raise ValueError(errmsg)

    # Loop through forces and check for equality
    for sfhash, sforce in stored_force_dict.items():
        # Barostat case - seed changed so we need to check manually
        if isinstance(sforce, (openmm.MonteCarloBarostat, openmm.MonteCarloMembraneBarostat)):
            # Find the equivalent force in the reference
            rforce = [
                f
                for f in ref_force_dict.values()
                if isinstance(f, (openmm.MonteCarloBarostat, openmm.MonteCarloMembraneBarostat))
            ][0]

            if (
                (sforce.getFrequency() != rforce.getFrequency())
                or (sforce.getForceGroup() != rforce.getForceGroup())
                or (sforce.getDefaultPressure() != rforce.getDefaultPressure())
                or (sforce.getDefaultTemperature() != rforce.getDefaultTemperature())
            ):
                errmsg = (
                    f"Barostat Force {sforce.getName()} in the stored checkpoint "
                    "System does not match the same force in the simulated System."
                )
                raise ValueError(errmsg)

        else:
            if sfhash not in ref_force_dict:
                msg = (
                    f"Force {sforce.getName()} in the stored checkpoint System "
                    "does not exactly match one of the forces in the simulated System "
                    "this may be due to machine precision issues."
                )
                logger.info(msg)


def validate_chemical_system(system: ChemicalSystem):
    """
    Validate that the input ChemicalSystem is suitable for use in an OpenMM-based
    alchemical protocol.

    Parameters
    ----------
    state : ChemicalSystem
      The chemical system to validate.

    Raises
    ------
    ComponentValidationError
      If any component in the ChemicalSystem fails validation.
    """
    for entry in system.components:
        try:
            system.components[entry].validate()
        except ComponentValidationError as e:
            errmsg = f"Component {entry} from ChemicalSystem {system.name} failed validation: {e}"
            raise ComponentValidationError(errmsg)


def validate_nondeterministic_charges(
    system: ChemicalSystem,
    small_molecule_forcefield: str,
    charge_settings: OpenFFPartialChargeSettings,
):
    """
    Validate that the SmallMoleculeComponents of the system will have deterministic partial charges.

    This is determined in the following order:
        1. If the SmallMoleculeComponent has pre-computed (not all zero charges), it is considered deterministic.
        2. If the SmallMoleculeComponent has no pre-computed charges, only the ``nagl`` and ``espaloma`` methods are considered deterministic.
        3. If the SmallMoleculeComponent has no pre-computed charges and the method is ``forcefield``,
            then we check if the small molecule force field uses a deterministic charge method (not AM1-BCC).

    Notes
    -----
    - Charge increment models are treated as non-deterministic, use the CLI to assign partial charges using this model.
    - Only library and NAGL charges are considered deterministic if the ``partial_charge_method`` is set to ``forcefield``.

    Parameters
    ----------
    system : ChemicalSystem
        The ChemicalSystem to validate with SmallMoleculeComponents.
    small_molecule_forcefield : str
        The force field to be used for the SmallMoleculeComponents.
    charge_settings : OpenFFPartialChargeSettings
        The settings for how charges are assigned to the SmallMoleculeComponents.

    Raises
    ------
    ProtocolValidationError
        - If any SmallMoleculeComponents in the system would have non-deterministic charges generated at runtime.
        - If the small molecule force field cannot be loaded.
    """
    if charge_settings.partial_charge_method in ["nagl", "espaloma"]:
        # these methods are deterministic, so we don't need to check for missing charges
        return

    # get the smcs and track which have missing charges
    smcs_missing_charges = {}
    for smc in system.get_components_of_type(SmallMoleculeComponent):
        off_mol = smc.to_openff()
        # the np.allclose check is aligned with openmmforcfields which ultimately decides
        # if the molecules are pre-charged
        if off_mol.partial_charges is None or np.allclose(
            off_mol.partial_charges.m_as(offunit.elementary_charge), 0
        ):
            smcs_missing_charges[smc] = off_mol

    # if there are no off mols with missing charges, we can return early
    if not smcs_missing_charges:
        return

    # collect the smcs which will have non-deterministic charges generated at runtime
    errors: list[SmallMoleculeComponent] = []

    # check if the partial charge method/force field uses a deterministic charge method
    if (
        charge_settings.partial_charge_method != "forcefield"
        or small_molecule_forcefield
        in EspalomaTemplateGenerator.INSTALLED_FORCEFIELDS  # check if esploma is requested
        or small_molecule_forcefield
        in GAFFTemplateGenerator.INSTALLED_FORCEFIELDS  # check if gaff is requested
    ):
        errors = list(smcs_missing_charges)

    else:
        # inspect the charges from the openff force field
        try:
            ff = ForceField(small_molecule_forcefield)
        except OSError:
            # try again but adding offxml to the end of the force field name if the user passed one of the
            # installed force fields without the extension
            try:
                ff = ForceField(small_molecule_forcefield + ".offxml")
            except OSError as e:
                errmsg = f"Could not load force field {small_molecule_forcefield} or {small_molecule_forcefield}.offxml: {e}"
                raise ProtocolValidationError(errmsg)

        # apply the force field to the smcs and check if a deterministic charge method is used
        for smc, off_mol in smcs_missing_charges.items():
            labels = ff.label_molecules(off_mol.to_topology())[0]

            # we count library and nagl charges as deterministic, library charges take precedence so check them first
            library_matches = labels.get("LibraryCharges", {})
            # the atoms can be covered by n parameters in the force field, collect the ids of the atoms across matches
            covered_atoms = {atom_index for match in library_matches for atom_index in match}
            # compare this with the expected set of atom indices
            has_library_charges = covered_atoms == set(range(off_mol.n_atoms))

            # while users could use a deterministic charge method with charge increments we don't currently support this
            if not has_library_charges and "NAGLCharges" not in labels:
                errors.append(smc)

    if errors:
        errmsg = (
            f"System: '{system.name}' contains SmallMoleculeComponents which may have non-deterministic charges generated at runtime. "
            f"Please provide pre-computed or library charges, or use a deterministic method ('nagl' or 'espaloma'). "
            f"The following Components are affected: {', '.join([str(smc) for smc in errors])}"
        )
        raise ProtocolValidationError(errmsg)
