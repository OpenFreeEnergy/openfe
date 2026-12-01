# This code is part of OpenFE and is licensed under the MIT license.
# For details, see https://github.com/OpenFreeEnergy/openfe
"""
Hybrid Topology Protocol variant which restrains user-specified metal atoms
in a ProteinComponent to their coordinating atoms.

Non-bonded models of metal ions frequently fail to keep the ion in its
coordination site over the course of a simulation. This Protocol adds
flat-bottom harmonic distance restraints between each user-specified metal
atom and its coordinating atoms. The restraints are identical in both end
states and are not alchemically scaled.
"""

from __future__ import annotations

import logging
from typing import Any

import gufe
import numpy as np
import openmm
from gufe import ChemicalSystem, ProteinComponent
from gufe.settings import SettingsBaseModel
from openff.units import Quantity
from openff.units import unit as offunit
from openff.units.openmm import from_openmm

from ..restraint_utils.openmm.omm_forces import add_force_in_separate_group
from ._rfe_utils.relative import HybridTopologyFactory
from .equil_rfe_settings import (
    MetalRestraintSettings,
    RelativeHybridTopologyMetalRestraintProtocolSettings,
    RelativeHybridTopologyProtocolSettings,
)
from .hybridtop_protocols import RelativeHybridTopologyProtocol
from .hybridtop_units import HybridTopologySetupUnit

logger = logging.getLogger(__name__)


# Elements that are not considered metals when validating metal_atoms.
_NON_METALS = frozenset(
    {
        "H", "He", "B", "C", "N", "O", "F", "Ne", "Si", "P", "S", "Cl",
        "Ar", "As", "Se", "Br", "Kr", "Te", "I", "Xe", "At", "Rn",
    }
)  # fmt: skip


def get_metal_coordinating_atoms(
    protein: ProteinComponent,
    metal_atoms: list[int],
    coordinating_atoms: list[list[int]] | None,
    coordination_cutoff: Quantity,
    coordinating_elements: list[str],
) -> list[list[int]]:
    """
    Validate the metal atoms and get their coordinating atoms in a
    ProteinComponent.

    Parameters
    ----------
    protein : ProteinComponent
      The ProteinComponent containing the metal atoms.
    metal_atoms : list[int]
      ProteinComponent indices of the metal atoms.
    coordinating_atoms : list[list[int]] | None
      Explicitly defined coordinating atoms for each metal atom. If ``None``,
      they are detected based on ``coordination_cutoff`` and
      ``coordinating_elements``.
    coordination_cutoff : openff.units.Quantity
      The distance cutoff used to detect coordinating atoms.
    coordinating_elements : list[str]
      The element symbols of atoms which can be coordinating atoms.

    Returns
    -------
    list[list[int]]
      The ProteinComponent indices of the coordinating atoms
      for each metal atom.

    Raises
    ------
    ValueError
      * If any metal atom index is out of range or is not a metal.
      * If any coordinating atom index is out of range or is one of the
        metal atoms.
      * If no coordinating atoms are found for a metal atom.
    """
    rdmol = protein.to_rdkit()
    n_atoms = rdmol.GetNumAtoms()

    def _check_idx(idx: int, label: str):
        if idx >= n_atoms:
            errmsg = (
                f"{label} index {idx} is out of range for ProteinComponent "
                f"{protein.name} with {n_atoms} atoms."
            )
            raise ValueError(errmsg)

    for idx in metal_atoms:
        _check_idx(idx, "Metal atom")
        symbol = rdmol.GetAtomWithIdx(idx).GetSymbol()
        if symbol in _NON_METALS:
            errmsg = (
                f"Atom {idx} in ProteinComponent {protein.name} is a {symbol} atom, not a metal."
            )
            raise ValueError(errmsg)

    if coordinating_atoms is not None:
        for metal, coords in zip(metal_atoms, coordinating_atoms):
            for idx in coords:
                _check_idx(idx, "Coordinating atom")
                if idx in metal_atoms:
                    errmsg = (
                        f"Coordinating atom {idx} for metal atom {metal} is "
                        "itself one of the restrained metal atoms."
                    )
                    raise ValueError(errmsg)
        return [list(c) for c in coordinating_atoms]

    # Automatically detect coordinating atoms
    elements = {e.capitalize() for e in coordinating_elements}
    candidates = np.array(
        [
            a.GetIdx()
            for a in rdmol.GetAtoms()
            if a.GetSymbol() in elements and a.GetIdx() not in metal_atoms
        ],
        dtype=int,
    )
    # RDKit positions are in angstrom
    positions = rdmol.GetConformer().GetPositions()
    cutoff = coordination_cutoff.to(offunit.angstrom).m

    found = []
    for metal in metal_atoms:
        if len(candidates) == 0:
            coords = []
        else:
            dists = np.linalg.norm(positions[candidates] - positions[metal], axis=1)
            coords = sorted(candidates[dists <= cutoff].tolist())

        if len(coords) == 0:
            errmsg = (
                f"No coordinating atoms ({sorted(elements)}) found within "
                f"{coordination_cutoff} of metal atom {metal} in "
                f"ProteinComponent {protein.name}. Consider increasing the "
                "coordination_cutoff or explicitly setting coordinating_atoms."
            )
            raise ValueError(errmsg)
        found.append(coords)

    return found


def get_protein_to_system_atom_map(
    protein_topology: openmm.app.Topology,
    system_topology: openmm.app.Topology,
) -> dict[int, int]:
    """
    Map ProteinComponent atom indices to atom indices in a Topology
    built using :func:`openfe.protocols.openmm_utils.system_creation.get_omm_modeller`.

    The ProteinComponent is always added first to the system, but extra
    particles (e.g. virtual sites on crystal waters) may be inserted, so
    the mapping is created residue by residue, skipping virtual particles.

    Parameters
    ----------
    protein_topology : openmm.app.Topology
      The Topology of the ProteinComponent.
    system_topology : openmm.app.Topology
      The Topology of the full System.

    Returns
    -------
    dict[int, int]
      A mapping of ProteinComponent atom indices to System atom indices.

    Raises
    ------
    ValueError
      If the protein residues cannot be matched to the system residues.
    """
    mapping = {}
    for prot_res, sys_res in zip(protein_topology.residues(), system_topology.residues()):
        prot_atoms = list(prot_res.atoms())
        sys_atoms = [a for a in sys_res.atoms() if a.element is not None]

        if len(prot_atoms) != len(sys_atoms) or any(
            p.name != s.name for p, s in zip(prot_atoms, sys_atoms)
        ):
            errmsg = (
                f"Could not match ProteinComponent residue {prot_res} to System residue {sys_res}."
            )
            raise ValueError(errmsg)

        mapping |= {p.index: s.index for p, s in zip(prot_atoms, sys_atoms)}

    if len(mapping) != protein_topology.getNumAtoms():
        raise ValueError("Could not map all ProteinComponent atoms to the System.")

    return mapping


def get_metal_restraint_force(
    atom_pairs: list[tuple[int, int]],
    reference_distances: Quantity,
    spring_constant: Quantity,
    flat_bottom_width: Quantity,
    use_periodic_boundary_conditions: bool,
) -> openmm.CustomBondForce:
    """
    Create a flat-bottom harmonic distance restraint Force.

    Parameters
    ----------
    atom_pairs : list[tuple[int, int]]
      The pairs of System atom indices to restrain.
    reference_distances : openff.units.Quantity
      The reference distance for each pair.
    spring_constant : openff.units.Quantity
      The restraint spring constant.
    flat_bottom_width : openff.units.Quantity
      The half-width of the flat-bottom region around the reference distance.
    use_periodic_boundary_conditions : bool
      Whether the Force should use periodic boundary conditions.

    Returns
    -------
    openmm.CustomBondForce
      The restraint Force.
    """
    energy = "0.5 * k_metal * max(0, abs(r - r0_metal) - w_metal)^2"
    force = openmm.CustomBondForce(energy)
    force.addPerBondParameter("k_metal")
    force.addPerBondParameter("r0_metal")
    force.addPerBondParameter("w_metal")
    force.setName("MetalRestraintForce")
    force.setUsesPeriodicBoundaryConditions(use_periodic_boundary_conditions)

    k = spring_constant.to(offunit.kilojoule_per_mole / offunit.nanometer**2).m
    w = flat_bottom_width.to(offunit.nanometer).m
    r0s = reference_distances.to(offunit.nanometer).m

    for (i, j), r0 in zip(atom_pairs, r0s):
        force.addBond(int(i), int(j), [k, float(r0), w])

    return force


class HybridTopologyMetalRestraintSetupUnit(HybridTopologySetupUnit):
    """
    Setup unit for Hybrid Topology Protocol transformations with
    restraints on user-specified metal atoms in the ProteinComponent.
    """

    @staticmethod
    def _get_settings(
        settings: RelativeHybridTopologyMetalRestraintProtocolSettings,
    ) -> dict[str, SettingsBaseModel]:
        protocol_settings = HybridTopologySetupUnit._get_settings(settings)
        protocol_settings["metal_restraint_settings"] = settings.metal_restraint_settings
        return protocol_settings

    def _add_restraints(
        self,
        hybrid_factory: HybridTopologyFactory,
        stateA_topology: openmm.app.Topology,
        protein_component: ProteinComponent | None,
        settings: dict[str, SettingsBaseModel],
    ) -> dict[str, Any]:
        """
        Add metal restraints to the hybrid System.

        Returns
        -------
        dict[str, Any]
          A dictionary containing:
            * ``metal_restraint_atom_pairs``: the hybrid System indices of
              each restrained (metal, coordinating atom) pair.
            * ``metal_restraint_reference_distances``: the reference
              distance of each pair in nanometers.
        """
        metal_settings: MetalRestraintSettings = settings["metal_restraint_settings"]

        if len(metal_settings.metal_atoms) == 0:
            return {}

        if protein_component is None:
            if self.verbose:
                self.logger.info("No ProteinComponent found, no metal restraints will be added")
            return {}

        coordinating_atoms = get_metal_coordinating_atoms(
            protein=protein_component,
            metal_atoms=metal_settings.metal_atoms,
            coordinating_atoms=metal_settings.coordinating_atoms,
            coordination_cutoff=metal_settings.coordination_cutoff,
            coordinating_elements=metal_settings.coordinating_elements,
        )

        protein_to_stateA = get_protein_to_system_atom_map(
            protein_component.to_openmm_topology(), stateA_topology
        )
        stateA_to_hybrid = hybrid_factory.old_to_hybrid_atom_map

        def _to_hybrid(idx: int) -> int:
            return stateA_to_hybrid[protein_to_stateA[idx]]

        atom_pairs = [
            (_to_hybrid(metal), _to_hybrid(coord))
            for metal, coords in zip(metal_settings.metal_atoms, coordinating_atoms)
            for coord in coords
        ]

        positions = from_openmm(hybrid_factory.hybrid_positions).to(offunit.nanometer).m
        reference_distances = (
            np.array([np.linalg.norm(positions[i] - positions[j]) for i, j in atom_pairs])
            * offunit.nanometer
        )

        hybrid_system = hybrid_factory.hybrid_system
        force = get_metal_restraint_force(
            atom_pairs=atom_pairs,
            reference_distances=reference_distances,
            spring_constant=metal_settings.spring_constant,
            flat_bottom_width=metal_settings.flat_bottom_width,
            use_periodic_boundary_conditions=hybrid_system.usesPeriodicBoundaryConditions(),
        )
        add_force_in_separate_group(system=hybrid_system, force=force)

        if self.verbose:
            self.logger.info(
                f"Added {len(atom_pairs)} metal restraints for "
                f"{len(metal_settings.metal_atoms)} metal atoms"
            )

        return {
            "metal_restraint_atom_pairs": [list(p) for p in atom_pairs],
            "metal_restraint_reference_distances": reference_distances.m.tolist(),
        }


class RelativeHybridTopologyMetalRestraintProtocol(RelativeHybridTopologyProtocol):
    """
    Relative Free Energy calculations using a Hybrid Topology scheme
    using OpenMM and OpenMMTools, with restraints between user-specified
    metal atoms in the ProteinComponent and their coordinating atoms.

    The restraints are identical in both end states and are not
    alchemically scaled. If the ChemicalSystems do not contain a
    ProteinComponent (e.g. the solvent leg of a relative binding free
    energy calculation) no restraints are added, allowing the same
    Protocol to be used for both legs.

    See Also
    --------
    :class:`openfe.protocols.openmm_rfe.RelativeHybridTopologyProtocol`
    :class:`openfe.protocols.openmm_rfe.equil_rfe_settings.MetalRestraintSettings`
    """

    _settings_cls = RelativeHybridTopologyMetalRestraintProtocolSettings
    _settings: RelativeHybridTopologyMetalRestraintProtocolSettings
    _setup_unit_cls = HybridTopologyMetalRestraintSetupUnit

    @classmethod
    def _default_settings(cls) -> RelativeHybridTopologyMetalRestraintProtocolSettings:
        """A dictionary of initial settings for this creating this Protocol

        These settings are intended as a suitable starting point for creating
        an instance of this protocol.  It is recommended, however that care is
        taken to inspect and customize these before performing a Protocol.

        Note that by default no metal atoms are restrained, users must set
        ``metal_restraint_settings.metal_atoms``.

        Returns
        -------
        Settings
          a set of default settings
        """
        base: RelativeHybridTopologyProtocolSettings = super()._default_settings()
        return RelativeHybridTopologyMetalRestraintProtocolSettings(
            **{field: getattr(base, field) for field in type(base).model_fields},
            metal_restraint_settings=MetalRestraintSettings(),
        )

    def _validate(
        self,
        stateA: ChemicalSystem,
        stateB: ChemicalSystem,
        mapping: gufe.ComponentMapping | list[gufe.ComponentMapping] | None,
        extends: gufe.ProtocolDAGResult | None = None,
    ) -> None:
        super()._validate(stateA=stateA, stateB=stateB, mapping=mapping, extends=extends)

        metal_settings = self.settings.metal_restraint_settings

        if len(metal_settings.metal_atoms) == 0:
            return

        proteins = stateA.get_components_of_type(ProteinComponent)
        if len(proteins) == 0:
            # e.g. the solvent leg of an RBFE, no restraints will be applied
            return

        # Will raise if the metal or coordinating atoms are invalid
        get_metal_coordinating_atoms(
            protein=proteins[0],
            metal_atoms=metal_settings.metal_atoms,
            coordinating_atoms=metal_settings.coordinating_atoms,
            coordination_cutoff=metal_settings.coordination_cutoff,
            coordinating_elements=metal_settings.coordinating_elements,
        )
