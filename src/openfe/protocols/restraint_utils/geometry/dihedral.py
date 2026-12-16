# This code is part of OpenFE and is licensed under the MIT license.
# For details, see https://github.com/OpenFreeEnergy/openfe
"""
Restraint geometry classes for intramolecular dihedral restraints.

These restraints are intended to hold a ligand's slow torsions in their
bound-state conformation whilst the ligand is alchemically decoupled, so that
the non-interacting end state does not sample conformers that the interacting
end state never visits.

The restraint is ramped on whilst the ligand is still fully interacting and
held on through the non-interacting end state. The confined non-interacting
end state is common to the complex and solvent legs, so that contribution
cancels in the ddG. The work of applying the restraint to the fully
interacting ligand does not cancel: it is the conformational penalty between
the restrained and unrestrained ensembles, and is computed by the ramp
windows in each leg. Expect it to be small in the complex, where the target
angles come from the bound pose, and possibly large in solvent.
"""

import logging

import numpy as np
from pydantic import field_validator, model_validator
from rdkit import Chem
from rdkit.Chem import rdMolTransforms

from .base import BaseRestraintGeometry

logger = logging.getLogger(__name__)


class DihedralRestraintGeometry(BaseRestraintGeometry):
    """
    A geometry class defining a set of dihedrals to restrain within a single
    molecule, alongside the angle each dihedral should be restrained to.

    Note
    ----
    The atom indices are indices into the full OpenMM System, and the order
    within each quartet matters: it defines the sign convention of the
    corresponding target angle.

    The cancellation of this restraint's free energy contribution between the
    complex and solvent legs requires that:

    * the non-interacting end state is genuinely non-interacting with its
      environment,
    * the identical geometry (atoms *and* target angles) is used in both legs,
    * the restraint is fully off in the interacting end state and fully on in
      the non-interacting end state of both legs,
    * no restrained dihedral is also restrained by the Boresch restraint on
      the same ligand (see :func:`validate_against_boresch_geometry`).
    """

    torsion_atoms: list[tuple[int, int, int, int]]
    """
    An ordered list of atom index quartets defining each restrained dihedral.
    """
    target_angles: list[float]
    """
    The target angle for each restrained dihedral, in radians, in the range
    (-pi, pi].
    """

    def summarise(self) -> str:
        """
        Render the restrained dihedrals and their target angles as a table.

        The atom indices are indices into the full OpenMM System, matching
        what the CustomTorsionForce is built with.
        """
        if not self.torsion_atoms:
            return "no dihedrals restrained"

        lines = [f"{'torsion (system indices)':>28}  {'target angle / degrees':>22}"]
        for quartet, angle in zip(self.torsion_atoms, self.target_angles, strict=True):
            lines.append(f"{'-'.join(str(idx) for idx in quartet):>28}  {np.rad2deg(angle):>22.1f}")
        return "\n".join(lines)

    @field_validator("torsion_atoms")
    def positive_idxs(cls, v):
        if any(idx < 0 for quartet in v for idx in quartet):
            errmsg = "negative indices passed"
            raise ValueError(errmsg)
        return v

    @field_validator("torsion_atoms")
    def unique_idxs_per_torsion(cls, v):
        for quartet in v:
            if len(set(quartet)) != 4:
                errmsg = f"repeated atom index in torsion definition {quartet}"
                raise ValueError(errmsg)
        return v

    @model_validator(mode="after")
    def matching_lengths(self):
        if len(self.torsion_atoms) != len(self.target_angles):
            errmsg = (
                f"got {len(self.torsion_atoms)} torsions but "
                f"{len(self.target_angles)} target angles, these must match"
            )
            raise ValueError(errmsg)
        return self


def _heavy_neighbor_idxs(atom: Chem.Atom, exclude_idx: int) -> list[int]:
    """
    Get the indices of an atom's heavy (non-hydrogen) neighbors, excluding
    one given atom.
    """
    return [
        neighbor.GetIdx()
        for neighbor in atom.GetNeighbors()
        if neighbor.GetAtomicNum() > 1 and neighbor.GetIdx() != exclude_idx
    ]


def _is_conjugated_carbonyl_bond(bond: Chem.Bond) -> bool:
    """
    Whether a bond is the C-X bond of an amide, ester or thioester.

    These have barriers far above thermal energy and do not interconvert on
    simulation timescales, so they stay in whichever conformer the input pose
    defines and there is nothing to gain from restraining them.
    """
    begin, end = bond.GetBeginAtom(), bond.GetEndAtom()
    for heteroatom, carbon in ((begin, end), (end, begin)):
        if heteroatom.GetAtomicNum() not in (7, 8, 16) or carbon.GetAtomicNum() != 6:
            continue
        for carbon_bond in carbon.GetBonds():
            if carbon_bond.GetBondType() != Chem.BondType.DOUBLE:
                continue
            if carbon_bond.GetOtherAtom(carbon).GetAtomicNum() in (8, 16):
                return True
    return False

def _is_linear_centre_bond(bond: Chem.Bond) -> bool:
    """
    Whether either end of the bond is an sp (linear) centre. Rotation about
    such a bond is not a torsional degree of freedom, and any quartet spanning
    it contains a 180 degree angle, making the dihedral undefined.
    """
    return any(
        atom.GetHybridization() == Chem.HybridizationType.SP
        for atom in (bond.GetBeginAtom(), bond.GetEndAtom())
    )


def _has_heavy_substituents(bond: Chem.Bond) -> bool:
    """
    Whether both ends of a bond carry at least one heavy substituent besides
    each other, i.e. rotating about the bond moves heavy atoms on both sides.
    """
    begin, end = bond.GetBeginAtom(), bond.GetEndAtom()
    return bool(
        _heavy_neighbor_idxs(begin, end.GetIdx()) and _heavy_neighbor_idxs(end, begin.GetIdx())
    )


def _is_degenerate_rotor(
    bond: Chem.Bond,
    symmetry_classes: list[int],
) -> bool:
    """
    Whether rotating about a bond maps the molecule onto an equivalent
    structure, e.g. a -CF3, -C(CH3)3 or monosubstituted phenyl rotor.

    Such a rotor may well be trapped in one of its minima, but because the
    minima are indistinguishable there is no associated free energy error, so
    there is nothing to gain from restraining it.
    """
    begin, end = bond.GetBeginAtom(), bond.GetEndAtom()
    for atom, partner in ((begin, end), (end, begin)):
        substituents = [
            symmetry_classes[idx] for idx in _heavy_neighbor_idxs(atom, partner.GetIdx())
        ]
        if len(substituents) > 1 and len(set(substituents)) == 1:
            return True
    return False


def _select_torsion_atoms(
    bond: Chem.Bond,
    canonical_ranks: list[int],
) -> tuple[int, int, int, int]:
    """
    Pick a dihedral quartet spanning a rotatable bond.

    The outer atoms are chosen as the highest canonically ranked heavy
    neighbor on each side, so that the same quartet is picked every time the
    same molecule is passed in. This determinism matters: the complex and
    solvent legs must restrain identical dihedrals for the restraint
    contribution to cancel.
    """
    begin_idx, end_idx = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
    outer_begin = max(
        _heavy_neighbor_idxs(bond.GetBeginAtom(), end_idx),
        key=lambda idx: canonical_ranks[idx],
    )
    outer_end = max(
        _heavy_neighbor_idxs(bond.GetEndAtom(), begin_idx),
        key=lambda idx: canonical_ranks[idx],
    )
    return (outer_begin, begin_idx, end_idx, outer_end)


def report_torsion_selection(
    rdmol: Chem.Mol,
    exclude_degenerate_rotors: bool = True,
    exclude_conjugated_carbonyls: bool = True,
    excluded_bonds: list[tuple[int, int]] | None = None,
) -> list[dict]:
    """
    Report, for every acyclic single bond between heavy atoms, whether it
    would be restrained and why.

    This is the selection logic of :func:`select_restrained_torsions` with its
    decisions kept rather than discarded, so that it can be logged, stored in
    a Protocol's outputs, or inspected when tuning the heuristics.

    Parameters
    ----------
    rdmol : Chem.Mol
      The molecule to report on. Indices are indices into this molecule.
    exclude_degenerate_rotors : bool
      Whether to drop rotors related by symmetry, e.g. -CF3 or a
      monosubstituted phenyl. Default True.
    exclude_conjugated_carbonyls : bool
      Whether to drop amide, ester and thioester bonds. Default True.
    excluded_bonds : Optional[list[tuple[int, int]]]
      Central bonds to skip, given as pairs of indices into ``rdmol``.

    Returns
    -------
    list[dict]
      One entry per candidate bond, each with the keys ``bond`` (the central
      bond indices), ``torsion`` (the selected atom quartet, or ``None`` if
      the bond was skipped), ``restrained`` (bool) and ``reason`` (a short
      human readable explanation of the decision).
    """
    excluded = {frozenset(bond) for bond in (excluded_bonds or [])}
    # breakTies=False gives symmetry classes, breakTies=True gives a unique
    # deterministic ordering; we need both.
    symmetry_classes = list(Chem.CanonicalRankAtoms(rdmol, breakTies=False))
    canonical_ranks = list(Chem.CanonicalRankAtoms(rdmol, breakTies=True))

    report = []
    for bond in rdmol.GetBonds():
        if bond.GetBondType() != Chem.BondType.SINGLE or bond.IsInRing():
            continue
        # bonds to hydrogen are not candidates and would swamp the report
        if 1 in (bond.GetBeginAtom().GetAtomicNum(), bond.GetEndAtom().GetAtomicNum()):
            continue

        begin_idx, end_idx = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        entry: dict = {"bond": (begin_idx, end_idx), "torsion": None}

        if _is_linear_centre_bond(bond):
            entry.update(
                restrained = False,
                reason = "bond to an sp centre, rotation is not a torsional degree of freedom",
            )
        elif not _has_heavy_substituents(bond):
            entry.update(
                restrained=False,
                reason="terminal rotor, no heavy substituent on one side",
            )
        elif exclude_conjugated_carbonyls and _is_conjugated_carbonyl_bond(bond):
            entry.update(
                restrained=False,
                reason="amide, ester or thioester bond, barrier far above thermal energy",
            )
        elif frozenset((begin_idx, end_idx)) in excluded:
            entry.update(restrained=False, reason="bond explicitly excluded")
        elif exclude_degenerate_rotors and _is_degenerate_rotor(bond, symmetry_classes):
            entry.update(
                restrained=False,
                reason="rotation is degenerate by symmetry, minima are indistinguishable",
            )
        else:
            entry.update(
                torsion=_select_torsion_atoms(bond, canonical_ranks),
                restrained=True,
                reason="non-degenerate acyclic rotor",
            )
        report.append(entry)
    return report


def format_torsion_selection_report(
    rdmol: Chem.Mol,
    report: list[dict],
) -> str:
    """
    Render the output of :func:`report_torsion_selection` as a table, using
    element symbols and indices to name the atoms.
    """

    def label(idxs) -> str:
        return "-".join(f"{rdmol.GetAtomWithIdx(idx).GetSymbol()}{idx}" for idx in idxs)

    lines = [f"{'bond':>12}  {'torsion':>20}  {'restrained':>10}  reason"]
    for entry in report:
        torsion = label(entry["torsion"]) if entry["torsion"] is not None else "-"
        lines.append(
            f"{label(entry['bond']):>12}  {torsion:>20}  "
            f"{str(entry['restrained']):>10}  {entry['reason']}"
        )
    return "\n".join(lines)


def select_restrained_torsions(
    rdmol: Chem.Mol,
    exclude_degenerate_rotors: bool = True,
    exclude_conjugated_carbonyls: bool = True,
    excluded_bonds: list[tuple[int, int]] | None = None,
) -> list[tuple[int, int, int, int]]:
    """
    Heuristically select the dihedrals of a molecule worth restraining.

    Terminal rotors, ring bonds, amide bonds and rotors whose rotation is
    degenerate by symmetry are all excluded: either they sample well on
    simulation timescales, or their minima are indistinguishable, so
    restraining them adds restraint work without removing any sampling error.

    See :func:`report_torsion_selection` for the same selection with the
    reason for each decision kept.

    Parameters
    ----------
    rdmol : Chem.Mol
      The molecule to select torsions for. Indices in the returned quartets
      are indices into this molecule.
    exclude_degenerate_rotors : bool
      Whether to drop rotors related by symmetry, e.g. -CF3 or a
      monosubstituted phenyl. Default True.
    exclude_conjugated_carbonyls : bool
      Whether to drop amide, ester and thioester bonds. Default True.
    excluded_bonds : Optional[list[tuple[int, int]]]
      Central bonds to skip, given as pairs of indices into ``rdmol``. Use
      this to avoid restraining a torsion that a Boresch restraint on the
      same ligand already acts on.

    Returns
    -------
    list[tuple[int, int, int, int]]
      An ordered list of atom index quartets.
    """
    report = report_torsion_selection(
        rdmol=rdmol,
        exclude_degenerate_rotors=exclude_degenerate_rotors,
        exclude_conjugated_carbonyls=exclude_conjugated_carbonyls,
        excluded_bonds=excluded_bonds,
    )
    return [entry["torsion"] for entry in report if entry["restrained"]]

#: Bond angles beyond this, in degrees, leave a dihedral numerically ill-defined.
MAX_TORSION_BOND_ANGLE_DEG = 175.0


def validate_torsion_angles(
    rdmol: Chem.Mol,
    torsion_atoms: list[tuple[int, int, int, int]],
    conformer_id: int = 0,
    max_bond_angle: float = MAX_TORSION_BOND_ANGLE_DEG,
) -> None:
    """
    Check that no dihedral quartet spans a near-linear bond angle.

    A dihedral i-j-k-l is the angle between the i-j-k and j-k-l planes. As
    either bond angle approaches 180 degrees those planes become degenerate,
    the dihedral is undefined, and the restraint force on the outer atom
    diverges as 1/sin of the bond angle. The restraint exerts no force at
    setup, where the dihedral sits at its target, so this is not caught by
    minimisation; it surfaces as ``Particle coordinate is NaN`` a few steps
    into dynamics instead. Rejecting it here fails at setup, where the cause
    is legible.

    All indices are indices into ``rdmol``.

    Parameters
    ----------
    rdmol : Chem.Mol
      The ligand, with the conformer defining the bound pose.
    torsion_atoms : list[tuple[int, int, int, int]]
      The dihedral quartets to check, as indices into ``rdmol``.
    conformer_id : int
      Which conformer of ``rdmol`` to measure the bond angles in.
    max_bond_angle : float
      The largest permitted bond angle, in degrees.

    Raises
    ------
    ValueError
      If any quartet spans a bond angle outside
      ``(180 - max_bond_angle, max_bond_angle)`` degrees.
    """
    conformer = rdmol.GetConformer(conformer_id)

    offenders = []
    for quartet in torsion_atoms:
        for triplet in (quartet[:3], quartet[1:]):
            angle = rdMolTransforms.GetAngleDeg(conformer, *triplet)
            if angle > max_bond_angle or angle < 180.0 - max_bond_angle:
                offenders.append((quartet, triplet, angle))

    if offenders:
        details = "\n".join(
            f"  torsion {'-'.join(str(idx) for idx in quartet)}: "
            f"bond angle {'-'.join(str(idx) for idx in triplet)} is {angle:.1f} degrees"
            for quartet, triplet, angle in offenders
        )
        errmsg = (
            "One or more dihedral restraints span a near-linear bond angle, which "
            "leaves the dihedral undefined and the restraint force numerically "
            f"unstable:\n{details}\n"
            "Rotation about a bond to an sp centre is not a torsional degree of "
            "freedom. Exclude these bonds with 'excluded_bonds', or pass the "
            "torsions you want with 'torsion_atoms'."
        )
        raise ValueError(errmsg)



def get_dihedral_restraint_geometry(
    rdmol: Chem.Mol,
    ligand_idxs: list[int],
    torsion_atoms: list[tuple[int, int, int, int]] | None = None,
    target_angles: list[float] | None = None,
    exclude_degenerate_rotors: bool = True,
    exclude_conjugated_carbonyls: bool = True,
    excluded_bonds: list[tuple[int, int]] | None = None,
    conformer_id: int = 0,
) -> DihedralRestraintGeometry:
    """
    Get a DihedralRestraintGeometry for a ligand.

    Target angles are read from the ligand's input conformer, which is the
    bound pose, rather than from an equilibration trajectory. This keeps the
    restraint definition deterministic and identical between the complex and
    solvent legs without either leg having to depend on the other.

    Parameters
    ----------
    rdmol : Chem.Mol
      The ligand, with the conformer defining the bound pose.
    ligand_idxs : list[int]
      The indices of the ligand's atoms in the full OpenMM System, ordered to
      match ``rdmol``.
    torsion_atoms : Optional[list[tuple[int, int, int, int]]]
      Explicit dihedral quartets, as indices into ``rdmol``. If ``None``,
      these are selected heuristically.
    target_angles : Optional[list[float]]
      Explicit target angles in radians. If ``None``, these are read from the
      conformer.
    exclude_degenerate_rotors : bool
      See :func:`select_restrained_torsions`. Ignored if ``torsion_atoms`` is
      given.
    exclude_conjugated_carbonyls : bool
      See :func:`select_restrained_torsions`. Ignored if ``torsion_atoms`` is
      given.
    excluded_bonds : Optional[list[tuple[int, int]]]
      See :func:`select_restrained_torsions`. Ignored if ``torsion_atoms`` is
      given.
    conformer_id : int
      Which conformer of ``rdmol`` to read the target angles from.

    Returns
    -------
    DihedralRestraintGeometry
      An object defining the dihedral restraint geometry.
    """
    if torsion_atoms is None:
        report = report_torsion_selection(
            rdmol=rdmol,
            exclude_degenerate_rotors=exclude_degenerate_rotors,
            exclude_conjugated_carbonyls=exclude_conjugated_carbonyls,
            excluded_bonds=excluded_bonds,
        )
        torsion_atoms = [entry["torsion"] for entry in report if entry["restrained"]]
        logger.info(
            "Selected %d of %d candidate rotors for dihedral restraints:\n%s",
            len(torsion_atoms),
            len(report),
            format_torsion_selection_report(rdmol, report),
        )
    validate_torsion_angles(
        rdmol=rdmol,
        torsion_atoms=torsion_atoms,
        conformer_id=conformer_id,
    )

    if target_angles is None:
        conformer = rdmol.GetConformer(conformer_id)
        target_angles = [
            rdMolTransforms.GetDihedralRad(conformer, *quartet) for quartet in torsion_atoms
        ]

    # wrap into (-pi, pi] so that serialised geometries compare cleanly
    target_angles = [
        float(angle - np.floor(angle / (2 * np.pi) + 0.5) * (2 * np.pi)) for angle in target_angles
    ]

    return DihedralRestraintGeometry(
        torsion_atoms=[
            tuple(ligand_idxs[idx] for idx in quartet)  # type: ignore[misc]
            for quartet in torsion_atoms
        ],
        target_angles=target_angles,
    )


def validate_against_boresch_geometry(
    rdmol: Chem.Mol,
    torsion_atoms: list[tuple[int, int, int, int]],
    boresch_guest_atoms: list[int],
) -> None:
    """
    Check that the Boresch restraint's guest anchors all lie within a single
    rigid fragment of the ligand, i.e. that no restrained dihedral lies
    between any two of them.

    If one does, the Boresch restraint acts on the ligand's internal
    conformation in the complex leg but not in the solvent leg, and the
    dihedral restraint contribution no longer cancels between the two.

    All indices are indices into ``rdmol``.
    """
    restrained_bonds = [
        rdmol.GetBondBetweenAtoms(quartet[1], quartet[2]).GetIdx() for quartet in torsion_atoms
    ]
    if not restrained_bonds:
        return

    fragmented = Chem.FragmentOnBonds(rdmol, restrained_bonds, addDummies=False)
    fragment_ids = Chem.GetMolFrags(fragmented, asMols=False)
    atom_fragment = {idx: fragment for fragment, idxs in enumerate(fragment_ids) for idx in idxs}

    anchor_fragments = {atom_fragment[idx] for idx in boresch_guest_atoms}
    if len(anchor_fragments) > 1:
        errmsg = (
            f"The Boresch restraint guest anchors {boresch_guest_atoms} do not all "
            "lie within one rigid fragment of the ligand: a restrained dihedral lies "
            "between them. The Boresch restraint would then act on the ligand's "
            "internal conformation in the complex leg but not in the solvent leg, so "
            "the dihedral restraint contribution would no longer cancel between the "
            "legs. Pick guest anchors within a single rigid fragment, or exclude the "
            "intervening bond from the dihedral restraints."
        )
        raise ValueError(errmsg)
