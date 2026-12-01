# This code is part of OpenFE and is licensed under the MIT license.
# For details, see https://github.com/OpenFreeEnergy/openfe
import gufe
import numpy as np
import openmm
import pytest
from numpy.testing import assert_allclose
from openff.units import unit
from openmm import app
from openmm import unit as omm_unit
from openmmtools.multistate.multistatesampler import MultiStateSampler

import openfe
from openfe.protocols import openmm_rfe
from openfe.protocols.openmm_rfe import (
    HybridTopologyMetalRestraintSetupUnit,
    HybridTopologyMultiStateSimulationUnit,
    HybridTopologySetupUnit,
    MetalRestraintSettings,
    RelativeHybridTopologyMetalRestraintProtocol,
    RelativeHybridTopologyMetalRestraintProtocolSettings,
)
from openfe.protocols.openmm_rfe.hybridtop_metal_restraints import (
    get_metal_coordinating_atoms,
    get_metal_restraint_force,
    get_protein_to_system_atom_map,
)


def _get_units(protocol_units, unit_type):
    return [pu for pu in protocol_units if isinstance(pu, unit_type)]


def _get_metal_forces(system: openmm.System) -> list[openmm.Force]:
    return [f for f in system.getForces() if f.getName() == "MetalRestraintForce"]


@pytest.fixture(scope="module")
def T4_zinc_protein(T4_protein_component_pdb, tmp_path_factory):
    """
    T4 lysozyme with a fictitious Zn2+ ion placed 2.1 A away
    from the carboxylate oxygen OE1 of GLU 128.

    Returns the ProteinComponent, the Zn index and the OE1 index.
    """
    pdb = app.PDBFile(T4_protein_component_pdb)
    pos = np.array(pdb.getPositions(asNumpy=True).value_in_unit(omm_unit.angstrom))

    res = list(pdb.topology.residues())[128]
    assert res.name == "GLU"
    atoms = {a.name: a.index for a in res.atoms()}
    vec = pos[atoms["OE1"]] - pos[atoms["CD"]]
    zn_pos = pos[atoms["OE1"]] + 2.1 * vec / np.linalg.norm(vec)

    modeller = app.Modeller(pdb.topology, pdb.positions)
    zn_top = app.Topology()
    zn_res = zn_top.addResidue("ZN", zn_top.addChain())
    zn_top.addAtom("ZN", app.element.zinc, zn_res)
    modeller.add(zn_top, [zn_pos] * omm_unit.angstrom)

    fn = tmp_path_factory.mktemp("t4_zn") / "t4_zn.pdb"
    with open(fn, "w") as f:
        app.PDBFile.writeFile(modeller.topology, modeller.positions, f)

    protein = gufe.ProteinComponent.from_pdb_file(str(fn), name="T4_zn")
    zn_idx = protein.to_rdkit().GetNumAtoms() - 1
    return protein, zn_idx, atoms["OE1"]


@pytest.fixture()
def zn_systems(T4_zinc_protein, benzene_modifications):
    protein, _, _ = T4_zinc_protein
    solvent = openfe.SolventComponent()
    return [
        openfe.ChemicalSystem(
            {"ligand": benzene_modifications[name], "solvent": solvent, "protein": protein}
        )
        for name in ["benzene", "toluene"]
    ]


@pytest.fixture()
def metal_settings():
    settings = RelativeHybridTopologyMetalRestraintProtocol.default_settings()
    settings.engine_settings.compute_platform = None
    settings.protocol_repeats = 1
    return settings


class TestMetalRestraintSettings:
    def test_defaults(self):
        s = MetalRestraintSettings()
        assert s.metal_atoms == []
        assert s.coordinating_atoms is None
        assert s.coordination_cutoff == 0.3 * unit.nanometer
        assert s.coordinating_elements == ["N", "O", "S"]

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"metal_atoms": [-1]}, "non-negative"),
            ({"metal_atoms": [1, 1]}, "duplicate"),
            ({"metal_atoms": [1], "coordinating_atoms": [[]]}, "at least one"),
            ({"metal_atoms": [1], "coordinating_atoms": [[-2]]}, "non-negative"),
            ({"metal_atoms": [1], "coordinating_atoms": [[2, 2]]}, "duplicate"),
            ({"metal_atoms": [1, 3], "coordinating_atoms": [[2]]}, "one entry per metal"),
            ({"coordination_cutoff": 0 * unit.nanometer}, "positive"),
            ({"flat_bottom_width": -0.1 * unit.nanometer}, "zero or positive"),
            ({"coordinating_elements": []}, "must not be empty"),
            ({"not_a_field": 1}, "Extra inputs"),
        ],
    )
    def test_invalid(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            MetalRestraintSettings(**kwargs)

    def test_protocol_default_settings(self):
        settings = RelativeHybridTopologyMetalRestraintProtocol.default_settings()
        assert isinstance(settings, RelativeHybridTopologyMetalRestraintProtocolSettings)
        assert settings.metal_restraint_settings == MetalRestraintSettings()
        # Everything else should match the parent defaults
        parent = openmm_rfe.RelativeHybridTopologyProtocol.default_settings()
        for field in type(parent).model_fields:
            assert getattr(settings, field) == getattr(parent, field)

    def test_serialization_roundtrip(self):
        settings = RelativeHybridTopologyMetalRestraintProtocol.default_settings()
        settings.metal_restraint_settings.metal_atoms = [10, 20]
        settings.metal_restraint_settings.coordinating_atoms = [[1, 2], [3]]
        protocol = RelativeHybridTopologyMetalRestraintProtocol(settings=settings)

        ser = protocol.to_dict()
        ret = gufe.tokenization.GufeTokenizable.from_dict(ser)
        assert ret == protocol
        assert ret.settings.metal_restraint_settings.coordinating_atoms == [[1, 2], [3]]


class TestGetMetalCoordinatingAtoms:
    def test_autodetect(self, T4_zinc_protein):
        protein, zn, oe1 = T4_zinc_protein
        coords = get_metal_coordinating_atoms(protein, [zn], None, 0.3 * unit.nanometer, ["O"])
        assert len(coords) == 1
        assert oe1 in coords[0]
        assert zn not in coords[0]

    def test_autodetect_a2a_sodium(self, a2a_protein_membrane_component):
        protein = a2a_protein_membrane_component
        rdmol = protein.to_rdkit()
        na = [a.GetIdx() for a in rdmol.GetAtoms() if a.GetSymbol() == "Na"]
        assert len(na) == 1

        coords = get_metal_coordinating_atoms(
            protein, na, None, 0.3 * unit.nanometer, ["N", "O", "S"]
        )
        resnames = {
            rdmol.GetAtomWithIdx(i).GetPDBResidueInfo().GetResidueName() for i in coords[0]
        }
        # Allosteric sodium binding site: ASP, SER and water oxygens
        assert {"ASP", "SER", "HOH"} <= resnames
        for i in coords[0]:
            assert rdmol.GetAtomWithIdx(i).GetSymbol() in {"N", "O", "S"}

    def test_explicit(self, T4_zinc_protein):
        protein, zn, oe1 = T4_zinc_protein
        coords = get_metal_coordinating_atoms(
            protein, [zn], [[oe1, 5]], 0.3 * unit.nanometer, ["O"]
        )
        assert coords == [[oe1, 5]]

    def test_not_a_metal(self, T4_zinc_protein):
        protein, _, oe1 = T4_zinc_protein
        with pytest.raises(ValueError, match="not a metal"):
            get_metal_coordinating_atoms(protein, [oe1], None, 0.3 * unit.nanometer, ["O"])

    def test_metal_out_of_range(self, T4_zinc_protein):
        protein, _, _ = T4_zinc_protein
        with pytest.raises(ValueError, match="Metal atom index 99999 is out of range"):
            get_metal_coordinating_atoms(protein, [99999], None, 0.3 * unit.nanometer, ["O"])

    def test_coordinating_out_of_range(self, T4_zinc_protein):
        protein, zn, _ = T4_zinc_protein
        with pytest.raises(ValueError, match="Coordinating atom index 99999"):
            get_metal_coordinating_atoms(
                protein, [zn], [[99999]], 0.3 * unit.nanometer, ["O"]
            )

    def test_coordinating_is_metal(self, T4_zinc_protein):
        protein, zn, _ = T4_zinc_protein
        with pytest.raises(ValueError, match="itself one of the restrained metal atoms"):
            get_metal_coordinating_atoms(protein, [zn], [[zn]], 0.3 * unit.nanometer, ["O"])

    def test_none_found(self, T4_zinc_protein):
        protein, zn, _ = T4_zinc_protein
        with pytest.raises(ValueError, match="No coordinating atoms"):
            get_metal_coordinating_atoms(protein, [zn], None, 0.1 * unit.nanometer, ["O"])


class TestProteinToSystemAtomMap:
    def test_identity(self, T4_zinc_protein):
        protein, _, _ = T4_zinc_protein
        top = protein.to_openmm_topology()
        mapping = get_protein_to_system_atom_map(top, top)
        assert mapping == {i: i for i in range(top.getNumAtoms())}

    def test_skips_virtual_sites(self):
        # Protein topology with a single water, system topology with a
        # 4-site water (extra particle) preceding a second residue
        prot = app.Topology()
        chain = prot.addChain()
        for name in ["HOH", "NA"]:
            res = prot.addResidue(name, chain)
            if name == "HOH":
                prot.addAtom("O", app.element.oxygen, res)
                prot.addAtom("H1", app.element.hydrogen, res)
                prot.addAtom("H2", app.element.hydrogen, res)
            else:
                prot.addAtom("NA", app.element.sodium, res)

        sys_top = app.Topology()
        chain = sys_top.addChain()
        res = sys_top.addResidue("HOH", chain)
        sys_top.addAtom("O", app.element.oxygen, res)
        sys_top.addAtom("H1", app.element.hydrogen, res)
        sys_top.addAtom("H2", app.element.hydrogen, res)
        sys_top.addAtom("EP", None, res)
        res = sys_top.addResidue("NA", chain)
        sys_top.addAtom("NA", app.element.sodium, res)

        mapping = get_protein_to_system_atom_map(prot, sys_top)
        assert mapping == {0: 0, 1: 1, 2: 2, 3: 4}

    def test_mismatch(self, T4_zinc_protein, T4_protein_component):
        # Zn-free T4 vs T4 with Zn, the Zn can't be mapped
        protein, _, _ = T4_zinc_protein
        with pytest.raises(ValueError, match="Could not map all"):
            get_protein_to_system_atom_map(
                protein.to_openmm_topology(), T4_protein_component.to_openmm_topology()
            )


@pytest.mark.parametrize(
    "distance, width, expected",
    [
        (0.20, 0.0, 0.0),
        (0.25, 0.0, 0.5 * 1000 * 0.05**2),
        (0.15, 0.0, 0.5 * 1000 * 0.05**2),
        (0.21, 0.02, 0.0),
        (0.25, 0.02, 0.5 * 1000 * 0.03**2),
    ],
)
def test_metal_restraint_force_energy(distance, width, expected):
    system = openmm.System()
    system.addParticle(65.38)
    system.addParticle(16.0)
    force = get_metal_restraint_force(
        atom_pairs=[(0, 1)],
        reference_distances=np.array([0.2]) * unit.nanometer,
        spring_constant=1000 * unit.kilojoule_per_mole / unit.nanometer**2,
        flat_bottom_width=width * unit.nanometer,
        use_periodic_boundary_conditions=False,
    )
    assert force.getName() == "MetalRestraintForce"
    assert not force.usesPeriodicBoundaryConditions()
    system.addForce(force)

    context = openmm.Context(
        system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("CPU")
    )
    context.setPositions([[0, 0, 0], [distance, 0, 0]] * omm_unit.nanometer)
    energy = context.getState(getEnergy=True).getPotentialEnergy()
    assert energy.value_in_unit(omm_unit.kilojoule_per_mole) == pytest.approx(expected)


class TestProtocolValidation:
    def test_create_uses_metal_setup_unit(
        self, benzene_system, toluene_system, benzene_to_toluene_mapping, metal_settings
    ):
        protocol = RelativeHybridTopologyMetalRestraintProtocol(settings=metal_settings)
        dag = protocol.create(
            stateA=benzene_system, stateB=toluene_system, mapping=benzene_to_toluene_mapping
        )
        setup_units = _get_units(dag.protocol_units, HybridTopologySetupUnit)
        assert len(setup_units) == 1
        assert isinstance(setup_units[0], HybridTopologyMetalRestraintSetupUnit)

    def test_parent_protocol_unchanged(
        self, benzene_system, toluene_system, benzene_to_toluene_mapping
    ):
        settings = openmm_rfe.RelativeHybridTopologyProtocol.default_settings()
        protocol = openmm_rfe.RelativeHybridTopologyProtocol(settings=settings)
        dag = protocol.create(
            stateA=benzene_system, stateB=toluene_system, mapping=benzene_to_toluene_mapping
        )
        setup_units = _get_units(dag.protocol_units, HybridTopologySetupUnit)
        assert not isinstance(setup_units[0], HybridTopologyMetalRestraintSetupUnit)

    def test_no_protein_with_metals(
        self, benzene_system, toluene_system, benzene_to_toluene_mapping, metal_settings
    ):
        # e.g. the solvent leg of an RBFE, metal restraints are ignored
        metal_settings.metal_restraint_settings.metal_atoms = [99999]
        protocol = RelativeHybridTopologyMetalRestraintProtocol(settings=metal_settings)
        protocol.validate(
            stateA=benzene_system, stateB=toluene_system, mapping=benzene_to_toluene_mapping
        )

    def test_valid_metal(self, zn_systems, T4_zinc_protein, benzene_to_toluene_mapping, metal_settings):
        _, zn, _ = T4_zinc_protein
        metal_settings.metal_restraint_settings.metal_atoms = [zn]
        protocol = RelativeHybridTopologyMetalRestraintProtocol(settings=metal_settings)
        protocol.validate(
            stateA=zn_systems[0], stateB=zn_systems[1], mapping=benzene_to_toluene_mapping
        )

    @pytest.mark.parametrize(
        "metal_atoms, match",
        [
            ([0], "not a metal"),
            ([99999], "out of range"),
        ],
    )
    def test_invalid_metal(
        self, zn_systems, benzene_to_toluene_mapping, metal_settings, metal_atoms, match
    ):
        metal_settings.metal_restraint_settings.metal_atoms = metal_atoms
        protocol = RelativeHybridTopologyMetalRestraintProtocol(settings=metal_settings)
        with pytest.raises(ValueError, match=match):
            protocol.validate(
                stateA=zn_systems[0], stateB=zn_systems[1], mapping=benzene_to_toluene_mapping
            )


class TestDryRun:
    def test_no_metals(self, zn_systems, benzene_to_toluene_mapping, metal_settings, tmp_path):
        protocol = RelativeHybridTopologyMetalRestraintProtocol(settings=metal_settings)
        dag = protocol.create(
            stateA=zn_systems[0], stateB=zn_systems[1], mapping=benzene_to_toluene_mapping
        )
        setup = _get_units(dag.protocol_units, HybridTopologySetupUnit)[0]
        results = setup.run(dry=True, scratch_basepath=tmp_path, shared_basepath=tmp_path)

        assert _get_metal_forces(results["hybrid_system"]) == []
        assert "metal_restraint_atom_pairs" not in results

    def test_solvent_leg(
        self, benzene_system, toluene_system, benzene_to_toluene_mapping, metal_settings, tmp_path
    ):
        metal_settings.metal_restraint_settings.metal_atoms = [0]
        protocol = RelativeHybridTopologyMetalRestraintProtocol(settings=metal_settings)
        dag = protocol.create(
            stateA=benzene_system, stateB=toluene_system, mapping=benzene_to_toluene_mapping
        )
        setup = _get_units(dag.protocol_units, HybridTopologySetupUnit)[0]
        results = setup.run(dry=True, scratch_basepath=tmp_path, shared_basepath=tmp_path)

        assert _get_metal_forces(results["hybrid_system"]) == []
        assert "metal_restraint_atom_pairs" not in results

    @pytest.mark.parametrize("explicit", [True, False])
    def test_complex_with_metal(
        self,
        zn_systems,
        T4_zinc_protein,
        benzene_to_toluene_mapping,
        metal_settings,
        explicit,
        tmp_path,
    ):
        protein, zn, oe1 = T4_zinc_protein
        mset = metal_settings.metal_restraint_settings
        mset.metal_atoms = [zn]
        mset.spring_constant = 2000 * unit.kilojoule_per_mole / unit.nanometer**2
        mset.flat_bottom_width = 0.01 * unit.nanometer
        if explicit:
            mset.coordinating_atoms = [[oe1]]
        else:
            mset.coordinating_elements = ["O"]

        protocol = RelativeHybridTopologyMetalRestraintProtocol(settings=metal_settings)
        dag = protocol.create(
            stateA=zn_systems[0], stateB=zn_systems[1], mapping=benzene_to_toluene_mapping
        )
        setup = _get_units(dag.protocol_units, HybridTopologySetupUnit)[0]
        sim = _get_units(dag.protocol_units, HybridTopologyMultiStateSimulationUnit)[0]
        results = setup.run(dry=True, scratch_basepath=tmp_path, shared_basepath=tmp_path)

        hybrid_system = results["hybrid_system"]
        factory = results["hybrid_factory"]
        forces = _get_metal_forces(hybrid_system)
        assert len(forces) == 1
        force = forces[0]
        assert force.usesPeriodicBoundaryConditions()

        # The restraint must live in its own force group
        groups = [f.getForceGroup() for f in hybrid_system.getForces()]
        assert groups.count(force.getForceGroup()) == 1

        pairs = results["metal_restraint_atom_pairs"]
        dists = results["metal_restraint_reference_distances"]
        assert force.getNumBonds() == len(pairs) == len(dists)
        if explicit:
            assert len(pairs) == 1

        # Protein atoms come first in the system, so indices are unchanged
        assert all(p[0] == zn for p in pairs)
        assert [zn, oe1] in pairs

        # Hybrid topology atoms should be the right elements
        top_atoms = list(factory.hybrid_topology.atoms)
        assert top_atoms[zn].element.symbol == "Zn"
        for _, j in pairs:
            assert top_atoms[j].element.symbol == "O"

        positions = factory.hybrid_positions.value_in_unit(omm_unit.nanometer)
        for i in range(force.getNumBonds()):
            p1, p2, (k, r0, w) = force.getBondParameters(i)
            assert [p1, p2] == pairs[i]
            assert k == pytest.approx(2000)
            assert w == pytest.approx(0.01)
            assert r0 == pytest.approx(dists[i])
            assert r0 == pytest.approx(np.linalg.norm(positions[p1] - positions[p2]))

        assert dict(zip(map(tuple, pairs), dists))[(zn, oe1)] == pytest.approx(0.21, abs=1e-3)

        # The force should survive serialization through to the simulation unit
        system_file = results["system"]
        assert system_file.exists()
        sim_results = sim.run(
            system=hybrid_system,
            positions=results["hybrid_positions"],
            selection_indices=results["selection_indices"],
            dry=True,
            scratch_basepath=tmp_path,
            shared_basepath=tmp_path,
        )
        sampler = sim_results["sampler"]
        assert isinstance(sampler, MultiStateSampler)
        for state in [sampler._thermodynamic_states[0], sampler._thermodynamic_states[-1]]:
            assert len(_get_metal_forces(state.system)) == 1
