# This code is part of OpenFE and is licensed under the MIT license.
# For details, see https://github.com/OpenFreeEnergy/openfe
import copy
import json
import logging
import sys
import xml.etree.ElementTree as ET
from importlib import resources
from math import sqrt
from pathlib import Path
from unittest import mock

import gufe
import MDAnalysis as mda
import mdtraj as mdt
import numpy as np
import openmm
import pytest
from gufe.protocols import ProtocolValidationError
from kartograf import KartografAtomMapper
from kartograf.atom_aligner import align_mol_shape
from numpy.testing import assert_allclose
from openff.toolkit import Molecule
from openff.units import unit
from openff.units.openmm import ensure_quantity, from_openmm, to_openmm
from openmm import (
    CustomNonbondedForce,
    MonteCarloBarostat,
    MonteCarloMembraneBarostat,
    NonbondedForce,
    Vec3,
    XmlSerializer,
    app,
)
from openmm import unit as omm_unit
from openmmforcefields.generators import SMIRNOFFTemplateGenerator
from openmmtools.multistate.multistatesampler import MultiStateSampler
from rdkit import Chem
from rdkit.Geometry import Point3D

import openfe
from openfe import setup
from openfe.protocols import openmm_rfe
from openfe.protocols.openmm_rfe._rfe_utils import topologyhelpers
from openfe.protocols.openmm_rfe.hybridtop_units import (
    HybridTopologyMultiStateAnalysisUnit,
    HybridTopologyMultiStateSimulationUnit,
    HybridTopologySetupUnit,
)
from openfe.protocols.openmm_utils import omm_compute, system_creation
from openfe.protocols.openmm_utils.charge_generation import (
    HAS_ESPALOMA_CHARGE,
    HAS_NAGL,
    HAS_OPENEYE,
)
from openfe.protocols.openmm_utils.offmolecule_utils import (
    _set_offmol_metadata,
)
from openfe.tests.conftest import single_to_triple_bond_mapping


def _get_units(protocol_units, unit_type):
    """
    Helper method to extract setup units
    """
    return [pu for pu in protocol_units if isinstance(pu, unit_type)]


@pytest.fixture()
def vac_settings():
    settings = openmm_rfe.RelativeHybridTopologyProtocol.default_settings()
    settings.forcefield_settings.nonbonded_method = "nocutoff"
    settings.engine_settings.compute_platform = None
    settings.protocol_repeats = 1
    return settings


@pytest.fixture()
def solv_settings():
    settings = openmm_rfe.RelativeHybridTopologyProtocol.default_settings()
    settings.engine_settings.compute_platform = None
    settings.protocol_repeats = 1
    return settings


def test_compute_platform_warn():
    with pytest.warns(UserWarning, match="Non-CUDA platform selected: CPU"):
        omm_compute.get_openmm_platform("CPU")


def test_append_topology(benzene_complex_system, toluene_complex_system):
    mod = app.Modeller(
        benzene_complex_system["protein"].to_openmm_topology(),
        benzene_complex_system["protein"].to_openmm_positions(),
    )
    lig1 = benzene_complex_system["ligand"].to_openff()
    mod.add(
        lig1.to_topology().to_openmm(),
        ensure_quantity(lig1.conformers[0], "openmm"),
    )

    top1 = mod.topology

    assert len(list(top1.atoms())) == 2625
    assert len(list(top1.bonds())) == 2645

    lig2 = toluene_complex_system["ligand"].to_openff()

    top2, appended_resids = openmm_rfe._rfe_utils.topologyhelpers.combined_topology(
        top1,
        lig2.to_topology().to_openmm(),
        exclude_resids=np.asarray(list(top1.residues())[-1].index),
    )

    assert len(list(top2.atoms())) == 2625 + 3  # added methyl
    assert len(list(top2.bonds())) == 2645 + 4 - 1  # add methyl bonds, minus hydrogen
    assert appended_resids[0] == len(list(top1.residues())) - 1


def test_append_topology_no_exclude(benzene_complex_system, toluene_complex_system):
    mod = app.Modeller(
        benzene_complex_system["protein"].to_openmm_topology(),
        benzene_complex_system["protein"].to_openmm_positions(),
    )
    lig1 = benzene_complex_system["ligand"].to_openff()
    mod.add(
        lig1.to_topology().to_openmm(),
        ensure_quantity(lig1.conformers[0], "openmm"),
    )

    top1 = mod.topology

    assert len(list(top1.atoms())) == 2625
    assert len(list(top1.bonds())) == 2645

    lig2 = toluene_complex_system["ligand"].to_openff()

    top2, appended_resids = openmm_rfe._rfe_utils.topologyhelpers.combined_topology(
        top1,
        lig2.to_topology().to_openmm(),
        exclude_resids=None,
    )

    assert len(list(top2.atoms())) == 2625 + 15  # added toluene
    assert len(list(top2.bonds())) == 2645 + 15  # 15 bonds in toluene
    assert appended_resids[0] == len(list(top1.residues()))


def test_create_default_settings():
    settings = openmm_rfe.RelativeHybridTopologyProtocol.default_settings()

    assert settings


def test_adaptive_settings_no_initial(benzene_system, toluene_system, benzene_to_toluene_mapping):
    settings = openmm_rfe.RelativeHybridTopologyProtocol._adaptive_settings(
        stateA=benzene_system,
        stateB=toluene_system,
        mapping=[benzene_to_toluene_mapping],
    )
    # this is a solvent system make sure the padding is 1.5 nm
    assert settings.solvation_settings.solvent_padding == 1.5 * unit.nanometer
    # make sure the default parameter is not changed
    assert settings.protocol_repeats == 3


def test_create_default_protocol():
    # this is roughly how it should be created
    protocol = openmm_rfe.RelativeHybridTopologyProtocol(
        settings=openmm_rfe.RelativeHybridTopologyProtocol.default_settings(),
    )

    assert protocol


def test_invalid_protocol_repeats():
    settings = openmm_rfe.RelativeHybridTopologyProtocol.default_settings()
    with pytest.raises(ValueError, match="must be a positive value"):
        settings.protocol_repeats = -1


def test_serialize_protocol():
    protocol = openmm_rfe.RelativeHybridTopologyProtocol(
        settings=openmm_rfe.RelativeHybridTopologyProtocol.default_settings(),
    )

    ser = protocol.to_dict()

    ret = openmm_rfe.RelativeHybridTopologyProtocol.from_dict(ser)

    assert protocol == ret


def test_repeat_units(benzene_system, toluene_system, benzene_to_toluene_mapping):
    settings = openmm_rfe.RelativeHybridTopologyProtocol.default_settings()

    protocol = openmm_rfe.RelativeHybridTopologyProtocol(
        settings=settings,
    )

    dag = protocol.create(
        stateA=benzene_system,
        stateB=toluene_system,
        mapping=benzene_to_toluene_mapping,
    )

    # 9 protocol units, 3 per repeat
    pus = list(dag.protocol_units)
    assert len(pus) == 9

    # Aggregate some info for each repeat
    setup = _get_units(pus, HybridTopologySetupUnit)
    simulation = _get_units(pus, HybridTopologyMultiStateSimulationUnit)
    analysis = _get_units(pus, HybridTopologyMultiStateAnalysisUnit)

    # Should be 3 of everything
    assert len(setup) == len(simulation) == len(analysis) == 3

    # Check that the dag chain is correct
    for analysis_pu in analysis:
        repeat_id = analysis_pu.inputs["repeat_id"]
        setup_pu = [s for s in setup if s.inputs["repeat_id"] == repeat_id][0]
        sim_pu = [s for s in simulation if s.inputs["repeat_id"] == repeat_id][0]

        assert analysis_pu.inputs["setup_results"] == setup_pu
        assert analysis_pu.inputs["simulation_results"] == sim_pu
        assert sim_pu.inputs["setup_results"] == setup_pu


def test_create_independent_repeat_ids(benzene_system, toluene_system, benzene_to_toluene_mapping):
    # if we create two dags each with 3 repeats, they should give 6 repeat_ids
    # this allows multiple DAGs in flight for one Transformation that don't clash on gather
    settings = openmm_rfe.RelativeHybridTopologyProtocol.default_settings()

    protocol = openmm_rfe.RelativeHybridTopologyProtocol(
        settings=settings,
    )
    dag1 = protocol.create(
        stateA=benzene_system,
        stateB=toluene_system,
        mapping=benzene_to_toluene_mapping,
    )
    dag2 = protocol.create(
        stateA=benzene_system,
        stateB=toluene_system,
        mapping=benzene_to_toluene_mapping,
    )

    repeat_ids = set()
    for u in dag1.protocol_units:
        repeat_ids.add(u.inputs["repeat_id"])
    for u in dag2.protocol_units:
        repeat_ids.add(u.inputs["repeat_id"])

    assert len(repeat_ids) == 6


def test_bad_sampler():
    class FakeSimSettings(gufe.settings.SettingsBaseModel):
        sampler_method: str = "foo bar"

    errmsg = "Unknown sampler foo bar"
    with pytest.raises(AttributeError, match=errmsg):
        HybridTopologyMultiStateSimulationUnit._get_sampler(
            system=None,
            positions=None,
            lambdas=None,
            integrator=None,
            reporter=None,
            simulation_settings=FakeSimSettings(),
            thermo_settings=None,
            alchem_settings=None,
            platform=None,
            restart=False,
            dry=False,
        )


@pytest.mark.parametrize("method", ["repex", "sams", "independent", "InDePeNdENT"])
def test_setup_dry_sim_default_vacuum(
    benzene_vacuum_system,
    toluene_vacuum_system,
    benzene_to_toluene_mapping,
    method,
    vac_settings,
    tmp_path,
    benzene_toluene_topology,
):
    vac_settings.simulation_settings.sampler_method = method

    protocol = openmm_rfe.RelativeHybridTopologyProtocol(
        settings=vac_settings,
    )

    # create DAG from protocol and take first (and only) work unit from within
    dag = protocol.create(
        stateA=benzene_vacuum_system,
        stateB=toluene_vacuum_system,
        mapping=benzene_to_toluene_mapping,
    )
    dag_setup_unit = _get_units(dag.protocol_units, HybridTopologySetupUnit)[0]
    dag_sim_unit = _get_units(dag.protocol_units, HybridTopologyMultiStateSimulationUnit)[0]

    # Manually run the units
    setup_results = dag_setup_unit.run(
        dry=True, scratch_basepath=tmp_path, shared_basepath=tmp_path
    )

    sim_results = dag_sim_unit.run(
        system=setup_results["hybrid_system"],
        positions=setup_results["hybrid_positions"],
        selection_indices=setup_results["selection_indices"],
        dry=True,
        scratch_basepath=tmp_path,
        shared_basepath=tmp_path,
    )

    sampler = sim_results["sampler"]
    assert isinstance(sampler, MultiStateSampler)
    assert not sampler.is_periodic
    assert sampler._thermodynamic_states[0].barostat is None

    # Check hybrid OMM and MDTtraj Topologies
    htf = setup_results["hybrid_factory"]
    # 16 atoms:
    # 11 common atoms, 1 extra hydrogen in benzene, 4 extra in toluene
    # 12 bonds in benzene + 4 extra toluene bonds
    assert len(list(htf.hybrid_topology.atoms)) == 16
    assert len(list(htf.omm_hybrid_topology.atoms())) == 16
    assert len(list(htf.hybrid_topology.bonds)) == 16
    assert len(list(htf.omm_hybrid_topology.bonds())) == 16

    # smoke test - can convert back the mdtraj topology
    ret_top = mdt.Topology.to_openmm(htf.hybrid_topology)
    assert len(list(ret_top.atoms())) == 16
    assert len(list(ret_top.bonds())) == 16

    # check that our PDB has the right number of atoms
    pdb = mdt.load_pdb(tmp_path / "hybrid_system.pdb")
    assert pdb.n_atoms == 16

    # regression test that we have the expected mdtraj topology
    assert benzene_toluene_topology == htf.hybrid_topology

    # check we can extract the correct positions for the end states
    old_positions = htf.old_positions(htf.hybrid_positions)
    # check the shape and positions match the input
    assert old_positions.shape == (12, 3)
    # compare with the input positions which are stored on the htf
    assert_allclose(
        old_positions.value_in_unit(omm_unit.angstrom),
        htf._old_positions.value_in_unit(omm_unit.angstrom),
    )
    # same for toluene
    new_positions = htf.new_positions(htf.hybrid_positions)
    assert new_positions.shape == (15, 3)
    assert_allclose(
        new_positions.value_in_unit(omm_unit.angstrom),
        htf._new_positions.value_in_unit(omm_unit.angstrom),
    )


def test_setup_gaff_vacuum(
    benzene_vacuum_system, toluene_vacuum_system, benzene_to_toluene_mapping, vac_settings, tmp_path
):
    """
    Simple dry run of the setup unit to make sure that parameterisation
    will work with gaff.
    """
    vac_settings.forcefield_settings.small_molecule_forcefield = "gaff-2.11"

    protocol = openmm_rfe.RelativeHybridTopologyProtocol(
        settings=vac_settings,
    )

    # create DAG from protocol and take first (and only) work unit from within
    dag = protocol.create(
        stateA=benzene_vacuum_system,
        stateB=toluene_vacuum_system,
        mapping=benzene_to_toluene_mapping,
    )
    dag_setup_unit = _get_units(dag.protocol_units, HybridTopologySetupUnit)[0]

    _ = dag_setup_unit.run(dry=True, scratch_basepath=tmp_path, shared_basepath=tmp_path)


@pytest.mark.slow
def test_dry_many_molecules_solvent(
    benzene_many_solv_system,
    toluene_many_solv_system,
    benzene_to_toluene_mapping,
    solv_settings,
    tmp_path,
):
    """
    A basic setup test flushing "will it work if you pass multiple molecules"
    """
    protocol = openmm_rfe.RelativeHybridTopologyProtocol(
        settings=solv_settings,
    )

    # create DAG from protocol and take first (and only) work unit from within
    dag = protocol.create(
        stateA=benzene_many_solv_system,
        stateB=toluene_many_solv_system,
        mapping=benzene_to_toluene_mapping,
    )
    dag_setup_unit = _get_units(dag.protocol_units, HybridTopologySetupUnit)[0]

    _ = dag_setup_unit.run(dry=True, scratch_basepath=tmp_path, shared_basepath=tmp_path)


BENZ = """\
benzene
  PyMOL2.5          3D                             0

 12 12  0  0  0  0  0  0  0  0999 V2000
    1.4045   -0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    0.7022    1.2164    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -0.7023    1.2164    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -1.4045   -0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -0.7023   -1.2164    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    0.7023   -1.2164    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    2.5079   -0.0000    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0
    1.2540    2.1720    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0
   -1.2540    2.1720    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0
   -2.5079   -0.0000    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0
   -1.2540   -2.1719    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0
    1.2540   -2.1720    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  2  0  0  0  0
  1  6  1  0  0  0  0
  1  7  1  0  0  0  0
  2  3  1  0  0  0  0
  2  8  1  0  0  0  0
  3  4  2  0  0  0  0
  3  9  1  0  0  0  0
  4  5  1  0  0  0  0
  4 10  1  0  0  0  0
  5  6  2  0  0  0  0
  5 11  1  0  0  0  0
  6 12  1  0  0  0  0
M  END
$$$$
"""


PYRIDINE = """\
pyridine
  PyMOL2.5          3D                             0

 11 11  0  0  0  0  0  0  0  0999 V2000
    1.4045   -0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -0.7023    1.2164    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -1.4045   -0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -0.7023   -1.2164    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    0.7023   -1.2164    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    2.4940   -0.0325    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0
    1.2473   -2.1604    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0
   -1.2473   -2.1604    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0
   -2.4945   -0.0000    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0
   -1.2753    2.1437    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0
    0.7525    1.3034    0.0000 N   0  0  0  0  0  0  0  0  0  0  0  0
  1  5  1  0  0  0  0
  1  6  1  0  0  0  0
  1 11  2  0  0  0  0
  2  3  2  0  0  0  0
  2 10  1  0  0  0  0
  3  4  1  0  0  0  0
  3  9  1  0  0  0  0
  4  5  2  0  0  0  0
  4  8  1  0  0  0  0
  5  7  1  0  0  0  0
  2 11  1  0  0  0  0
M  END
$$$$
"""


def test_setup_core_element_change(vac_settings, tmp_path):
    benz = openfe.SmallMoleculeComponent(Chem.MolFromMolBlock(BENZ, removeHs=False))
    pyr = openfe.SmallMoleculeComponent(Chem.MolFromMolBlock(PYRIDINE, removeHs=False))

    mapping = openfe.LigandAtomMapping(
        benz, pyr, {0: 0, 1: 10, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 8: 9, 9: 8, 10: 7, 11: 6}
    )

    protocol = openmm_rfe.RelativeHybridTopologyProtocol(settings=vac_settings)

    dag = protocol.create(
        stateA=openfe.ChemicalSystem({"ligand": benz}),
        stateB=openfe.ChemicalSystem({"ligand": pyr}),
        mapping=mapping,
    )

    dag_setup_unit = _get_units(dag.protocol_units, HybridTopologySetupUnit)[0]

    results = dag_setup_unit.run(dry=True, scratch_basepath=tmp_path, shared_basepath=tmp_path)
    system = results["hybrid_system"]
    assert system.getNumParticles() == 12
    # Average mass between nitrogen and carbon
    assert system.getParticleMass(1) == 12.0127235 * omm_unit.amu

    # Get out the CustomNonbondedForce
    cnf = [f for f in system.getForces() if f.__class__.__name__ == "CustomNonbondedForce"][0]
    # there should be no new unique atoms
    assert cnf.getInteractionGroupParameters(6) == [(), ()]
    # there should be one old unique atom (spare hydrogen from the benzene)
    assert cnf.getInteractionGroupParameters(7) == [(7,), (7,)]


@pytest.mark.parametrize("method", ["repex", "sams", "independent"])
def test_dry_run_ligand(
    benzene_system, toluene_system, benzene_to_toluene_mapping, method, solv_settings, tmp_path
):
    # this might be a bit time consuming
    solv_settings.simulation_settings.sampler_method = method
    solv_settings.output_settings.output_indices = "resname LIG"

    protocol = openmm_rfe.RelativeHybridTopologyProtocol(
        settings=solv_settings,
    )
    dag = protocol.create(
        stateA=benzene_system,
        stateB=toluene_system,
        mapping=benzene_to_toluene_mapping,
    )
    dag_setup_unit = _get_units(dag.protocol_units, HybridTopologySetupUnit)[0]
    dag_sim_unit = _get_units(dag.protocol_units, HybridTopologyMultiStateSimulationUnit)[0]

    # Manually run the units
    setup_results = dag_setup_unit.run(
        dry=True, scratch_basepath=tmp_path, shared_basepath=tmp_path
    )

    sim_results = dag_sim_unit.run(
        system=setup_results["hybrid_system"],
        positions=setup_results["hybrid_positions"],
        selection_indices=setup_results["selection_indices"],
        dry=True,
        scratch_basepath=tmp_path,
        shared_basepath=tmp_path,
    )

    sampler = sim_results["sampler"]
    assert isinstance(sampler, MultiStateSampler)
    assert sampler.is_periodic
    assert isinstance(sampler._thermodynamic_states[0].barostat, MonteCarloBarostat)
    assert sampler._thermodynamic_states[1].pressure == 1 * omm_unit.bar

    # Check we have the right number of atoms in the PDB
    pdb = mdt.load_pdb(tmp_path / "hybrid_system.pdb")
    assert pdb.n_atoms == 16


def test_confgen_mocked_fail(
    benzene_system, toluene_system, benzene_to_toluene_mapping, solv_settings, tmp_path
):
    """
    Check that even if conformer generation fails, we can still perform a sim
    """
    protocol = openmm_rfe.RelativeHybridTopologyProtocol(settings=solv_settings)

    dag = protocol.create(
        stateA=benzene_system, stateB=toluene_system, mapping=benzene_to_toluene_mapping
    )
    dag_unit = list(dag.protocol_units)[0]

    with mock.patch("rdkit.Chem.AllChem.EmbedMultipleConfs", return_value=0):
        sampler = dag_unit.run(dry=True, scratch_basepath=tmp_path, shared_basepath=tmp_path)

        assert sampler


@pytest.fixture(scope="session")
def tip4p_hybrid_factory(
    benzene_system,
    toluene_system,
    benzene_to_toluene_mapping,
    tmp_path_factory,
):
    """
    Hybrid system with virtual sites in the environment (waters)
    """
    settings = openmm_rfe.RelativeHybridTopologyProtocol.default_settings()
    settings.engine_settings.compute_platform = None
    settings.forcefield_settings.forcefields = [
        "amber/ff14SB.xml",  # ff14SB protein force field
        "amber/tip4pew_standard.xml",  # FF we are testing with the fun VS
        "amber/phosaa10.xml",  # Handles THE TPO
    ]
    settings.solvation_settings.solvent_padding = 1.5 * unit.nanometer
    settings.forcefield_settings.nonbonded_cutoff = 0.9 * unit.nanometer
    settings.solvation_settings.solvent_model = "tip4pew"
    settings.integrator_settings.reassign_velocities = True

    protocol = openmm_rfe.RelativeHybridTopologyProtocol(
        settings=settings,
    )
    dag = protocol.create(
        stateA=benzene_system,
        stateB=toluene_system,
        mapping=benzene_to_toluene_mapping,
    )
    dag_setup_unit = [pu for pu in dag.protocol_units if isinstance(pu, HybridTopologySetupUnit)][0]

    shared_temp = tmp_path_factory.mktemp("tip4p_shared")
    scratch_temp = tmp_path_factory.mktemp("tip4p_scratch")

    dag_unit_setup_result = dag_setup_unit.run(
        dry=True,
        scratch_basepath=scratch_temp,
        shared_basepath=shared_temp,
    )

    return dag_unit_setup_result["hybrid_factory"]


def test_tip4p_particle_count(tip4p_hybrid_factory):
    """
    Check that the total number of particles in the system
    are as expected.
    """

    htf = tip4p_hybrid_factory

    old_particle_count = htf._old_system.getNumParticles()
    unique_new_count = len(htf._unique_new_atoms)
    hybrid_particle_count = htf.hybrid_system.getNumParticles()

    assert old_particle_count + unique_new_count == hybrid_particle_count


def test_tip4p_num_waters(tip4p_hybrid_factory):
    """
    Check that the number of virtual sites is equal the number of waters.
    """

    htf = tip4p_hybrid_factory

    # Test 2
    num_waters = len([r for r in htf._old_topology.residues() if r.name == "HOH"])
    virtual_sites = [
        ix
        for ix in range(htf.hybrid_system.getNumParticles())
        if htf.hybrid_system.isVirtualSite(ix)
    ]
    assert num_waters == len(virtual_sites)


def test_tip4p_check_vsite_parameters(tip4p_hybrid_factory):
    """
    Check that the virtual site parameters are those expected
    as defined by the tip4p-ew parameters in openmmforcefields
    """

    htf = tip4p_hybrid_factory

    virtual_sites = [
        ix
        for ix in range(htf.hybrid_system.getNumParticles())
        if htf.hybrid_system.isVirtualSite(ix)
    ]

    # get the standard and custom nonbonded forces - one of each
    nonbond = [f for f in htf.hybrid_system.getForces() if isinstance(f, NonbondedForce)][0]

    cust_nonbond = [
        f for f in htf.hybrid_system.getForces() if isinstance(f, CustomNonbondedForce)
    ][0]

    # loop through every virtual site and check that they have the
    # expected tip4p parameters
    for entry in virtual_sites:
        vs = htf.hybrid_system.getVirtualSite(entry)
        vs_mass = htf.hybrid_system.getParticleMass(entry)
        assert ensure_quantity(vs_mass, "openff").m == pytest.approx(0)
        vs_weights = [vs.getWeight(ix) for ix in range(vs.getNumParticles())]
        np.testing.assert_allclose(vs_weights, [0.786646558, 0.106676721, 0.106676721])
        c, s, e = nonbond.getParticleParameters(entry)
        assert ensure_quantity(c, "openff").m == pytest.approx(-1.04844)
        assert ensure_quantity(s, "openff").m == 1
        assert ensure_quantity(e, "openff").m == 0

        s1, e1, s2, e2, i, j = cust_nonbond.getParticleParameters(entry)

        assert i == j == 0
        assert s1 == s2 == 1
        assert e1 == e2 == 0


@pytest.mark.slow
@pytest.mark.parametrize(
    "cutoff",
    [
        1.0 * unit.nanometer,
        12.0 * unit.angstrom,
        0.9 * unit.nanometer,
    ],
)
def test_setup_ligand_system_cutoff(
    cutoff, benzene_system, toluene_system, benzene_to_toluene_mapping, solv_settings, tmp_path
):
    """
    Test that the right nonbonded cutoff is propagated to the hybrid system.
    """
    solv_settings.solvation_settings.solvent_padding = 1.5 * unit.nanometer
    solv_settings.forcefield_settings.nonbonded_cutoff = cutoff

    protocol = openmm_rfe.RelativeHybridTopologyProtocol(
        settings=solv_settings,
    )

    dag = protocol.create(
        stateA=benzene_system,
        stateB=toluene_system,
        mapping=benzene_to_toluene_mapping,
    )

    dag_setup_unit = [pu for pu in dag.protocol_units if isinstance(pu, HybridTopologySetupUnit)][0]

    hs = dag_setup_unit.run(dry=True, scratch_basepath=tmp_path, shared_basepath=tmp_path)[
        "hybrid_system"
    ]

    nbfs = [
        f
        for f in hs.getForces()
        if isinstance(f, CustomNonbondedForce) or isinstance(f, NonbondedForce)
    ]

    for f in nbfs:
        f_cutoff = from_openmm(f.getCutoffDistance())
        assert f_cutoff == cutoff


@pytest.mark.parametrize(
    "method, backend, ref_key",
    [
        ("am1bcc", "ambertools", "ambertools"),
        pytest.param(
            "am1bcc",
            "openeye",
            "openeye",
            marks=pytest.mark.skipif(not HAS_OPENEYE, reason="needs oechem"),
        ),
        pytest.param(
            "nagl",
            "rdkit",
            "nagl",
            marks=pytest.mark.skipif(
                not HAS_NAGL,
                reason="needs NAGL",
            ),
        ),
        pytest.param(
            "espaloma",
            "rdkit",
            "espaloma",
            marks=pytest.mark.skipif(not HAS_ESPALOMA_CHARGE, reason="needs espaloma charge"),
        ),
    ],
)
def test_setup_charge_backends(
    CN_molecule, tmp_path, method, backend, ref_key, vac_settings, am1bcc_ref_charges
):
    vac_settings.partial_charge_settings.partial_charge_method = method
    vac_settings.partial_charge_settings.off_toolkit_backend = backend
    vac_settings.partial_charge_settings.nagl_model = "openff-gnn-am1bcc-0.1.0-rc.1.pt"

    protocol = openmm_rfe.RelativeHybridTopologyProtocol(
        settings=vac_settings,
    )

    # make stateB molecule
    offmolB = Molecule.from_smiles("CCN")
    offmolB.generate_conformers()
    molB = openfe.SmallMoleculeComponent.from_openff(offmolB)
    a_molB = align_mol_shape(molB, ref_mol=CN_molecule)
    mapper = KartografAtomMapper(atom_map_hydrogens=True)
    mapping = next(mapper.suggest_mappings(CN_molecule, a_molB))

    systemA = openfe.ChemicalSystem({"l": CN_molecule})
    systemB = openfe.ChemicalSystem({"l": a_molB})

    dag = protocol.create(stateA=systemA, stateB=systemB, mapping=mapping)

    dag_setup_unit = [pu for pu in dag.protocol_units if isinstance(pu, HybridTopologySetupUnit)][0]

    results = dag_setup_unit.run(dry=True, scratch_basepath=tmp_path, shared_basepath=tmp_path)
    htf = results["hybrid_factory"]
    hybrid_system = results["hybrid_system"]

    # get the standard nonbonded force
    nonbond = [f for f in hybrid_system.getForces() if isinstance(f, NonbondedForce)]
    assert len(nonbond) == 1

    # get the particle parameter offsets
    c_offsets = {}
    for i in range(nonbond[0].getNumParticleParameterOffsets()):
        offset = nonbond[0].getParticleParameterOffset(i)
        c_offsets[offset[1]] = ensure_quantity(offset[2], "openff")

    # See the user charges test below for an idea of what we're doing here
    # In this particular case we are solely checking that the old atoms
    # match the reference charges in am1bcc_ref_charges
    for i in range(hybrid_system.getNumParticles()):
        c, s, e = nonbond[0].getParticleParameters(i)
        # get the particle charge (c)
        c = ensure_quantity(c, "openff")
        # particle charge (c) is equal to molA particle charge
        # offset (c_offsets) is equal to -(molA particle charge)
        if i in htf._atom_classes["unique_old_atoms"]:
            idx = htf._hybrid_to_old_map[i]
            ref = am1bcc_ref_charges[ref_key][idx]
            np.testing.assert_allclose(c, ref, rtol=1e-4)
            np.testing.assert_allclose(c_offsets[i], -ref, rtol=1e-4)
        # particle charge (c) is equal to molA particle charge
        # offset (c_offsets) is equal to difference between molB and molA
        elif i in htf._atom_classes["core_atoms"]:
            old_i = htf._hybrid_to_old_map[i]
            ref = am1bcc_ref_charges[ref_key][i]
            np.testing.assert_allclose(c, ref, rtol=1e-4)


def test_setup_same_mol_different_charges(benzene_modifications_uncharged, vac_settings, tmp_path):
    """
    Issue #1120 - make sure we can do an RFE of a system with different
    parameters but the same molecule.
    """
    protocol = openmm_rfe.RelativeHybridTopologyProtocol(settings=vac_settings)

    benzene_offmol = benzene_modifications_uncharged["benzene"].to_openff()
    # Give state A some gasteiger charges
    benzene_offmol.assign_partial_charges(partial_charge_method="gasteiger")
    stateA_charges = copy.deepcopy(benzene_offmol.partial_charges)
    stateA_mol = openfe.SmallMoleculeComponent.from_openff(benzene_offmol)

    # Give state B gasteiger charges scaled by 0.9
    benzene_offmol.partial_charges *= 0.9
    stateB_charges = copy.deepcopy(benzene_offmol.partial_charges)
    stateB_mol = openfe.SmallMoleculeComponent.from_openff(benzene_offmol)

    # Create new mapping
    mapping = gufe.LigandAtomMapping(
        componentA=stateA_mol,
        componentB=stateB_mol,
        componentA_to_componentB={i: i for i in range(12)},
    )

    # create DAG from protocol and take first (and only) work unit from within
    dag = protocol.create(
        stateA=openfe.ChemicalSystem({"l": stateA_mol}),
        stateB=openfe.ChemicalSystem({"l": stateB_mol}),
        mapping=mapping,
    )
    dag_setup_unit = [pu for pu in dag.protocol_units if isinstance(pu, HybridTopologySetupUnit)][0]

    results = dag_setup_unit.run(dry=True, scratch_basepath=tmp_path, shared_basepath=tmp_path)
    htf = results["hybrid_factory"]
    hybrid_system = results["hybrid_system"]

    # get the standard nonbonded force
    nonbond = [f for f in hybrid_system.getForces() if isinstance(f, NonbondedForce)]

    # get the particle parameters & offsets
    for i in range(hybrid_system.getNumParticles()):
        # All particles should be core atoms
        assert i in htf._atom_classes["core_atoms"]

        # offsets
        offset = ensure_quantity(nonbond[0].getParticleParameterOffset(i)[2], "openff")

        # parameters
        c, s, e = nonbond[0].getParticleParameters(i)
        c = ensure_quantity(c, "openff")

        # check state A charge
        assert pytest.approx(c) == stateA_charges[i]

        # check state B charge
        c_diff = stateB_charges[i] - stateA_charges[i]
        assert pytest.approx(offset) == c_diff

        # check that the offset value is non-zero
        assert abs(offset) > 0 * offset.units


@pytest.mark.flaky(reruns=3)  # bad minimisation can happen
def test_setup_user_charges(benzene_modifications_uncharged, vac_settings, tmp_path):
    """
    Create a hybrid system with a set of fictitious user supplied charges
    and ensure that they are properly passed through to the constructed
    hybrid topology.
    """
    protocol = openmm_rfe.RelativeHybridTopologyProtocol(
        settings=vac_settings,
    )

    def assign_fictitious_charges(offmol):
        """
        Get a random array of fake partial charges (ints because why not)
        that sums up to 0. Note that OpenFF will complain if you try to
        create a molecule that has a total charge that is different from
        the expected formal charge, hence we enforce a zero charge here.
        """
        rand_arr = np.random.randint(1, 10, size=offmol.n_atoms) / 100
        rand_arr[-1] = -sum(rand_arr[:-1])
        return rand_arr * unit.elementary_charge

    def check_propchgs(smc, charge_array):
        """
        Check that the partial charges we assigned to our offmol from which
        the smc was constructed are present and the right ones.
        """
        prop_chgs = smc.to_dict()["molprops"]["atom.dprop.PartialCharge"]
        prop_chgs = np.array(prop_chgs.split(), dtype=float)
        np.testing.assert_allclose(prop_chgs, charge_array.m)

    # Create new smc with overridden charges
    benzene_offmol = benzene_modifications_uncharged["benzene"].to_openff()
    toluene_offmol = benzene_modifications_uncharged["toluene"].to_openff()
    benzene_rand_chg = assign_fictitious_charges(benzene_offmol)
    toluene_rand_chg = assign_fictitious_charges(toluene_offmol)
    benzene_offmol.partial_charges = benzene_rand_chg
    toluene_offmol.partial_charges = toluene_rand_chg
    benzene_smc = openfe.SmallMoleculeComponent.from_openff(benzene_offmol)
    toluene_smc = openfe.SmallMoleculeComponent.from_openff(toluene_offmol)

    # Check that the new smcs have the new overridden charges
    check_propchgs(benzene_smc, benzene_rand_chg)
    check_propchgs(toluene_smc, toluene_rand_chg)

    # Create new mapping
    mapper = openfe.setup.LomapAtomMapper(element_change=False)
    mapping = next(mapper.suggest_mappings(benzene_smc, toluene_smc))

    # create DAG from protocol and take first (and only) work unit from within
    dag = protocol.create(
        stateA=openfe.ChemicalSystem({"l": benzene_smc}),
        stateB=openfe.ChemicalSystem({"l": toluene_smc}),
        mapping=mapping,
    )
    dag_setup_unit = [pu for pu in dag.protocol_units if isinstance(pu, HybridTopologySetupUnit)][0]

    results = dag_setup_unit.run(dry=True, scratch_basepath=tmp_path, shared_basepath=tmp_path)
    htf = results["hybrid_factory"]
    hybrid_system = results["hybrid_system"]

    # get the standard nonbonded force
    nonbond = [f for f in hybrid_system.getForces() if isinstance(f, NonbondedForce)]
    assert len(nonbond) == 1

    # get the particle parameter offsets
    c_offsets = {}
    for i in range(nonbond[0].getNumParticleParameterOffsets()):
        offset = nonbond[0].getParticleParameterOffset(i)
        c_offsets[offset[1]] = ensure_quantity(offset[2], "openff")

    # Here is a bit of exposition on what we're doing
    # HTF creates two sets of nonbonded forces, a standard one (for the
    # PME) and a custom one (for sterics).
    # Here we specifically check charges, so we only concentrate on the
    # standard NonbondedForce.
    # The way the NonbondedForce is constructed is as follows:
    # - unique old atoms:
    #  * The particle charge is set to the input molA particle charge
    #  * The chargeScale offset is set to the negative value of the molA
    #    particle charge (such that by scaling you effectively zero out
    #    the charge.
    # - unique new atoms:
    #  * The particle charge is set to zero (doesn't exist in the starting
    #    end state).
    #  * The chargeScale offset is set to the value of the molB particle
    #    charge (such that by scaling you effectively go from 0 to molB
    #    charge).
    # - core atoms:
    #  * The particle charge is set to the input molA particle charge
    #    (i.e. we start from a system that has molA charges).
    #  * The particle charge offset is set to the difference between
    #    the molB particle charge and the molA particle charge (i.e.
    #    we scale by that difference to get to the value of the molB
    #    particle charge).
    for i in range(hybrid_system.getNumParticles()):
        c, s, e = nonbond[0].getParticleParameters(i)
        # get the particle charge (c)
        c = ensure_quantity(c, "openff")
        # particle charge (c) is equal to molA particle charge
        # offset (c_offsets) is equal to -(molA particle charge)
        if i in htf._atom_classes["unique_old_atoms"]:
            idx = htf._hybrid_to_old_map[i]
            np.testing.assert_allclose(c, benzene_rand_chg[idx])
            np.testing.assert_allclose(c_offsets[i], -benzene_rand_chg[idx])
        # particle charge (c) is equal to 0
        # offset (c_offsets) is equal to molB particle charge
        elif i in htf._atom_classes["unique_new_atoms"]:
            idx = htf._hybrid_to_new_map[i]
            np.testing.assert_allclose(c, 0 * unit.elementary_charge)
            np.testing.assert_allclose(c_offsets[i], toluene_rand_chg[idx])
        # particle charge (c) is equal to molA particle charge
        # offset (c_offsets) is equal to difference between molB and molA
        elif i in htf._atom_classes["core_atoms"]:
            old_i = htf._hybrid_to_old_map[i]
            new_i = htf._hybrid_to_new_map[i]
            c_exp = toluene_rand_chg[new_i] - benzene_rand_chg[old_i]
            np.testing.assert_allclose(c, benzene_rand_chg[old_i])
            np.testing.assert_allclose(c_offsets[i], c_exp)


def test_virtual_sites_no_reassign(
    benzene_system, toluene_system, benzene_to_toluene_mapping, solv_settings, tmp_path
):
    """
    Because of some as-of-yet not fully identified issue, not reassigning
    velocities will cause systems to NaN.
    See https://github.com/choderalab/openmmtools/issues/695
    """
    solv_settings.forcefield_settings.forcefields = [
        "amber/ff14SB.xml",  # ff14SB protein force field
        "amber/tip4pew_standard.xml",  # FF we are testing with the fun VS
        "amber/phosaa10.xml",  # Handles THE TPO
    ]
    solv_settings.solvation_settings.solvent_padding = 1.0 * unit.nanometer
    solv_settings.forcefield_settings.nonbonded_cutoff = 0.9 * unit.nanometer
    solv_settings.solvation_settings.solvent_model = "tip4pew"
    solv_settings.integrator_settings.reassign_velocities = False

    protocol = openmm_rfe.RelativeHybridTopologyProtocol(
        settings=solv_settings,
    )
    dag = protocol.create(
        stateA=benzene_system,
        stateB=toluene_system,
        mapping=benzene_to_toluene_mapping,
    )
    dag_setup_unit = _get_units(dag.protocol_units, HybridTopologySetupUnit)[0]
    dag_sim_unit = _get_units(dag.protocol_units, HybridTopologyMultiStateSimulationUnit)[0]

    # Manually run the units
    setup_results = dag_setup_unit.run(
        dry=True, scratch_basepath=tmp_path, shared_basepath=tmp_path
    )
    errmsg = "Simulations with virtual sites without velocity"
    with pytest.raises(ValueError, match=errmsg):
        _ = dag_sim_unit.run(
            system=setup_results["hybrid_system"],
            positions=setup_results["hybrid_positions"],
            selection_indices=setup_results["selection_indices"],
            dry=True,
            scratch_basepath=tmp_path,
            shared_basepath=tmp_path,
        )


def test_setup_dodecahdron_ligand_box(
    benzene_system, toluene_system, benzene_to_toluene_mapping, solv_settings, tmp_path
):
    """
    Test that a hybrid system with a dodechadron is built properly.
    """
    solv_settings.solvation_settings.solvent_padding = 1.5 * unit.nanometer
    solv_settings.solvation_settings.box_shape = "dodecahedron"
    protocol = openmm_rfe.RelativeHybridTopologyProtocol(settings=solv_settings)

    dag = protocol.create(
        stateA=benzene_system,
        stateB=toluene_system,
        mapping=benzene_to_toluene_mapping,
    )
    dag_setup_unit = _get_units(dag.protocol_units, HybridTopologySetupUnit)[0]

    hs = dag_setup_unit.run(dry=True, scratch_basepath=tmp_path, shared_basepath=tmp_path)[
        "hybrid_system"
    ]

    vectors = hs.getDefaultPeriodicBoxVectors()

    width = float(from_openmm(vectors)[0][0].to("nanometer").m)
    # dodecahedron has the following shape:
    # [width, 0, 0], [0, width, 0], [0.5, 0.5, 0.5 * sqrt(2)] * width

    expected_vectors = [
        [width, 0, 0],
        [0, width, 0],
        [0.5 * width, 0.5 * width, 0.5 * sqrt(2) * width],
    ] * unit.nanometer
    assert_allclose(expected_vectors, from_openmm(vectors))


@pytest.mark.slow
@pytest.mark.parametrize("method", ["repex", "sams", "independent"])
def test_dry_run_complex(
    benzene_complex_system,
    toluene_complex_system,
    benzene_to_toluene_mapping,
    method,
    solv_settings,
    tmp_path,
):
    # this will be very time consuming
    solv_settings.simulation_settings.sampler_method = method
    solv_settings.output_settings.output_indices = "protein or resname  LIG"

    protocol = openmm_rfe.RelativeHybridTopologyProtocol(
        settings=solv_settings,
    )
    dag = protocol.create(
        stateA=benzene_complex_system,
        stateB=toluene_complex_system,
        mapping=benzene_to_toluene_mapping,
    )
    dag_setup_unit = _get_units(dag.protocol_units, HybridTopologySetupUnit)[0]
    dag_sim_unit = _get_units(dag.protocol_units, HybridTopologyMultiStateSimulationUnit)[0]

    setup_results = dag_setup_unit.run(
        dry=True, scratch_basepath=tmp_path, shared_basepath=tmp_path
    )
    sim_results = dag_sim_unit.run(
        system=setup_results["hybrid_system"],
        positions=setup_results["hybrid_positions"],
        selection_indices=setup_results["selection_indices"],
        dry=True,
        scratch_basepath=tmp_path,
        shared_basepath=tmp_path,
    )
    sampler = sim_results["sampler"]
    assert isinstance(sampler, MultiStateSampler)
    assert sampler.is_periodic
    assert isinstance(sampler._thermodynamic_states[0].barostat, MonteCarloBarostat)
    assert sampler._thermodynamic_states[1].pressure == 1 * omm_unit.bar

    # Check we have the right number of atoms in the PDB
    pdb = mdt.load_pdb(tmp_path / "hybrid_system.pdb")
    assert pdb.n_atoms == 2629


@pytest.mark.slow
def test_dry_run_membrane_complex(
    a2a_protein_membrane_component,
    a2a_ligands,
    tmpdir,
):
    # TODO check if we can remove the slow mark once the HTF speed up is merged
    ligA = next(c for c in a2a_ligands if c.name == "4g")
    ligB = next(c for c in a2a_ligands if c.name == "4h")

    mapping = openfe.LigandAtomMapping(
        componentA=ligA,
        componentB=ligB,
        componentA_to_componentB={i: i for i in range(36)},
    )

    settings = openmm_rfe.RelativeHybridTopologyProtocol.default_settings()
    settings.protocol_repeats = 1
    settings.engine_settings.compute_platform = "cpu"
    settings.output_settings.output_indices = "all"

    systemA = openfe.ChemicalSystem(
        {"ligand": mapping.componentA, "protein": a2a_protein_membrane_component},
        name=f"{mapping.componentA.name}_{a2a_protein_membrane_component.name}",
    )
    systemB = openfe.ChemicalSystem(
        {"ligand": mapping.componentB, "protein": a2a_protein_membrane_component},
        name=f"{mapping.componentB.name}_{a2a_protein_membrane_component.name}",
    )

    adaptive_settings = openmm_rfe.RelativeHybridTopologyProtocol._adaptive_settings(
        stateA=systemA, stateB=systemB, mapping=mapping, initial_settings=settings
    )
    protocol = openmm_rfe.RelativeHybridTopologyProtocol(
        settings=adaptive_settings,
    )
    dag = protocol.create(
        stateA=systemA,
        stateB=systemB,
        mapping=mapping,
    )
    dag_setup_unit = _get_units(dag.protocol_units, HybridTopologySetupUnit)[0]
    dag_sim_unit = _get_units(dag.protocol_units, HybridTopologyMultiStateSimulationUnit)[0]

    with tmpdir.as_cwd():
        setup_results = dag_setup_unit.run(dry=True)
        input_box = a2a_protein_membrane_component.box_vectors
        system_box = from_openmm(setup_results["hybrid_system"].getDefaultPeriodicBoxVectors())
        assert_allclose(system_box, input_box, atol=1e-5)
        sim_results = dag_sim_unit.run(
            system=setup_results["hybrid_system"],
            positions=setup_results["hybrid_positions"],
            selection_indices=setup_results["selection_indices"],
            dry=True,
        )
        sampler = sim_results["sampler"]

        assert isinstance(sampler, MultiStateSampler)
        assert sampler.is_periodic
        assert isinstance(sampler._thermodynamic_states[0].barostat, MonteCarloMembraneBarostat)
        assert sampler._thermodynamic_states[1].pressure == 1 * omm_unit.bar

        # Check we have the right number of atoms in the PDB
        pdb = mdt.load_pdb("hybrid_system.pdb")
        # 39391 protein + membrane + water atoms
        # 36 ligand atoms
        assert pdb.n_atoms == 39427
        box = sampler._thermodynamic_states[0].system.getDefaultPeriodicBoxVectors()
        vectors = from_openmm(box)  # convert to a Quantity array

        # Extract box lengths in nanometers
        width_x, width_y, width_z = [v[i].to("nanometer").m for i, v in enumerate(vectors)]

        # Expected orthogonal box (axis-aligned)
        expected_vectors = (
            np.array(
                [
                    [width_x, 0, 0],
                    [0, width_y, 0],
                    [0, 0, width_z],
                ]
            )
            * unit.nanometer
        )

        assert_allclose(
            vectors, expected_vectors, atol=1e-5, err_msg=f"Box is not orthogonal:\n{vectors}"
        )


def test_validate_charge_difference_membrane_system(
    a2a_protein_membrane_component,
    benzene_to_aniline_mapping,
):
    settings = openmm_rfe.RelativeHybridTopologyProtocol.default_settings()

    protocol = openmm_rfe.RelativeHybridTopologyProtocol(settings=settings)
    protocol._validate_charge_difference(
        mapping=benzene_to_aniline_mapping,
        nonbonded_method=settings.forcefield_settings.nonbonded_method,
        explicit_charge_correction=True,
        solvent_component=a2a_protein_membrane_component,
    )


def test_lambda_schedule_default():
    lambdas = openmm_rfe._rfe_utils.lambdaprotocol.LambdaProtocol(functions="default")
    assert len(lambdas.lambda_schedule) == 10


@pytest.mark.parametrize("windows", [11, 6, 9000])
def test_lambda_schedule(windows):
    lambdas = openmm_rfe._rfe_utils.lambdaprotocol.LambdaProtocol(
        functions="default", windows=windows
    )
    assert len(lambdas.lambda_schedule) == windows


@pytest.mark.parametrize("windows", [4, 10, 11, 12, 13, 16])
def test_lambda_functions_charge_conserving_shared_electrostatics(windows):
    lambdas = openmm_rfe._rfe_utils.lambdaprotocol.LambdaProtocol(
        functions="charge-conserving", windows=windows
    )
    for lam in np.linspace(0.0, 1.0, 101):
        core = lambdas.functions["lambda_electrostatics_core"](lam)
        assert lambdas.functions["lambda_electrostatics_insert"](lam) == core
        assert lambdas.functions["lambda_electrostatics_delete"](lam) == core


@pytest.mark.parametrize(
    "windows, expected_steps",
    [
        (4, (1, 1, 1)),
        (10, (3, 3, 3)),
        (11, (3, 4, 3)),
        (12, (4, 3, 4)),
        (13, (4, 4, 4)),
        (16, (5, 5, 5)),
    ],
)
def test_lambda_functions_charge_conserving_stage_steps(windows, expected_steps):
    lambdas = openmm_rfe._rfe_utils.lambdaprotocol.LambdaProtocol(
        functions="charge-conserving", windows=windows
    )

    def changing_intervals(name):
        values = [lambdas.functions[name](lam) for lam in lambdas.lambda_schedule]
        return int(np.count_nonzero(np.diff(values)))

    steps = tuple(
        changing_intervals(name)
        for name in (
            "lambda_sterics_insert",
            "lambda_electrostatics_core",
            "lambda_sterics_delete",
        )
    )
    assert steps == expected_steps
    # each window changes exactly one stage: no overlap between stages
    assert sum(steps) == windows - 1


def test_lambda_functions_charge_conserving_twelve_windows():
    lambdas = openmm_rfe._rfe_utils.lambdaprotocol.LambdaProtocol(
        functions="charge-conserving", windows=12
    )
    values = {
        name: [lambdas.functions[name](lam) for lam in lambdas.lambda_schedule]
        for name in (
            "lambda_sterics_insert",
            "lambda_electrostatics_core",
            "lambda_sterics_delete",
            "lambda_sterics_core",
        )
    }
    expected = {
        "lambda_sterics_insert": [0, 0.25, 0.5, 0.75, 1, 1, 1, 1, 1, 1, 1, 1],
        "lambda_electrostatics_core": [0, 0, 0, 0, 0, 1 / 3, 2 / 3, 1, 1, 1, 1, 1],
        "lambda_sterics_delete": [0, 0, 0, 0, 0, 0, 0, 0, 0.25, 0.5, 0.75, 1],
        "lambda_sterics_core": [0, 0.125, 0.25, 0.375, 0.5, 0.5, 0.5, 0.5, 0.625, 0.75, 0.875, 1],
    }
    for name, expected_values in expected.items():
        assert values[name] == pytest.approx(expected_values)


@pytest.mark.parametrize("windows", [10, 12, 13])
def test_lambda_functions_charge_conserving_core_and_valence(windows):
    functions = openmm_rfe._rfe_utils.lambdaprotocol.LambdaProtocol(
        functions="charge-conserving", windows=windows
    ).functions
    for lam in np.linspace(0.0, 1.0, 101):
        expected = 0.5 * (
            functions["lambda_sterics_insert"](lam) + functions["lambda_sterics_delete"](lam)
        )
        for name in ("lambda_sterics_core", "lambda_bonds", "lambda_angles", "lambda_torsions"):
            assert functions[name](lam) == pytest.approx(expected)


@pytest.mark.parametrize("windows", [2, 3])
def test_lambda_functions_charge_conserving_too_few_windows(windows):
    with pytest.raises(ValueError, match="need at least 4 windows"):
        openmm_rfe._rfe_utils.lambdaprotocol.LambdaProtocol(
            functions="charge-conserving", windows=windows
        )


def test_setup_ligand_overlap_warning(
    benzene_vacuum_system, toluene_vacuum_system, benzene_to_toluene_mapping, vac_settings, tmp_path
):
    protocol = openmm_rfe.RelativeHybridTopologyProtocol(
        settings=vac_settings,
    )

    # update atom positions
    sysA = benzene_vacuum_system
    rdmol = benzene_vacuum_system["ligand"].to_rdkit()
    conf = rdmol.GetConformer()

    for atm in range(rdmol.GetNumAtoms()):
        x, y, z = conf.GetAtomPosition(atm)
        conf.SetAtomPosition(atm, Point3D(x + 3, y, z))

    new_ligand = openfe.SmallMoleculeComponent.from_rdkit(
        rdmol, name=benzene_vacuum_system["ligand"].name
    )
    components = dict(benzene_vacuum_system.components)
    components["ligand"] = new_ligand
    sysA = openfe.ChemicalSystem(components)

    mapping = benzene_to_toluene_mapping.copy_with_replacements(componentA=new_ligand)

    # Specifically check that the first pair throws a warning
    with pytest.warns(UserWarning, match="0 : 4 deviates"):
        dag = protocol.create(
            stateA=sysA,
            stateB=toluene_vacuum_system,
            mapping=mapping,
        )
        dag_setup_unit = [
            pu for pu in dag.protocol_units if isinstance(pu, HybridTopologySetupUnit)
        ][0]

        dag_setup_unit.run(dry=True, scratch_basepath=tmp_path, shared_basepath=tmp_path)


@pytest.fixture
def solvent_protocol_dag(benzene_system, toluene_system, benzene_to_toluene_mapping):
    settings = openmm_rfe.RelativeHybridTopologyProtocol.default_settings()
    protocol = openmm_rfe.RelativeHybridTopologyProtocol(
        settings=settings,
    )
    return protocol.create(
        stateA=benzene_system,
        stateB=toluene_system,
        mapping=benzene_to_toluene_mapping,
    )


@pytest.fixture()
def unit_mock_patcher():
    with (
        mock.patch(
            "openfe.protocols.openmm_rfe.hybridtop_units.HybridTopologySetupUnit.run",
            return_value={
                "system": Path("system.xml.bz2"),
                "positions": Path("positions.npy"),
                "pdb_structure": Path("hybrid_system.pdb"),
                "selection_indices": np.zeros(100),
                "alchemical_resnames": ["LIG"],
                "gufe_version": gufe.__version__,
                "openfe_version": openfe.__version__,
                "openmm_version": openmm.__version__,
            },
        ),
        mock.patch(
            "openfe.protocols.openmm_rfe.hybridtop_units.np.load",
            return_value=np.zeros(100),
        ),
        mock.patch(
            "openfe.protocols.openmm_rfe.hybridtop_units.deserialize",
            return_value={
                "item": "foo",
            },
        ),
        mock.patch(
            "openfe.protocols.openmm_rfe.hybridtop_units.HybridTopologyMultiStateSimulationUnit.run",
            return_value={
                "nc": Path("file.nc"),
                "checkpoint": Path("chk.chk"),
            },
        ),
        mock.patch(
            "openfe.protocols.openmm_rfe.hybridtop_units.HybridTopologyMultiStateAnalysisUnit.run",
            return_value={
                "foo": "bar",
            },
        ),
    ):
        yield


def test_unit_tagging(solvent_protocol_dag, unit_mock_patcher, tmp_path):
    # test that executing the Units includes correct generation and repeat info
    dag_units = solvent_protocol_dag.protocol_units

    setup_results = {}
    sim_results = {}
    analysis_results = {}

    setup_units = _get_units(dag_units, HybridTopologySetupUnit)
    sim_units = _get_units(dag_units, HybridTopologyMultiStateSimulationUnit)
    analysis_units = _get_units(dag_units, HybridTopologyMultiStateAnalysisUnit)

    for u in setup_units:
        rid = u.inputs["repeat_id"]
        setup_results[rid] = u.execute(context=gufe.Context(tmp_path, tmp_path))

    for u in sim_units:
        rid = u.inputs["repeat_id"]
        sim_results[rid] = u.execute(
            context=gufe.Context(tmp_path, tmp_path), setup_results=setup_results[rid]
        )

    for u in analysis_units:
        rid = u.inputs["repeat_id"]
        analysis_results[rid] = u.execute(
            context=gufe.Context(tmp_path, tmp_path),
            setup_results=setup_results[rid],
            simulation_results=sim_results[rid],
        )

    for results in [setup_results, sim_results, analysis_results]:
        for ret in results.values():
            assert isinstance(ret, gufe.ProtocolUnitResult)
            assert ret.outputs["generation"] == 0

    # repeats are random ints, so check we got 3 individual numbers
    assert len(setup_results) == len(sim_results) == len(analysis_results) == 3


def test_gather(solvent_protocol_dag, unit_mock_patcher, tmp_path):
    # check .gather behaves as expected
    dagres = gufe.protocols.execute_DAG(
        solvent_protocol_dag,
        shared_basedir=tmp_path,
        scratch_basedir=tmp_path,
        keep_shared=True,
    )

    prot = openmm_rfe.RelativeHybridTopologyProtocol(
        settings=openmm_rfe.RelativeHybridTopologyProtocol.default_settings()
    )

    res = prot.gather([dagres])

    assert isinstance(res, openmm_rfe.RelativeHybridTopologyProtocolResult)


class TestConstraintRemoval:
    @staticmethod
    def make_systems(
        ligA: openfe.SmallMoleculeComponent,
        ligB: openfe.SmallMoleculeComponent,
        constraints,
    ):
        """Make vacuum system for each, return Topology and System for each"""
        omm_forcefield_A = app.ForceField("tip3p.xml")
        smirnoff_A = SMIRNOFFTemplateGenerator(
            forcefield="openff-2.0.0.offxml",
            molecules=[ligA.to_openff()],
        )
        omm_forcefield_A.registerTemplateGenerator(smirnoff_A.generator)

        omm_forcefield_B = app.ForceField("tip3p.xml")
        smirnoff_B = SMIRNOFFTemplateGenerator(
            forcefield="openff-2.0.0.offxml",
            molecules=[ligB.to_openff()],
        )
        omm_forcefield_B.registerTemplateGenerator(smirnoff_B.generator)

        stateA_modeller = app.Modeller(
            ligA.to_openff().to_topology().to_openmm(),
            ensure_quantity(ligA.to_openff().conformers[0], "openmm"),
        )
        stateA_topology = stateA_modeller.getTopology()
        stateA_system = omm_forcefield_A.createSystem(
            stateA_topology,
            nonbondedMethod=app.CutoffNonPeriodic,
            nonbondedCutoff=ensure_quantity(1.1 * unit.nm, "openmm"),
            constraints=constraints,
            rigidWater=True,
            hydrogenMass=None,
            removeCMMotion=True,
        )

        stateB_topology, _ = openmm_rfe._rfe_utils.topologyhelpers.combined_topology(
            stateA_topology,
            ligB.to_openff().to_topology().to_openmm(),
            exclude_resids=np.array([r.index for r in list(stateA_topology.residues())]),
        )
        # since we're doing a swap of the only molecule, this is equivalent:
        # stateB_topology = app.Modeller(
        #    sysB['ligand'].to_openff().to_topology().to_openmm(),
        #    ensure_quantity(sysB['ligand'].to_openff().conformers[0], 'openmm')
        # )

        stateB_system = omm_forcefield_B.createSystem(
            stateB_topology,
            nonbondedMethod=app.CutoffNonPeriodic,
            nonbondedCutoff=ensure_quantity(1.1 * unit.nm, "openmm"),
            constraints=constraints,
            rigidWater=True,
            hydrogenMass=None,
            removeCMMotion=True,
        )

        return stateA_topology, stateA_system, stateB_topology, stateB_system

    @pytest.mark.parametrize("reverse", [False, True])
    def test_remove_constraints_lengthchange(self, benzene_modifications, reverse):
        # check that mappings are correctly corrected to avoid changes in
        # constraint length
        # use a phenol->toluene transform to test
        ligA = benzene_modifications["phenol"]
        ligB = benzene_modifications["toluene"]

        mapping = {
            0: 4, 1: 5, 2: 6, 3: 7, 4: 8, 5: 9, 6: 10,
            7: 11, 8: 12, 9: 13, 10: 1, 11: 14, 12: 2,
        }  # fmt: skip

        expected = 10  # this should get removed from mapping

        if reverse:
            ligA, ligB = ligB, ligA
            expected = mapping[expected]
            mapping = {v: k for k, v in mapping.items()}

        mapping = setup.LigandAtomMapping(
            componentA=ligA,
            componentB=ligB,
            # this is default lomap
            # importantly the H in -OH maps to one of the -CH3
            # this constraint will change length
            componentA_to_componentB=mapping,
        )

        stateA_topology, stateA_system, stateB_topology, stateB_system = self.make_systems(
            ligA, ligB, constraints=app.HBonds
        )

        # this normally requires global indices, however as ligandA/B is only thing
        # in system, this mapping is still correct
        ret = openmm_rfe._rfe_utils.topologyhelpers._remove_constraints(
            mapping.componentA_to_componentB,
            stateA_system,
            stateA_topology,
            stateB_system,
            stateB_topology,
        )

        # all of this just to check that an entry was removed from the mapping
        # the removed constraint
        assert expected not in ret
        # but only one constraint should be removed
        assert len(ret) == len(mapping.componentA_to_componentB) - 1

    @pytest.mark.parametrize("reverse", [False, True])
    def test_constraint_to_harmonic(self, benzene_modifications, reverse):
        ligA = benzene_modifications["benzene"]
        ligB = benzene_modifications["toluene"]
        expected = 10
        mapping = {
            0: 4, 1: 5, 2: 6, 3: 7, 4: 8, 5: 9,
            6: 10, 7: 11, 8: 12, 9: 13, 10: 2, 11: 14
        }  # fmt: skip
        if reverse:
            ligA, ligB = ligB, ligA
            expected = mapping[expected]
            mapping = {v: k for k, v in mapping.items()}

        # this maps a -H to a -C, so the constraint on -H turns into a C-C bond
        # H constraint is A(4, 10) and C-C is B(8, 2)
        mapping = setup.LigandAtomMapping(
            componentA=ligA, componentB=ligB, componentA_to_componentB=mapping
        )

        stateA_topology, stateA_system, stateB_topology, stateB_system = self.make_systems(
            ligA, ligB, constraints=app.HBonds
        )

        ret = openmm_rfe._rfe_utils.topologyhelpers._remove_constraints(
            mapping.componentA_to_componentB,
            stateA_system,
            stateA_topology,
            stateB_system,
            stateB_topology,
        )

        assert expected not in ret
        assert len(ret) == len(mapping.componentA_to_componentB) - 1

    @pytest.mark.parametrize("reverse", [False, True])
    def test_constraint_to_harmonic_nitrile(self, benzene_modifications, reverse):
        # same as previous test, but ligands are swapped
        # this follows a slightly different code path
        ligA = benzene_modifications["toluene"]
        ligB = benzene_modifications["benzonitrile"]

        if reverse:
            ligA, ligB = ligB, ligA

        mapping = {
            0: 0, 2: 1, 4: 2, 5: 3, 6: 4, 7: 5, 8: 6, 9: 7, 10: 8,
            11: 9, 12: 10, 13: 11, 14: 12,
        }  # fmt: skip
        if reverse:
            mapping = {v: k for k, v in mapping.items()}
        mapping = setup.LigandAtomMapping(
            componentA=ligA,
            componentB=ligB,
            componentA_to_componentB=mapping,
        )

        stateA_topology, stateA_system, stateB_topology, stateB_system = self.make_systems(
            ligA, ligB, constraints=app.HBonds
        )

        ret = openmm_rfe._rfe_utils.topologyhelpers._remove_constraints(
            mapping.componentA_to_componentB,
            stateA_system,
            stateA_topology,
            stateB_system,
            stateB_topology,
        )

        assert 0 not in ret
        assert len(ret) == len(mapping.componentA_to_componentB) - 1

    @pytest.mark.parametrize("reverse", [False, True])
    def test_non_H_constraint_fail(self, benzene_modifications, reverse):
        # here we specify app.AllBonds constraints
        # in this transform, the C-C[#N] to C-C[=O] constraint changes length
        # indices A(8, 2) to B(6, 1)
        # there's no Hydrogen involved so we can't trivially figure out the
        # best atom to remove from mapping
        # (but it would be 2 [& 1] in this case..)
        ligA = benzene_modifications["toluene"]
        ligB = benzene_modifications["benzonitrile"]

        mapping = {
            0: 0, 2: 1, 4: 2, 5: 3, 6: 4, 7: 5, 8: 6, 9: 7, 10: 8,
            11: 9, 12: 10, 13: 11, 14: 12,
        }  # fmt: skip

        if reverse:
            ligA, ligB = ligB, ligA
            mapping = {v: k for k, v in mapping.items()}

        mapping = setup.LigandAtomMapping(
            componentA=ligA,
            componentB=ligB,
            componentA_to_componentB=mapping,
        )

        stateA_topology, stateA_system, stateB_topology, stateB_system = self.make_systems(
            ligA, ligB, constraints=app.AllBonds
        )

        with pytest.raises(ValueError, match="resolve constraint") as e:
            _ = openmm_rfe._rfe_utils.topologyhelpers._remove_constraints(
                mapping.componentA_to_componentB,
                stateA_system,
                stateA_topology,
                stateB_system,
                stateB_topology,
            )
        if not reverse:
            assert "A: 2-8 B: 1-6" in str(e)
        else:
            assert "A: 1-6 B: 2-8" in str(e)

    def test_double_constraint_fail(self):
        # make sure catch cases where a H is involved with two different unique constraints in the end states
        # see <https://github.com/OpenFreeEnergy/openfe/issues/1093>
        with resources.as_file(resources.files("openfe.tests.data.openmm_rfe")) as d:
            fn1 = str(d / "malt1_shapefit_Pfizer-01-01.sdf")
            fn2 = str(d / "malt1_shapefit_1832577-09-9.sdf")

        lig1 = openfe.SmallMoleculeComponent.from_sdf_file(fn1)
        lig2 = openfe.SmallMoleculeComponent.from_sdf_file(fn2)

        # mapping taken from issue
        mapping = setup.LigandAtomMapping(
            componentA=lig1,
            componentB=lig2,
            componentA_to_componentB={
                26: 28, 27: 30, 28: 29, 29: 31, 30: 27, 31: 32, 32: 38, 34: 13, 39: 40, 40: 41, 0: 0, 1: 2, 2: 1, 3: 3,
                4: 6, 5: 4, 6: 5, 7: 7, 8: 8, 9: 9, 10: 10, 11: 11, 12: 23, 14: 14, 15: 15, 16: 16, 17: 17, 18: 18, 19: 19, 20: 20, 21: 21, 22: 22,
            }
        )  # fmt: skip

        stateA_topology, stateA_system, stateB_topology, stateB_system = self.make_systems(
            lig1, lig2, constraints=app.HBonds
        )

        with pytest.raises(ValueError, match="Atom 34 was involved in 2 unique constraints"):
            _ = openmm_rfe._rfe_utils.topologyhelpers._remove_constraints(
                mapping.componentA_to_componentB,
                stateA_system,
                stateA_topology,
                stateB_system,
                stateB_topology,
            )


@pytest.fixture(scope="session")
def tyk2_xml(tmp_path_factory):
    with resources.as_file(resources.files("openfe.tests.data.openmm_rfe")) as d:
        fn1 = str(d / "ligand_23.sdf")
        fn2 = str(d / "ligand_55.sdf")
    lig23 = openfe.SmallMoleculeComponent.from_sdf_file(fn1)
    lig55 = openfe.SmallMoleculeComponent.from_sdf_file(fn2)

    mapping = setup.LigandAtomMapping(
        componentA=lig23,
        componentB=lig55,
        # perses mapper output
        componentA_to_componentB={
            0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6,
            7: 7, 8: 8, 9: 9, 10: 10, 11: 11, 12: 12,
            13: 13, 14: 14, 15: 15, 16: 16, 17: 17,
            18: 18, 23: 19, 26: 20, 27: 21, 28: 22,
            29: 23, 30: 24, 31: 25, 32: 26, 33: 27,
        }
    )  # fmt: skip

    vac_settings = openmm_rfe.RelativeHybridTopologyProtocol.default_settings()
    vac_settings.forcefield_settings.nonbonded_method = "nocutoff"
    vac_settings.engine_settings.compute_platform = None
    vac_settings.forcefield_settings.small_molecule_forcefield = "openff-2.0.0"
    vac_settings.forcefield_settings.hydrogen_mass = 3.0
    vac_settings.protocol_repeats = 1

    protocol = openmm_rfe.RelativeHybridTopologyProtocol(vac_settings)

    dag = protocol.create(
        stateA=openfe.ChemicalSystem({"ligand": lig23}),
        stateB=openfe.ChemicalSystem({"ligand": lig55}),
        mapping=mapping,
    )
    dag_setup_unit = _get_units(dag.protocol_units, HybridTopologySetupUnit)[0]

    tmp = tmp_path_factory.mktemp("xml_reg")

    setup_results = dag_setup_unit.run(dry=True, shared_basepath=tmp)

    system = setup_results["hybrid_system"]

    return ET.fromstring(XmlSerializer.serialize(system))


@pytest.fixture(scope="session")
def tyk2_reference_xml():
    with resources.as_file(resources.files("openfe.tests.data.openmm_rfe")) as d:
        f = d / "reference.xml"
        with open(f, "r") as i:
            xmldata = i.read()
    return ET.fromstring(xmldata)


@pytest.mark.slow
class TestTyk2XmlRegression:
    """Generates Hybrid system XML and performs regression test"""

    @staticmethod
    def test_particles(tyk2_xml, tyk2_reference_xml):
        # < Particle mass = "10.018727" / >
        particles = tyk2_xml.find("Particles")
        assert particles

        ref_particles = tyk2_reference_xml.find("Particles")

        for a, b in zip(particles, ref_particles):
            assert float(a.get("mass")) == pytest.approx(float(b.get("mass")))

    @staticmethod
    def test_constraints(tyk2_xml, tyk2_reference_xml):
        # <Constraint d=".1085358495916" p1="12" p2="31"/>
        constraints = tyk2_xml.find("Constraints")
        assert constraints

        ref_constraints = tyk2_reference_xml.find("Constraints")
        for a, b in zip(constraints, ref_constraints):
            assert a.get("p1") == b.get("p1")
            assert a.get("p2") == b.get("p2")
            assert float(a.get("d")) == pytest.approx(float(b.get("d")))


class TestProtocolResult:
    @pytest.fixture()
    def protocolresult(self, rfe_transformation_json):
        d = json.loads(rfe_transformation_json, cls=gufe.tokenization.JSON_HANDLER.decoder)

        pr = openfe.ProtocolResult.from_dict(d["protocol_result"])

        return pr

    def test_reload_protocol_result(self, rfe_transformation_json):
        d = json.loads(rfe_transformation_json, cls=gufe.tokenization.JSON_HANDLER.decoder)

        pr = openmm_rfe.RelativeHybridTopologyProtocolResult.from_dict(d["protocol_result"])

        assert pr

    def test_get_estimate(self, protocolresult):
        est = protocolresult.get_estimate()

        assert est
        assert est.m == pytest.approx(16.85, abs=0.3)
        assert isinstance(est, unit.Quantity)
        assert est.is_compatible_with(unit.kilojoule_per_mole)

    def test_get_uncertainty_single_result(self, protocolresult):
        """Make sure this is 0.0 and not nan when we have a single result"""
        res = protocolresult.to_dict()
        keys = list(res["data"].keys())
        for key in keys[1:]:
            res["data"].pop(key)
        single_pr = openfe.ProtocolResult.from_dict(res)
        est = single_pr.get_uncertainty()
        assert est.m == 0.0
        assert isinstance(est, unit.Quantity)
        assert est.is_compatible_with(unit.kilojoule_per_mole)

    def test_get_uncertainty(self, protocolresult):
        est = protocolresult.get_uncertainty()

        assert est
        assert est.m == pytest.approx(0.1, abs=0.2)
        assert isinstance(est, unit.Quantity)
        assert est.is_compatible_with(unit.kilojoule_per_mole)

    def test_get_individual(self, protocolresult):
        inds = protocolresult.get_individual_estimates()

        assert isinstance(inds, list)
        assert len(inds) == 3
        for e, u in inds:
            assert e.is_compatible_with(unit.kilojoule_per_mole)
            assert u.is_compatible_with(unit.kilojoule_per_mole)

    def test_get_forwards_etc(self, protocolresult):
        far = protocolresult.get_forward_and_reverse_energy_analysis()

        assert isinstance(far, list)
        far1 = far[0]
        assert isinstance(far1, dict)
        for k in ["fractions", "forward_DGs", "forward_dDGs", "reverse_DGs", "reverse_dDGs"]:
            assert k in far1

            if k == "fractions":
                assert isinstance(far1[k], np.ndarray)
            else:
                assert isinstance(far1[k], unit.Quantity)
                assert far1[k].is_compatible_with(unit.kilojoule_per_mole)

    def test_none_foward_reverse_energies(self, protocolresult):
        # get the first entry's results
        data = [i for i in protocolresult.data.values()][0][0]
        # set the forward and reverse analysis to None
        data.outputs["forward_and_reverse_energies"] = None

        # now call the getter and expect a user warning
        wmsg = "One or more ``None`` entries were found in"
        with pytest.warns(UserWarning, match=wmsg):
            protocolresult.get_forward_and_reverse_energy_analysis()

    def test_get_overlap_matrices(self, protocolresult):
        ovp = protocolresult.get_overlap_matrices()

        assert isinstance(ovp, list)
        assert len(ovp) == 3

        ovp1 = ovp[0]
        assert isinstance(ovp1["matrix"], np.ndarray)
        assert ovp1["matrix"].shape == (11, 11)

    def test_get_replica_transition_statistics(self, protocolresult):
        rpx = protocolresult.get_replica_transition_statistics()

        assert isinstance(rpx, list)
        assert len(rpx) == 3
        rpx1 = rpx[0]
        assert "eigenvalues" in rpx1
        assert "matrix" in rpx1
        assert rpx1["eigenvalues"].shape == (11,)
        assert rpx1["matrix"].shape == (11, 11)

    def test_equilibration_iterations(self, protocolresult):
        eq = protocolresult.equilibration_iterations()

        assert isinstance(eq, list)
        assert len(eq) == 3
        assert all(isinstance(v, float) for v in eq)

    def test_production_iterations(self, protocolresult):
        prod = protocolresult.production_iterations()

        assert isinstance(prod, list)
        assert len(prod) == 3
        assert all(isinstance(v, float) for v in prod)

    def test_filenotfound_replica_states(self, protocolresult):
        errmsg = "File could not be found"

        with pytest.raises(ValueError, match=errmsg):
            protocolresult.get_replica_states()


@pytest.fixture(scope="session")
def benzene_solvent_openmm_system(benzene_modifications):
    smc = benzene_modifications["benzene"]
    offmol = smc.to_openff()
    settings = openmm_rfe.RelativeHybridTopologyProtocol.default_settings()

    system_generator = system_creation.get_system_generator(
        forcefield_settings=settings.forcefield_settings,
        integrator_settings=settings.integrator_settings,
        thermo_settings=settings.thermo_settings,
        cache=None,
        has_solvent=True,
    )

    system_generator.create_system(
        offmol.to_topology().to_openmm(),
        molecules=[offmol],
    )

    modeller, _ = system_creation.get_omm_modeller(
        protein_comp=None,
        solvent_comp=openfe.SolventComponent(),
        small_mols={smc: offmol},
        omm_forcefield=system_generator.forcefield,
        solvent_settings=settings.solvation_settings,
    )

    topology = modeller.getTopology()
    positions = to_openmm(from_openmm(modeller.getPositions()))
    system = system_generator.create_system(topology, molecules=[offmol])

    return system, topology, positions, system_generator.forcefield


@pytest.fixture(scope="session")
def benzene_tip4p_solvent_openmm_system(benzene_modifications):
    smc = benzene_modifications["benzene"]
    offmol = smc.to_openff()
    settings = openmm_rfe.RelativeHybridTopologyProtocol.default_settings()
    settings.forcefield_settings.forcefields = [
        "amber/ff14SB.xml",
        "amber/tip4pew_standard.xml",
        "amber/phosaa10.xml",
    ]
    settings.solvation_settings.solvent_model = "tip4pew"

    system_generator = system_creation.get_system_generator(
        forcefield_settings=settings.forcefield_settings,
        integrator_settings=settings.integrator_settings,
        thermo_settings=settings.thermo_settings,
        cache=None,
        has_solvent=True,
    )

    system_generator.create_system(
        offmol.to_topology().to_openmm(),
        molecules=[offmol],
    )

    modeller, _ = system_creation.get_omm_modeller(
        protein_comp=None,
        solvent_comp=openfe.SolventComponent(),
        small_mols={smc: offmol},
        omm_forcefield=system_generator.forcefield,
        solvent_settings=settings.solvation_settings,
    )

    topology = modeller.getTopology()
    positions = to_openmm(from_openmm(modeller.getPositions()))
    system = system_generator.create_system(topology, molecules=[offmol])

    return system, topology, positions


@pytest.fixture
def benzene_self_system_mapping(benzene_solvent_openmm_system):
    """
    A fictitious mapping of benzene to benzene where there is no
    alchemical transformation (this technically doesn't work in practice
    because the RFE protocol expects an alchemical component).
    """
    system, topology, positions, forcefield = benzene_solvent_openmm_system

    res = [r for r in topology.residues()]
    benzene_res = [r for r in res if r.name == "UNK"][0]
    benzene_ids = [a.index for a in benzene_res.atoms()]
    env_ids = [a.index for a in topology.atoms() if a.index not in benzene_ids]
    all_ids = [a.index for a in topology.atoms()]

    system_mapping = {
        "new_to_old_atom_map": {i: i for i in all_ids},
        "old_to_new_atom_map": {i: i for i in all_ids},
        "new_to_old_core_atom_map": {i: i for i in benzene_ids},
        "old_to_new_core_atom_map": {i: i for i in benzene_ids},
        "old_to_new_env_atom_map": {i: i for i in env_ids},
        "new_to_old_env_atom_map": {i: i for i in env_ids},
        "old_mol_indices": benzene_ids,
        "new_mol_indices": benzene_ids,
    }

    return system_mapping


@pytest.mark.parametrize(
    "charge_difference,expected_charge",
    [
        (1, 1.0),  # positive charge difference -> Na+ fallback
        (-1, -1.0),  # negative charge difference -> Cl- fallback
    ],
)
def test_get_ion_parameters_fallback_to_forcefield(
    benzene_modifications,
    charge_difference,
    expected_charge,
    caplog,
):
    """
    Check that when no matching ion is found in the topology,
    parameters are obtained from the forcefield.
    """
    smc = benzene_modifications["benzene"]
    offmol = smc.to_openff()
    settings = openmm_rfe.RelativeHybridTopologyProtocol.default_settings()

    system_generator = system_creation.get_system_generator(
        forcefield_settings=settings.forcefield_settings,
        integrator_settings=settings.integrator_settings,
        thermo_settings=settings.thermo_settings,
        cache=None,
        has_solvent=True,
    )
    system_generator.create_system(
        offmol.to_topology().to_openmm(),
        molecules=[offmol],
    )

    modeller, _ = system_creation.get_omm_modeller(
        protein_comp=None,
        solvent_comp=openfe.SolventComponent(ion_concentration=0 * unit.molar),
        small_mols={smc: offmol},
        omm_forcefield=system_generator.forcefield,
        solvent_settings=settings.solvation_settings,
    )

    topology = modeller.getTopology()
    system = system_generator.create_system(topology, molecules=[offmol])

    with caplog.at_level(logging.WARNING):
        ion_charge, ion_sigma, ion_epsilon = topologyhelpers._get_ion_parameters(
            topology,
            system,
            charge_difference=charge_difference,
            forcefield=system_generator.forcefield,
        )

    assert "No monovalent ion" in caplog.text
    assert ion_charge.value_in_unit(omm_unit.elementary_charge) == pytest.approx(expected_charge)


def test_get_alchemical_waters_no_waters(
    benzene_solvent_openmm_system,
):
    system, topology, positions, forcefield = benzene_solvent_openmm_system

    errmsg = "There are no waters"

    with pytest.raises(ValueError, match=errmsg):
        topologyhelpers.get_alchemical_waters(
            topology, positions, charge_difference=1, distance_cutoff=3.0 * unit.nanometer
        )


def test_get_alchemical_waters_periodic_distance():
    """
    Make sure that the periodic distance is used when selecting alchemical waters
    """
    # create a fake topology with a ligand and a water molecule which is close to the ligand in periodic space
    top = app.Topology()
    chain = top.addChain()

    # make a single atom ligand
    ligand = top.addResidue("LIG", chain)
    top.addAtom("C", app.element.carbon, ligand)

    # add water with the correct residue and atom names
    water = top.addResidue("HOH", chain)
    top.addAtom("O", app.element.oxygen, water)
    top.addAtom("H1", app.element.hydrogen, water)
    top.addAtom("H2", app.element.hydrogen, water)

    top.setPeriodicBoxVectors(
        (
            Vec3(2, 0, 0) * omm_unit.nanometer,
            Vec3(0, 2, 0) * omm_unit.nanometer,
            Vec3(0, 0, 2) * omm_unit.nanometer,
        )
    )
    xyz = np.array(
        [
            [0.05, 0.00, 0.0],  # ligand
            # water oxygen, far away in absolute space, but close in periodic space
            [1.95, 0.00, 0.0],
            [1.96, 0.09, 0.0],
            [1.96, -0.09, 0.0],
        ]
    )

    with pytest.raises(ValueError, match="There are no waters"):
        _ = topologyhelpers.get_alchemical_waters(
            top, xyz * unit.nanometer, 1, 0.8 * unit.nanometer
        )


def test_handle_alchemwats_incorrect_count(
    benzene_solvent_openmm_system,
):
    """
    Check that an error is thrown when charge_difference != len(water_resids)
    """
    system, topology, positions, forcefield = benzene_solvent_openmm_system

    errmsg = "There should be as many alchemical water residues:"

    with pytest.raises(ValueError, match=errmsg):
        topologyhelpers.handle_alchemical_waters(
            water_resids=[1, 2, 3],
            topology=topology,
            system=system,
            system_mapping={},
            charge_difference=1,
            forcefield=forcefield,
        )


def test_handle_alchemwats_too_many_nbf(
    benzene_solvent_openmm_system,
):
    """
    Check that an error is thrown when there are multiple NonbondedForces
    """
    system, topology, positions, forcefield = benzene_solvent_openmm_system

    new_system = copy.deepcopy(system)
    new_system.addForce(NonbondedForce())

    errmsg = "Too many NonbondedForce forces"

    with pytest.raises(ValueError, match=errmsg):
        topologyhelpers.handle_alchemical_waters(
            water_resids=[1],
            topology=topology,
            system=new_system,
            system_mapping={},
            charge_difference=1,
            forcefield=forcefield,
        )


def test_handle_alchemwats_vsite_water(
    benzene_tip4p_solvent_openmm_system,
):
    """
    Check that an error is thrown when trying to use a 4 site
    water as an alchemical species
    """
    system, topology, positions = benzene_tip4p_solvent_openmm_system

    errmsg = "Non 3-site waters"

    with pytest.raises(ValueError, match=errmsg):
        topologyhelpers.handle_alchemical_waters(
            water_resids=[1],
            topology=topology,
            system=system,
            system_mapping={},
            charge_difference=1,
            forcefield=app.ForceField(),
        )


def test_handle_alchemwats_incorrect_atom(
    benzene_solvent_openmm_system,
    benzene_self_system_mapping,
):
    """
    Check that an error is thrown when charge_difference != len(water_resids)
    """
    system, topology, positions, forcefield = benzene_solvent_openmm_system

    # modify the charge of hydrogen atom 25
    new_system = copy.deepcopy(system)  # protect the session scoped object
    nbf = [i for i in new_system.getForces() if isinstance(i, NonbondedForce)][0]
    c, s, e = nbf.getParticleParameters(25)
    nbf.setParticleParameters(25, 1 * omm_unit.elementary_charge, s, e)

    errmsg = "modifying an atom that doesn't match"

    with pytest.raises(ValueError, match=errmsg):
        topologyhelpers.handle_alchemical_waters(
            water_resids=[5],
            topology=topology,
            system=new_system,
            system_mapping=benzene_self_system_mapping,
            charge_difference=1,
            forcefield=forcefield,
        )


@pytest.mark.parametrize(
    "charge_difference,expected_charge",
    [
        (1, 1.0),  # positive charge difference -> water becomes Na+
        (-1, -1.0),  # negative charge difference -> water becomes Cl-
    ],
)
def test_handle_alchemical_wats(
    benzene_solvent_openmm_system,
    benzene_self_system_mapping,
    charge_difference,
    expected_charge,
):
    system, topology, positions, forcefield = benzene_solvent_openmm_system
    system = copy.deepcopy(system)

    n_env = len(benzene_self_system_mapping["old_to_new_env_atom_map"])
    n_core = len(benzene_self_system_mapping["old_to_new_core_atom_map"])

    topologyhelpers.handle_alchemical_waters(
        water_resids=[5],
        topology=topology,
        system=system,
        system_mapping=benzene_self_system_mapping,
        charge_difference=charge_difference,
        forcefield=forcefield,
    )

    # check the mappings
    old_new_env = benzene_self_system_mapping["old_to_new_env_atom_map"]
    old_new_core = benzene_self_system_mapping["old_to_new_core_atom_map"]
    assert len(old_new_env) == n_env - 3
    assert old_new_env == benzene_self_system_mapping["new_to_old_env_atom_map"]
    assert len(old_new_core) == n_core + 3
    assert old_new_core == benzene_self_system_mapping["new_to_old_core_atom_map"]
    expected_old_new_core = {i: i for i in range(12)} | {24: 24, 25: 25, 26: 26}
    assert old_new_core == expected_old_new_core

    # check ion parameters were correctly applied
    nbf = [i for i in system.getForces() if isinstance(i, NonbondedForce)][0]
    i_chg, i_sig, i_eps = topologyhelpers._get_ion_parameters(
        topology,
        system,
        charge_difference=charge_difference,
        forcefield=forcefield,
    )

    charge, sigma, epsilon = nbf.getParticleParameters(24)
    assert charge.value_in_unit(omm_unit.elementary_charge) == pytest.approx(expected_charge)
    assert charge == i_chg
    assert sigma == i_sig
    assert epsilon == i_eps

    # check the hydrogen parameters
    for i in [25, 26]:
        charge, _, _ = nbf.getParticleParameters(i)
        assert charge == 0.0 * omm_unit.elementary_charge


def _assert_total_charge(system, atom_classes, chgA, chgB):
    nonbond = [f for f in system.getForces() if isinstance(f, NonbondedForce)]

    offsets = {}
    for i in range(nonbond[0].getNumParticleParameterOffsets()):
        offset = nonbond[0].getParticleParameterOffset(i)
        assert len(offset) == 5
        offsets[offset[1]] = ensure_quantity(offset[2], "openff")

    stateA_charges = np.zeros(system.getNumParticles())
    stateB_charges = np.zeros(system.getNumParticles())

    for i in range(system.getNumParticles()):
        # get the particle charge (c) and the chargeScale offset (c_offset)
        c, s, e = nonbond[0].getParticleParameters(i)
        c = ensure_quantity(c, "openff")

        # particle charge (c) is equal to molA particle charge
        # offset (c_offset) is equal to -(molA particle charge)
        if i in atom_classes["unique_old_atoms"]:
            stateA_charges[i] = c.m
        # particle charge (c) is equal to 0
        # offset (c_offset) is equal to molB particle charge
        elif i in atom_classes["unique_new_atoms"]:
            stateB_charges[i] = offsets[i].m
        # particle charge (c) is equal to molA particle charge
        # offset (c_offset) is equal to difference between molB and molA
        elif i in atom_classes["core_atoms"]:
            stateA_charges[i] = c.m
            stateB_charges[i] = c.m + offsets[i].m
        # an environment atom
        else:
            assert i in atom_classes["environment_atoms"]
            stateA_charges[i] = c.m
            stateB_charges[i] = c.m

    assert chgA == pytest.approx(np.sum(stateA_charges))
    assert chgB == pytest.approx(np.sum(stateB_charges))


def test_dry_run_alchemwater_solvent(benzene_to_benzoic_mapping, solv_settings, tmp_path):
    stateA_system = openfe.ChemicalSystem(
        {
            "ligand": benzene_to_benzoic_mapping.componentA,
            "solvent": openfe.SolventComponent(),
        }
    )
    stateB_system = openfe.ChemicalSystem(
        {
            "ligand": benzene_to_benzoic_mapping.componentB,
            "solvent": openfe.SolventComponent(),
        }
    )
    solv_settings.alchemical_settings.explicit_charge_correction = True
    protocol = openmm_rfe.RelativeHybridTopologyProtocol(
        settings=solv_settings,
    )

    # create DAG from protocol and take first (and only) work unit from within
    dag = protocol.create(
        stateA=stateA_system,
        stateB=stateB_system,
        mapping=benzene_to_benzoic_mapping,
    )

    dag_setup_unit = _get_units(dag.protocol_units, HybridTopologySetupUnit)[0]

    results = dag_setup_unit.run(dry=True, scratch_basepath=tmp_path, shared_basepath=tmp_path)
    htf = results["hybrid_factory"]
    _assert_total_charge(htf.hybrid_system, htf._atom_classes, 0, 0)

    assert len(htf._atom_classes["core_atoms"]) == 14
    assert len(htf._atom_classes["unique_new_atoms"]) == 3
    assert len(htf._atom_classes["unique_old_atoms"]) == 1

    # check the intended alchemical water residues were selected
    water_resids = set(results["alchemical_water_residue_indices"])
    htop = htf.hybrid_topology
    chosen_water = set(
        [
            htop.atom(i).residue.index
            for i in sorted(htf._atom_classes["core_atoms"])
            if htop.atom(i).residue.is_water
        ]
    )
    assert water_resids == chosen_water


@pytest.mark.slow
@pytest.mark.parametrize(
    "mapping_name,chgA,chgB,correction,core_atoms,new_uniq,old_uniq",
    [
        ["benzene_to_aniline_mapping", 0, 1, False, 11, 4, 1],
        ["aniline_to_benzene_mapping", 0, 0, True, 14, 1, 4],
        ["aniline_to_benzene_mapping", 0, -1, False, 11, 1, 4],
        ["benzene_to_benzoic_mapping", 0, 0, True, 14, 3, 1],
        ["benzene_to_benzoic_mapping", 0, -1, False, 11, 3, 1],
        ["benzoic_to_benzene_mapping", 0, 0, True, 14, 1, 3],
        ["benzoic_to_benzene_mapping", 0, 1, False, 11, 1, 3],
    ],
)
def test_setup_complex_alchemwater_totcharge(
    mapping_name,
    chgA,
    chgB,
    correction,
    core_atoms,
    new_uniq,
    old_uniq,
    tmp_path,
    request,
    T4_protein_component,
    solv_settings,
):
    mapping = request.getfixturevalue(mapping_name)
    solvent = openfe.SolventComponent()
    stateA_system = openfe.ChemicalSystem(
        {
            "ligand": mapping.componentA,
            "solvent": solvent,
            "protein": T4_protein_component,
        }
    )
    stateB_system = openfe.ChemicalSystem(
        {
            "ligand": mapping.componentB,
            "solvent": solvent,
            "protein": T4_protein_component,
        }
    )

    solv_settings.solvation_settings.solvent_padding = "0.9 nm"
    solv_settings.solvation_settings.box_shape = "dodecahedron"
    solv_settings.alchemical_settings.explicit_charge_correction = correction

    protocol = openmm_rfe.RelativeHybridTopologyProtocol(
        settings=solv_settings,
    )

    # create DAG from protocol and take first (and only) work unit from within
    dag = protocol.create(
        stateA=stateA_system,
        stateB=stateB_system,
        mapping=mapping,
    )
    dag_setup_unit = _get_units(dag.protocol_units, HybridTopologySetupUnit)[0]

    setup_results = dag_setup_unit.run(
        dry=True, scratch_basepath=tmp_path, shared_basepath=tmp_path
    )
    htf = setup_results["hybrid_factory"]
    _assert_total_charge(htf.hybrid_system, htf._atom_classes, chgA, chgB)

    assert len(htf._atom_classes["core_atoms"]) == core_atoms
    assert len(htf._atom_classes["unique_new_atoms"]) == new_uniq
    assert len(htf._atom_classes["unique_old_atoms"]) == old_uniq

    if correction:
        # check the intended alchemical water residues were selected
        water_resids = set(setup_results["alchemical_water_residue_indices"])
        htop = htf.hybrid_topology
        chosen_water = set(
            [
                htop.atom(i).residue.index
                for i in sorted(htf._atom_classes["core_atoms"])
                if htop.atom(i).residue.is_water
            ]
        )
        assert water_resids == chosen_water


def test_structural_analysis_error(tmp_path):
    ret = openmm_rfe.hybridtop_units.HybridTopologyMultiStateAnalysisUnit._structural_analysis(
        Path(tmp_path),
        Path(tmp_path),
        Path(tmp_path),
        True,
        ["LG1"],
    )

    assert "structural_analysis_error" in ret
    assert "structural_analysis" not in ret


@pytest.mark.parametrize(
    "positions_write_frequency,velocities_write_frequency",
    [
        [100 * unit.picosecond, None],
        [None, None],
        [None, 100 * unit.picosecond],
    ],
)
def test_dry_run_vacuum_write_frequency(
    benzene_vacuum_system,
    toluene_vacuum_system,
    benzene_to_toluene_mapping,
    positions_write_frequency,
    velocities_write_frequency,
    vac_settings,
    tmp_path,
):
    vac_settings.output_settings.positions_write_frequency = positions_write_frequency
    vac_settings.output_settings.velocities_write_frequency = velocities_write_frequency

    # set the time per iteration to 1 to get the expected outputs
    vac_settings.simulation_settings.time_per_iteration = 1 * unit.picosecond

    protocol = openmm_rfe.RelativeHybridTopologyProtocol(
        settings=vac_settings,
    )

    # create DAG from protocol and take first (and only) work unit from within
    dag = protocol.create(
        stateA=benzene_vacuum_system,
        stateB=toluene_vacuum_system,
        mapping=benzene_to_toluene_mapping,
    )
    dag_setup_unit = _get_units(dag.protocol_units, HybridTopologySetupUnit)[0]
    dag_sim_unit = _get_units(dag.protocol_units, HybridTopologyMultiStateSimulationUnit)[0]

    # Manually run the units
    setup_results = dag_setup_unit.run(
        dry=True, scratch_basepath=tmp_path, shared_basepath=tmp_path
    )

    sim_results = dag_sim_unit.run(
        system=setup_results["hybrid_system"],
        positions=setup_results["hybrid_positions"],
        selection_indices=setup_results["selection_indices"],
        dry=True,
        scratch_basepath=tmp_path,
        shared_basepath=tmp_path,
    )

    sampler = sim_results["sampler"]
    reporter = sampler._reporter
    if positions_write_frequency:
        assert reporter.position_interval == positions_write_frequency.m
    else:
        assert reporter.position_interval == 0
    if velocities_write_frequency:
        assert reporter.velocity_interval == velocities_write_frequency.m
    else:
        assert reporter.velocity_interval == 0


@pytest.fixture
def eg5_vac_inputs(eg5_ligands, eg5_cofactor):
    ligA, ligB = eg5_ligands[0], eg5_ligands[1]
    mapper = openfe.LomapAtomMapper()
    mapping = next(mapper.suggest_mappings(ligA, ligB))
    stateA = openfe.ChemicalSystem({"ligand": ligA, "cofactor": eg5_cofactor})
    stateB = openfe.ChemicalSystem({"ligand": ligB, "cofactor": eg5_cofactor})
    return stateA, stateB, mapping


def _run_setup_dry(stateA, stateB, mapping, settings, tmp_path):
    protocol = openmm_rfe.RelativeHybridTopologyProtocol(settings=settings)
    dag = protocol.create(stateA=stateA, stateB=stateB, mapping=mapping)
    setup_unit = _get_units(dag.protocol_units, HybridTopologySetupUnit)[0]
    return setup_unit.run(dry=True, scratch_basepath=tmp_path, shared_basepath=tmp_path)


def _named_smc(smc, resname):
    off = Molecule.from_rdkit(copy.deepcopy(smc.to_rdkit()))
    _set_offmol_metadata(off, "residue_name", resname)
    return openfe.SmallMoleculeComponent.from_openff(off)


def test_default_resnames(eg5_vac_inputs, vac_settings, tmp_path):
    """Unnamed ligands -> LIG stored; cofactor -> COF; all separable."""
    vac_settings.output_settings.output_indices = "all"
    stateA, stateB, mapping = eg5_vac_inputs
    out = _run_setup_dry(stateA, stateB, mapping, vac_settings, tmp_path)

    assert out["alchemical_resnames"] == ["LIG"]

    u = mda.Universe(out["pdb_structure"])
    lig = u.select_atoms("resname " + " ".join(out["alchemical_resnames"]))
    cof = u.select_atoms("resname COF")
    assert lig.n_atoms > 0
    assert cof.n_atoms > 0
    assert set(lig.indices).isdisjoint(cof.indices)


def test_cofactors_share_cof_distinct_resindices(
    eg5_ligands, eg5_cofactor, benzene_modifications, vac_settings, tmp_path
):
    """Two cofactors share the name COF but stay separate residues."""
    vac_settings.output_settings.output_indices = "all"
    ligA, ligB = eg5_ligands[0], eg5_ligands[1]
    cof2 = benzene_modifications["toluene"]  # a distinct second cofactor
    mapper = openfe.setup.KartografAtomMapper()
    mapping = next(mapper.suggest_mappings(ligA, ligB))
    stateA = openfe.ChemicalSystem({"ligand": ligA, "cofactor": eg5_cofactor, "cofactor2": cof2})
    stateB = openfe.ChemicalSystem({"ligand": ligB, "cofactor": eg5_cofactor, "cofactor2": cof2})

    out = _run_setup_dry(stateA, stateB, mapping, vac_settings, tmp_path)

    u = mda.Universe(out["pdb_structure"])
    cof = u.select_atoms("resname COF")
    assert cof.n_atoms > 0
    assert cof.residues.n_residues == 2
    assert len(set(cof.residues.resids)) == 2
    # all small-molecule residues have distinct residue numbers
    smols = u.select_atoms("resname LIG COF")
    resids = list(smols.residues.resids)
    assert len(resids) == len(set(resids))


def test_cofactor_clash_worked_around(eg5_ligands, eg5_cofactor, vac_settings, tmp_path):
    """A cofactor pre-named LIG doesn't give an error; the ligand names work around it."""
    vac_settings.output_settings.output_indices = "all"
    ligA, ligB = eg5_ligands[0], eg5_ligands[1]
    cof = _named_smc(eg5_cofactor, "LIG")  # deliberately clashes with a ligand default
    mapper = openfe.setup.KartografAtomMapper()
    mapping = next(mapper.suggest_mappings(ligA, ligB))
    stateA = openfe.ChemicalSystem({"ligand": ligA, "cofactor": cof})
    stateB = openfe.ChemicalSystem({"ligand": ligB, "cofactor": cof})

    out = _run_setup_dry(stateA, stateB, mapping, vac_settings, tmp_path)

    # ligands avoid LIG (taken by the cofactor)
    assert out["alchemical_resnames"] == ["LG1"]

    u = mda.Universe(out["pdb_structure"])
    resnames = list(u.residues.resnames)
    assert len(resnames) == len(set(resnames))  # all residues distinct-named
    assert "LG1" in resnames  # the cofactor kept its name
    lig = u.select_atoms("resname " + " ".join(out["alchemical_resnames"]))
    cof_sel = u.select_atoms("resname LIG")
    assert lig.n_atoms > 0
    assert set(lig.indices).isdisjoint(cof_sel.indices)


def test_existing_resname_preserved(eg5_ligands, eg5_cofactor, vac_settings, tmp_path):
    """A pre-set cofactor name survives, not overwritten with COF."""
    vac_settings.output_settings.output_indices = "all"
    ligA, ligB = eg5_ligands[0], eg5_ligands[1]
    cof = _named_smc(eg5_cofactor, "MYC")
    mapper = openfe.setup.KartografAtomMapper()
    mapping = next(mapper.suggest_mappings(ligA, ligB))
    stateA = openfe.ChemicalSystem({"ligand": ligA, "cofactor": cof})
    stateB = openfe.ChemicalSystem({"ligand": ligB, "cofactor": cof})

    out = _run_setup_dry(stateA, stateB, mapping, vac_settings, tmp_path)

    resnames = set(mda.Universe(out["pdb_structure"]).residues.resnames)
    assert "MYC" in resnames  # preserved
    assert "COF" not in resnames  # not auto-assigned over the user's name
    assert out["alchemical_resnames"] == ["LIG"]


def test_structural_analysis_uses_ligand_resnames(tmp_path):
    """The analysis builds a union selection from the stored resname list."""
    captured = {}

    def fake_gather(*args, ligand_selection="resname UNK"):
        captured["ligand_selection"] = ligand_selection
        return {
            "protein_RMSD": [],
            "ligand_RMSD": [],
            "ligand_wander": [],
            "protein_2D_RMSD": [],
            "time(ps)": [],
        }

    with mock.patch("openfe_analysis.rmsd.gather_rms_data", side_effect=fake_gather):
        HybridTopologyMultiStateAnalysisUnit._structural_analysis(
            pdb_file=Path("dummy.pdb"),
            trj_file=Path("dummy.nc"),
            output_directory=tmp_path,
            dry=True,
            ligand_resnames=["LIG"],
        )

    assert captured["ligand_selection"] == "resname LIG"


def test_empty_atom_mapping(benzene_vacuum_system, toluene_vacuum_system, vac_settings):
    """Make sure an informative error is raised if the user supplies an empty atom mapping which is not supported."""

    protocol = openmm_rfe.RelativeHybridTopologyProtocol(
        settings=vac_settings,
    )

    blank_mapping = gufe.LigandAtomMapping(
        componentA=benzene_vacuum_system["ligand"],
        componentB=toluene_vacuum_system["ligand"],
        componentA_to_componentB={},
    )

    with pytest.raises(
        ValueError, match="No atoms are mapped between the two alchemical components."
    ):
        # create the DAG and run validation
        _ = protocol.create(
            stateA=benzene_vacuum_system,
            stateB=toluene_vacuum_system,
            mapping=blank_mapping,
        )


def test_broken_bond_mapping(broken_bond_mapping, vac_settings):
    """Make sure an informative error is raised if the user supplies an atom mapping which would break a chemical bond."""
    protocol = openmm_rfe.RelativeHybridTopologyProtocol(
        settings=vac_settings,
    )

    with pytest.raises(
        ValueError,
        match="Bond 16-27 in componentA is broken in componentB via the provided mapping.",
    ):
        _ = protocol.create(
            stateA=gufe.ChemicalSystem({"ligand": broken_bond_mapping.componentA}),
            stateB=gufe.ChemicalSystem({"ligand": broken_bond_mapping.componentB}),
            mapping=broken_bond_mapping,
        )


def test_appearing_bond_mapping(appearing_bond_mapping, vac_settings):

    protocol = openmm_rfe.RelativeHybridTopologyProtocol(
        settings=vac_settings,
    )

    with pytest.raises(
        ValueError, match="Bond 0-1 in componentB is broken in componentA via the provided mapping."
    ):
        _ = protocol.create(
            stateA=gufe.ChemicalSystem({"ligand": appearing_bond_mapping.componentA}),
            stateB=gufe.ChemicalSystem({"ligand": appearing_bond_mapping.componentB}),
            mapping=appearing_bond_mapping,
        )


def test_too_few_mapped_atoms(benzene_vacuum_system, toluene_vacuum_system, vac_settings):
    """Make sure an informative error is raised if the user supplies too few mapped heavy atoms."""

    protocol = openmm_rfe.RelativeHybridTopologyProtocol(
        settings=vac_settings,
    )

    small_mapping = gufe.LigandAtomMapping(
        componentA=benzene_vacuum_system["ligand"],
        componentB=toluene_vacuum_system["ligand"],
        # map H-C-C-H 4 atoms but only 2 heavy
        componentA_to_componentB={0: 4, 1: 5, 6: 10, 7: 11},
    )

    with pytest.raises(
        ValueError,
        match="Number of mapped heavy atoms is less than 4: 2 which is required for this protocol.",
    ):
        _ = protocol.validate(
            stateA=benzene_vacuum_system,
            stateB=toluene_vacuum_system,
            mapping=small_mapping,
        )


def test_too_few_mapped_small_molecules(chloroethane_to_ethane_mapping, vac_settings):
    # make sure this mapping of only 2 heavy atoms passes due to the small size of the molecules
    protocol = openmm_rfe.RelativeHybridTopologyProtocol(settings=vac_settings)
    # make sure the heavy atom mapping only has 2 atoms
    assert len(chloroethane_to_ethane_mapping.heavy_atom_componentA_to_componentB) == 2
    # make sure validation passes without issue
    _ = protocol.validate(
        stateA=gufe.ChemicalSystem({"ligand": chloroethane_to_ethane_mapping.componentA}),
        stateB=gufe.ChemicalSystem({"ligand": chloroethane_to_ethane_mapping.componentB}),
        mapping=chloroethane_to_ethane_mapping,
    )


def test_high_heavy_atom_mapping_ratio_warning(atom_mapping_basic_test_files, vac_settings, caplog):
    # make sure a warning is emitted if the alchemical to mapped heavy atom ratio is over 2.0
    protocol = openmm_rfe.RelativeHybridTopologyProtocol(settings=vac_settings)
    mapping = gufe.LigandAtomMapping(
        componentA=atom_mapping_basic_test_files["1,3,7-trimethylnaphthalene"],
        componentB=atom_mapping_basic_test_files["2-methylnaphthalene"],
        componentA_to_componentB={0: 0, 1: 1, 2: 10, 3: 9, 8: 8},
    )

    with pytest.warns(
        UserWarning,
        match="The ratio of alchemical to mapped heavy atoms: 2.8 is large, please review the mapping if the simulation is unstable.",
    ):
        _ = protocol.validate(
            stateA=gufe.ChemicalSystem({"ligand": mapping.componentA}),
            stateB=gufe.ChemicalSystem({"ligand": mapping.componentB}),
            mapping=mapping,
        )

    # check the log as well
    assert (
        "The ratio of alchemical to mapped heavy atoms: 2.8 is large, please review the mapping if the simulation is unstable."
        in caplog.text
    )


@pytest.mark.parametrize(
    "mapping_name, error_msg",
    [
        pytest.param(
            "single_to_triple_bond_mapping",
            "Single to triple bond mapping found between componentA 1->2:type:SINGLE and componentB 1->2:type:TRIPLE, which leads to instabilities.",
            id="single_to_triple_bond_mapping",
        ),
        pytest.param(
            "triple_to_single_bond_mapping",
            "Single to triple bond mapping found between componentA 1->2:type:TRIPLE and componentB 1->2:type:SINGLE, which leads to instabilities.",
            id="triple_to_single_bond_mapping",
        ),
    ],
)
def test_single_to_triple_bond_mapping_validation(vac_settings, mapping_name, error_msg, request):
    # make sure an error is raised if a single bond is mapped to a triple bond or vice versa
    protocol = openmm_rfe.RelativeHybridTopologyProtocol(settings=vac_settings)

    mapping = request.getfixturevalue(mapping_name)

    with pytest.raises(
        ProtocolValidationError,
        match=error_msg,
    ):
        _ = protocol.validate(
            stateA=gufe.ChemicalSystem({"ligand": mapping.componentA}),
            stateB=gufe.ChemicalSystem({"ligand": mapping.componentB}),
            mapping=mapping,
        )

    # try removing the bond from the mapping and make sure validation passes
    atom_map = mapping.componentA_to_componentB.copy()
    # remove the ether linker and methyl group from the mapping to avoid the hybridization change
    for atom_idx in [1, 0, 31, 32, 33]:
        del atom_map[atom_idx]

    mapping_no_bond = gufe.LigandAtomMapping(
        componentA=mapping.componentA,
        componentB=mapping.componentB,
        componentA_to_componentB=atom_map,
    )

    _ = protocol.validate(
        stateA=gufe.ChemicalSystem({"ligand": mapping_no_bond.componentA}),
        stateB=gufe.ChemicalSystem({"ligand": mapping_no_bond.componentB}),
        mapping=mapping_no_bond,
    )
