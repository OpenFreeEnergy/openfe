# This code is part of OpenFE and is licensed under the MIT license.
# For details, see https://github.com/OpenFreeEnergy/openfe
import json
import logging
import pathlib
import sys
from unittest import mock

import gufe
import numpy as np
import openmm
import pytest
from gufe import ChemicalSystem, LigandAtomMapping, SmallMoleculeComponent
from numpy.testing import assert_allclose
from openff.units import unit
from openff.units.openmm import from_openmm, to_openmm
from openmm import MonteCarloBarostat, NonbondedForce
from openmm import unit as omm_unit
from openmmtools.states import ThermodynamicState

import openfe
from openfe.protocols import openmm_md
from openfe.protocols.openmm_md.plain_md_methods import (
    PlainMDEquilibrationUnit,
    PlainMDProtocol,
    PlainMDProtocolResult,
    PlainMDSetupUnit,
    PlainMDSimulationUnit,
    PlainMDUnitMixin,
)
from openfe.protocols.openmm_utils import serialization
from openfe.protocols.openmm_utils.base_equilibration import EquilibrationInput
from openfe.protocols.openmm_utils.charge_generation import (
    HAS_ESPALOMA_CHARGE,
    HAS_NAGL,
    HAS_OPENEYE,
)
from openfe.protocols.openmm_utils.equilibration_stages import EquilibrationStage
from openfe.protocols.restraint_utils.openmm.positional_restraints import get_restrained_system
from openfe.tests.conftest import HAS_ESPALOMA


@pytest.fixture()
def vac_settings():
    settings = PlainMDProtocol.default_settings()
    settings.forcefield_settings.nonbonded_method = "nocutoff"
    settings.engine_settings.compute_platform = None
    return settings


@pytest.mark.parametrize(
    "inputs, expected",
    [
        # inputs are current step count, nvt steps, npt steps and prod steps
        # outputs are steps to run for nvt, npt, prod and if the production phase has started
        pytest.param([50, 100, 100, 100], [50, 100, 100, False], id="nvt resuming"),
        pytest.param([101, 100, 100, 100], [0, 99, 100, False], id="npt resuming"),
        pytest.param([220, 100, 100, 100], [0, 0, 80, True], id="prod resuming"),
        pytest.param([200, 100, 100, 100], [0, 0, 100, False], id="prod resuming not started"),
    ],
)
def test_get_remaining_steps(inputs, expected):
    # legacy helper used by _run_MD, which ABFE and SepTop still call
    nvt, npt, prod, is_prod = PlainMDUnitMixin._get_remaining_steps(*inputs)
    assert nvt == expected[0]
    assert npt == expected[1]
    assert prod == expected[2]
    assert is_prod == expected[3]


@pytest.mark.parametrize(
    "current_step_count, expected",
    [
        (200, 100),  # production has not started
        (220, 80),  # 20 production steps completed
        (300, 0),  # production is complete
    ],
)
def test_get_remaining_production_steps(current_step_count, expected):
    remaining = PlainMDSimulationUnit._get_remaining_production_steps(
        current_step_count=current_step_count,
        equilibration_end_step=200,
        prod_steps=100,
    )
    assert remaining == expected


@pytest.mark.parametrize("current_step_count", [199, 301])
def test_get_remaining_production_steps_outside_interval(current_step_count):
    with pytest.raises(ValueError, match="outside the production interval"):
        PlainMDSimulationUnit._get_remaining_production_steps(
            current_step_count=current_step_count,
            equilibration_end_step=200,
            prod_steps=100,
        )


def test_create_default_settings():
    settings = PlainMDProtocol.default_settings()

    assert settings


def test_create_default_protocol():
    # this is roughly how it should be created
    protocol = PlainMDProtocol(
        settings=PlainMDProtocol.default_settings(),
    )

    assert protocol


def test_invalid_protocol_repeats():
    settings = PlainMDProtocol.default_settings()
    with pytest.raises(ValueError, match="must be a positive value"):
        settings.protocol_repeats = -1


def test_serialize_protocol():
    protocol = PlainMDProtocol(
        settings=PlainMDProtocol.default_settings(),
    )

    ser = protocol.to_dict()

    ret = PlainMDProtocol.from_dict(ser)

    assert protocol == ret


def test_create_independent_repeat_ids(benzene_system):
    # if we create two dags each with 3 repeats, they should give 6 repeat_ids
    # this allows multiple DAGs in flight for one Transformation that don't clash on gather
    settings = PlainMDProtocol.default_settings()
    # Default protocol is 1 repeat, change to 3 repeats
    settings.protocol_repeats = 3
    protocol = PlainMDProtocol(settings=settings)
    dag1 = protocol.create(
        stateA=benzene_system,
        stateB=benzene_system,
        mapping=None,
    )
    dag2 = protocol.create(
        stateA=benzene_system,
        stateB=benzene_system,
        mapping=None,
    )

    repeat_ids = set()
    u: PlainMDSetupUnit | PlainMDEquilibrationUnit | PlainMDSimulationUnit
    for u in dag1.protocol_units:
        repeat_ids.add(u.inputs["repeat_id"])
    for u in dag2.protocol_units:
        repeat_ids.add(u.inputs["repeat_id"])

    assert len(repeat_ids) == 6


def test_dry_run_default_vacuum(benzene_vacuum_system, vac_settings, tmp_path):
    protocol = PlainMDProtocol(settings=vac_settings)

    # create DAG from protocol and take the setup unit
    dag = protocol.create(
        stateA=benzene_vacuum_system,
        stateB=benzene_vacuum_system,
        mapping=None,
    )
    setup_unit = list(dag.protocol_units)[0]
    result = setup_unit.run(
        dry=True, verbose=True, scratch_basepath=tmp_path, shared_basepath=tmp_path
    )
    system = result["debug"]["system"]
    assert not ThermodynamicState(
        system,
        temperature=to_openmm(protocol.settings.thermo_settings.temperature),
    ).is_periodic

    assert (
        ThermodynamicState(
            system,
            temperature=to_openmm(protocol.settings.thermo_settings.temperature),
        ).barostat
        is None
    )


def test_three_unit_dag(benzene_vacuum_system, vac_settings):
    protocol = PlainMDProtocol(settings=vac_settings)
    dag = protocol.create(
        stateA=benzene_vacuum_system,
        stateB=benzene_vacuum_system,
        mapping=None,
    )
    setup, equil, production = list(dag.protocol_units)
    assert isinstance(setup, PlainMDSetupUnit)
    assert isinstance(equil, PlainMDEquilibrationUnit)
    assert isinstance(production, PlainMDSimulationUnit)
    assert equil.inputs["setup_results"] == setup
    assert production.inputs["setup_results"] == setup
    assert production.inputs["equilibration_results"] == equil


def test_run_logger_output(benzene_vacuum_system, vac_settings, tmp_path, caplog):
    vac_settings.simulation_settings.equilibration_length_nvt = 1 * unit.picosecond
    vac_settings.simulation_settings.equilibration_length = 1 * unit.picosecond
    vac_settings.simulation_settings.production_length = 1 * unit.picosecond

    protocol = PlainMDProtocol(
        settings=vac_settings,
    )

    # create DAG from protocol
    dag = protocol.create(
        stateA=benzene_vacuum_system,
        stateB=benzene_vacuum_system,
        mapping=None,
    )
    setup_unit, equil_unit, prod_unit = list(dag.protocol_units)
    setup_path = tmp_path / "setup"
    equil_path = tmp_path / "equilibration"
    prod_path = tmp_path / "production"
    for path in (setup_path, equil_path, prod_path):
        path.mkdir()

    caplog.set_level(logging.INFO)
    setup_results = setup_unit.run(
        dry=False, verbose=True, scratch_basepath=setup_path, shared_basepath=setup_path
    )

    messages = [r.message for r in caplog.records]
    assert "Creating system" in messages

    # Equilibration owns minimization, NVT and NPT.
    system = serialization.deserialize(setup_results["system"])
    positions = np.load(setup_results["positions"]) * omm_unit.nanometers
    topology = openmm.app.PDBFile(str(setup_results["system_pdb"])).getTopology()

    equil_results = equil_unit.run(
        equilibration_inputs=[
            EquilibrationInput(
                index=0,
                state=None,
                system=system,
                positions=positions,
                topology=topology,
            ),
        ],
        equil_steps_nvt=setup_results["equil_steps_nvt"] or 0,
        equil_steps_npt=setup_results["equil_steps_npt"],
        component_residues=setup_results["component_residues"],
        verbose=True,
        scratch_basepath=equil_path,
        shared_basepath=equil_path,
    )
    equilibrated = equil_results["equilibrated_states"][0]
    assert equilibrated["equilibrated_state"].exists()
    assert equilibrated["equilibration_end_step"] == 500
    # No Context parameters, so production can load the State into a System
    # without equilibration-only forces (e.g. restraints).
    assert "<Parameters" not in equilibrated["equilibrated_state"].read_text()

    # Production builds a fresh Context from the original setup System.
    prod_results = prod_unit.run(
        system=serialization.deserialize(setup_results["system"]),
        topology=topology,
        equilibrated_state=equilibrated["equilibrated_state"],
        equilibration_end_step=equilibrated["equilibration_end_step"],
        prod_steps=setup_results["prod_steps"],
        reinitialize_velocities_for_production=equilibrated[
            "reinitialize_velocities_for_production"
        ],
        verbose=True,
        scratch_basepath=prod_path,
        shared_basepath=prod_path,
    )
    assert prod_results["nc"].exists()
    messages = [r.message for r in caplog.records]
    k_unit = unit.kilocalorie_per_mole / unit.angstrom**2
    assert "Minimizing systems" in messages
    assert f"Minimization positional restraints: {5 * k_unit} (scale=1)" in messages
    # NVT heats from 50 K in 10 chunks of 25 steps, as K goes from 5 to 1
    assert "Running NVT equilibration for 250 steps" in messages
    assert _chunk_message("NVT", 25, 5 * k_unit, 1, temperature=50 * unit.kelvin) in messages
    assert _chunk_message("NVT", 25, 1 * k_unit, 0.2) in messages
    # two thirds of NPT (166 steps, chunks of 16 or 17) take K from 0.5 to 0.2
    assert "Running NPT restrained equilibration for 166 steps" in messages
    assert _chunk_message("NPT restrained", 16, 0.5 * k_unit, 0.1) in messages
    assert _chunk_message("NPT restrained", 17, 0.2 * k_unit, 0.04) in messages
    # the last third is unrestrained, in one go
    assert "Running NPT equilibration for 84 steps" in messages
    assert _chunk_message("NPT", 84, None, 0) in messages
    assert "Running production phase for 250 steps" in messages


def test_dry_run_ffcache_none_vacuum(benzene_vacuum_system, vac_settings, tmp_path):
    vac_settings.output_settings.forcefield_cache = None

    protocol = PlainMDProtocol(
        settings=vac_settings,
    )
    assert protocol.settings.output_settings.forcefield_cache is None

    # create DAG from protocol and take setup unit from within
    dag = protocol.create(
        stateA=benzene_vacuum_system,
        stateB=benzene_vacuum_system,
        mapping=None,
    )
    dag_unit = list(dag.protocol_units)[0]
    dag_unit.run(dry=True, scratch_basepath=tmp_path, shared_basepath=tmp_path)["debug"]["system"]


def test_dry_run_gaff_vacuum(benzene_vacuum_system, vac_settings, tmp_path):
    vac_settings.forcefield_settings.small_molecule_forcefield = "gaff-2.11"

    protocol = PlainMDProtocol(
        settings=vac_settings,
    )

    # create DAG from protocol and take setup unit from within
    dag = protocol.create(
        stateA=benzene_vacuum_system,
        stateB=benzene_vacuum_system,
        mapping=None,
    )
    dag_unit = list(dag.protocol_units)[0]
    dag_unit.run(dry=True, scratch_basepath=tmp_path, shared_basepath=tmp_path)["debug"]["system"]


@pytest.mark.xfail(reason="Issue #1940")
@pytest.mark.skipif(not HAS_ESPALOMA, reason="espaloma is not available")
def test_dry_run_espaloma_vacuum_user_charges(
    benzene_modifications_uncharged, vac_settings, tmp_path
):
    vac_settings.forcefield_settings.small_molecule_forcefield = "espaloma-0.3.2"

    protocol = PlainMDProtocol(
        settings=vac_settings,
    )

    # add some dummy charges to the benzene molecule
    benzene = benzene_modifications_uncharged["benzene"]
    benzene_openff = benzene.to_openff()
    # assign some fake charges
    expected_charges = [-0.5, -0.5, -0.5, -0.5, -0.5, -0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
    benzene_openff.partial_charges = expected_charges * unit.elementary_charge
    benzene_system = ChemicalSystem({"ligand": SmallMoleculeComponent.from_openff(benzene_openff)})
    # create DAG from protocol and take setup unit from within
    dag = protocol.create(
        stateA=benzene_system,
        stateB=benzene_system,
        mapping=None,
    )
    dag_unit = list(dag.protocol_units)[0]
    result = dag_unit.run(dry=True, scratch_basepath=tmp_path, shared_basepath=tmp_path)
    system = result["debug"]["system"]
    assert system.getNumParticles() == 12
    # check the charges assigned
    nb_force = [f for f in system.getForces() if isinstance(f, NonbondedForce)][0]
    charges = []
    for i in range(nb_force.getNumParticles()):
        c, _, _ = nb_force.getParticleParameters(i)
        charges.append(c.value_in_unit(omm_unit.elementary_charge))
    assert_allclose(charges, expected_charges, rtol=1e-6)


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
def test_dry_run_charge_backends(
    CN_molecule, tmp_path, method, backend, ref_key, vac_settings, am1bcc_ref_charges
):
    vac_settings.partial_charge_settings.partial_charge_method = method
    vac_settings.partial_charge_settings.off_toolkit_backend = backend
    vac_settings.partial_charge_settings.nagl_model = "openff-gnn-am1bcc-0.1.0-rc.1.pt"

    protocol = PlainMDProtocol(settings=vac_settings)

    csystem = openfe.ChemicalSystem({"ligand": CN_molecule})

    dag = protocol.create(stateA=csystem, stateB=csystem, mapping=None)
    md_unit = list(dag.protocol_units)[0]

    result = md_unit.run(dry=True, scratch_basepath=tmp_path, shared_basepath=tmp_path)
    system = result["debug"]["system"]

    nonbond = [f for f in system.getForces() if isinstance(f, NonbondedForce)][0]

    charges = []
    for i in range(system.getNumParticles()):
        c, s, e = nonbond.getParticleParameters(i)
        charges.append(from_openmm(c))

    charges = unit.Quantity.from_list(charges)

    assert_allclose(am1bcc_ref_charges[ref_key], charges, rtol=1e-4)


def test_dry_many_molecules_solvent(benzene_many_solv_system, tmp_path):
    """
    A basic test flushing "will it work if you pass multiple molecules"
    """
    settings = PlainMDProtocol.default_settings()
    settings.engine_settings.compute_platform = None

    protocol = PlainMDProtocol(settings=settings)

    # create DAG from protocol and take setup unit from within
    dag = protocol.create(
        stateA=benzene_many_solv_system,
        stateB=benzene_many_solv_system,
        mapping=None,
    )
    dag_unit = list(dag.protocol_units)[0]

    dag_unit.run(dry=True, scratch_basepath=tmp_path, shared_basepath=tmp_path)["debug"]["system"]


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


def test_dry_run_ligand_tip4p(benzene_system, tmp_path):
    """
    Test that we can create a system with virtual sites in the
    environment (waters)
    """
    settings = PlainMDProtocol.default_settings()
    settings.engine_settings.compute_platform = None
    settings.forcefield_settings.forcefields = [
        "amber/ff14SB.xml",  # ff14SB protein force field
        "amber/tip4pew_standard.xml",  # FF we are testing with the fun VS
        "amber/phosaa10.xml",  # Handles THE TPO
    ]
    # we need a larger padding distance when using the dodecahedron box
    settings.solvation_settings.solvent_padding = 1.5 * unit.nanometer
    settings.forcefield_settings.nonbonded_cutoff = 0.9 * unit.nanometer
    settings.solvation_settings.solvent_model = "tip4pew"
    settings.integrator_settings.reassign_velocities = True

    protocol = PlainMDProtocol(settings=settings)
    dag = protocol.create(
        stateA=benzene_system,
        stateB=benzene_system,
        mapping=None,
    )
    dag_unit = list(dag.protocol_units)[0]

    result = dag_unit.run(dry=True, scratch_basepath=tmp_path, shared_basepath=tmp_path)
    system = result["debug"]["system"]
    assert system


@pytest.mark.slow
def test_dry_run_complex(benzene_complex_system, tmp_path):
    # this will be very time consuming
    settings = PlainMDProtocol.default_settings()
    settings.engine_settings.compute_platform = None

    protocol = PlainMDProtocol(settings=settings)
    dag = protocol.create(
        stateA=benzene_complex_system,
        stateB=benzene_complex_system,
        mapping=None,
    )
    dag_unit = list(dag.protocol_units)[0]

    result = dag_unit.run(dry=True, scratch_basepath=tmp_path, shared_basepath=tmp_path)
    sim = result["debug"]["system"]
    assert ThermodynamicState(
        sim,
        temperature=to_openmm(protocol.settings.thermo_settings.temperature),
    ).is_periodic
    assert isinstance(
        ThermodynamicState(
            sim,
            temperature=to_openmm(protocol.settings.thermo_settings.temperature),
        ).barostat,
        MonteCarloBarostat,
    )
    assert (
        ThermodynamicState(
            sim,
            temperature=to_openmm(protocol.settings.thermo_settings.temperature),
        ).pressure
        == 1 * omm_unit.bar
    )


def test_hightimestep(benzene_vacuum_system, tmp_path):
    settings = PlainMDProtocol.default_settings()
    settings.forcefield_settings.hydrogen_mass = 1.0
    settings.forcefield_settings.nonbonded_method = "nocutoff"

    p = PlainMDProtocol(settings=settings)
    errmsg = "too large for hydrogen mass"
    # make sure this is triggered in validate
    with pytest.raises(ValueError, match=errmsg):
        _ = p.create(
            stateA=benzene_vacuum_system,
            stateB=benzene_vacuum_system,
            mapping=None,
        )


def test_vaccuum_PME_error(benzene_vacuum_system):
    p = PlainMDProtocol(
        settings=PlainMDProtocol.default_settings(),
    )
    errmsg = "PME cannot be used for vacuum transform"
    # make sure this is triggered in validate
    with pytest.raises(ValueError, match=errmsg):
        _ = p.create(
            stateA=benzene_vacuum_system,
            stateB=benzene_vacuum_system,
            mapping=None,
        )


def test_multiple_basesolvents_error(a2a_protein_membrane_component):
    p = PlainMDProtocol(
        settings=PlainMDProtocol.default_settings(),
    )
    system = ChemicalSystem(
        {
            "protein-membrane": a2a_protein_membrane_component,
            "solvent": openfe.SolventComponent(),
        }
    )
    errmsg = "Multiple BaseSolventComponents found, only one is supported."
    with pytest.raises(ValueError, match=errmsg):
        _ = p.create(
            stateA=system,
            stateB=system,
            mapping=None,
        )


def test_states_not_matching_error(benzene_vacuum_system, toluene_vacuum_system):
    p = PlainMDProtocol(settings=PlainMDProtocol.default_settings())
    errmsg = "The two end states do not match."
    with pytest.raises(ValueError, match=errmsg):
        _ = p.create(
            stateA=benzene_vacuum_system,
            stateB=toluene_vacuum_system,
            mapping=None,
        )


def test_mapping_warning(benzene_vacuum_system, tmp_path):
    settings = PlainMDProtocol.default_settings()
    settings.forcefield_settings.nonbonded_method = "nocutoff"
    p = PlainMDProtocol(settings=settings)
    warnmsg = "A mapping was passed but is not used by this Protocol."
    benzene = benzene_vacuum_system.components["ligand"]
    with pytest.warns(match=warnmsg):
        _ = p.create(
            stateA=benzene_vacuum_system,
            stateB=benzene_vacuum_system,
            mapping=LigandAtomMapping(
                componentA=benzene,
                componentB=benzene,
                componentA_to_componentB=dict((i, i) for i in range(12)),
            ),
        )


@pytest.fixture
def solvent_protocol_dag(benzene_system):
    settings = PlainMDProtocol.default_settings()
    settings.protocol_repeats = 3
    protocol = PlainMDProtocol(settings=settings)

    return protocol.create(
        stateA=benzene_system,
        stateB=benzene_system,
        mapping=None,
    )


def test_unit_tagging(benzene_system, tmp_path):
    # test that executing the Units includes correct generation and repeat info
    settings = PlainMDProtocol.default_settings()
    settings.protocol_repeats = 3
    protocol = PlainMDProtocol(settings=settings)
    dag = protocol.create(
        stateA=benzene_system,
        stateB=benzene_system,
        mapping=None,
    )
    dag_units = dag.protocol_units

    with mock.patch(
        "openfe.protocols.openmm_md.plain_md_methods.PlainMDSimulationUnit.run",
        return_value={
            "nc": "simulation.xtc",
            "last_checkpoint": "checkpoint.chk",
        },
    ):
        results = []
        for u in dag_units:
            # just execute the setup unit so we don't have to pass the results though to the simulation unit
            if isinstance(u, PlainMDSetupUnit):
                ret = u.execute(context=gufe.Context(tmp_path, tmp_path))
                results.append(ret)

    repeats = set()
    for ret in results:
        assert isinstance(ret, gufe.ProtocolUnitResult)
        assert ret.outputs["generation"] == 0
        repeats.add(ret.outputs["repeat_id"])
    # repeats are random ints, so check we got 3 individual numbers
    assert len(repeats) == 3


K_RESTRAINT = 100 * unit.kilocalorie_per_mole / unit.angstrom**2

def _chunk_message(name, steps, spring_constant, scale, temperature=298.15 * unit.kelvin):
    """The log line for a chunk of an equilibration stage."""
    k_text = f"{spring_constant:.3g}" if spring_constant is not None else "none"
    return (
        f"{name}: {steps} steps at {temperature:.2f}, "
        f"positional restraints {k_text} (scale={scale:.3g})"
    )


class TestRestrainedEquilibration:
    """PlainMD equilibration with a patched, positionally restrained schedule."""

    @pytest.fixture
    def restrained_md(self, benzene_vacuum_system, vac_settings, tmp_path):
        """
        Run PlainMD setup for benzene in vacuum and return what the restrained
        equilibration tests need.

        Checkpoints are written every 0.5 ps (125 steps), so equilibration and
        production both leave a checkpoint behind.
        """
        vac_settings.simulation_settings.production_length = 1 * unit.picosecond
        vac_settings.output_settings.checkpoint_interval = 0.5 * unit.picosecond
        protocol = PlainMDProtocol(settings=vac_settings)
        dag = protocol.create(
            stateA=benzene_vacuum_system,
            stateB=benzene_vacuum_system,
            mapping=None,
        )
        setup_unit, equil_unit, prod_unit = list(dag.protocol_units)
        paths = {name: tmp_path / name for name in ("setup", "equilibration", "production")}
        for path in paths.values():
            path.mkdir()

        setup_results = setup_unit.run(
            dry=False,
            verbose=False,
            scratch_basepath=paths["setup"],
            shared_basepath=paths["setup"],
        )
        topology = openmm.app.PDBFile(str(setup_results["system_pdb"])).getTopology()
        equilibration_input = EquilibrationInput(
            index=0,
            state=None,
            system=serialization.deserialize(setup_results["system"]),
            positions=np.load(setup_results["positions"]) * omm_unit.nanometers,
            topology=topology,
        )
        carbons = [atom.index for atom in topology.atoms() if atom.element.symbol == "C"]
        return setup_results, equil_unit, prod_unit, paths, equilibration_input, carbons

    @staticmethod
    def _run_equilibration(
        equil_unit,
        equilibration_input,
        path,
        component_residues,
        minimization_spring_constant=None,
    ):
        """
        Run PlainMD equilibration with a restrained schedule, restraining the
        solute heavy atoms: minimization at the given spring constant, then
        two stages at K and K/2.
        """
        stages = [
            EquilibrationStage(
                name="restrained",
                steps=250,
                barostat=False,
                reinitialize_velocities=True,
                restraint_spring_constant=K_RESTRAINT,
            ),
            # the barostat flag has no effect in vacuum, but makes this the
            # equivalent of PlainMD's final NPT stage for production's velocities
            EquilibrationStage(
                name="half restrained",
                steps=250,
                barostat=True,
                reinitialize_velocities=False,
                restraint_spring_constant=K_RESTRAINT / 2,
            ),
        ]
        with (
            mock.patch.object(
                PlainMDEquilibrationUnit, "_get_stages", new=staticmethod(lambda **kwargs: stages)
            ),
            mock.patch.object(
                PlainMDEquilibrationUnit,
                "_get_minimization_restraint_spring_constant",
                new=staticmethod(lambda: minimization_spring_constant),
            ),
        ):
            results = equil_unit.run(
                equilibration_inputs=[equilibration_input],
                equil_steps_nvt=0,
                equil_steps_npt=0,
                component_residues=component_residues,
                verbose=True,
                scratch_basepath=path,
                shared_basepath=path,
            )
        return results["equilibrated_states"][0]

    @staticmethod
    def _checkpoint_state(path):
        return openmm.XmlSerializer.deserialize(path.read_text())

    @pytest.mark.parametrize(
        "minimization_spring_constant, scales",
        [
            pytest.param(None, (0, 1, 0.5), id="unrestrained minimization"),
            pytest.param(2 * K_RESTRAINT, (1, 0.5, 0.25), id="restrained minimization"),
        ],
    )
    def test_equilibration_and_production(
        self, restrained_md, caplog, minimization_spring_constant, scales
    ):
        """
        A restrained schedule restrains the selected atoms during minimization
        and each stage, at their own strength, and production runs from the
        equilibrated State on the unrestrained setup System.
        """
        setup_results, equil_unit, prod_unit, paths, equilibration_input, carbons = restrained_md
        minimization_scale, restrained_scale, half_restrained_scale = scales

        # benzene's heavy atoms are its carbons
        restrained_atoms = PlainMDEquilibrationUnit._get_restrained_atoms(
            state_input=equilibration_input,
            component_residues=setup_results["component_residues"],
            chemical_system=equil_unit.inputs["stateA"],
        )

        assert restrained_atoms == carbons

        # record the restraint scale the minimizer sees
        minimize_energy = openmm.app.Simulation.minimizeEnergy
        minimization_scales = []

        def record_scale(simulation, **kwargs):
            scale = simulation.context.getParameter("positional_restraint_scale")
            minimization_scales.append(scale)
            return minimize_energy(simulation, **kwargs)

        caplog.set_level(logging.INFO)
        with mock.patch.object(
            openmm.app.Simulation, "minimizeEnergy", autospec=True, side_effect=record_scale
        ):
            equilibrated = self._run_equilibration(
                equil_unit,
                equilibration_input,
                paths["equilibration"],
                setup_results["component_residues"],
                minimization_spring_constant=minimization_spring_constant,
            )

        # minimization and each stage scale the restraints to their own strength
        assert minimization_scales == [pytest.approx(minimization_scale)]
        messages = [r.message for r in caplog.records]
        assert (
            f"Minimization positional restraints: {minimization_spring_constant} "
            f"(scale={minimization_scale:g})"
        ) in messages
        assert _chunk_message("restrained", 250, K_RESTRAINT,
                              restrained_scale) in messages
        assert (
                _chunk_message("half restrained", 250, K_RESTRAINT / 2,
                               half_restrained_scale)
                in messages
        )

        # the last equilibration checkpoint (step 500) holds the second stage's scale
        checkpoint = self._checkpoint_state(paths["equilibration"] / "checkpoint.xml")
        assert checkpoint.getStepCount() == 500
        assert checkpoint.getParameters()["positional_restraint_scale"] == pytest.approx(
            half_restrained_scale
        )

        # the restrained carbons stay close to their reference positions
        state_xml = equilibrated["equilibrated_state"].read_text()
        final = (
            openmm.XmlSerializer.deserialize(state_xml)
            .getPositions(asNumpy=True)
            .value_in_unit(omm_unit.angstrom)[carbons]
        )
        reference = equilibration_input.positions.value_in_unit(omm_unit.angstrom)[carbons]
        assert np.sqrt(((final - reference) ** 2).sum(axis=1).mean()) < 0.6

        # the State handed to production has no restraint parameter, and
        # production keeps the velocities of the final (NPT) stage
        assert "<Parameters" not in state_xml
        assert equilibrated["reinitialize_velocities_for_production"] is False

        # the setup System is unchanged and production runs from the State
        assert not any(
            f.getName() == "PositionalRestraints" for f in equilibration_input.system.getForces()
        )
        prod_results = prod_unit.run(
            system=serialization.deserialize(setup_results["system"]),
            topology=equilibration_input.topology,
            equilibrated_state=equilibrated["equilibrated_state"],
            equilibration_end_step=equilibrated["equilibration_end_step"],
            prod_steps=setup_results["prod_steps"],
            reinitialize_velocities_for_production=equilibrated[
                "reinitialize_velocities_for_production"
            ],
            verbose=False,
            scratch_basepath=paths["production"],
            shared_basepath=paths["production"],
        )
        assert prod_results["nc"].exists()
        final_step = self._checkpoint_state(prod_results["last_checkpoint"]).getStepCount()
        assert final_step == equilibrated["equilibration_end_step"] + setup_results["prod_steps"]

    def test_resume(self, restrained_md, caplog):
        """
        Resuming part-way through a restrained stage sets the stage's scale,
        whatever scale the checkpoint holds.
        """
        setup_results, equil_unit, prod_unit, paths, equilibration_input, carbons = restrained_md

        # a checkpoint at step 375, half-way through the second stage, with a
        # wrong scale saved in it
        restrained_system = get_restrained_system(
            system=equilibration_input.system,
            reference_positions=equilibration_input.positions,
            restrained_atoms=carbons,
            spring_constant=2 * K_RESTRAINT,
        )
        context = openmm.Context(
            restrained_system,
            openmm.VerletIntegrator(0.001),
            openmm.Platform.getPlatformByName("CPU"),
        )
        context.setPositions(equilibration_input.positions)
        context.setVelocitiesToTemperature(298.15 * omm_unit.kelvin)
        context.setStepCount(375)
        context.setParameter("positional_restraint_scale", 0.9)
        state = context.getState(getPositions=True, getVelocities=True, getParameters=True)
        (paths["equilibration"] / "checkpoint.xml").write_text(
            openmm.XmlSerializer.serialize(state)
        )
        del context

        caplog.set_level(logging.INFO)
        equilibrated = self._run_equilibration(
            equil_unit,
            equilibration_input,
            paths["equilibration"],
            setup_results["component_residues"],
            minimization_spring_constant=2 * K_RESTRAINT,
        )

        messages = [r.message for r in caplog.records]
        assert "Restarting simulation from checkpoint state" in messages
        assert "Minimizing systems" not in messages
        assert not any(m.startswith("Running restrained equilibration") for m in messages)
        assert "Running half restrained equilibration for 125 steps" in messages
        assert _chunk_message("half restrained", 125, K_RESTRAINT / 2, 0.25) in messages
        assert equilibrated["equilibration_end_step"] == 500
        checkpoint = self._checkpoint_state(paths["equilibration"] / "checkpoint.xml")
        assert checkpoint.getParameters()["positional_restraint_scale"] == pytest.approx(0.25)


def test_gather(solvent_protocol_dag, tmp_path):
    # Mock dynamics in both units; exercise the three-unit GUFE DAG.
    with (
        mock.patch(
            "openfe.protocols.openmm_md.plain_md_methods.PlainMDEquilibrationUnit.run",
            return_value={
                "equilibrated_states": [
                    {
                        "index": 0,
                        "equilibrated_state": tmp_path / "equilibrated_state.xml",
                        "equilibration_end_step": 0,
                        "reinitialize_velocities_for_production": True,
                        "minimized_pdb": None,
                        "nvt_equil_pdb": None,
                        "npt_equil_pdb": None,
                    }
                ],
            },
        ),
        mock.patch(
            "openfe.protocols.openmm_md.plain_md_methods.PlainMDSimulationUnit.run",
            return_value={
                "nc": "simulation.xtc",
                "last_checkpoint": "checkpoint.chk",
            },
        ),
    ):
        dagres = gufe.protocols.execute_DAG(
            solvent_protocol_dag,
            shared_basedir=tmp_path,
            scratch_basedir=tmp_path,
            keep_shared=True,
        )

    settings = PlainMDProtocol.default_settings()
    settings.protocol_repeats = 3
    prot = PlainMDProtocol(settings=settings)

    res = prot.gather([dagres])

    assert isinstance(res, PlainMDProtocolResult)


class TestProtocolResult:
    @pytest.fixture()
    def protocolresult(self, md_json):
        d = json.loads(md_json, cls=gufe.tokenization.JSON_HANDLER.decoder)

        pr = openfe.ProtocolResult.from_dict(d["protocol_result"])

        return pr

    def test_reload_protocol_result(self, md_json):
        d = json.loads(md_json, cls=gufe.tokenization.JSON_HANDLER.decoder)

        pr = openmm_md.plain_md_methods.PlainMDProtocolResult.from_dict(d["protocol_result"])

        assert pr

    def test_get_estimate(self, protocolresult):
        est = protocolresult.get_estimate()

        assert est is None

    def test_get_uncertainty(self, protocolresult):
        est = protocolresult.get_uncertainty()

        assert est is None

    def test_get_traj_filename(self, protocolresult):
        traj = protocolresult.get_traj_filename()

        assert isinstance(traj, list)
        assert isinstance(traj[0], pathlib.Path)

    def test_get_pdb_filename(self, protocolresult):
        pdb = protocolresult.get_pdb_filename()

        assert isinstance(pdb, list)
        assert isinstance(pdb[0], pathlib.Path)
