# This code is part of OpenFE and is licensed under the MIT license.
# For details, see https://github.com/OpenFreeEnergy/openfe
import logging
import os
import pathlib
import shutil

import gufe
import numpy as np
import openmm
import openmm.unit as openmm_unit
import pytest
from gufe.protocols.errors import ProtocolUnitExecutionError
from openff.units import unit

import openfe
from openfe.data._registry import POOCH_CACHE
from openfe.protocols.openmm_md.plain_md_methods import (
    PlainMDEquilibrationUnit,
    PlainMDProtocol,
    PlainMDSetupUnit,
    PlainMDSimulationUnit,
)
from openfe.protocols.openmm_utils import serialization
from openfe.protocols.openmm_utils.base_equilibration import EquilibrationInput
from openfe.protocols.openmm_utils.equilibration_stages import (
    EquilibrationStage,
    get_stage_progress,
)

from ...conftest import HAS_INTERNET


@pytest.fixture()
def vacuum_protocol_settings():
    # setup a cheap vacuum md protocol
    settings = PlainMDProtocol.default_settings()
    settings.protocol_repeats = 1
    settings.forcefield_settings.nonbonded_method = "nocutoff"
    settings.engine_settings.compute_platform = None
    settings.simulation_settings.equilibration_length_nvt = 1 * unit.picoseconds
    settings.simulation_settings.equilibration_length = 1 * unit.picoseconds
    settings.simulation_settings.production_length = 1 * unit.picoseconds
    settings.output_settings.checkpoint_interval = 0.5 * unit.picoseconds
    settings.output_settings.trajectory_write_interval = 0.5 * unit.picoseconds
    return settings


def test_verify_execution_environment():
    # verify using the current versions of the software
    PlainMDSimulationUnit._verify_execution_environment(
        setup_outputs={
            "gufe_version": gufe.__version__,
            "openfe_version": openfe.__version__,
            "openmm_version": openmm.__version__,
        }
    )


def test_verify_execution_environment_fail():
    # pass in different versions to force failure
    with pytest.raises(ProtocolUnitExecutionError, match="Python environment"):
        PlainMDSimulationUnit._verify_execution_environment(
            setup_outputs={
                "gufe_version": 0.1,
                "openfe_version": openmm.__version__,
                "openmm_version": openmm.__version__,
            }
        )


def test_verify_execution_env_missing_key():
    errmsg = "Missing environment information from setup outputs."
    with pytest.raises(ProtocolUnitExecutionError, match=errmsg):
        PlainMDSimulationUnit._verify_execution_environment(
            setup_outputs={
                "foo_version": 0.1,
                "openfe_version": openfe.__version__,
                "openmm_version": openmm.__version__,
            },
        )


@pytest.mark.skipif(
    not os.path.exists(POOCH_CACHE) and not HAS_INTERNET,
    reason="Internet unavailable and test data is not cached locally",
)
def test_check_restart(vacuum_protocol_settings, plain_md_checkpoint_path):
    # test we can correctly detect when we should be restarting
    assert PlainMDSimulationUnit._check_restart(
        output_settings=vacuum_protocol_settings.output_settings,
        shared_path=plain_md_checkpoint_path.parent,
    )

    # make sure it does not try and restart if inputs are missing
    assert not PlainMDSimulationUnit._check_restart(
        output_settings=vacuum_protocol_settings.output_settings,
        shared_path=pathlib.Path("."),
    )


@pytest.mark.parametrize(
    "step, remaining",
    [
        (0, (250, 200, 100)),
        (125, (125, 200, 100)),  # partial NVT
        (250, (0, 200, 100)),  # exactly at NVT/NPT boundary
        (400, (0, 50, 100)),  # partial restrained NPT
        (550, (0, 0, 0)),  # equilibration complete
    ],
)
def test_remaining_equilibration_steps(step, remaining):
    progress = get_stage_progress(
        stages=PlainMDEquilibrationUnit._get_stages(
            equil_steps_nvt=250,
            equil_steps_npt=300,
        ),
        current_step_count=step,
    )
    assert tuple(p.steps_remaining for p in progress) == remaining


def test_default_schedule():
    k_unit = unit.kilocalorie_per_mole / unit.angstrom**2
    stages = PlainMDEquilibrationUnit._get_stages(equil_steps_nvt=250, equil_steps_npt=250)

    assert [stage.name for stage in stages] == ["NVT", "NPT restrained", "NPT"]
    # the restrained NPT stage gets two thirds of the NPT steps
    assert [stage.steps for stage in stages] == [250, 166, 84]
    assert [stage.barostat for stage in stages] == [False, True, True]
    assert [stage.restraint_spring_constant for stage in stages] == [5 * k_unit, 0.5 * k_unit, None]
    assert [stage.final_restraint_spring_constant for stage in stages] == [
        1 * k_unit,
        0.2 * k_unit,
        None,
    ]
    assert [stage.start_temperature for stage in stages] == [50 * unit.kelvin, None, None]
    # velocities are drawn once, then carried through the stages
    assert [stage.reinitialize_velocities for stage in stages] == [True, False, False]
    assert PlainMDEquilibrationUnit._get_minimization_restraint_spring_constant() == 5 * k_unit
    tolerance = PlainMDEquilibrationUnit._get_minimization_tolerance()
    assert tolerance == 0.1 * unit.kilocalorie_per_mole / unit.angstrom


def test_default_schedule_without_nvt():
    """Without NVT, the restrained NPT stage draws the velocities."""
    stages = PlainMDEquilibrationUnit._get_stages(equil_steps_nvt=0, equil_steps_npt=250)
    assert [stage.reinitialize_velocities for stage in stages] == [True, True, False]


def test_get_component_residues(benzene_system):
    ligand = benzene_system.components["ligand"]
    solvent = benzene_system.components["solvent"]
    comp_resids = {ligand: np.array([0]), solvent: np.array([1, 2, 3])}

    component_residues = PlainMDSetupUnit._get_component_residues(
        comp_resids=comp_resids,
        chemical_system=benzene_system,
    )
    assert component_residues == {"ligand": [0], "solvent": [1, 2, 3]}
    # plain ints, so the setup results serialise
    assert all(type(r) is int for rs in component_residues.values() for r in rs)


def test_get_restrained_atoms(T4_protein_component, benzene_modifications):
    """The heavy atoms of the small molecules and the protein, without the
    protein's waters and ions or the solvent."""
    chemical_system = openfe.ChemicalSystem(
        {
            "protein": T4_protein_component,
            "ligand": benzene_modifications["benzene"],
            "solvent": openfe.SolventComponent(),
        }
    )
    topology = openmm.app.Topology()
    chain = topology.addChain()
    elements = {symbol: openmm.app.Element.getBySymbol(symbol) for symbol in "HCNO"}
    elements["Na"] = openmm.app.Element.getBySymbol("Na")

    def add_residue(name, symbols):
        residue = topology.addResidue(name, chain)
        atoms = [
            topology.addAtom(f"{symbol}{i}", elements[symbol], residue).index
            for i, symbol in enumerate(symbols)
        ]
        return residue.index, atoms

    ala, ala_atoms = add_residue("ALA", ["N", "C", "C", "O", "C", "H"])
    crystal_water, _ = add_residue("HOH", ["O", "H", "H"])
    ion, _ = add_residue("NA", ["Na"])
    ligand, ligand_atoms = add_residue("LIG", ["C", "C", "O", "H"])
    solvent, _ = add_residue("HOH", ["O", "H", "H"])

    state_input = EquilibrationInput(
        index=0,
        state=None,
        system=openmm.System(),
        positions=np.zeros((topology.getNumAtoms(), 3)) * openmm_unit.nanometer,
        topology=topology,
    )
    restrained_atoms = PlainMDEquilibrationUnit._get_restrained_atoms(
        state_input=state_input,
        component_residues={
            "protein": [ala, crystal_water, ion],
            "ligand": [ligand],
            "solvent": [solvent],
        },
        chemical_system=chemical_system,
    )
    assert sorted(restrained_atoms) == ala_atoms[:5] + ligand_atoms[:3]


@pytest.mark.parametrize("step", [-1, 501, 625])
def test_invalid_equilibration_checkpoint_step(step):
    with pytest.raises(ValueError, match="outside the equilibration interval"):
        get_stage_progress(
            stages=PlainMDEquilibrationUnit._get_stages(
                equil_steps_nvt=250,
                equil_steps_npt=250,
            ),
            current_step_count=step,
        )


def test_remaining_equilibration_without_nvt():
    progress = get_stage_progress(
        stages=PlainMDEquilibrationUnit._get_stages(
            equil_steps_nvt=0,
            equil_steps_npt=300,
        ),
        current_step_count=150,
    )
    assert tuple(p.steps_remaining for p in progress) == (0, 50, 100)


@pytest.mark.skipif(
    not os.path.exists(POOCH_CACHE) and not HAS_INTERNET,
    reason="Internet unavailable and test data is not cached locally",
)
class TestPlainMDResume:
    @pytest.fixture
    def protocol_dag(self, vacuum_protocol_settings, benzene_vacuum_system):
        protocol = PlainMDProtocol(
            settings=vacuum_protocol_settings,
        )
        return protocol.create(
            stateA=benzene_vacuum_system, stateB=benzene_vacuum_system, mapping=None
        )

    def test_resume(
        self, protocol_dag, tmp_path, caplog, vacuum_protocol_settings, plain_md_checkpoint_path
    ):
        setup_unit, equil_unit, simulation_unit = list(protocol_dag.protocol_units)
        assert isinstance(setup_unit, PlainMDSetupUnit)
        assert isinstance(equil_unit, PlainMDEquilibrationUnit)
        assert isinstance(simulation_unit, PlainMDSimulationUnit)

        setup_path = tmp_path / "setup"
        equil_path = tmp_path / "equilibration"
        prod_path = tmp_path / "production"
        for path in (setup_path, equil_path, prod_path):
            path.mkdir()

        # dry run the setup unit
        setup_results = setup_unit.run(
            dry=True, scratch_basepath=tmp_path, shared_basepath=tmp_path
        )
        equil_results = equil_unit.run(
            equilibration_inputs=[
                EquilibrationInput(
                    index=0,
                    state=None,
                    system=serialization.deserialize(setup_results["system"]),
                    positions=setup_results["debug"]["positions"],
                    topology=setup_results["debug"]["topology"],
                ),
            ],
            equil_steps_nvt=setup_results["equil_steps_nvt"] or 0,
            equil_steps_npt=setup_results["equil_steps_npt"],
            component_residues=setup_results["component_residues"],
            scratch_basepath=equil_path,
            shared_basepath=equil_path,
        )
        equilibrated = equil_results["equilibrated_states"][0]
        assert equilibrated["equilibration_end_step"] == 500
        # Create a genuine production checkpoint at 2.5 ps (625 steps):
        # the equilibrated XML State contributes the first 500 steps, then
        # we simulate 125 of the 250 production steps.
        checkpoint = (
            prod_path / vacuum_protocol_settings.output_settings.checkpoint_storage_filename
        )
        partial = openmm.app.Simulation(
            setup_results["debug"]["topology"],
            serialization.deserialize(setup_results["system"]),
            openmm.LangevinMiddleIntegrator(
                298.15 * openmm_unit.kelvin,
                1.0 / openmm_unit.picosecond,
                4 * openmm_unit.femtoseconds,
            ),
        )
        partial.loadState(str(equilibrated["equilibrated_state"]))
        partial.step(125)
        partial.saveState(str(checkpoint))
        assert partial.context.getStepCount() == 625
        del partial

        assert PlainMDSimulationUnit._check_restart(
            output_settings=vacuum_protocol_settings.output_settings,
            shared_path=prod_path,
        )
        caplog.clear()
        caplog.set_level(logging.INFO)
        sim_results = simulation_unit.run(
            system=serialization.deserialize(setup_results["system"]),
            topology=setup_results["debug"]["topology"],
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
        assert "Restarting simulation from checkpoint state" in caplog.text
        assert "Running production phase for 125 steps" in caplog.text
        assert "Running NPT equilibration" not in caplog.text
        assert sim_results["nc"].exists()
        assert sim_results["last_checkpoint"] is not None
        assert sim_results["last_checkpoint"].exists()

        # The final checkpoint should contain the total 3 ps, 750 steps.
        final = openmm.app.Simulation(
            setup_results["debug"]["topology"],
            serialization.deserialize(setup_results["system"]),
            openmm.LangevinMiddleIntegrator(
                298.15 * openmm_unit.kelvin,
                1.0 / openmm_unit.picosecond,
                4 * openmm_unit.femtoseconds,
            ),
        )
        final.loadState(str(sim_results["last_checkpoint"]))
        assert final.context.getTime().value_in_unit(openmm_unit.picoseconds) == pytest.approx(3)
        assert final.context.getStepCount() == 750
        del final


@pytest.mark.skipif(
    not os.path.exists(POOCH_CACHE) and not HAS_INTERNET,
    reason="Internet unavailable and test data is not cached locally",
)
def test_resume_equilibration_from_npt_checkpoint(
    vacuum_protocol_settings,
    benzene_vacuum_system,
    plain_md_checkpoint_path,
    tmp_path,
    caplog,
):
    """The legacy 1.5-ps checkpoint (step 375) resumes in the second NPT stage
    and ends at 2 ps.

    Unlike the production test, this intentionally uses the original
    mid-equilibration checkpoint fixture.
    """
    protocol = PlainMDProtocol(settings=vacuum_protocol_settings)
    dag = protocol.create(
        stateA=benzene_vacuum_system,
        stateB=benzene_vacuum_system,
        mapping=None,
    )
    setup_unit, equil_unit, _ = list(dag.protocol_units)
    setup_dir = tmp_path / "setup"
    equil_dir = tmp_path / "equilibration"
    setup_dir.mkdir()
    equil_dir.mkdir()
    setup = setup_unit.run(
        dry=True,
        scratch_basepath=setup_dir,
        shared_basepath=setup_dir,
    )

    checkpoint_name = vacuum_protocol_settings.output_settings.checkpoint_storage_filename
    shutil.copyfile(plain_md_checkpoint_path, equil_dir / checkpoint_name)

    caplog.set_level(logging.INFO)
    result = equil_unit.run(
        equilibration_inputs=[
            EquilibrationInput(
                index=0,
                state=None,
                system=serialization.deserialize(setup["system"]),
                positions=setup["debug"]["positions"],
                topology=setup["debug"]["topology"],
            ),
        ],
        equil_steps_nvt=setup["equil_steps_nvt"] or 0,
        equil_steps_npt=setup["equil_steps_npt"],
        component_residues=setup["component_residues"],
        shared_basepath=equil_dir,
        scratch_basepath=equil_dir,
    )

    state = result["equilibrated_states"][0]

    assert "Restarting simulation from checkpoint state" in caplog.text
    assert "Minimizing systems" not in caplog.text
    assert "Running NVT equilibration" not in caplog.text
    # NPT's 250 steps are split 166/84, so step 375 is 125 steps into the
    # restrained stage
    assert "Running NPT restrained equilibration for 41 steps" in caplog.text
    assert "Running NPT equilibration for 84 steps" in caplog.text
    assert state["equilibration_end_step"] == 500
    assert state["equilibrated_state"].is_file()
    assert state["reinitialize_velocities_for_production"] is False

    final = openmm.app.Simulation(
        setup["debug"]["topology"],
        serialization.deserialize(setup["system"]),
        openmm.LangevinMiddleIntegrator(
            298.15 * openmm_unit.kelvin,
            1.0 / openmm_unit.picosecond,
            4 * openmm_unit.femtoseconds,
        ),
    )
    final.loadState(str(state["equilibrated_state"]))
    assert final.context.getStepCount() == 500
    assert final.context.getTime().value_in_unit(openmm_unit.picoseconds) == pytest.approx(2)
    del final


@pytest.mark.parametrize(
    "barostats, steps, expected",
    [
        pytest.param([False, True], [250, 250], False, id="NVT then NPT: keep"),
        pytest.param([False, True], [250, 0], True, id="NPT skipped: redraw"),
        pytest.param([False, True], [0, 0], True, id="no equilibration: redraw"),
        pytest.param([True, False], [250, 250], True, id="last stage NVT: redraw"),
        pytest.param([True, False], [250, 0], False, id="empty last stage ignored: keep"),
    ],
)
def test_reinitialize_velocities_for_production(barostats, steps, expected):
    stages = [
        EquilibrationStage(
            name=f"stage {i}", steps=n, barostat=barostat, reinitialize_velocities=True
        )
        for i, (barostat, n) in enumerate(zip(barostats, steps))
    ]
    assert PlainMDEquilibrationUnit._reinitialize_velocities_for_production(stages) is expected
