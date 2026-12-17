# This code is part of OpenFE and is licensed under the MIT license.
# For details, see https://github.com/OpenFreeEnergy/openfe
import pathlib

import MDAnalysis as mda
import pytest
from gufe.protocols import execute_DAG
from openff.units import unit

from openfe.protocols import openmm_md

def _shared_dirs(dag_result, tmp_path):
    """
    Get the shared directories of the setup, equilibration and production
    units, and the production unit result.
    """
    assert len(dag_result.protocol_unit_results) == 3
    shared = {}
    for name in ("Setup", "Equilibration", "Simulation"):
        (pur,) = [pur for pur in dag_result.protocol_unit_results if name in pur.name]
        shared[name] = tmp_path / f"shared_{pur.source_key}_attempt_0"
        assert shared[name].is_dir()
        if name == "Simulation":
            production = pur
    return shared["Setup"], shared["Equilibration"], shared["Simulation"], production

@pytest.mark.integration
@pytest.mark.parametrize("platform", ["CPU", "CUDA"])
def test_vacuum_sim(
    benzene_vacuum_system,
    platform,
    available_platforms,
    tmp_path,
):
    if platform not in available_platforms:
        pytest.skip(f"OpenMM Platform: {platform} is not available")

    # Run a vacuum MD simulation and check what files we get.
    settings = openmm_md.PlainMDProtocol.default_settings()
    settings.simulation_settings.equilibration_length_nvt = None
    settings.simulation_settings.equilibration_length = 10 * unit.picosecond
    settings.simulation_settings.production_length = 20 * unit.picosecond
    settings.output_settings.checkpoint_interval = 5 * unit.picosecond
    settings.forcefield_settings.nonbonded_method = "nocutoff"
    settings.engine_settings.compute_platform = platform

    prot = openmm_md.PlainMDProtocol(settings)

    dag = prot.create(
        stateA=benzene_vacuum_system,
        stateB=benzene_vacuum_system,
        mapping=None,
    )

    r = execute_DAG(
        dag,
        shared_basedir=tmp_path,
        scratch_basedir=tmp_path,
        keep_shared=True,
    )

    assert r.ok()

    setup_shared, equil_shared, unit_shared, pur = _shared_dirs(r, tmp_path)

    # check the files: equilibration writes the structures, production the
    # trajectory, log and checkpoint
    for file in ["equil_npt.pdb", "minimized.pdb"]:
        assert (equil_shared / file).exists()
    for file in ["simulation.xtc", "simulation.log", "checkpoint.xml"]:
        assert (unit_shared / file).exists()

    # NVT PDB should not exist
    assert not (equil_shared / "equil_nvt.pdb").exists()

    # check that the output file paths are correct
    assert pur.outputs["system_pdb"] == setup_shared / "system.pdb"
    assert pur.outputs["minimized_pdb"] == equil_shared / "minimized.pdb"
    assert pur.outputs["nc"] == unit_shared / "simulation.xtc"
    assert pur.outputs["last_checkpoint"] == unit_shared / "checkpoint.xml"
    assert pur.outputs["npt_equil_pdb"] == equil_shared / "equil_npt.pdb"
    assert pur.outputs["nvt_equil_pdb"] is None

    # Check that the residue name is correct
    univ = mda.Universe(pur.outputs["npt_equil_pdb"])
    assert univ.atoms.resnames[0] == "LIG"
    assert univ.atoms.resnums[0] == 1


@pytest.mark.integration
@pytest.mark.parametrize("platform", ["CUDA"])
def test_complex_solvent_sim_gpu(
    benzene_complex_system,
    platform,
    available_platforms,
    tmp_path,
):
    if platform not in available_platforms:
        pytest.skip(f"OpenMM Platform: {platform} is not available")

    # Run an MD simulation and check what files we get.
    settings = openmm_md.PlainMDProtocol.default_settings()
    settings.simulation_settings.equilibration_length_nvt = 50 * unit.picosecond
    settings.simulation_settings.equilibration_length = 50 * unit.picosecond
    settings.simulation_settings.production_length = 100 * unit.picosecond
    settings.output_settings.checkpoint_interval = 10 * unit.picosecond
    settings.engine_settings.compute_platform = platform

    prot = openmm_md.PlainMDProtocol(settings)

    dag = prot.create(
        stateA=benzene_complex_system,
        stateB=benzene_complex_system,
        mapping=None,
    )

    r = execute_DAG(
        dag,
        shared_basedir=tmp_path,
        scratch_basedir=tmp_path,
        keep_shared=True,
    )

    assert r.ok()

    setup_shared, equil_shared, unit_shared, pur = _shared_dirs(r, tmp_path)

    # check the files: equilibration writes the structures, production the
    # trajectory, log and checkpoint
    for file in ["equil_nvt.pdb", "equil_npt.pdb", "minimized.pdb"]:
        assert (equil_shared / file).exists()
    for file in ["checkpoint.xml", "simulation.xtc", "simulation.log"]:
        assert (unit_shared / file).exists()

    # check that the output file paths are correct
    assert pur.outputs["system_pdb"] == setup_shared / "system.pdb"
    assert pur.outputs["minimized_pdb"] == equil_shared / "minimized.pdb"
    assert pur.outputs["nc"] == unit_shared / "simulation.xtc"
    assert pur.outputs["last_checkpoint"] == unit_shared / "checkpoint.xml"
    assert pur.outputs["nvt_equil_pdb"] == equil_shared / "equil_nvt.pdb"
    assert pur.outputs["npt_equil_pdb"] == equil_shared / "equil_npt.pdb"
