# This code is part of OpenFE and is licensed under the MIT license.
# For details, see https://github.com/OpenFreeEnergy/openfe
import copy
import gzip
import logging
import os
import re
import sys
from importlib import resources
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from gufe import ChemicalSystem
from gufe.components.errors import ComponentValidationError
from gufe.protocols.errors import ProtocolValidationError
from gufe.settings import OpenMMSystemGeneratorFFSettings, ThermoSettings
from numpy.testing import assert_allclose, assert_equal
from openff.toolkit import ForceField
from openff.toolkit import Molecule as OFFMol
from openff.toolkit.utils.toolkit_registry import ToolkitRegistry
from openff.toolkit.utils.toolkits import RDKitToolkitWrapper
from openff.units import unit
from openff.units.openmm import ensure_quantity, from_openmm, to_openmm
from openmm import MonteCarloBarostat, MonteCarloMembraneBarostat, NonbondedForce, app
from openmm import unit as ommunit
from openmmtools import multistate
from pymbar.utils import ParameterError

import openfe
from openfe.data._registry import POOCH_CACHE
from openfe.protocols.openmm_rfe.equil_rfe_settings import (
    IntegratorSettings,
    OpenMMSolvationSettings,
)
from openfe.protocols.openmm_utils import (
    charge_generation,
    multistate_analysis,
    omm_settings,
    settings_validation,
    system_creation,
    system_validation,
)
from openfe.protocols.openmm_utils.charge_generation import (
    HAS_ESPALOMA_CHARGE,
    HAS_NAGL,
    HAS_OPENEYE,
)
from openfe.protocols.openmm_utils.offmolecule_utils import (
    _get_offmol_metadata,
    _set_offmol_metadata,
    assign_offmol_residue_metadata,
)

from ..conftest import HAS_INTERNET


@pytest.mark.parametrize(
    "padding, number_solv, box_vectors, box_size",
    [
        [1.2 * unit.nanometer, 20, 20 * np.identity(3) * unit.angstrom, [2, 2, 2] * unit.angstrom],
        [1.2 * unit.nanometer, None, None, [2, 2, 2] * unit.angstrom],
        [1.2 * unit.nanometer, None, 20 * np.identity(3) * unit.angstrom, None],
        [1.2 * unit.nanometer, 20, None, None],
    ],
)
def test_validate_ommsolvation_settings_unique_settings(
    padding, number_solv, box_vectors, box_size
):
    settings = OpenMMSolvationSettings(
        solvent_padding=padding,
        number_of_solvent_molecules=number_solv,
        box_vectors=box_vectors,
        box_size=box_size,
    )

    errmsg = "Only one of solvent_padding, number_of_solvent_molecules,"
    with pytest.raises(ValueError, match=errmsg):
        settings_validation.validate_openmm_solvation_settings(settings)


@pytest.mark.parametrize(
    "box_vectors, box_size",
    [
        [20 * np.identity(3) * unit.angstrom, None],
        [None, [2, 2, 2] * unit.angstrom],
    ],
)
def test_validate_ommsolvation_settings_shape_conflicts(
    box_vectors,
    box_size,
):
    settings = OpenMMSolvationSettings(
        solvent_padding=None,
        box_vectors=box_vectors,
        box_size=box_size,
        box_shape="cube",
    )

    errmsg = "box_shape cannot be defined alongside either box_size"
    with pytest.raises(ValueError, match=errmsg):
        settings_validation.validate_openmm_solvation_settings(settings)


def test_validate_timestep():
    with pytest.raises(ValueError, match="too large for hydrogen mass"):
        settings_validation.validate_timestep(2.0, 4.0 * unit.femtoseconds)


@pytest.mark.parametrize(
    "s,ts,mc,es",
    [
        [5 * unit.nanoseconds, 4 * unit.femtoseconds, 250, 1250000],
        [1 * unit.nanoseconds, 4 * unit.femtoseconds, 250, 250000],
        [1 * unit.picoseconds, 2 * unit.femtoseconds, 250, 500],
    ],
)
def test_get_simsteps(s, ts, mc, es):
    sim_steps = settings_validation.get_simsteps(s, ts, mc)

    assert sim_steps == es


def test_get_simsteps_indivisible_simtime():
    errmsg = "Simulation time not divisible by timestep"
    timelength = 1.003 * unit.picosecond
    with pytest.raises(ValueError, match=errmsg):
        settings_validation.get_simsteps(timelength, 2 * unit.femtoseconds, 100)


def test_mc_indivisible():
    errmsg = "Simulation time 1.0 ps should contain"
    timelength = 1 * unit.picoseconds
    with pytest.raises(ValueError, match=errmsg):
        settings_validation.get_simsteps(timelength, 2 * unit.femtoseconds, 1000)


def test_get_alchemical_components(benzene_modifications, T4_protein_component):
    stateA = openfe.ChemicalSystem(
        {
            "A": benzene_modifications["benzene"],
            "B": benzene_modifications["toluene"],
            "P": T4_protein_component,
            "S": openfe.SolventComponent(smiles="C"),
        }
    )
    stateB = openfe.ChemicalSystem(
        {
            "A": benzene_modifications["benzene"],
            "B": benzene_modifications["benzonitrile"],
            "P": T4_protein_component,
            "S": openfe.SolventComponent(),
        }
    )

    alchem_comps = system_validation.get_alchemical_components(stateA, stateB)

    assert len(alchem_comps["stateA"]) == 2
    assert benzene_modifications["toluene"] in alchem_comps["stateA"]
    assert openfe.SolventComponent(smiles="C") in alchem_comps["stateA"]
    assert len(alchem_comps["stateB"]) == 2
    assert benzene_modifications["benzonitrile"] in alchem_comps["stateB"]
    assert openfe.SolventComponent() in alchem_comps["stateB"]


def test_duplicate_chemical_components(benzene_modifications):
    stateA = openfe.ChemicalSystem(
        {
            "A": benzene_modifications["toluene"],
            "B": benzene_modifications["toluene"],
        }
    )
    stateB = openfe.ChemicalSystem({"A": benzene_modifications["toluene"]})

    errmsg = "state A components B:"

    with pytest.raises(ValueError, match=errmsg):
        system_validation.get_alchemical_components(stateA, stateB)


def test_validate_solvent_nocutoff(benzene_modifications):
    state = openfe.ChemicalSystem(
        {"A": benzene_modifications["toluene"], "S": openfe.SolventComponent()}
    )

    with pytest.raises(ValueError, match="nocutoff cannot be used"):
        system_validation.validate_solvent(state, "nocutoff")


def test_validate_solvent_multiple_solvent(benzene_modifications):
    state = openfe.ChemicalSystem(
        {
            "A": benzene_modifications["toluene"],
            "S": openfe.SolventComponent(),
            "S2": openfe.SolventComponent(),
        }
    )

    with pytest.raises(ValueError, match="Multiple SolventComponent"):
        system_validation.validate_solvent(state, "pme")


def test_validate_solvent_multiple_solvated(benzene_modifications, a2a_protein_membrane_component):
    state = openfe.ChemicalSystem(
        {
            "A": benzene_modifications["toluene"],
            "S": a2a_protein_membrane_component,
            "S2": a2a_protein_membrane_component,
        }
    )

    with pytest.raises(ValueError, match="Multiple SolvatedPDBComponent"):
        system_validation.validate_solvent(state, "pme")


def test_not_water_solvent(benzene_modifications):
    state = openfe.ChemicalSystem(
        {"A": benzene_modifications["toluene"], "S": openfe.SolventComponent(smiles="C")}
    )

    with pytest.raises(ValueError, match="Non water solvent"):
        system_validation.validate_solvent(state, "pme")


def test_multiple_proteins(T4_protein_component):
    state = openfe.ChemicalSystem({"A": T4_protein_component, "B": T4_protein_component})

    with pytest.raises(ValueError, match="Multiple ProteinComponent"):
        system_validation.validate_protein(state)


def test_membrane_protein_warns_with_non_membrane_barostat(a2a_protein_membrane_component):
    state = openfe.ChemicalSystem({"A": a2a_protein_membrane_component})
    with pytest.warns(UserWarning, match="ProteinMembraneComponent"):
        system_validation.validate_barostat(
            state,
            barostat="MonteCarloBarostat",
        )


def test_non_membrane_protein_warns_with_membrane_barostat(T4_protein_component):
    state = openfe.ChemicalSystem({"A": T4_protein_component})
    with pytest.warns(UserWarning, match="MonteCarloMembraneBarostat"):
        system_validation.validate_barostat(
            state,
            barostat="MonteCarloMembraneBarostat",
        )


def test_get_components_gas(benzene_modifications):
    state = openfe.ChemicalSystem(
        {
            "A": benzene_modifications["benzene"],
            "B": benzene_modifications["toluene"],
        }
    )

    s, p, mols = system_validation.get_components(state)

    assert s is None
    assert p is None
    assert len(mols) == 2


def test_components_solvent(benzene_modifications):
    state = openfe.ChemicalSystem(
        {
            "S": openfe.SolventComponent(),
            "A": benzene_modifications["benzene"],
            "B": benzene_modifications["toluene"],
        }
    )

    s, p, mols = system_validation.get_components(state)

    assert s == openfe.SolventComponent()
    assert p is None
    assert len(mols) == 2


def test_components_complex(T4_protein_component, benzene_modifications):
    state = openfe.ChemicalSystem(
        {
            "S": openfe.SolventComponent(),
            "A": benzene_modifications["benzene"],
            "B": benzene_modifications["toluene"],
            "P": T4_protein_component,
        }
    )

    s, p, mols = system_validation.get_components(state)

    assert s == openfe.SolventComponent()
    assert p == T4_protein_component
    assert len(mols) == 2


def test_validate_chemical_system(a2a_protein_membrane_pdb):
    inflated_box_vectors = (
        np.asarray(
            [
                [1000, 0, 0],
                [0, 1000, 0],
                [0, 0, 1000],
            ]
        )
        * unit.nanometer
    )

    with gzip.open(a2a_protein_membrane_pdb, "rb") as f:
        comp = openfe.ProteinMembraneComponent.from_pdb_file(
            f, name="a2a", box_vectors=inflated_box_vectors
        )

    chemical_system = openfe.ChemicalSystem({"protein": comp}, name="A")

    errmsg = "Component protein from ChemicalSystem A failed validation"
    with pytest.raises(ComponentValidationError, match=errmsg):
        system_validation.validate_chemical_system(chemical_system)


@pytest.fixture(scope="module")
def get_settings():
    forcefield_settings = OpenMMSystemGeneratorFFSettings()
    integrator_settings = IntegratorSettings()
    thermo_settings = ThermoSettings(
        temperature=298.15 * unit.kelvin,
        pressure=1 * unit.bar,
    )

    return forcefield_settings, integrator_settings, thermo_settings


class TestFEAnalysis:
    # Note: class scope _will_ cause this to segfault - the reporter has to close
    @pytest.fixture(scope="function")
    def reporter(self):
        with resources.as_file(resources.files("openfe.tests.data.openmm_rfe")) as d:
            ncfile = str(d / "vacuum_nocoord.nc")

        with resources.as_file(resources.files("openfe.tests.data.openmm_rfe")) as d:
            chkfile = str(d / "vacuum_nocoord_checkpoint.nc")

        r = multistate.MultiStateReporter(storage=ncfile, checkpoint_storage=chkfile)
        try:
            yield r
        finally:
            r.close()

    @pytest.fixture()
    def analyzer(self, reporter):
        return multistate_analysis.MultistateEquilFEAnalysis(
            reporter,
            sampling_method="repex",
            result_units=unit.kilocalorie_per_mole,
        )

    def test_free_energies(self, analyzer):
        ret_dict = analyzer.unit_results_dict
        assert len(ret_dict.items()) == 7
        assert pytest.approx(ret_dict["unit_estimate"].m) == -47.9606
        # more variation when using bootstrap errors so we need a loser tolerance
        assert pytest.approx(ret_dict["unit_estimate_error"].m, rel=1e4) == 0.0251
        # forward and reverse (since we do this ourselves)
        assert_allclose(
            ret_dict['forward_and_reverse_energies']['fractions'],
            np.array(
                [
                    0.08988764, 0.191011, 0.292135, 0.393258, 0.494382,
                    0.595506, 0.696629, 0.797753, 0.898876, 1.0
                ]
            ),
            rtol=1e-04,
        )  # fmt: skip
        assert_allclose(
            ret_dict["forward_and_reverse_energies"]["forward_DGs"].m,
            np.array(
                [
                    -47.823889, -47.905875, -47.935716, -47.951184, -47.971532,
                    -47.949007, -47.938932, -47.936925, -47.951239, -47.960623,
                ]
            ),
            rtol=1e-04,
        )  # fmt: skip
        assert_allclose(
            ret_dict["forward_and_reverse_energies"]["forward_dDGs"].m,
            np.array(
                [
                    0.077645, 0.054695, 0.044680, 0.03947, 0.034822,
                    0.033443, 0.030793, 0.028777, 0.026683, 0.026199,
                ]
            ),
            rtol=5e-01,
        )  # fmt: skip
        assert_allclose(
            ret_dict["forward_and_reverse_energies"]["reverse_DGs"].m,
            np.array(
                [
                    -48.0018, -48.00823 , -48.012272, -47.974658, -47.96017,
                    -47.961262, -47.971833, -47.971134, -47.971301, -47.960623,
                ]
            ),
            rtol=1e-04,
        )  # fmt: skip
        assert_allclose(
            ret_dict["forward_and_reverse_energies"]["reverse_dDGs"].m,
            np.array(
                [
                    0.088335, 0.059483, 0.046254, 0.041504, 0.03877,
                    0.035495, 0.031981, 0.029707, 0.027095, 0.026296,
                ]
            ),
            rtol=5e-01,
        )  # fmt: skip

    def test_forward_reverse_uln_to_ukln_to_uln_conversion(self, analyzer):
        def _recreate_ukln(analyzer):
            """
            Helper method to recreate u_kln the same way openmmtools does.
            """
            energy_data = list(analyzer._read_energies(truncate_max_n_iterations=True))
            (
                sampled_energy_matrix,
                unsampled_energy_matrix,
                neighborhoods,
                replicas_state_indices,
            ) = energy_data
            number_equilibrated, g_t, Neff_max = analyzer._get_equilibration_data(
                sampled_energy_matrix, neighborhoods, replicas_state_indices
            )
            for i, energies in enumerate(energy_data):
                energies = multistate.utils.remove_unequilibrated_data(
                    energies, number_equilibrated, -1
                )
                energy_data[i] = multistate.utils.subsample_data_along_axis(energies, g_t, -1)
            sampled_energy_matrix, unsampled_energy_matrix, neighborhood, replicas_state_indices = (
                energy_data
            )
            return sampled_energy_matrix

        u_ln = analyzer.analyzer._unbiased_decorrelated_u_ln
        N_l = analyzer.analyzer._unbiased_decorrelated_N_l

        u_kln = analyzer._get_ukln_from_uln(u_ln, len(N_l), N_l[0])

        assert (u_kln == _recreate_ukln(analyzer.analyzer)).all()

        new_u_ln = analyzer._get_uln_from_ukln(u_kln)

        assert (new_u_ln == u_ln).all()

    def test_ukln_from_uln_errors(self, analyzer):
        # Check the exceptions we could raise ahead of the conversion
        u_ln = np.zeros((2, 100))

        errmsg = r"u_ln shape \(2, 100\) is not compatible with n_states 3"
        with pytest.raises(ValueError, match=errmsg):
            analyzer._get_ukln_from_uln(u_ln, 3, 100)

        errmsg = r"u_ln shape \(2, 100\) is not compatible with n_states 2 and num_samples 75"
        with pytest.raises(ValueError, match=errmsg):
            analyzer._get_ukln_from_uln(u_ln, 2, 75)

    @pytest.mark.parametrize("fail_on_call", [1, 2], ids=["forward_fails", "reverse_fails"])
    def test_forward_and_reverse_nan_on_mbar_failure(self, analyzer, fail_on_call):
        """
        If MBAR fails for *either* the forward or reverse estimate of a given
        fraction of the uncorrelated samples, NaN is recorded for *both*
        directions at that fraction (too few effective samples to trust either)
        and the rest of the analysis is still returned, rather than discarding
        everything by returning ``None``.

        The two parametrizations inject the failure into the lowest fraction's
        forward estimate (call 1) and reverse estimate (call 2) respectively.
        """
        original = type(analyzer)._get_free_energy
        state = {"calls": 0}

        def flaky_get_free_energy(analyzer_arg, u_ln, N_l, bootstraps, return_units):
            state["calls"] += 1
            # Fail the forward (call 1) or reverse (call 2) estimate of the
            # lowest fraction, mimicking an MBAR convergence failure on sparse
            # data in one of the two directions.
            if state["calls"] == fail_on_call:
                raise ParameterError("forced low-fraction MBAR failure")
            return original(analyzer_arg, u_ln, N_l, bootstraps, return_units)

        with mock.patch.object(analyzer, "_get_free_energy", flaky_get_free_energy):
            with pytest.warns(UserWarning, match="Could not obtain a free energy estimate"):
                ret = analyzer.get_forward_and_reverse_analysis(num_samples=10)

        # The analysis is still returned rather than being discarded.
        assert ret is not None

        forward_DGs = ret["forward_DGs"].m
        forward_dDGs = ret["forward_dDGs"].m
        reverse_DGs = ret["reverse_DGs"].m
        reverse_dDGs = ret["reverse_dDGs"].m

        # A failure in either direction -> NaN for both directions (value and
        # error) at the lowest fraction.
        assert np.isnan(forward_DGs[0])
        assert np.isnan(forward_dDGs[0])
        assert np.isnan(reverse_DGs[0])
        assert np.isnan(reverse_dDGs[0])
        # Every higher fraction is finite in both directions.
        assert np.all(np.isfinite(forward_DGs[1:]))
        assert np.all(np.isfinite(reverse_DGs[1:]))
        # The fractions axis is preserved at the full requested length.
        assert len(ret["fractions"]) == 10

    def test_forward_and_reverse_none_on_final_fraction_failure(self, analyzer):
        """
        If MBAR fails for the final fraction (1.0, the full set of uncorrelated
        samples), the whole analysis is discarded (returns ``None``), since that
        estimate is the reported free energy and anchors the convergence plot.
        """
        # The final fraction uses every column of the decorrelated energy
        # matrix, so its forward/reverse slices span the full width. Failing on
        # that width targets the fraction-1.0 estimate regardless of num_samples.
        full_width = analyzer.analyzer._unbiased_decorrelated_u_ln.shape[1]
        original = type(analyzer)._get_free_energy

        def flaky_get_free_energy(analyzer_arg, u_ln, N_l, bootstraps, return_units):
            if u_ln.shape[1] == full_width:
                raise ParameterError("forced full-data MBAR failure")
            return original(analyzer_arg, u_ln, N_l, bootstraps, return_units)

        with mock.patch.object(analyzer, "_get_free_energy", flaky_get_free_energy):
            with pytest.warns(UserWarning, match="full set of uncorrelated samples"):
                ret = analyzer.get_forward_and_reverse_analysis(num_samples=10)

        assert ret is None

    def test_plots(self, analyzer, tmp_path):
        analyzer.plot(filepath=Path(tmp_path), filename_prefix="")
        assert Path(tmp_path / "forward_reverse_convergence.png").is_file()
        assert Path(tmp_path / "mbar_overlap_matrix.png").is_file()
        assert Path(tmp_path / "replica_exchange_matrix.png").is_file()
        assert Path(tmp_path / "replica_state_timeseries.png").is_file()

    def test_plot_convergence_bad_units(self, analyzer):
        with pytest.raises(ValueError, match="Unknown plotting units"):
            openfe.analysis.plotting.plot_convergence(
                analyzer.forward_and_reverse_free_energies,
                unit.nanometer,
            )

    def test_analyze_unknown_method_warning_and_error(self, reporter):
        with pytest.warns(UserWarning, match="Unknown sampling method"):
            ana = multistate_analysis.MultistateEquilFEAnalysis(
                reporter,
                sampling_method="replex",
                result_units=unit.kilocalorie_per_mole,
            )

        with pytest.raises(ValueError, match="Exchange matrix"):
            ana.replica_exchange_statistics


class TestSystemCreation:
    def test_system_generator_nosolv_nocache(self, get_settings):
        ffsets, intsets, thermosets = get_settings
        generator = system_creation.get_system_generator(ffsets, thermosets, intsets, None, False)
        assert generator.barostat is None
        assert generator.template_generator._cache is None
        assert not generator.postprocess_system

        forcefield_kwargs = {
            "constraints": app.HBonds,
            "rigidWater": True,
            "removeCMMotion": False,
            "hydrogenMass": 3.0 * ommunit.amu,
        }
        assert generator.forcefield_kwargs == forcefield_kwargs
        periodic_kwargs = {
            "nonbondedMethod": app.PME,
            "nonbondedCutoff": 0.9 * ommunit.nanometer,
        }
        nonperiodic_kwargs = {"nonbondedMethod": app.NoCutoff}
        assert generator.nonperiodic_forcefield_kwargs == nonperiodic_kwargs
        assert generator.periodic_forcefield_kwargs == periodic_kwargs

    def test_system_generator_solv_cache(self, get_settings):
        ffsets, intsets, thermosets = get_settings

        thermosets.temperature = 320 * unit.kelvin
        thermosets.pressure = 1.25 * unit.bar
        intsets.barostat_frequency = 200 * unit.timestep
        generator = system_creation.get_system_generator(
            ffsets, thermosets, intsets, Path("./db.json"), True
        )

        # Check barostat conditions
        assert isinstance(generator.barostat, MonteCarloBarostat)

        pressure = ensure_quantity(generator.barostat.getDefaultPressure(), "openff")
        temperature = ensure_quantity(generator.barostat.getDefaultTemperature(), "openff")
        assert pressure.m == pytest.approx(1.25)
        assert pressure.units == unit.bar
        assert temperature.m == pytest.approx(320)
        assert temperature.units == unit.kelvin
        assert generator.barostat.getFrequency() == 200

        # Check cache file
        assert generator.template_generator._cache == "db.json"

    def test_system_generator_membrane(self, get_settings):
        ffsets, intsets, thermosets = get_settings

        thermosets.temperature = 320 * unit.kelvin
        thermosets.pressure = 1.25 * unit.bar
        intsets.barostat = "MonteCarloMembraneBarostat"
        intsets.barostat_frequency = 200 * unit.timestep
        generator = system_creation.get_system_generator(
            ffsets, thermosets, intsets, Path("./db.json"), True
        )

        # Check barostat conditions
        assert isinstance(generator.barostat, MonteCarloMembraneBarostat)

        pressure = ensure_quantity(generator.barostat.getDefaultPressure(), "openff")
        temperature = ensure_quantity(generator.barostat.getDefaultTemperature(), "openff")
        assert pressure.m == pytest.approx(1.25)
        assert pressure.units == unit.bar
        assert temperature.m == pytest.approx(320)
        assert temperature.units == unit.kelvin
        assert generator.barostat.getFrequency() == 200

    def test_get_omm_modeller_complex(
        self,
        T4_protein_component,
        benzene_modifications,
        get_settings,
    ):
        ffsets, intsets, thermosets = get_settings
        generator = system_creation.get_system_generator(ffsets, thermosets, intsets, None, True)

        smc = benzene_modifications["toluene"]
        mol = smc.to_openff()
        generator.create_system(mol.to_topology().to_openmm(), molecules=[mol])

        model, comp_resids = system_creation.get_omm_modeller(
            T4_protein_component,
            openfe.SolventComponent(),
            {smc: mol},
            generator.forcefield,
            OpenMMSolvationSettings(),
        )

        resids = [r for r in model.topology.residues()]
        assert resids[163].name == "NME"
        assert resids[164].name == "UNK"
        assert resids[165].name == "HOH"
        assert_equal(comp_resids[T4_protein_component], np.linspace(0, 163, 164))
        assert_equal(comp_resids[smc], np.array([164]))
        assert_equal(
            comp_resids[openfe.SolventComponent()],
            np.linspace(165, len(resids) - 1, len(resids) - 165),
        )

    def test_get_omm_modeller_membrane_box(
        self,
        a2a_protein_membrane_component,
        a2a_ligands,
        get_settings,
    ):
        ffsets, intsets, thermosets = get_settings
        intsets.barostat = "MonteCarloMembraneBarostat"
        ffsets.forcefields = [
            "amber/ff14SB.xml",
            "amber/tip3p_standard.xml",
            "amber/tip3p_HFE_multivalent.xml",
            "amber/lipid17_merged.xml",
            "amber/phosaa10.xml",
        ]
        generator = system_creation.get_system_generator(ffsets, thermosets, intsets, None, True)

        smc = a2a_ligands[0]
        mol = smc.to_openff()
        generator.create_system(mol.to_topology().to_openmm(), molecules=[mol])

        model, comp_resids = system_creation.get_omm_modeller(
            a2a_protein_membrane_component,
            a2a_protein_membrane_component,
            {smc: mol},
            generator.forcefield,
            OpenMMSolvationSettings(),
        )

        # Check the number of particles hasn't changed
        assert model.topology.getNumAtoms() == 39426

        # check residue contents
        residues = [r for r in model.topology.residues()]
        # No waters should have been added / removed
        # Note: waters are renamed to HOH
        water_residues = [r for r in residues if r.name == "HOH"]
        assert len(water_residues) == 7782

        # Should be one ligand
        ligand_residues = [r for r in residues if r.name == "UNK"]
        assert len(ligand_residues) == 1

        # Should be one sodium, no chloride
        sodium_residues = [r for r in residues if r.name == "NA"]
        assert len(sodium_residues) == 1
        chloride_residues = [r for r in residues if r.name == "CL"]
        assert len(chloride_residues) == 0

        # Check the periodic box vectors are the same
        box_modeller = model.topology.getPeriodicBoxVectors()
        box_protein = a2a_protein_membrane_component.box_vectors

        assert np.allclose(box_modeller, to_openmm(box_protein), atol=1e-6)

    @pytest.fixture(scope="module")
    def ligand_mol_and_generator(self, get_settings):
        # Create offmol
        offmol = OFFMol.from_smiles("[O-]C=O")
        offmol.generate_conformers()
        offmol.assign_partial_charges(partial_charge_method="am1bcc")
        smc = openfe.SmallMoleculeComponent.from_openff(offmol)

        ffsets, intsets, thermosets = get_settings
        generator = system_creation.get_system_generator(ffsets, thermosets, intsets, None, True)

        # Register offmol in generator
        generator.create_system(offmol.to_topology().to_openmm(), molecules=[offmol])

        return (offmol, smc, generator)

    def test_get_omm_modeller_ligand_no_neutralize(self, ligand_mol_and_generator):
        offmol, smc, generator = ligand_mol_and_generator

        model, comp_resids = system_creation.get_omm_modeller(
            None,
            openfe.SolventComponent(neutralize=False),
            {smc: offmol},
            generator.forcefield,
            OpenMMSolvationSettings(),
        )

        system = generator.create_system(
            model.topology,
            molecules=[offmol],
        )

        # Now let's check the total charge
        nonbonded = [f for f in system.getForces() if isinstance(f, NonbondedForce)][0]

        charge = 0 * ommunit.elementary_charge

        for i in range(system.getNumParticles()):
            c, s, e = nonbonded.getParticleParameters(i)
            charge += c

        charge = ensure_quantity(charge, "openff")

        assert pytest.approx(charge.m) == -1.0

    @pytest.mark.parametrize(
        "n_expected, neutralize, shape",
        [[400, False, "cube"], [399, True, "dodecahedron"], [400, False, "octahedron"]],
    )
    def test_omm_modeller_ligand_n_solv(
        self, ligand_mol_and_generator, n_expected, neutralize, shape
    ):
        offmol, smc, generator = ligand_mol_and_generator

        solv_settings = OpenMMSolvationSettings(
            solvent_padding=None,
            number_of_solvent_molecules=400,
            box_vectors=None,
            box_size=None,
            box_shape=shape,
        )

        model, comp_resids = system_creation.get_omm_modeller(
            None,
            openfe.SolventComponent(
                neutralize=neutralize,
                ion_concentration=0 * unit.molar,
            ),
            {smc: offmol},
            generator.forcefield,
            solv_settings,
        )

        waters = [r for r in model.topology.residues() if r.name == "HOH"]
        assert len(waters) == n_expected

    def test_omm_modeller_box_size(self, ligand_mol_and_generator):
        offmol, smc, generator = ligand_mol_and_generator

        solv_settings = OpenMMSolvationSettings(
            solvent_padding=None,
            number_of_solvent_molecules=None,
            box_vectors=None,
            box_size=[2, 2, 2] * unit.nanometer,
            box_shape=None,
        )

        model, comp_resids = system_creation.get_omm_modeller(
            None,
            openfe.SolventComponent(),
            {smc: offmol},
            generator.forcefield,
            solv_settings,
        )

        vectors = model.topology.getPeriodicBoxVectors()

        assert_allclose(
            from_openmm(vectors),
            [[2, 0, 0], [0, 2, 0], [0, 0, 2]] * unit.nanometer,
        )

    def test_omm_modeller_box_vectors(self, ligand_mol_and_generator):
        offmol, smc, generator = ligand_mol_and_generator

        solv_settings = OpenMMSolvationSettings(
            solvent_padding=None,
            number_of_solvent_molecules=None,
            box_vectors=[[2, 0, 0], [0, 2, 0], [0, 0, 5]] * unit.nanometer,
            box_size=None,
            box_shape=None,
        )

        model, comp_resids = system_creation.get_omm_modeller(
            None,
            openfe.SolventComponent(),
            {smc: offmol},
            generator.forcefield,
            solv_settings,
        )

        vectors = model.topology.getPeriodicBoxVectors()

        assert_allclose(
            from_openmm(vectors),
            [[2, 0, 0], [0, 2, 0], [0, 0, 5]] * unit.nanometer,
        )


def test_convert_steps_per_iteration():
    sim = omm_settings.MultiStateSimulationSettings(
        equilibration_length="10 ps",
        production_length="10 ps",
        time_per_iteration="1.0 ps",
    )
    inty = omm_settings.IntegratorSettings(timestep="4 fs")

    spi = settings_validation.convert_steps_per_iteration(sim, inty)

    assert spi == 250


def test_convert_steps_per_iteration_failure():
    sim = omm_settings.MultiStateSimulationSettings(
        equilibration_length="10 ps",
        production_length="10 ps",
        time_per_iteration="1.0 ps",
    )
    inty = omm_settings.IntegratorSettings(timestep="3 fs")

    with pytest.raises(ValueError, match="does not evenly divide"):
        settings_validation.convert_steps_per_iteration(sim, inty)


def test_convert_real_time_analysis_iterations():
    sim = omm_settings.MultiStateSimulationSettings(
        equilibration_length="10 ps",
        production_length="10 ps",
        time_per_iteration="1.0 ps",
        real_time_analysis_interval="250 ps",
        real_time_analysis_minimum_time="500 ps",
    )

    rta_its, rta_min_its = settings_validation.convert_real_time_analysis_iterations(sim)

    assert rta_its == 250, 500


def test_convert_real_time_analysis_iterations_interval_fail():
    # shouldn't like 250.5 ps / 1.0 ps
    sim = omm_settings.MultiStateSimulationSettings(
        equilibration_length="10 ps",
        production_length="10 ps",
        time_per_iteration="1.0 ps",
        real_time_analysis_interval="250.5 ps",
        real_time_analysis_minimum_time="500 ps",
    )

    with pytest.raises(ValueError, match="does not evenly divide"):
        settings_validation.convert_real_time_analysis_iterations(sim)


def test_convert_real_time_analysis_iterations_min_interval_fail():
    # shouldn't like 500.5 ps / 1 ps
    sim = omm_settings.MultiStateSimulationSettings(
        equilibration_length="10 ps",
        production_length="10 ps",
        time_per_iteration="1.0 ps",
        real_time_analysis_interval="250 ps",
        real_time_analysis_minimum_time="500.5 ps",
    )

    with pytest.raises(ValueError, match="does not evenly divide"):
        settings_validation.convert_real_time_analysis_iterations(sim)


def test_convert_real_time_analysis_iterations_None():
    sim = omm_settings.MultiStateSimulationSettings(
        equilibration_length="10 ps",
        production_length="10 ps",
        time_per_iteration="1.0 ps",
        real_time_analysis_interval=None,
        real_time_analysis_minimum_time="500 ps",
    )

    rta_its, rta_min_its = settings_validation.convert_real_time_analysis_iterations(sim)

    assert rta_its is None
    assert rta_min_its is None


def test_convert_target_error_from_kcal_per_mole_to_kT():
    kT = settings_validation.convert_target_error_from_kcal_per_mole_to_kT(
        temperature=298.15 * unit.kelvin,
        target_error=0.12 * unit.kilocalorie_per_mole,
    )

    assert kT == pytest.approx(0.20253681663365392)


def test_convert_target_error_from_kcal_per_mole_to_kT_zero():
    # special case, 0 input gives 0 output
    kT = settings_validation.convert_target_error_from_kcal_per_mole_to_kT(
        temperature=298.15 * unit.kelvin,
        target_error=0.0 * unit.kilocalorie_per_mole,
    )

    assert kT == 0.0


class TestOFFPartialCharge:
    @pytest.fixture(scope="function")
    def uncharged_mol(self, CN_molecule):
        return CN_molecule.to_openff()

    @pytest.mark.parametrize("overwrite", [True, False])
    def test_offmol_chg_gen_charged_overwrite(self, overwrite, uncharged_mol):
        chg = [1 for _ in range(len(uncharged_mol.atoms))] * unit.elementary_charge

        uncharged_mol.partial_charges = copy.deepcopy(chg)

        charge_generation.assign_offmol_partial_charges(
            uncharged_mol,
            overwrite=overwrite,
            method="am1bcc",
            toolkit_backend="ambertools",
            generate_n_conformers=None,
            nagl_model=None,
        )

        assert np.allclose(uncharged_mol.partial_charges, chg) != overwrite

    def test_unknown_method(self, uncharged_mol):
        with pytest.raises(ValueError, match="Unknown partial charge method"):
            charge_generation.assign_offmol_partial_charges(
                uncharged_mol,
                overwrite=False,
                method="foo",
                toolkit_backend="ambertools",
                generate_n_conformers=None,
                nagl_model=None,
            )

    @pytest.mark.parametrize(
        "method, backend",
        [
            ["am1bcc", "rdkit"],
            ["am1bccelf10", "ambertools"],
            ["nagl", "bar"],
            ["espaloma", "openeye"],
        ],
    )
    def test_incompatible_backend_am1bcc(self, method, backend, uncharged_mol):
        with pytest.raises(ValueError, match="Selected toolkit_backend"):
            charge_generation.assign_offmol_partial_charges(
                uncharged_mol,
                overwrite=False,
                method=method,
                toolkit_backend=backend,
                generate_n_conformers=None,
                nagl_model=None,
            )

    def test_no_conformers(self, uncharged_mol):
        uncharged_mol._conformers = None

        with pytest.raises(ValueError, match="No conformers"):
            charge_generation.assign_offmol_partial_charges(
                uncharged_mol,
                overwrite=False,
                method="am1bcc",
                toolkit_backend="ambertools",
                generate_n_conformers=None,
                nagl_model=None,
            )

    def test_too_many_existing_conformers(self, uncharged_mol):
        uncharged_mol.generate_conformers(
            n_conformers=2,
            rms_cutoff=0.001 * unit.angstrom,
            toolkit_registry=RDKitToolkitWrapper(),
        )

        with pytest.raises(ValueError, match="too many conformers"):
            charge_generation.assign_offmol_partial_charges(
                uncharged_mol,
                overwrite=False,
                method="am1bcc",
                toolkit_backend="ambertools",
                generate_n_conformers=None,
                nagl_model=None,
            )

    def test_too_many_requested_conformers(self, uncharged_mol):
        with pytest.raises(ValueError, match="5 conformers were requested"):
            charge_generation.assign_offmol_partial_charges(
                uncharged_mol,
                overwrite=False,
                method="am1bcc",
                toolkit_backend="ambertools",
                generate_n_conformers=5,
                nagl_model=None,
            )

    def test_am1bcc_no_conformer(self, uncharged_mol):
        uncharged_mol._conformers = None

        with pytest.raises(ValueError, match="at least one conformer"):
            charge_generation.assign_offmol_am1bcc_charges(
                uncharged_mol,
                partial_charge_method="am1bcc",
                toolkit_registry=ToolkitRegistry([RDKitToolkitWrapper()]),
            )

    @pytest.mark.slow
    def test_am1bcc_conformer_nochange(self, eg5_ligands_uncharged):
        lig = eg5_ligands_uncharged[0].to_openff()

        conf = copy.deepcopy(lig.conformers)

        # Get charges without conf generation
        charge_generation.assign_offmol_partial_charges(
            lig,
            overwrite=False,
            method="am1bcc",
            toolkit_backend="ambertools",
            generate_n_conformers=None,
            nagl_model=None,
        )

        # check the conformation hasn't changed
        assert_allclose(conf, lig.conformers)

        # copy the charges to check that the conf gen will change things
        charges = copy.deepcopy(lig.partial_charges)

        # now with conformer generation
        charge_generation.assign_offmol_partial_charges(
            lig,
            overwrite=True,
            method="am1bcc",
            toolkit_backend="ambertools",
            generate_n_conformers=1,
            nagl_model=None,
        )

        # conformer shouldn't have changed
        assert_allclose(conf, lig.conformers)

        # but the charges should have
        assert not np.allclose(charges, lig.partial_charges)

    @pytest.mark.skipif(
        not HAS_NAGL or HAS_OPENEYE, reason="NAGL is not available or oechem is installed"
    )
    def test_latest_production_nagl(self, uncharged_mol):
        """We expect to find a NAGL model and be able to generate partial charges with it."""
        charge_generation.assign_offmol_partial_charges(
            uncharged_mol,
            overwrite=False,
            method="nagl",
            toolkit_backend="rdkit",
            generate_n_conformers=None,
            nagl_model=None,
        )
        assert uncharged_mol.partial_charges.units == "elementary_charge"

    @pytest.mark.skipif(
        not HAS_NAGL or HAS_OPENEYE, reason="NAGL is not available or oechem is installed"
    )
    def test_no_production_nagl(self, uncharged_mol):
        """Cleanly handle the case where a NAGL model isn't found."""
        with mock.patch(
            "openfe.protocols.openmm_utils.charge_generation.get_models_by_type", return_value=[]
        ):
            with pytest.raises(ValueError, match="No production am1bcc NAGL"):
                charge_generation.assign_offmol_partial_charges(
                    uncharged_mol,
                    overwrite=False,
                    method="nagl",
                    toolkit_backend="rdkit",
                    generate_n_conformers=None,
                    nagl_model=None,
                )

    # Note: skipping nagl tests on macos/darwin due to known issues
    # see: https://github.com/openforcefield/openff-nagl/issues/78
    @pytest.mark.parametrize(
        "method, backend, ref_key, confs",
        [
            ("am1bcc", "ambertools", "ambertools", None),
            pytest.param(
                "am1bcc",
                "openeye",
                "openeye",
                None,
                marks=pytest.mark.skipif(
                    not HAS_OPENEYE,
                    reason="needs oechem",
                ),
            ),
            pytest.param(
                "am1bccelf10",
                "openeye",
                "openeye",
                500,
                marks=pytest.mark.skipif(
                    not HAS_OPENEYE,
                    reason="needs oechem",
                ),
            ),
            pytest.param(
                "nagl",
                "rdkit",
                "nagl",
                None,
                marks=pytest.mark.skipif(
                    not HAS_NAGL or HAS_OPENEYE or sys.platform.startswith("darwin"),
                    reason="needs NAGL (without oechem) and/or on macos",
                ),
            ),
            pytest.param(
                "nagl",
                "ambertools",
                "nagl",
                None,
                marks=pytest.mark.skipif(
                    not HAS_NAGL or HAS_OPENEYE or sys.platform.startswith("darwin"),
                    reason="needs NAGL (without oechem) and/or on macos",
                ),
            ),
            pytest.param(
                "nagl",
                "openeye",
                "nagl",
                None,
                marks=pytest.mark.skipif(
                    not HAS_NAGL or not HAS_OPENEYE or sys.platform.startswith("darwin"),
                    reason="needs NAGL and oechem and not on macos",
                ),
            ),
            pytest.param(
                "espaloma",
                "rdkit",
                "espaloma",
                None,
                marks=pytest.mark.skipif(
                    not HAS_ESPALOMA_CHARGE,
                    reason="needs espaloma charge",
                ),
            ),
            pytest.param(
                "espaloma",
                "ambertools",
                "espaloma",
                None,
                marks=pytest.mark.skipif(
                    not HAS_ESPALOMA_CHARGE,
                    reason="needs espaloma charge",
                ),
            ),
        ],
    )
    def test_am1bcc_reference(
        self,
        uncharged_mol,
        method,
        backend,
        ref_key,
        confs,
        am1bcc_ref_charges,
    ):
        """
        Check partial charge generation using what would
        be intended default settings for a CN molecule
        """
        charge_generation.assign_offmol_partial_charges(
            uncharged_mol,
            overwrite=False,
            method=method,
            toolkit_backend=backend,
            generate_n_conformers=None,
            nagl_model="openff-gnn-am1bcc-0.1.0-rc.1.pt",
        )

        assert_allclose(
            am1bcc_ref_charges[ref_key],
            uncharged_mol.partial_charges,
            rtol=1e-4,
        )

    @pytest.mark.skipif(not HAS_OPENEYE, reason="OEToolkit is not available")
    def test_nagl_oechem_not_openeye_error(self, uncharged_mol):
        errmsg = "OpenEye toolkit is installed but not used in the OpenFF toolkit registry."
        with pytest.raises(ValueError, match=errmsg):
            charge_generation.assign_offmol_partial_charges(
                uncharged_mol,
                overwrite=False,
                method="nagl",
                toolkit_backend="rdkit",
                generate_n_conformers=None,
                nagl_model=None,
            )

    @pytest.mark.skipif(
        HAS_OPENEYE, reason="NAGL does not work with OpenEye when using the rdkit backend"
    )
    def test_nagl_import_error(self, monkeypatch, uncharged_mol):
        monkeypatch.setattr(
            sys.modules["openfe.protocols.openmm_utils.charge_generation"],
            "HAS_NAGL",
            False,
        )

        with pytest.raises(ImportError, match="NAGL toolkit is not available"):
            charge_generation.assign_offmol_partial_charges(
                uncharged_mol,
                overwrite=False,
                method="nagl",
                toolkit_backend="rdkit",
                generate_n_conformers=None,
                nagl_model=None,
            )

    def test_espaloma_import_error(self, monkeypatch, uncharged_mol):
        monkeypatch.setattr(
            sys.modules["openfe.protocols.openmm_utils.charge_generation"],
            "HAS_ESPALOMA_CHARGE",
            False,
        )

        with pytest.raises(ImportError, match="Espaloma"):
            charge_generation.assign_offmol_partial_charges(
                uncharged_mol,
                overwrite=False,
                method="espaloma",
                toolkit_backend="rdkit",
                generate_n_conformers=None,
                nagl_model=None,
            )

    def test_openeye_import_error(self, monkeypatch, uncharged_mol):
        monkeypatch.setattr(
            sys.modules["openfe.protocols.openmm_utils.charge_generation"],
            "HAS_OPENEYE",
            False,
        )

        with pytest.raises(ImportError, match="OpenEye is not available"):
            charge_generation.assign_offmol_partial_charges(
                uncharged_mol,
                overwrite=False,
                method="am1bcc",
                toolkit_backend="openeye",
                generate_n_conformers=None,
                nagl_model=None,
            )

    @pytest.mark.parametrize("forcefields", [None, []])
    def test_forcefield_missing_ff(self, uncharged_mol, forcefields):
        # Make sure an error is raised if we forget to pass a force field to charge with
        with pytest.raises(
            ValueError,
            match="The forcefield method requires a force field or list of force fields' to be provided via `forcefields`.",
        ):
            charge_generation.assign_offmol_partial_charges(
                uncharged_mol,
                overwrite=False,
                method="forcefield",
                toolkit_backend="rdkit",
                generate_n_conformers=None,
                nagl_model=None,
                forcefields=forcefields,
            )

    def test_forcefields_wrong_method(self, uncharged_mol):
        # Make sure an error is raised if we pass in some forcefields but the method isn't forcefield
        with pytest.raises(
            ValueError,
            match="The `forcefields` option is only valid with the `forcefield` charge method, but got am1bcc.",
        ):
            charge_generation.assign_offmol_partial_charges(
                uncharged_mol,
                overwrite=False,
                method="am1bcc",
                toolkit_backend="ambertools",
                generate_n_conformers=None,
                nagl_model=None,
                forcefields=["openff-2.0.0.offxml"],
            )

    def test_forcefield_charges_library(self, uncharged_mol):
        # Make sure that the forcefield method can assign charges from a library
        # Create a force field with a charge library for the molecule using a force field with an AM1BCC handler as well
        ff = ForceField("openff-2.0.0.offxml")
        lib_handler = ff.get_parameter_handler("LibraryCharges")
        # add the new parameter
        charged_mol = copy.deepcopy(uncharged_mol)
        dummy_charges = np.zeros(charged_mol.n_atoms) * unit.e
        # no other method should assign all zero charges
        charged_mol.partial_charges = dummy_charges
        lib_param = lib_handler._INFOTYPE.from_molecule(charged_mol)
        lib_handler.add_parameter(parameter=lib_param)
        del charged_mol
        charge_generation.assign_offmol_partial_charges(
            uncharged_mol,
            overwrite=False,
            method="forcefield",
            toolkit_backend="rdkit",
            generate_n_conformers=None,
            nagl_model=None,
            forcefields=[ff.to_string()],
        )

        assert_allclose(uncharged_mol.partial_charges.m, dummy_charges.m)

    @pytest.mark.skipif(not HAS_NAGL, reason="NAGL is not available")
    def test_forcefield_nagl_charges(self, uncharged_mol):
        # Make sure that the forcefield method can assign charges from a NAGL model
        opc = ForceField("opc-1.0.0.offxml")
        charge_generation.assign_offmol_partial_charges(
            uncharged_mol,
            overwrite=False,
            method="forcefield",
            toolkit_backend="rdkit",
            generate_n_conformers=None,
            # set the model to none this should use the model define in the force field.
            nagl_model=None,
            # use a force field that has a NAGL handler and another redundant force field file
            # this is also testing that missing the file extension doesn't break the code
            forcefields=["openff-2.3.0", opc.to_string()],
        )

        assert uncharged_mol.partial_charges is not None

        # get the reference charges to compare with
        ff = ForceField("openff-2.3.0.offxml")
        nagl_model = ff.get_parameter_handler("NAGLCharges").model_file
        copy_mol = copy.deepcopy(uncharged_mol)
        copy_mol.partial_charges = None
        copy_mol.assign_partial_charges(partial_charge_method=nagl_model)

        assert_allclose(uncharged_mol.partial_charges.m, copy_mol.partial_charges.m, rtol=1e-4)

    def test_forcefield_charges_vsites(self):
        # Test assigning partial charges to a molecule with virtual sites using the forcefield method
        offmol = OFFMol.from_smiles("O")
        offmol.generate_conformers()
        with pytest.warns(
            UserWarning,
            match="Found a VirtualSiteHandler: VirtualSites in the force field, base charges before applying the virtual site handler will be assigned to the molecule.",
        ):
            charge_generation.assign_offmol_partial_charges(
                offmol,
                overwrite=False,
                method="forcefield",
                toolkit_backend="rdkit",
                generate_n_conformers=None,
                nagl_model=None,
                forcefields=["tip4p_fb.offxml"],
            )
        # the libary charges for water in tip4p_fb.offxml are all zero, so we expect the charges to be zero
        assert_allclose(offmol.partial_charges.m, np.array([0.0, 0.0, 0.0]), rtol=1e-4)

    def test_bulk_raise_errors(self, bodipy_molecules):
        # Make sure that bulk charge assignment caches errors and returns a helpful error message when it fails
        with pytest.raises(
            ExceptionGroup,
            match="Partial charge generation failed for 2 molecules",
        ):
            charge_generation.bulk_assign_partial_charges(
                bodipy_molecules,
                overwrite=False,
                # there should be no bcc for Boron, so this should fail for all molecules
                method="am1bcc",
                toolkit_backend="ambertools",
                generate_n_conformers=None,
                nagl_model=None,
                processors=1,
                raise_errors=True,
            )

    @pytest.mark.slow
    def test_bulk_raise_errors_multi_processors(self, bodipy_molecules):
        # Make sure that bulk charge assignment caches errors and returns a helpful error message when it fails
        # when using multiple processors
        with pytest.raises(
            ExceptionGroup,
            match="Partial charge generation failed for 2 molecules",
        ):
            charge_generation.bulk_assign_partial_charges(
                bodipy_molecules,
                overwrite=False,
                # there should be no bcc for Boron, so this should fail for all molecules
                method="am1bcc",
                toolkit_backend="ambertools",
                generate_n_conformers=None,
                nagl_model=None,
                processors=2,
                raise_errors=True,
            )

    def test_bulk_ignore_errors(self, bodipy_molecules):
        # Make sure errors are ignored when raise_errors=False
        # and that a warning is used to indicate that some molecules failed to generate charges
        with pytest.warns(
            RuntimeWarning,
            match="Partial charge generation failed for 2 molecules, ",
        ):
            results = charge_generation.bulk_assign_partial_charges(
                bodipy_molecules,
                overwrite=False,
                # there should be no bcc for Boron, so this should fail for all molecules
                method="am1bcc",
                toolkit_backend="ambertools",
                generate_n_conformers=None,
                nagl_model=None,
                processors=1,
                raise_errors=False,
            )
            # it should be an empty list since all molecules failed to generate charges
            assert not results


@pytest.mark.slow
@pytest.mark.skipif(
    not os.path.exists(POOCH_CACHE) and not HAS_INTERNET,
    reason="Internet seems to be unavailable and test data is not cached locally.",
)
def test_forward_backwards_failure(simulation_nc):
    rep = multistate.multistatereporter.MultiStateReporter(simulation_nc, open_mode="r")
    ana = multistate_analysis.MultistateEquilFEAnalysis(
        rep,
        sampling_method="repex",
        result_units=unit.kilocalorie_per_mole,
    )

    with mock.patch(
        "openfe.protocols.openmm_utils.multistate_analysis.MultistateEquilFEAnalysis._get_free_energy",
        side_effect=ParameterError,
    ):
        ret = ana.get_forward_and_reverse_analysis()

    assert ret is None


def test_get_metadata_inconsistent_warns(caplog):
    mol = OFFMol.from_smiles("CC")
    _set_offmol_metadata(mol, "residue_name", "LIG")
    mol.atoms[0].metadata["residue_name"] = "COF"

    with caplog.at_level(logging.WARNING):
        result = _get_offmol_metadata(mol, "residue_name")

    assert result is None
    assert "Inconsistent metadata" in caplog.text


def test_set_metadata_none_clears():
    mol = OFFMol.from_smiles("CC")
    _set_offmol_metadata(mol, "residue_name", "LIG")
    _set_offmol_metadata(mol, "residue_name", None)
    assert all("residue_name" not in a.metadata for a in mol.atoms)


class TestAssignOffmolResidueMetadata:
    # name, is_ligand, preset resname, preset residue number
    _RESIDUE_METADATA_CASES = {
        "single ligand": (
            [("benzene", True, None, None)],
            [("LIG", "1")],
        ),
        "ligand and cofactors": (
            [
                ("benzene", True, None, None),
                ("toluene", False, None, None),
                ("phenol", False, None, None),
            ],
            [("LIG", "1"), ("COF", "2"), ("COF", "3")],
        ),
        "two ligands pool to LIG": (
            [
                ("benzene", True, None, None),
                ("toluene", True, None, None),
                ("phenol", False, None, None),
            ],
            [("LIG", "1"), ("LIG", "2"), ("COF", "3")],
        ),
        "custom cofactor name kept": (
            [("benzene", True, None, None), ("toluene", False, "NAD", None)],
            [("LIG", "1"), ("NAD", "2")],
        ),
        "custom ligand name kept": (
            [("benzene", True, "BNZ", None), ("toluene", False, None, None)],
            [("BNZ", "1"), ("COF", "2")],
        ),
        "cofactor named LIG, ligands fall back to LG1": (
            [
                ("benzene", True, None, None),
                ("toluene", True, None, None),
                ("phenol", False, "LIG", None),
                ("benzonitrile", False, None, None),
            ],
            [("LG1", "1"), ("LG1", "2"), ("LIG", "3"), ("COF", "4")],
        ),
        "ligand named COF, cofactors fall back to CF1": (
            [
                ("benzene", True, "COF", None),
                ("toluene", False, None, None),
                ("phenol", False, None, None),
            ],
            [("COF", "1"), ("CF1", "2"), ("CF1", "3")],
        ),
        "pinned residue number respected": (
            [("benzene", True, None, None), ("toluene", False, None, "5")],
            [("LIG", "1"), ("COF", "5")],
        ),
        "auto residue number steps past a pinned one": (
            [
                ("benzene", True, None, None),
                ("toluene", False, None, "2"),
                ("phenol", False, None, None),
            ],
            [("LIG", "1"), ("COF", "2"), ("COF", "3")],
        ),
    }

    @staticmethod
    def _build_small_molecules(benzene_modifications, specs):
        """Build the small molecules and alchemical components for a test case."""
        small, alchemical = {}, []

        for name, is_ligand, resname, residue_number in specs:
            smc = benzene_modifications[name]
            off = copy.deepcopy(smc.to_openff())

            if resname is not None:
                _set_offmol_metadata(off, "residue_name", resname)
            if residue_number is not None:
                _set_offmol_metadata(off, "residue_number", residue_number)

            small[smc] = off
            if is_ligand:
                alchemical.append(smc)

        return small, alchemical

    @pytest.mark.parametrize(
        "specs, expected",
        _RESIDUE_METADATA_CASES.values(),
        ids=list(_RESIDUE_METADATA_CASES),
    )
    def test_assign_offmol_residue_metadata(self, benzene_modifications, specs, expected):
        small, alchemical = self._build_small_molecules(benzene_modifications, specs)

        assigned = assign_offmol_residue_metadata(small, alchemical)

        for smc, off, (resname, residue_number) in zip(small.keys(), small.values(), expected):
            assert _get_offmol_metadata(off, "residue_name") == resname
            assert _get_offmol_metadata(off, "residue_number") == residue_number
            assert assigned[smc] == resname


class TestChargeValidation:
    """Test validation of nondeterministic partial charge assignment."""

    @pytest.fixture
    def benzene_charged_system(self, benzene_modifications):
        return ChemicalSystem({"ligand": benzene_modifications["benzene"]}, name="charged")

    @pytest.fixture
    def benzene_no_charge_system(self, benzene_modifications_uncharged):
        return ChemicalSystem(
            {"ligand": benzene_modifications_uncharged["benzene"]}, name="no charges"
        )

    @pytest.fixture
    def mixed_charge_system(self, benzene_modifications, benzene_modifications_uncharged):
        return ChemicalSystem(
            {
                "benzene": benzene_modifications["benzene"],
                "toluene": benzene_modifications_uncharged["toluene"],
            },
            name="mixed charges",
        )

    @pytest.fixture
    def many_no_charge_system(self, benzene_modifications_uncharged):
        return ChemicalSystem(
            {
                "benzene": benzene_modifications_uncharged["benzene"],
                "toluene": benzene_modifications_uncharged["toluene"],
                "phenol": benzene_modifications_uncharged["phenol"],
            },
            name="many no charges",
        )

    def test_gaff_with_molecule_charges(self, benzene_charged_system):
        system_validation.validate_nondeterministic_charges(
            benzene_charged_system,
            small_molecule_forcefield="gaff-2.11",
            charge_settings=omm_settings.OpenFFPartialChargeSettings(),
        )

    def test_gaff_no_charges(self, benzene_no_charge_system):
        with pytest.raises(
            ProtocolValidationError,
            match=re.escape(
                "The following Components are affected: SmallMoleculeComponent(name=benzene)"
            ),
        ):
            system_validation.validate_nondeterministic_charges(
                benzene_no_charge_system,
                small_molecule_forcefield="gaff-2.11",
                # the default partial charge method is now `forcefield` which will assign charges using am1bcc
                charge_settings=omm_settings.OpenFFPartialChargeSettings(),
            )

    def test_gaff_no_charges_nagl_settings(self, benzene_no_charge_system):
        # If the molecule has no charges and wants to use gaff but has a good charge model it should pass
        system_validation.validate_nondeterministic_charges(
            benzene_no_charge_system,
            small_molecule_forcefield="gaff-2.11",
            charge_settings=omm_settings.OpenFFPartialChargeSettings(
                partial_charge_method="nagl",
            ),
        )

    def test_espaloma_with_molecule_charges(self, benzene_charged_system):
        system_validation.validate_nondeterministic_charges(
            benzene_charged_system,
            small_molecule_forcefield="espaloma-0.3.2",
            charge_settings=omm_settings.OpenFFPartialChargeSettings(),
        )

    def test_espaloma_no_charges(self, benzene_no_charge_system):
        with pytest.raises(
            ProtocolValidationError,
            match=re.escape(
                "The following Components are affected: SmallMoleculeComponent(name=benzene)"
            ),
        ):
            system_validation.validate_nondeterministic_charges(
                benzene_no_charge_system,
                small_molecule_forcefield="espaloma-0.3.2",
                # the default method is now force field which will assign charges using am1bcc
                charge_settings=omm_settings.OpenFFPartialChargeSettings(),
            )

    def test_openff_with_molecule_charges(self, benzene_charged_system):
        # as the molecules have charges this should pass despite the force field having an AM1BBC handler
        system_validation.validate_nondeterministic_charges(
            benzene_charged_system,
            small_molecule_forcefield="openff-2.2.0.offxml",
            charge_settings=omm_settings.OpenFFPartialChargeSettings(),
        )

    @pytest.mark.parametrize(
        "forcefield", ["openff-1.0.0.offxml", "openff-2.2.0.offxml", "openff-2.2.0"]
    )
    def test_openff_no_charges(self, benzene_no_charge_system, forcefield):
        # Test ffs with/out LibraryCharges handler, and with/out .offxml extension
        with pytest.raises(
            ProtocolValidationError,
            match=re.escape(
                "The following Components are affected: SmallMoleculeComponent(name=benzene)"
            ),
        ):
            system_validation.validate_nondeterministic_charges(
                benzene_no_charge_system,
                small_molecule_forcefield=forcefield,
                charge_settings=omm_settings.OpenFFPartialChargeSettings(),
            )

    def test_openff_nagl_no_charges(self, benzene_no_charge_system):
        # openff-2.3.0 has a NAGL handler, so this should pass even though the molecule has no charges
        system_validation.validate_nondeterministic_charges(
            benzene_no_charge_system,
            small_molecule_forcefield="openff-2.3.0.offxml",
            charge_settings=omm_settings.OpenFFPartialChargeSettings(),
        )

    def test_openff_nagl_no_charges_am1_setting(self, benzene_no_charge_system):
        # openff-2.3.0 has a NAGL handler but if the user changes this to am1bcc it should fail since the molecule has no charges
        with pytest.raises(
            ProtocolValidationError,
            match=re.escape(
                "The following Components are affected: SmallMoleculeComponent(name=benzene)"
            ),
        ):
            system_validation.validate_nondeterministic_charges(
                benzene_no_charge_system,
                small_molecule_forcefield="openff-2.3.0.offxml",
                charge_settings=omm_settings.OpenFFPartialChargeSettings(
                    partial_charge_method="am1bcc",
                ),
            )

    def test_openff_lib_charges_no_charges(self, benzene_no_charge_system, benzene_modifications):
        # add some library charges to the force field and test using a string
        benzene = benzene_modifications["benzene"].to_openff()
        # use a force field with an am1bcc handler
        ff = ForceField("openff-2.2.0.offxml")
        lib_charge_handler = ff.get_parameter_handler("LibraryCharges")
        # make a new parameter which covers every atom
        lib_charge = lib_charge_handler._INFOTYPE.from_molecule(benzene)
        # add it to the handler
        lib_charge_handler.add_parameter(parameter=lib_charge)
        # run the validation
        system_validation.validate_nondeterministic_charges(
            benzene_no_charge_system,
            small_molecule_forcefield=ff.to_string(),
            # the default method is now force field which will assign library charges first
            charge_settings=omm_settings.OpenFFPartialChargeSettings(),
        )

    def test_openff_lib_charges_partial_coverage(
        self, benzene_no_charge_system, benzene_modifications
    ):
        # add library charges which only partially covers benzene
        benzene = benzene_modifications["benzene"].to_openff()
        # use a force field with an am1bcc handler
        ff = ForceField("openff-2.2.0.offxml")
        lib_charge_handler = ff.get_parameter_handler("LibraryCharges")
        # make a new parameter which only hits aromatic carbons, but not hydrogen
        lib_charge = lib_charge_handler._INFOTYPE(
            smirks="[c:1][c:2][c:3][c:4][c:5][c:6]",
            charge=[-0.115, -0.115, -0.115, -0.115, -0.115, -0.115] * unit.elementary_charge,
        )
        # add it to the handler
        lib_charge_handler.add_parameter(parameter=lib_charge)
        # run the validation, should raise an error since benzene is not **fully** covered
        with pytest.raises(
            ProtocolValidationError,
            match=re.escape(
                "The following Components are affected: SmallMoleculeComponent(name=benzene)"
            ),
        ):
            system_validation.validate_nondeterministic_charges(
                benzene_no_charge_system,
                small_molecule_forcefield=ff.to_string(),
                charge_settings=omm_settings.OpenFFPartialChargeSettings(),
            )

    def test_openff_mixed_charges(self, mixed_charge_system):
        # make sure an error is raised if not all smcs would have deterministic charges
        with pytest.raises(
            ProtocolValidationError,
            match=re.escape(
                "The following Components are affected: SmallMoleculeComponent(name=toluene)"
            ),
        ):
            system_validation.validate_nondeterministic_charges(
                # pick a force field with an am1bcc handler
                mixed_charge_system,
                small_molecule_forcefield="openff-2.2.0.offxml",
                charge_settings=omm_settings.OpenFFPartialChargeSettings(),
            )

    def test_openff_many_missing_charges(self, many_no_charge_system):
        # make sure an error is raised if not all smcs would have deterministic charges and all smcs are listed in the error message
        with pytest.raises(
            ProtocolValidationError,
            match=re.escape(
                "The following Components are affected: SmallMoleculeComponent(name=benzene), SmallMoleculeComponent(name=toluene), SmallMoleculeComponent(name=phenol)"
            ),
        ):
            system_validation.validate_nondeterministic_charges(
                # pick a force field with an am1bcc handler
                many_no_charge_system,
                small_molecule_forcefield="openff-2.2.0.offxml",
                charge_settings=omm_settings.OpenFFPartialChargeSettings(),
            )

    def test_openff_missing_forcefield(self, benzene_no_charge_system):
        # make sure an error is raised if the force field can not be loaded, e.g. if the user passes a non-existent force field
        with pytest.raises(
            ProtocolValidationError,
            match=re.escape(
                "Could not load force field my_very_fancy_forcefield or my_very_fancy_forcefield.offxml"
            ),
        ):
            system_validation.validate_nondeterministic_charges(
                benzene_no_charge_system,
                small_molecule_forcefield="my_very_fancy_forcefield",
                charge_settings=omm_settings.OpenFFPartialChargeSettings(),
            )

    def test_openff_local_file_with_conflicting_name(self, benzene_no_charge_system, tmp_path):
        # make sure that local offxml files with gaff or esploma in the name can be validated correctly
        ff_file = tmp_path / "openff_gaff_comp-2.3.0.offxml"
        ff = ForceField("openff-2.3.0.offxml")
        ff.to_file(ff_file)
        # validation should pass since the force field has a NAGL handler and the molecule has no charges
        system_validation.validate_nondeterministic_charges(
            benzene_no_charge_system,
            small_molecule_forcefield=str(ff_file),
            charge_settings=omm_settings.OpenFFPartialChargeSettings(),
        )
