# This code is part of OpenFE and is licensed under the MIT license.
# For details, see https://github.com/OpenFreeEnergy/openfe

"""Settings class for equilibrium SepTop Protocols using OpenMM + OpenMMTools

This module implements the necessary settings necessary to run SepTop RBFE
calculations using OpenMM.

See Also
--------
openfe.protocols.openmm_septop.SepTopProtocol
"""

import copy
import warnings
from typing import Any, Optional

import numpy as np
from gufe.settings import (
    OpenMMSystemGeneratorFFSettings,
    SettingsBaseModel,
    ThermoSettings,
)
from gufe.settings.typing import PicosecondQuantity
from openff.units import unit as offunit
from pydantic import Field, field_validator, model_validator

from openfe.protocols.openmm_afe.equil_afe_settings import (
    AlchemicalSettings,
)
from openfe.protocols.openmm_utils.omm_settings import (
    IntegratorSettings,
    MDOutputSettings,
    MDSimulationSettings,
    MultiStateAnalysisSettings,
    MultiStateOutputSettings,
    MultiStateSimulationSettings,
    OpenFFPartialChargeSettings,
    OpenMMEngineSettings,
    OpenMMSolvationSettings,
)
from openfe.protocols.restraint_utils.settings import (
    BaseRestraintSettings,
    BoreschRestraintSettings,
    DihedralRestraintSettings
)


class LambdaSettings(SettingsBaseModel):
    """Lambda schedule settings.

    Defines lists of floats to control various aspects of the alchemical
    transformation.

    Notes
    -----
    * In all cases a lambda value of 0 defines a fully interacting state A and
      a non-interacting state B, whilst a value of 1 defines a fully interacting
      state B and a non-interacting state A.
    * ``lambda_elec``, `lambda_vdw``, and ``lambda_restraints`` must all be of
      the same length, defining all the windows of the transformation.

    """

    # fmt: off
    lambda_elec_A: list[float] = [
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.25, 0.5, 0.75, 1.0,
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    ]
    # fmt: on
    """
    List of floats of the lambda values for the electrostatics of ligand A.
    Zero means fully interacting and 1 means fully decoupled.
    Length of this list needs to match length of lambda_vdw and lambda_restraints.
    """
    # fmt: off
    lambda_elec_B: list[float] = [
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
        1.0, 0.75, 0.5, 0.25, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ]
    # fmt: on
    """
    List of floats of the lambda values for the electrostatics of ligand B.
    Zero means fully interacting and 1 means fully decoupled.
    Length of this list needs to match length of lambda_vdw and
    lambda_restraints.
    """
    # fmt: off
    lambda_vdw_A: list[float] = [
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.14285714285714285, 0.2857142857142857, 0.42857142857142855, 0.5714285714285714, 0.7142857142857142, 0.8571428571428571, 1.0,
    ]
    # fmt: on
    """
    List of floats of lambda values for the van der Waals of ligand A.
    Zero means fully interacting and 1 means fully decoupled.
    Length of this list needs to match length of lambda_elec and
    lambda_restraints.
    """
    # fmt: off
    lambda_vdw_B: list[float] = [
        1.0, 0.8571428571428572, 0.7142857142857143, 0.5714285714285714, 0.4285714285714286, 0.2857142857142858, 0.1428571428571429,
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ]
    # fmt: on
    """
    List of floats of lambda values for the van der Waals of ligand B.
    Zero means fully interacting and 1 means fully decoupled.
    Length of this list needs to match length of lambda_elec and lambda_restraints.
    """
    # fmt: off
    lambda_restraints_A: list[float] = [
        0.0, 0.05, 0.1, 0.3, 0.5, 0.75, 1.0,
        1.0, 1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    ]
    # fmt: on
    """
    List of floats of lambda values for the restraints of ligand A.
    Zero means no restraints are applied and 1 means restraints are fully applied.
    Length of this list needs to match length of lambda_vdw and lambda_elec.
    """
    # fmt: off
    lambda_restraints_B: list[float] = [
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0, 1.0,
        1.0, 0.75, 0.5, 0.3, 0.1, 0.05, 0.0,
    ]
    # fmt: on
    """
    List of floats of lambda values for the restraints of ligand B.
    Zero means no restraints are applied and 1 means restraints are fully applied.
    Length of this list needs to match length of lambda_vdw and lambda_elec.
    """
    # fmt: off
    lambda_dihedral_restraints_A: list[float] = [
        0.0, 0.25, 0.5, 0.75, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    ]
    # fmt: on
    """
    List of floats of lambda values for the dihedral conformational restraints
    of ligand A. Zero means no restraints are applied and 1 means restraints
    are fully applied.

    These are ramped on whilst ligand A is still fully interacting, so that the
    restraint work is small and the ligand cannot change conformer at any point
    along the alchemical path. The restraints stay on through the
    non-interacting end state; their free energy contribution cancels against
    the solvent leg and needs no correction, provided the same schedule and the
    same restraint geometry are used in both legs.

    Length of this list needs to match length of lambda_vdw and lambda_elec.
    """
    # fmt: off
    lambda_dihedral_restraints_B: list[float] = [
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 0.75, 0.5, 0.25, 0.0,
    ]
    # fmt: on
    """
    List of floats of lambda values for the dihedral conformational restraints
    of ligand B. Zero means no restraints are applied and 1 means restraints
    are fully applied.
    Length of this list needs to match length of lambda_vdw and lambda_elec.
    """

    @field_validator(
        "lambda_elec_A",
        "lambda_elec_B",
        "lambda_vdw_A",
        "lambda_vdw_B",
        "lambda_restraints_A",
        "lambda_restraints_B",
        "lambda_dihedral_restraints_A",
        "lambda_dihedral_restraints_B",
    )
    def must_be_between_0_and_1(cls, v):
        for window in v:
            if not 0 <= window <= 1:
                errmsg = (
                    f"Lambda windows must be between 0 and 1, got a window with value {window}."
                )
                raise ValueError(errmsg)
        return v

    @field_validator(
        "lambda_elec_A",
        "lambda_vdw_A",
        "lambda_restraints_A",
        "lambda_dihedral_restraints_A",
    )
    def must_be_monotonically_increasing_A(cls, v):
        difference = np.diff(v)

        monotonic = np.all(difference >= 0)

        if not monotonic:
            errmsg = (
                "The lambda schedule for ligand A is not monotonically"
                f" increasing, got schedule {v}."
            )
            raise ValueError(errmsg)

        return v

    @field_validator(
        "lambda_elec_B",
        "lambda_vdw_B",
        "lambda_restraints_B",
        "lambda_dihedral_restraints_B",
    )
    def must_be_monotonically_decreasing_B(cls, v):
        difference = np.diff(v)

        monotonic = np.all(difference <= 0)

        if not monotonic:
            errmsg = (
                "The lambda schedule for ligand B is not monotonically"
                f" decreasing, got schedule {v}."
            )
            raise ValueError(errmsg)

        return v

    @model_validator(mode="after")
    def dihedral_restraints_on_whilst_decoupled(self):
        for label, elec, vdw, dihedral in (
                ("A", self.lambda_elec_A, self.lambda_vdw_A,
                 self.lambda_dihedral_restraints_A),
                ("B", self.lambda_elec_B, self.lambda_vdw_B,
                 self.lambda_dihedral_restraints_B),
        ):
            for window, (elec_value, vdw_value, dihedral_value) in enumerate(
                    zip(elec, vdw, dihedral, strict=True)
            ):
                if (
                        elec_value > 0.0 or vdw_value > 0.0) and dihedral_value != 1.0:
                    errmsg = (
                        f"lambda_dihedral_restraints_{label} must be 1.0 in every window "
                        f"where ligand {label} is not fully interacting, otherwise the "
                        "restraint contribution no longer cancels between the complex and "
                        f"solvent legs. Window {window} has elec={elec_value}, "
                        f"vdw={vdw_value}, dihedral={dihedral_value}"
                    )
                    raise ValueError(errmsg)
        return self


class SepTopEquilOutputSettings(MDOutputSettings):
    # reporter settings
    output_indices: str = "all"
    """
    Selection string for which part of the system to write coordinates for.
    The SepTop protocol enforces "all" since the full system output is
    required in the complex leg.
    Default "all".
    """
    production_trajectory_filename: Optional[str] = "simulation"
    """
    Basename for the path to the storage file for analysis. The protocol will
    append a '_stateA.xtc' and a '_stateB.xtc' for the output files of the
    respective endstates. Default 'simulation'.
    """
    trajectory_write_interval: PicosecondQuantity = 20.0 * offunit.picosecond
    """
    Frequency to write the xtc file. Default 20 * offunit.picosecond.
    """
    preminimized_structure: Optional[str] = "system"
    """
    Basename for the path to the pdb file of the full pre-minimized systems.
    The protocol will append a '_stateA.pdb' and a '_stateB.pdb' for the output
    files of the respective endstates. Default 'system'.
    """
    minimized_structure: Optional[str] = "minimized"
    """
    Basename for the path to the pdb file of the systems after minimization.
    The protocol will append a '_stateA.pdb' and a '_stateB.pdb' for the output
    files of the respective endstates. Default 'minimized'.
    """
    equil_nvt_structure: Optional[str] = "equil_nvt"
    """
    Basename for the path to the pdb file of the systems after NVT equilibration.
    The protocol will append a '_stateA' and a '_stateB' for the output files
    of the respective endstates. Default 'equil_nvt.pdb'.
    """
    equil_npt_structure: Optional[str] = "equil_npt"
    """
    Basename for the path to the pdb file of the systems after NPT equilibration.
    The protocol will append a '_stateA.pdb' and a '_stateB.pdb' for the output
    files of the respective endstates. Default 'equil_npt'.
    """
    log_output: Optional[str] = "simulation"
    """
    Basename for the filename for writing the log of the MD simulation,
    including timesteps, energies, density, etc.
    The protocol will append a '_stateA.pdb' and a '_stateB.pdb' for the output
    files of the respective endstates. Default 'simulation'.
    """

    @field_validator("output_indices")
    def must_be_all(cls, v):
        if v != "all":
            errmsg = f"Equilibration simulations need to output the full system, got {v}."
            raise ValueError(errmsg)
        return v


class SepTopSettings(SettingsBaseModel):
    """
    Configuration object for ``SepTopProtocol``.

    See Also
    --------
    openfe.protocols.openmm_septop.SepTopProtocol
    """

    protocol_repeats: int
    """
    The number of completely independent repeats of the entire sampling
    process. The mean of the repeats defines the final estimate of FE
    difference, while the variance between repeats is used as the uncertainty.
    """

    @field_validator("protocol_repeats")
    def must_be_positive(cls, v):
        if v <= 0:
            errmsg = f"protocol_repeats must be a positive value, got {v}."
            raise ValueError(errmsg)
        return v

    # Inherited things
    forcefield_settings: OpenMMSystemGeneratorFFSettings
    """Parameters to set up the force field with OpenMM Force Fields"""
    thermo_settings: ThermoSettings
    """Settings for thermodynamic parameters"""

    solvent_solvation_settings: OpenMMSolvationSettings
    """Settings for solvating the solvent system."""

    complex_solvation_settings: OpenMMSolvationSettings
    """Settings for solvating the complex system."""

    # Alchemical settings
    alchemical_settings: AlchemicalSettings
    """
    Alchemical protocol settings.
    """
    solvent_lambda_settings: LambdaSettings
    """
    Settings for controlling the lambda schedule for the different components
    (vdw, elec, restraints) in the solvent.
    """
    complex_lambda_settings: LambdaSettings
    """
    Settings for controlling the lambda schedule for the different components
    (vdw, elec, restraints) in the complex.
    """

    # MD Engine things
    engine_settings: OpenMMEngineSettings
    """
    Settings specific to the OpenMM engine, such as the compute platform.
    """

    # Sampling State defining things
    solvent_integrator_settings: IntegratorSettings
    """
    Settings for controlling the integrator, such as the timestep and
    barostat settings in the solvent.
    """
    complex_integrator_settings: IntegratorSettings
    """
    Settings for controlling the integrator, such as the timestep and
    barostat settings in the complex.
    """

    # Simulation run settings
    complex_equil_simulation_settings: MDSimulationSettings
    """
    Pre-alchemical complex simulation control settings.
    """
    complex_simulation_settings: MultiStateSimulationSettings
    """
    Simulation control settings, including simulation lengths
    for the complex transformation.
    """
    solvent_equil_simulation_settings: MDSimulationSettings
    """
    Pre-alchemical solvent simulation control settings.
    """
    solvent_simulation_settings: MultiStateSimulationSettings
    """
    Simulation control settings, including simulation lengths
    for the solvent transformation.
    """
    complex_equil_output_settings: SepTopEquilOutputSettings
    """
    Simulation output settings for the complex non-alchemical equilibration.
    """
    complex_output_settings: MultiStateOutputSettings
    """
    Simulation output settings for the complex transformation.
    """
    solvent_equil_output_settings: SepTopEquilOutputSettings
    """
    Simulation output settings for the solvent non-alchemical equilibration.
    """
    solvent_output_settings: MultiStateOutputSettings
    """
    Simulation output settings for the solvent transformation.
    """
    partial_charge_settings: OpenFFPartialChargeSettings
    """
    Settings for controlling how to assign partial charges,
    including the partial charge assignment method, and the
    number of conformers used to generate the partial charges.
    """
    solvent_restraint_settings: BaseRestraintSettings
    """
    Settings for the harmonic restraint in the solvent
    """
    complex_restraint_settings_A: BaseRestraintSettings
    """
    Settings for the Boresch restraint applied to ligand A in the complex.
    """
    complex_restraint_settings_B: BaseRestraintSettings
    """
    Settings for the Boresch restraint applied to ligand B in the complex.
    """
    dihedral_restraint_settings_A: DihedralRestraintSettings | None = None
    """
    Settings for the conformational (dihedral) restraints on ligand A, applied
    identically in the complex and solvent legs.
    """
    dihedral_restraint_settings_B: DihedralRestraintSettings | None = None
    """
    Settings for the conformational (dihedral) restraints on ligand B, applied
    identically in the complex and solvent legs.
    """

    @model_validator(mode="before")
    @classmethod
    def allow_legacy_complex_restraint_settings(cls, data: Any) -> Any:
        """
        Allow settings with ``complex_restraint_settings`` (pre openfe v1.13)
        to be loaded by converting it to ``complex_restraint_settings_A``
        and ``complex_restraint_settings_B``.
        """
        if (
            isinstance(data, dict)
            and "complex_restraint_settings" in data
            and "complex_restraint_settings_A" not in data
            and "complex_restraint_settings_B" not in data
        ):
            wmsg = (
                "Loading SepTop settings from `openfe<=1.12` "
                "which uses ``complex_restraint_settings``. "
                "The values of ``complex_restraint_settings`` have been copied over to "
                "``complex_restraint_settings_A`` and ``complex_restraint_settings_B``. "
                "This will no longer be supported in openfe v1.14."
            )
            warnings.warn(wmsg, FutureWarning, stacklevel=2)
            data = dict(data)
            legacy = data.pop("complex_restraint_settings")
            data["complex_restraint_settings_A"] = copy.deepcopy(legacy)
            data["complex_restraint_settings_B"] = copy.deepcopy(legacy)
        return data

    analysis_settings: MultiStateAnalysisSettings = Field(
        default_factory=MultiStateAnalysisSettings
    )
    """
    Settings for the structural analysis of the multistate trajectories
    """
