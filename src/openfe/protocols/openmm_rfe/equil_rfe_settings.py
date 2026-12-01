# This code is part of OpenFE and is licensed under the MIT license.
# For details, see https://github.com/OpenFreeEnergy/openfe
"""Equilibrium Relative Free Energy Protocol input settings.

This module implements the necessary settings necessary to run relative free
energies using :class:`openfe.protocols.openmm_rfe.equil_rfe_methods.py`

"""

from __future__ import annotations

from typing import Literal, Self

from gufe.settings import (
    OpenMMSystemGeneratorFFSettings,
    Settings,
    SettingsBaseModel,
    ThermoSettings,
)
from gufe.settings.typing import NanometerQuantity
from openff.units import unit
from pydantic import ConfigDict, field_validator, model_validator

from openfe.protocols.openmm_utils.omm_settings import (
    IntegratorSettings,
    MultiStateOutputSettings,
    MultiStateSimulationSettings,
    OpenFFPartialChargeSettings,
    OpenMMEngineSettings,
    OpenMMSolvationSettings,
)
from openfe.protocols.restraint_utils.settings import SpringConstantLinearQuantity


class LambdaSettings(SettingsBaseModel):
    model_config = ConfigDict(extra="ignore", arbitrary_types_allowed=True)

    """Lambda schedule settings.

    Settings controlling the lambda schedule, these include the switching
    function type, and the number of windows.
    """
    lambda_functions: Literal["default", "namd", "quarters"] = "default"
    """
    Key of which pre-defined switching functions to use for alchemical mutation.
    Default 'default'.
    """
    lambda_windows: int = 11
    """Number of lambda windows to calculate. Default 11."""


class AlchemicalSettings(SettingsBaseModel):
    model_config = ConfigDict(extra="ignore", arbitrary_types_allowed=True)

    """Settings for the alchemical protocol

    This describes the creation of the hybrid system.
    """

    endstate_dispersion_correction: bool = False
    """
    Whether to have extra unsampled endstate windows for long range
    correction. Default False.
    """

    # alchemical settings
    use_dispersion_correction: bool = False
    """
    Whether to use dispersion correction in the hybrid topology state.
    Default False.
    """
    softcore_LJ: Literal["gapsys", "beutler"]
    """
    Whether to use the LJ softcore function as defined by Gapsys et al.
    JCTC 2012, or the one by Beutler et al. Chem. Phys. Lett. 1994.
    Default 'gapsys'.
    """
    softcore_alpha: float = 0.85
    """Softcore alpha parameter. Default 0.85"""
    turn_off_core_unique_exceptions: bool = True
    """
    Whether to turn off interactions for new exceptions (not just 1,4s)
    at lambda 0 and old exceptions at lambda 1 between unique atoms and core
    atoms. If False they are present in the nonbonded force. Default True.
    """
    explicit_charge_correction: bool = False
    """
    Whether to explicitly account for a charge difference during the
    alchemical transformation by transforming a water to a counterion
    of the opposite charge of the formal charge difference.

    Please note that this feature is currently in beta and poorly tested.

    Absolute charge changes greater than 1 are
    currently not supported.

    Default False.
    """
    explicit_charge_correction_cutoff: NanometerQuantity = 0.8 * unit.nanometer
    """
    The minimum distance from the system solutes from which an
    alchemical water can be chosen. Default 0.8 * unit.nanometer.
    """


class RelativeHybridTopologyProtocolSettings(Settings):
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
    """Parameters to set up the force field with OpenMM Force Fields."""
    thermo_settings: ThermoSettings
    """Settings for thermodynamic parameters."""

    # Things for creating the systems
    solvation_settings: OpenMMSolvationSettings
    """Settings for solvating the system."""
    partial_charge_settings: OpenFFPartialChargeSettings
    """Settings for assigning partial charges to small molecules."""

    # Alchemical settings
    lambda_settings: LambdaSettings
    """
    Lambda protocol settings including lambda windows and lambda functions.
    """
    alchemical_settings: AlchemicalSettings
    """
    Alchemical protocol settings including soft core scaling.
    """
    simulation_settings: MultiStateSimulationSettings
    """
    Settings for alchemical sampler.
    """

    # MD Engine things
    engine_settings: OpenMMEngineSettings
    """Settings specific to the OpenMM engine such as the compute platform."""

    # Sampling State defining things
    integrator_settings: IntegratorSettings
    """Settings for the integrator such as timestep and barostat settings."""

    output_settings: MultiStateOutputSettings
    """
    Simulation output control settings.
    """


class MetalRestraintSettings(SettingsBaseModel):
    """
    Settings for restraining metal atoms in a ProteinComponent to their
    coordinating atoms.

    Each metal atom is restrained to each of its coordinating atoms using
    a flat-bottom harmonic distance restraint centered on the
    metal-coordinating atom distance found in the input structure:

    .. math::

       U(r) = \\frac{k}{2} \\max(0, |r - r_0| - w)^2

    where :math:`k` is the ``spring_constant``, :math:`w` the
    ``flat_bottom_width``, and :math:`r_0` the distance in the input
    structure.

    The restraints are applied identically in both end states and are
    not alchemically scaled.
    """

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    metal_atoms: list[int] = []
    """
    Indices of the metal atoms to restrain, as indexed in the
    ProteinComponent (i.e. 0-based index of the atom in the input
    structure). If empty, no restraints are applied. Default [].
    """
    coordinating_atoms: list[list[int]] | None = None
    """
    Optional explicit definition of the coordinating atoms for each metal.
    If defined, this must be a list of the same length as ``metal_atoms``,
    where each entry is a list of ProteinComponent atom indices to restrain
    the corresponding metal atom to. If ``None``, coordinating atoms are
    automatically detected as any atom of the ``coordinating_elements``
    within ``coordination_cutoff`` of the metal atom. Default None.
    """
    coordination_cutoff: NanometerQuantity = 0.3 * unit.nanometer
    """
    The cutoff distance used to automatically detect coordinating atoms.
    Only used if ``coordinating_atoms`` is ``None``.
    Default 0.3 * unit.nanometer.
    """
    coordinating_elements: list[str] = ["N", "O", "S"]
    """
    The element symbols considered when automatically detecting
    coordinating atoms. Only used if ``coordinating_atoms`` is ``None``.
    Default ["N", "O", "S"].
    """
    spring_constant: SpringConstantLinearQuantity = (
        5000.0 * unit.kilojoule_per_mole / unit.nanometer**2
    )
    """
    The spring constant of the distance restraints.
    Default 5000 kJ/mol/nm^2.
    """
    flat_bottom_width: NanometerQuantity = 0.0 * unit.nanometer
    """
    The half-width of the flat-bottom region around the reference
    distance within which no restraint energy is applied.
    A value of zero gives a purely harmonic restraint.
    Default 0.0 * unit.nanometer.
    """

    @field_validator("metal_atoms")
    def unique_non_negative_metal_atoms(cls, v):
        if any(i < 0 for i in v):
            raise ValueError("metal_atoms must be non-negative indices.")
        if len(set(v)) != len(v):
            raise ValueError("metal_atoms must not contain duplicate indices.")
        return v

    @field_validator("coordinating_atoms")
    def non_empty_coordinating_atoms(cls, v):
        if v is None:
            return v
        for entry in v:
            if len(entry) == 0:
                errmsg = "Each entry of coordinating_atoms must contain at least one atom index."
                raise ValueError(errmsg)
            if any(i < 0 for i in entry):
                raise ValueError("coordinating_atoms must be non-negative indices.")
            if len(set(entry)) != len(entry):
                errmsg = "Each entry of coordinating_atoms must not contain duplicate indices."
                raise ValueError(errmsg)
        return v

    @field_validator("coordination_cutoff", "spring_constant")
    def must_be_positive(cls, v):
        if v.m <= 0:
            raise ValueError(f"Value must be positive, got {v}.")
        return v

    @field_validator("flat_bottom_width")
    def must_be_zero_or_positive(cls, v):
        if v.m < 0:
            raise ValueError(f"flat_bottom_width must be zero or positive, got {v}.")
        return v

    @field_validator("coordinating_elements")
    def non_empty_elements(cls, v):
        if len(v) == 0:
            raise ValueError("coordinating_elements must not be empty.")
        return v

    @model_validator(mode="after")
    def check_coordinating_atoms_length(self) -> Self:
        if self.coordinating_atoms is not None and len(self.coordinating_atoms) != len(
            self.metal_atoms
        ):
            errmsg = (
                "coordinating_atoms must have one entry per metal atom: "
                f"got {len(self.coordinating_atoms)} entries for "
                f"{len(self.metal_atoms)} metal atoms."
            )
            raise ValueError(errmsg)
        return self


class RelativeHybridTopologyMetalRestraintProtocolSettings(RelativeHybridTopologyProtocolSettings):
    """
    Settings for the
    :class:`openfe.protocols.openmm_rfe.RelativeHybridTopologyMetalRestraintProtocol`.
    """

    metal_restraint_settings: MetalRestraintSettings
    """
    Settings defining the restraints applied to user-specified metal
    atoms in the ProteinComponent.
    """
