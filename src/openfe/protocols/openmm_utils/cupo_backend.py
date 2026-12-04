# Copyright (c) 2026 NVIDIA CORPORATION
# SPDX-License-Identifier: MIT
"""Internal RBFE integration using the cuPO converter.

The nonbonded conversion is vendored in ``_cupo_converter``; the cuPO plugin
itself is installed separately. Standard OpenMM does not import cuPO.
Only the tested native-exception, whole-molecule configuration is supported.
"""

from __future__ import annotations

import math
import types
from typing import TYPE_CHECKING, cast

import openmm as mm

from ._cupo_converter import convert_to_plugin
from ._cupo_geometry import bonded_components, check_exception_geometry, exception_pairs

if TYPE_CHECKING:
    from nv_openmm_plugin import NonbondedForce as CuPONonbondedForce

    from ..openmm_rfe.equil_rfe_settings import AlchemicalSettings

SOURCE_PME_EWALD_TOLERANCE = 5e-4
CUPO_BINDING_MODULES = frozenset({"nvplugin", "nv_openmm_plugin.nvplugin"})
UNSUPPORTED_BAROSTAT_TYPES = (
    mm.MonteCarloAnisotropicBarostat,
    mm.MonteCarloFlexibleBarostat,
    mm.MonteCarloMembraneBarostat,
)


class UnsupportedCuPOSystem(ValueError):
    """A requested configuration is outside the validated cuPO integration.

    Notes
    -----
    This exception does not imply that the configuration is unsupported by cuPO
    itself; it identifies the scope of this adapter.
    """


def is_cupo_system(system: mm.System) -> bool:
    """Identify systems containing the supported cuPO nonbonded force.

    Parameters
    ----------
    system : openmm.System
        System whose force types are inspected.

    Returns
    -------
    bool
        Whether a force is an instance of the supported plugin binding.

    Notes
    -----
    The plugin is imported only if a force MRO contains a known binding module.
    Standard OpenMM systems do not trigger a plugin import.
    """
    forces = system.getForces()
    if not any(
        cls.__module__ in CUPO_BINDING_MODULES for force in forces for cls in type(force).__mro__
    ):
        return False
    from nv_openmm_plugin import NonbondedForce

    return any(isinstance(force, NonbondedForce) for force in forces)


def validate_cupo_configuration(
    *,
    system: mm.System | None = None,
    alchemical_settings: AlchemicalSettings | None = None,
    sampler_method: str = "repex",
    endstates: bool = False,
) -> mm.NonbondedForce | None:
    """Validate RBFE options and, when supplied, the source system.

    Parameters
    ----------
    system : openmm.System, optional
        Source system to inspect; omitted for an options-only check.
    alchemical_settings : AlchemicalSettings, optional
        Endpoint and lambda-dependent dispersion-correction settings.
    sampler_method : str, optional
        Sampling method, restricted to replica exchange.
    endstates : bool, optional
        Whether LJPME endpoint correction is requested.

    Returns
    -------
    openmm.NonbondedForce or None
        The single source PME force, or ``None`` for an options-only check.

    Raises
    ------
    UnsupportedCuPOSystem
        If options, pair-force groups, direct-space treatment, pressure control
        or dispersion corrections are outside the validated scope.
    """
    if sampler_method.lower() != "repex":
        raise UnsupportedCuPOSystem("The cuPO prototype validates RBFE replica exchange only")
    if endstates or (
        alchemical_settings is not None and alchemical_settings.endstate_dispersion_correction
    ):
        raise UnsupportedCuPOSystem("cuPO LJPME endpoint correction is not validated")
    if alchemical_settings is not None and alchemical_settings.use_dispersion_correction:
        raise UnsupportedCuPOSystem("cuPO lambda-dependent dispersion correction is not validated")
    if system is None:
        return None
    native = [force for force in system.getForces() if isinstance(force, mm.NonbondedForce)]
    if len(native) != 1 or native[0].getNonbondedMethod() != mm.NonbondedForce.PME:
        raise UnsupportedCuPOSystem(
            "This prototype requires one source PME force; LJPME is unvalidated"
        )
    if not native[0].getIncludeDirectSpace():
        raise UnsupportedCuPOSystem(
            "cuPO conversion requires source direct-space interactions; "
            "IncludeDirectSpace=False is not preserved"
        )
    reciprocal_group = native[0].getReciprocalSpaceForceGroup()
    if reciprocal_group not in (-1, native[0].getForceGroup()):
        raise UnsupportedCuPOSystem(
            "cuPO fusion cannot preserve a separate reciprocal-space force group"
        )
    for force in system.getForces():
        if (
            isinstance(force, mm.CustomNonbondedForce)
            and force.getForceGroup() != native[0].getForceGroup()
        ):
            raise UnsupportedCuPOSystem(
                "Fused cuPO pair terms require one source force group; "
                "independent nonbonded force-group queries are not preserved"
            )
        if isinstance(force, UNSUPPORTED_BAROSTAT_TYPES):
            raise UnsupportedCuPOSystem(
                "cuPO RBFE supports isotropic MonteCarloBarostat pressure control only; "
                "membrane, flexible and anisotropic pressure control are not validated"
            )
        if isinstance(force, mm.CustomNonbondedForce) and force.getUseLongRangeCorrection():
            raise UnsupportedCuPOSystem(
                "Lambda-dependent alchemical dispersion correction is not validated"
            )
    return native[0]


def _validate_source_system(
    system: mm.System, positions: mm.unit.Quantity | None
) -> mm.NonbondedForce:
    """Check source PME settings and native-exception geometry.

    Parameters
    ----------
    system : openmm.System
        Original prepared RBFE system; it is not modified.
    positions : openmm.unit.Quantity or None
        Prepared coordinates with length units. ``None`` is rejected.

    Returns
    -------
    openmm.NonbondedForce
        Validated source PME force.

    Raises
    ------
    UnsupportedCuPOSystem
        If positions are missing, the source settings are unsupported or
        native exceptions connect separate bonded components.
    ValueError
        If the cell, coordinates or exception distances fail geometry checks.
    """
    if positions is None:
        raise UnsupportedCuPOSystem("Native-exception conversion requires input positions")
    native = cast("mm.NonbondedForce", validate_cupo_configuration(system=system))
    alpha, nx, ny, nz = native.getPMEParameters()
    if (
        native.getEwaldErrorTolerance() != SOURCE_PME_EWALD_TOLERANCE
        or alpha.value_in_unit(mm.unit.nanometer**-1) != 0
        or any((nx, ny, nz))
    ):
        raise UnsupportedCuPOSystem(
            "Only the tested automatic source PME mesh/tolerance is supported"
        )
    ids = bonded_components(system)
    pairs = exception_pairs(system)
    if any(ids[int(a)] != ids[int(b)] for a, b in pairs):
        raise UnsupportedCuPOSystem(
            "Cross-molecule native exceptions require a separate validated fallback"
        )
    check_exception_geometry(pairs, positions, system.getDefaultPeriodicBoxVectors())
    return native


def _convert_nonbonded(
    system: mm.System, plugin: types.ModuleType, method: str
) -> tuple[mm.System, CuPONonbondedForce]:
    """Clone the source system and convert its nonbonded terms.

    Parameters
    ----------
    system : openmm.System
        Original system to clone using OpenMM XML serialization.
    plugin : types.ModuleType
        Installed cuPO binding exposing nonbonded conversion constants.
    method : str
        Electrostatics method passed to the vendored converter.

    Returns
    -------
    result : openmm.System
        Converted clone of the source system.
    target : nv_openmm_plugin.NonbondedForce
        Fused nonbonded force returned by the vendored converter.

    Notes
    -----
    Conversion failures propagate to the caller.
    """
    result = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    target = convert_to_plugin(
        result, box_safety_factor=plugin.NonbondedForce.AutoBoxSafety, method=method
    )
    return result, target


def _apply_force_increment(target: CuPONonbondedForce, value: float | None) -> None:
    """Apply an explicitly requested legacy force-accumulation increment.

    Parameters
    ----------
    target : nv_openmm_plugin.NonbondedForce
        Converted nonbonded force.
    value : float or None
        Increment in kJ/mol/nm per integer count. ``None`` leaves the plugin
        default unchanged. Larger increments trade resolution for range.

    Raises
    ------
    ValueError
        If the requested increment is not finite and positive.
    UnsupportedCuPOSystem
        If this plugin build does not expose the legacy setter.
    """
    if value is None:
        return
    if not math.isfinite(value) or value <= 0:
        raise ValueError("cuPO force increment must be finite and positive")
    setter = getattr(target, "setForceQuantizationStep", None)
    if setter is None:
        raise UnsupportedCuPOSystem(
            "This cuPO build does not expose a configurable force increment; "
            "leave cupo_force_quantization_step unset"
        )
    setter(value)


def _replace_barostat(system: mm.System, plugin: types.ModuleType) -> None:
    """Replace isotropic stock barostats in the converted system in place.

    Parameters
    ----------
    system : openmm.System
        Converted clone whose barostat forces are replaced.
    plugin : types.ModuleType
        Installed binding exposing the cuPO Monte Carlo barostat.

    Notes
    -----
    Pressure, temperature, attempt frequency, random seed, force group and
    force name are copied from each original isotropic barostat.
    """
    for index in reversed(range(system.getNumForces())):
        force = system.getForce(index)
        if isinstance(force, mm.MonteCarloBarostat):
            replacement = plugin.MonteCarloBarostat(
                force.getDefaultPressure(),
                force.getDefaultTemperature(),
                frequency=force.getFrequency(),
                seed=force.getRandomNumberSeed(),
            )
            replacement.setForceGroup(force.getForceGroup())
            replacement.setName(force.getName())
            system.removeForce(index)
            system.addForce(replacement)


def convert_system(
    system: mm.System,
    *,
    backend: str = "stock",
    positions: mm.unit.Quantity | None = None,
    method: str = "Prolate",
    force_quantization_step: float | None = None,
) -> mm.System:
    """Select standard OpenMM or clone and convert a prepared RBFE system.

    Parameters
    ----------
    system : openmm.System
        Original prepared system.
    backend : str, optional
        ``"stock"`` returns the original object; ``"cupo"`` converts a clone.
    positions : openmm.unit.Quantity, optional
        Coordinates required for cuPO native-exception geometry validation.
    method : str, optional
        cuPO electrostatics method: ``"PME"`` or ``"Prolate"``.
    force_quantization_step : float, optional
        Legacy accumulation increment in kJ/mol/nm per count. Leaving it unset
        retains the plugin default.

    Returns
    -------
    openmm.System
        Original object for the stock backend, otherwise the converted clone.

    Raises
    ------
    ValueError
        If the backend, method or explicit accumulation increment is invalid.
    UnsupportedCuPOSystem
        If source validation fails, conversion changes the exception-distance
        policy or an explicitly requested legacy capability is unavailable.

    Notes
    -----
    The stock path performs no cuPO validation or import. The cuPO path fuses
    nonbonded terms through the vendored converter and replaces isotropic
    barostats with plugin barostats. Prolate is an intentional method choice.
    """
    if backend == "stock":
        return system
    if backend != "cupo" or method not in ("PME", "Prolate"):
        raise ValueError("Unknown cuPO backend or electrostatics method")
    native = _validate_source_system(system, positions)
    import nv_openmm_plugin as nv

    result, target = _convert_nonbonded(system, nv, method)
    if (
        target.getExceptionsUsePeriodicBoundaryConditions()
        != native.getExceptionsUsePeriodicBoundaryConditions()
    ):
        raise UnsupportedCuPOSystem("cuPO conversion changed the source exception-distance policy")
    _apply_force_increment(target, force_quantization_step)
    _replace_barostat(result, nv)
    return result
