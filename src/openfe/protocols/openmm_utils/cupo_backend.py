# Copyright (c) 2026 NVIDIA CORPORATION
# SPDX-License-Identifier: MIT
"""Internal RBFE integration using the separately installed cuPO converter.

This module does not vendor cuPO source. Standard OpenMM does not import cuPO.
Only the tested native-exception, whole-molecule configuration is supported.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import math
import os
import sys
import types
from pathlib import Path
from typing import TYPE_CHECKING, cast

import openmm as mm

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


def load_converter() -> tuple[types.ModuleType, dict[str, str | dict[str, str]]]:
    """Load the pinned external converter and its declared source helpers.

    Returns
    -------
    converter : types.ModuleType
        Initialized converter module, reused only while its source identity
        matches the verified checkout files.
    metadata : dict
        Converter path, converter SHA256 and helper path-to-SHA256 mapping.

    Raises
    ------
    RuntimeError
        If the source selection or required fingerprints are missing, helper
        files are missing, or actual hashes differ from the supplied pins.
    OSError
        If a selected source file cannot be read.

    Notes
    -----
    Source selection and trusted fingerprints come from ``OPENFE_CUPO_SOURCE``,
    ``OPENFE_CUPO_CONVERTER_SHA256`` and ``OPENFE_CUPO_HELPERS_SHA256``.
    Verification covers these source files, not the installed plugin, binary
    dependencies or datasets. Execution is not sandboxed. Exceptions and
    interruptions propagate after private-module cleanup. The temporary
    process-global benchmark-helper cache exchange is not thread-safe.
    """
    source = os.environ.get("OPENFE_CUPO_SOURCE")
    if not source:
        raise RuntimeError("Set OPENFE_CUPO_SOURCE to the compatible cuPO source checkout")
    expected = os.environ.get("OPENFE_CUPO_CONVERTER_SHA256")
    if not expected:
        raise RuntimeError("Set OPENFE_CUPO_CONVERTER_SHA256 to the trusted converter fingerprint")
    path = Path(source).expanduser().resolve() / "data" / "tyk2_alchemical.py"
    if not path.is_file():
        raise RuntimeError(f"cuPO optimized converter not found: {path}")
    source_bytes = path.read_bytes()
    digest = hashlib.sha256(source_bytes).hexdigest()
    if digest != expected:
        raise RuntimeError("cuPO converter SHA256 does not match the requested source pin")
    # Public cuPO's converter uses package-relative imports. Give the selected
    # data directory a private namespace without executing data/__init__.py or
    # adding a generic `data` package to sys.path. Include its imported helpers
    # and source location in the identity so two checkouts cannot share helpers.
    imports_datasets = any(
        isinstance(node, ast.ImportFrom) and node.level == 1 and node.module == "datasets"
        for node in ast.walk(ast.parse(source_bytes))
    )
    helper_paths = (
        (
            ("datasets", path.parent / "datasets.py"),
            (
                "_benchmark_systems",
                path.parents[1] / "plugins/openmm/python/nv_openmm_plugin/_benchmark_systems.py",
            ),
        )
        if imports_datasets
        else ()
    )
    for module_name, helper in helper_paths:
        if not helper.is_file():
            raise RuntimeError(f"cuPO converter requires helper source: {helper}")
    helper_sources = {
        module_name: (helper, helper.read_bytes()) for module_name, helper in helper_paths
    }
    helpers = {
        str(helper.relative_to(path.parents[1])): hashlib.sha256(payload).hexdigest()
        for helper, payload in helper_sources.values()
    }
    # Verify all checkout-local source before executing any of it. These pins
    # must come from a trusted record, rather than the unchecked checkout.
    try:
        expected_helpers = json.loads(os.environ.get("OPENFE_CUPO_HELPERS_SHA256", "{}"))
    except json.JSONDecodeError as error:
        raise RuntimeError(
            "OPENFE_CUPO_HELPERS_SHA256 must be a JSON object of source hashes"
        ) from error
    if not isinstance(expected_helpers, dict) or expected_helpers != helpers:
        raise RuntimeError(
            "cuPO helper SHA256 pins do not match; set OPENFE_CUPO_HELPERS_SHA256 "
            "to the trusted JSON object of helper paths and hashes"
        )
    identity = hashlib.sha256(
        repr((str(path), digest, sorted(helpers.items()))).encode()
    ).hexdigest()
    package_name = "_openfe_cupo_source_" + identity
    name = package_name + ".tyk2_alchemical"
    if name not in sys.modules:
        package = types.ModuleType(package_name)
        # Only verified, preloaded modules belong to this private package.
        # Normal imports must not discover additional checkout source or pyc.
        package.__path__ = []
        package.__package__ = package_name
        sys.modules[package_name] = package

        def execute_source(module_name: str, source_path: Path, payload: bytes) -> types.ModuleType:
            """Register a module and execute the verified source bytes.

            Parameters
            ----------
            module_name : str
                Qualified name within the private converter package.
            source_path : pathlib.Path
                Source location used for module metadata and tracebacks.
            payload : bytes
                Already verified source to compile and execute.

            Returns
            -------
            types.ModuleType
                Initialized module registered under ``module_name``.

            Notes
            -----
            The caller removes partial modules if execution fails or is
            interrupted; this helper propagates the original exception.
            """
            spec = importlib.util.spec_from_file_location(module_name, source_path)
            assert spec is not None, f"Could not create cuPO module spec for {source_path}"
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            # Execute exactly the fingerprinted bytes: timestamp pyc files can
            # contain old code after a same-size, same-mtime source replacement.
            exec(compile(payload, str(source_path), "exec"), module.__dict__)
            return module

        # datasets.py uses this fixed cache key for its file-loaded helper.
        # Scope that import to this source and restore any caller-owned entry.
        helper_cache_key = "_cupo_data_benchmark_systems"
        previous_helper = sys.modules.pop(helper_cache_key, None)
        try:
            if "_benchmark_systems" in helper_sources:
                helper, payload = helper_sources["_benchmark_systems"]
                sys.modules[helper_cache_key] = execute_source(
                    package_name + "._benchmark_systems", helper, payload
                )
            if "datasets" in helper_sources:
                helper, payload = helper_sources["datasets"]
                execute_source(package_name + ".datasets", helper, payload)
            execute_source(name, path, source_bytes)
        except BaseException:
            # Interrupted imports must not become successful cached imports.
            # Clean the private namespace, then propagate the original failure.
            for loaded in tuple(sys.modules):
                if loaded == package_name or loaded.startswith(package_name + "."):
                    sys.modules.pop(loaded, None)
            raise
        finally:
            sys.modules.pop(helper_cache_key, None)
            if previous_helper is not None:
                sys.modules[helper_cache_key] = previous_helper
    return sys.modules[name], {"converter": str(path), "sha256": digest, "helpers": helpers}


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
        Electrostatics method passed to the pinned converter.

    Returns
    -------
    result : openmm.System
        Converted clone of the source system.
    target : nv_openmm_plugin.NonbondedForce
        Fused nonbonded force returned by the external converter.

    Notes
    -----
    Converter loading and conversion failures propagate to the caller.
    """
    converter, _ = load_converter()
    result = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    target = converter.convert_to_plugin(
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
    nonbonded terms through the pinned external converter and replaces isotropic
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
