# This code is part of OpenFE and is licensed under the MIT license.
# For details, see https://github.com/OpenFreeEnergy/openfe

import copy

import openmm
from openff.units import Quantity
from openff.units.openmm import to_openmm
from openmm import unit as omm_unit

from .omm_forces import (
    add_force_in_separate_group,
    get_positional_restraint_energy_function,
)


def _verify_spring_constant(spring_constant: Quantity) -> None:
    """
    Check that a spring constant is a non-negative Quantity with units
    compatible with kilojoule/mole/nm**2.
    """
    if not isinstance(spring_constant, Quantity):
        errmsg = f"spring_constant must be an openff.units.Quantity, got {spring_constant}"
        raise ValueError(errmsg)
    if not spring_constant.is_compatible_with("kilojoule_per_mole / nanometer ** 2"):
        errmsg = (
            "spring_constant must have units compatible with kilojoule/mole/nm**2, "
            f"got {spring_constant.units}"
        )
        raise ValueError(errmsg)
    if spring_constant.m < 0:
        errmsg = f"spring_constant cannot be negative {spring_constant}"
        raise ValueError(errmsg)


def get_positional_restraint_force(
    reference_positions: omm_unit.Quantity,
    restrained_atoms: list[int],
    spring_constant: Quantity,
    periodic: bool,
    controlling_parameter_name: str = "lambda_positional_restraints",
) -> openmm.CustomExternalForce:
    """
    Get a CustomExternalForce that applies harmonic positional restraints.

    Parameters
    ----------
    reference_positions : openmm.unit.Quantity
      The positions of every particle in the System. Each restrained atom
      is tied to its own reference position.
    restrained_atoms : list[int]
      The idxs of the atoms to restrain.
    spring_constant : openff.units.Quantity
      The spring constant of the restraints in units compatible with
      kilojoule/mole/nm**2, applied when the controlling parameter is 1.
    periodic : bool
      Whether the System is periodic, in which case the minimum image
      distance is used.
    controlling_parameter_name : str
      The name of the global parameter that scales the restraints.
      Defaults to ``lambda_positional_restraints``, so that it does not
      clash with the ``lambda_restraints`` of other restraints.

    Returns
    -------
    openmm.CustomExternalForce
      The restraint Force, with the controlling parameter set to 1.

    Raises
    ------
    ValueError
      If no atoms are passed, an atom idx is repeated or has no reference
      position, or the spring constant is invalid.
    """
    if len(restrained_atoms) == 0:
        errmsg = "No atoms were passed to restrain"
        raise ValueError(errmsg)
    # Check for an atom listed twice
    if len(set(restrained_atoms)) != len(restrained_atoms):
        errmsg = "restrained_atoms must not contain duplicate idxs"
        raise ValueError(errmsg)
    # Check for an index with no reference position
    if min(restrained_atoms) < 0 or max(restrained_atoms) >= len(reference_positions):
        errmsg = (
            f"restrained_atoms must be between 0 and {len(reference_positions) - 1}, "
            f"got {min(restrained_atoms)} to {max(restrained_atoms)}"
        )
        raise ValueError(errmsg)
    _verify_spring_constant(spring_constant)

    k = to_openmm(spring_constant).value_in_unit_system(omm_unit.md_unit_system)
    positions = reference_positions.value_in_unit(omm_unit.nanometer)

    force = openmm.CustomExternalForce(
        get_positional_restraint_energy_function(
            control_parameter=controlling_parameter_name,
            periodic=periodic,
        )
    )
    force.setName("PositionalRestraints")
    force.addGlobalParameter(controlling_parameter_name, 1.0)
    for name in ["x0", "y0", "z0", "K"]:
        force.addPerParticleParameter(name)
    for idx in restrained_atoms:
        force.addParticle(idx, [float(xyz) for xyz in positions[idx]] + [k])

    return force


def get_restrained_system(
    system: openmm.System,
    reference_positions: omm_unit.Quantity,
    restrained_atoms: list[int],
    spring_constant: Quantity,
    controlling_parameter_name: str = "lambda_positional_restraints",
) -> openmm.System:
    """
    Get a copy of a System with harmonic positional restraints added in
    a separate force group.

    The input System is not modified.

    Parameters
    ----------
    system : openmm.System
      The System to restrain.
    reference_positions : openmm.unit.Quantity
      The positions of every particle in the System. Each restrained atom
      is tied to its own reference position.
    restrained_atoms : list[int]
      The idxs of the atoms to restrain.
    spring_constant : openff.units.Quantity
      The spring constant of the restraints in units compatible with
      kilojoule/mole/nm**2, applied when the controlling parameter is 1.
    controlling_parameter_name : str
      The name of the global parameter that scales the restraints.

    Returns
    -------
    openmm.System
      A copy of the System with the restraint Force added.

    Raises
    ------
    ValueError
      If the number of reference positions does not match the System, or
      any of the restraint inputs are invalid.
    """
    if len(reference_positions) != system.getNumParticles():
        errmsg = (
            f"{len(reference_positions)} reference positions were passed for a "
            f"System with {system.getNumParticles()} particles"
        )
        raise ValueError(errmsg)

    force = get_positional_restraint_force(
        reference_positions=reference_positions,
        restrained_atoms=restrained_atoms,
        spring_constant=spring_constant,
        periodic=system.usesPeriodicBoundaryConditions(),
        controlling_parameter_name=controlling_parameter_name,
    )
    restrained_system = copy.deepcopy(system)
    add_force_in_separate_group(system=restrained_system, force=force)
    return restrained_system


def set_positional_restraint_lambda(
    context: openmm.Context,
    lambda_value: float,
    controlling_parameter_name: str = "lambda_positional_restraints",
) -> None:
    """
    Scale the positional restraints of a Context.

    Parameters
    ----------
    context : openmm.Context
      A Context created from a System returned by
      :func:`get_restrained_system`.
    lambda_value : float
      The scaling of the spring constant, between 0 (restraints off) and
      1 (full spring constant).
    controlling_parameter_name : str
      The name of the global parameter that scales the restraints.

    Raises
    ------
    ValueError
      If ``lambda_value`` is not between 0 and 1, or the Context has no
      parameter named ``controlling_parameter_name``.
    """
    if not (0.0 <= lambda_value <= 1.0):
        errmsg = f"{controlling_parameter_name} must be between 0.0 and 1.0 and got {lambda_value}"
        raise ValueError(errmsg)
    context.setParameter(controlling_parameter_name, lambda_value)
