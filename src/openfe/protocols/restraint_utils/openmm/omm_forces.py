# This code is part of OpenFE and is licensed under the MIT license.
# For details, see https://github.com/OpenFreeEnergy/openfe
"""
Custom OpenMM Forces

TODO
----
* Add relevant duecredit entries.
"""

import numpy as np
import openmm


def get_boresch_energy_function(
    control_parameter: str,
) -> str:
    """
    Return a Boresch-style energy function for a CustomCompoundForce.

    Parameters
    ----------
    control_parameter : str
      A string for the lambda scaling control parameter

    Returns
    -------
    str
      The energy function string.
    """
    energy_function = (
        f"{control_parameter} * E; "
        "E = (K_r/2)*(distance(p3,p4) - r_aA0)^2 "
        "+ (K_thetaA/2)*(angle(p2,p3,p4)-theta_A0)^2 + (K_thetaB/2)*(angle(p3,p4,p5)-theta_B0)^2 "
        "+ (K_phiA/2)*dphi_A^2 + (K_phiB/2)*dphi_B^2 + (K_phiC/2)*dphi_C^2; "
        "dphi_A = dA - floor(dA/(2.0*pi)+0.5)*(2.0*pi); dA = dihedral(p1,p2,p3,p4) - phi_A0; "
        "dphi_B = dB - floor(dB/(2.0*pi)+0.5)*(2.0*pi); dB = dihedral(p2,p3,p4,p5) - phi_B0; "
        "dphi_C = dC - floor(dC/(2.0*pi)+0.5)*(2.0*pi); dC = dihedral(p3,p4,p5,p6) - phi_C0; "
        f"pi = {np.pi}; "
    )
    return energy_function


def get_periodic_boresch_energy_function(
    control_parameter: str,
) -> str:
    """
    Return a Boresch-style energy function with a periodic torsion for a
    CustomCompoundForce.

    Parameters
    ----------
    control_parameter : str
      A string for the lambda scaling control parameter

    Returns
    -------
    str
      The energy function string.
    """
    energy_function = (
        f"{control_parameter} * E; "
        "E = (K_r/2)*(distance(p3,p4) - r_aA0)^2 "
        "+ (K_thetaA/2)*(angle(p2,p3,p4)-theta_A0)^2 + (K_thetaB/2)*(angle(p3,p4,p5)-theta_B0)^2 "
        "+ (K_phiA/2)*uphi_A + (K_phiB/2)*uphi_B + (K_phiC/2)*uphi_C; "
        "uphi_A = (1-cos(dA)); dA = dihedral(p1,p2,p3,p4) - phi_A0; "
        "uphi_B = (1-cos(dB)); dB = dihedral(p2,p3,p4,p5) - phi_B0; "
        "uphi_C = (1-cos(dC)); dC = dihedral(p3,p4,p5,p6) - phi_C0; "
        f"pi = {np.pi}; "
    )
    return energy_function


def get_custom_compound_bond_force(
    energy_function: str,
    n_particles: int = 6,
):
    """
    Return an OpenMM CustomCompoundForce

    TODO
    ----
    Change this to a direct subclass like openmmtools.force.

    Acknowledgements
    ----------------
    Boresch-like energy functions are reproduced from `Yank <https://github.com/choderalab/yank>`_
    """
    return openmm.CustomCompoundBondForce(n_particles, energy_function)


def get_flat_bottom_dihedral_energy_function(
    control_parameter: str,
) -> str:
    """
    Return a flat-bottomed, periodic dihedral restraint energy function for a
    CustomTorsionForce.

    The restraint is zero whilst the dihedral lies within ``half_width`` of
    ``theta0`` and harmonic with force constant ``K_phi`` beyond it. Setting
    ``half_width`` to zero recovers a purely harmonic dihedral restraint.

    A flat bottom wide enough to cover the bound-state basin leaves the
    interacting end state essentially unperturbed whilst still preventing the
    decoupled ligand from hopping into a different basin, which keeps the
    restraint work small and well converged.

    Parameters
    ----------
    control_parameter : str
      A string for the lambda scaling control parameter

    Returns
    -------
    str
      The energy function string.
    """
    energy_function = (
        f"{control_parameter} * (K_phi/2) * excess^2; "
        "excess = max(0.0, abs(dphi) - half_width); "
        "dphi = d - floor(d/(2.0*pi) + 0.5)*(2.0*pi); "
        "d = theta - theta0; "
        f"pi = {np.pi}; "
    )
    return energy_function


def get_custom_torsion_force(
    energy_function: str,
    per_torsion_parameters: tuple[str, ...] = ("K_phi", "theta0", "half_width"),
) -> openmm.CustomTorsionForce:
    """
    Return an OpenMM CustomTorsionForce with the given per-torsion parameters
    registered.
    """
    force = openmm.CustomTorsionForce(energy_function)
    for parameter in per_torsion_parameters:
        force.addPerTorsionParameter(parameter)
    return force


def add_force_in_separate_group(
    system: openmm.System,
    force: openmm.Force,
):
    """
    Add force to a System in a separate force group.

    Parameters
    ----------
    system : openmm.System
      System to add the Force to.
    force : openmm.Force
      The Force to add to the System.

    Raises
    ------
    ValueError
      If all 32 force groups are occupied.


    TODO
    ----
    Unlike the original Yank implementation, we assume that
    all 32 force groups will not be filled. Should this be an issue
    we can consider just separating it from NonbondedForce.

    Acknowledgements
    ----------------
    Mostly reproduced from `Yank <https://github.com/choderalab/yank>`_.
    """
    available_force_groups = set(range(32))
    for existing_force in system.getForces():
        available_force_groups.discard(existing_force.getForceGroup())

    if len(available_force_groups) == 0:
        errmsg = "No available force groups could be found"
        raise ValueError(errmsg)

    force.setForceGroup(min(available_force_groups))
    system.addForce(force)
