# Copyright (c) 2026 NVIDIA CORPORATION
# SPDX-License-Identifier: MIT
"""Geometry preconditions for the internal RBFE prototype."""

from typing import TYPE_CHECKING, cast

import numpy as np
import openmm as mm

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    BoxRows = Sequence[Sequence[float | mm.unit.Quantity]] | NDArray

EXCEPTION_IMAGE_SHIFT_TOLERANCE_NM = 1e-8


def bonded_components(system: mm.System) -> list[int]:
    """Find conservative particle components from existing bonded connections.

    Parameters
    ----------
    system : openmm.System
        Source system whose constraints and bond forces define connections.

    Returns
    -------
    list of int
        Component representative for each particle, in particle-index order.

    Notes
    -----
    Constraints, HarmonicBondForce and CustomBondForce provide the links.
    Native exceptions never add links here. Other force types can supply
    additional OpenMM molecule links; omitting them conservatively rejects
    more unsupported cross-molecule exceptions. The system is not modified.
    """
    parent = list(range(system.getNumParticles()))

    def root(a: int) -> int:
        """Find a component representative and compress its parent path.

        Parameters
        ----------
        a : int
            Particle index in the local parent table.

        Returns
        -------
        int
            Representative index for the component containing the particle.
        """
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def join(a: int, b: int) -> None:
        """Connect two components in the local parent table.

        Parameters
        ----------
        a, b : int
            Indices of particles joined by an existing constraint or bond.
        """
        parent[root(a)] = root(b)

    for i in range(system.getNumConstraints()):
        a, b, _ = system.getConstraintParameters(i)
        join(a, b)
    for force in system.getForces():
        if isinstance(force, (mm.HarmonicBondForce, mm.CustomBondForce)):
            for i in range(force.getNumBonds()):
                a, b = force.getBondParameters(i)[:2]
                join(a, b)
    return [root(i) for i in range(system.getNumParticles())]


def exception_pairs(system: mm.System) -> "NDArray[np.int_]":
    """Collect pairs from forces exposing native-exception accessors.

    Parameters
    ----------
    system : openmm.System
        Source or converted system to inspect without modifying its forces.

    Returns
    -------
    numpy.ndarray of int, shape (n_exceptions, 2)
        Particle-index pairs in force and exception order. The empty result
        has shape ``(0, 2)``. Pairs are neither deduplicated nor reordered.
    """
    pairs: list[Sequence[int]] = []
    for force in system.getForces():
        if hasattr(force, "getNumExceptions") and hasattr(force, "getExceptionParameters"):
            pairs.extend(
                force.getExceptionParameters(i)[:2] for i in range(force.getNumExceptions())
            )
    return np.asarray(pairs, dtype=int).reshape((-1, 2))


def check_exception_geometry(
    pairs: "NDArray[np.int_]", positions: mm.unit.Quantity, box: "mm.unit.Quantity | BoxRows"
) -> None:
    """Reject native exceptions that require a different periodic image.

    Parameters
    ----------
    pairs : numpy.ndarray of int, shape (n_exceptions, 2)
        Particle-index pairs whose distance convention must be preserved.
    positions : openmm.unit.Quantity, shape (n_particles, 3)
        Finite coordinates with length units, converted to nanometers for
        checking. Bare coordinate arrays are not accepted by this interface.
    box : openmm.unit.Quantity or array-like, shape (3, 3)
        Finite, reduced OpenMM box vectors stored as rows. Numeric components
        are interpreted as nanometers; components with length units are
        converted to nanometers.

    Raises
    ------
    ValueError
        If coordinates are nonfinite or malformed, the box is not a finite
        reduced OpenMM cell, or an exception needs a periodic image shift.

    Notes
    -----
    Image shifts are tested with ``EXCEPTION_IMAGE_SHIFT_TOLERANCE_NM``.
    Coordinates, box vectors and force definitions are never changed. Box and
    coordinate validity are also checked when the exception list is empty.
    """
    positions = np.asarray(positions.value_in_unit(mm.unit.nanometer))
    if positions.ndim != 2 or positions.shape[1] != 3 or not np.isfinite(positions).all():
        raise ValueError("cuPO exception geometry requires finite (N, 3) positions")
    box = np.asarray(
        cast("mm.unit.Quantity", box).value_in_unit(mm.unit.nanometer)
        if mm.unit.is_quantity(box)
        else [
            [
                cast("mm.unit.Quantity", v).value_in_unit(mm.unit.nanometer)
                if mm.unit.is_quantity(v)
                else v
                for v in row
            ]
            for row in cast("BoxRows", box)
        ]
    )
    if (
        box.shape != (3, 3)
        or not np.isfinite(box).all()
        or np.any(np.diag(box) <= 0)
        or np.any(box[np.triu_indices(3, 1)] != 0)
        or box[0, 0] < 2 * abs(box[1, 0])
        or box[0, 0] < 2 * abs(box[2, 0])
        or box[1, 1] < 2 * abs(box[2, 1])
    ):
        raise ValueError("cuPO exception geometry requires a finite, reduced OpenMM box")
    delta = positions[pairs[:, 1]] - positions[pairs[:, 0]]
    minimum = delta.copy()
    for axis in (2, 1, 0):
        minimum -= np.rint(minimum[:, axis] / box[axis, axis])[:, None] * box[axis]
    count = int(
        np.count_nonzero(
            np.linalg.norm(delta - minimum, axis=1) > EXCEPTION_IMAGE_SHIFT_TOLERANCE_NM
        )
    )
    if count:
        raise ValueError(
            f"cuPO native-exception precondition failed: {count} pairs require image shifts"
        )
