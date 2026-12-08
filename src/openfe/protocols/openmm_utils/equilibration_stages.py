# This code is part of OpenFE and is licensed under the MIT license.
# For details, see https://github.com/OpenFreeEnergy/openfe
"""Describe an equilibration schedule as an ordered list of dynamics stages.

A schedule is protocol-specific; this module only provides the description
of one stage and the bookkeeping that maps an OpenMM step count onto the
schedule, so that equilibration can resume from a checkpoint in any stage.

Minimization is not a stage: it does not advance the OpenMM step count.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from openff.units import Quantity


@dataclass(frozen=True)
class EquilibrationStage:
    """One dynamics stage of an equilibration schedule.

    Parameters
    ----------
    name : str
      Label used in log messages, e.g. ``"NVT"``.
    steps : int
      Number of integration steps in the stage. A stage with zero steps is
      skipped.
    barostat : bool
      Whether the barostat is active during the stage.
    reinitialize_velocities : bool
      Whether to draw new velocities when the stage starts. Velocities are
      never redrawn when resuming part-way through the stage.
    restraint_spring_constant : openff.units.Quantity | None
      The spring constant of the positional restraints during the stage, in
      units compatible with kilojoule/mole/nm**2. ``None`` means the stage
      is unrestrained.
    """

    name: str
    steps: int
    barostat: bool
    reinitialize_velocities: bool
    restraint_spring_constant: Quantity | None = None

    def __post_init__(self):
        if self.steps < 0:
            raise ValueError(f"Stage {self.name!r} has a negative number of steps: {self.steps}")
        k = self.restraint_spring_constant
        if k is None:
            return
        expected_units = "kilojoule_per_mole / nanometer ** 2"
        if not isinstance(k, Quantity) or not k.is_compatible_with(expected_units):
            raise ValueError(
                f"Stage {self.name!r} restraint_spring_constant must be a Quantity "
                f"compatible with kilojoule/mole/nm**2, got {k}"
            )

        value = k.m_as(expected_units)

        if np.ndim(value) != 0:
            raise ValueError(
                f"Stage {self.name!r} restraint_spring_constant must be a scalar, got {k}"
            )

        if not np.isfinite(value):
            raise ValueError(
                f"Stage {self.name!r} restraint_spring_constant must be finite, got {k}"
            )

        if value < 0:
            raise ValueError(
                f"Stage {self.name!r} restraint_spring_constant cannot be negative {k}"
            )


@dataclass(frozen=True)
class StageProgress:
    """How far a simulation has progressed through one stage."""

    stage: EquilibrationStage
    steps_completed: int
    steps_remaining: int


def get_stage_progress(
    *,
    stages: list[EquilibrationStage],
    current_step_count: int,
) -> list[StageProgress]:
    """Map an OpenMM step count onto an equilibration schedule.

    The step count is absolute across all stages, so a checkpoint written
    in any stage can be resumed: stages before it are complete, the stage it
    falls in is partly complete and later stages have not started.

    Parameters
    ----------
    stages : list[EquilibrationStage]
      The schedule, in the order the stages run.
    current_step_count : int
      The step count of the Context, e.g. after loading a checkpoint.

    Returns
    -------
    list[StageProgress]
      One entry per stage, in schedule order.

    Raises
    ------
    ValueError
      If the step count lies outside the schedule.
    """
    end_step = sum(stage.steps for stage in stages)
    if current_step_count < 0 or current_step_count > end_step:
        raise ValueError(
            "Checkpoint step count is outside the equilibration interval: "
            f"step={current_step_count}, equilibration_end_step={end_step}"
        )

    progress = []
    stage_start = 0
    for stage in stages:
        steps_completed = min(max(current_step_count - stage_start, 0), stage.steps)
        progress.append(
            StageProgress(
                stage=stage,
                steps_completed=steps_completed,
                steps_remaining=stage.steps - steps_completed,
            )
        )
        stage_start += stage.steps
    return progress


def get_max_restraint_spring_constant(
    stages: list[EquilibrationStage],
    minimization_spring_constant: Quantity | None = None,
) -> Quantity | None:
    """
    Get the largest positional restraint spring constant used in equilibration.

    Parameters
    ----------
    stages : list[EquilibrationStage]
      The schedule.

    Returns
    -------
    openff.units.Quantity | None
      The largest spring constant, or ``None`` if no stage is restrained
      (all spring constants are ``None`` or zero).
    """
    spring_constants = [stage.restraint_spring_constant for stage in stages if stage.steps > 0] + [
        minimization_spring_constant
    ]
    restrained: list[Quantity] = [k for k in spring_constants if k is not None and k.m > 0]
    if not restrained:
        return None

    return max(restrained, key=lambda k: k.m_as("kilojoule_per_mole / nanometer ** 2"))


def get_positional_restraint_scale(
    spring_constant: Quantity | None, max_spring_constant: Quantity
) -> float:
    """
     Get the positional restraint scaling for a stage.

     Parameters
     ----------
    spring_constant : openff.units.Quantity | None
       he spring constant to apply, e.g. a stage's
       ``restraint_spring_constant``. ``None`` means unrestrained.
     max_spring_constant : openff.units.Quantity
       The spring constant the restraint Force was built with, i.e. the
       result of :func:`get_max_restraint_spring_constant`.

     Returns
     -------
     float
       ``spring_constant / max_spring_constant``, or 0 if ``spring_constant``
       is ``None``.
    """
    if spring_constant is None:
        return 0.0
    return float(spring_constant.m_as(max_spring_constant.units) / max_spring_constant.m)
