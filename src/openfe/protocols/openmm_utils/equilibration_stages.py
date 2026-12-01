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
    """

    name: str
    steps: int
    barostat: bool
    reinitialize_velocities: bool

    def __post_init__(self):
        if self.steps < 0:
            raise ValueError(f"Stage {self.name!r} has a negative number of steps: {self.steps}")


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
