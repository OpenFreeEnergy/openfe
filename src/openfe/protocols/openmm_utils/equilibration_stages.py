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
from openff.units import Quantity, unit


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
    start_temperature : openff.units.Quantity | None
      If given, the stage heats linearly from this temperature to the
      protocol temperature: it runs in ``heating_increments`` chunks, the
      first at ``start_temperature`` and the last at the protocol
      temperature. ``None`` runs the whole stage at the protocol temperature.
    heating_increments : int
      The number of chunks a heating stage runs in. Ignored without
      ``start_temperature``.
    """

    name: str
    steps: int
    barostat: bool
    reinitialize_velocities: bool
    restraint_spring_constant: Quantity | None = None
    start_temperature: Quantity | None = None
    heating_increments: int = 10

    def __post_init__(self):
        if self.steps < 0:
            raise ValueError(f"Stage {self.name!r} has a negative number of steps: {self.steps}")
        if self.start_temperature is not None:
            self._verify_start_temperature()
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

    def _verify_start_temperature(self) -> None:
        temperature = self.start_temperature
        if not isinstance(temperature, Quantity) or not temperature.is_compatible_with("kelvin"):
            errmsg = (
                f"Stage {self.name!r} start_temperature must be a Quantity compatible "
                f"with kelvin, got {temperature}"
            )
            raise ValueError(errmsg)
        value = temperature.m_as("kelvin")
        if np.ndim(value) != 0 or not np.isfinite(value) or value <= 0:
            errmsg = (
                f"Stage {self.name!r} start_temperature must be a finite, positive scalar, "
                f"got {temperature}"
            )
            raise ValueError(errmsg)
        if self.heating_increments < 2:
            errmsg = (
                f"Stage {self.name!r} needs at least 2 heating_increments to heat, "
                f"got {self.heating_increments}"
            )
            raise ValueError(errmsg)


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


def get_temperature_chunks(
    *,
    progress: StageProgress,
    temperature: Quantity,
) -> list[tuple[int, Quantity]]:
    """
    Split the remaining steps of a stage into chunks at constant temperature.

    A stage without a ``start_temperature`` is one chunk at ``temperature``.
    A heating stage is split into ``heating_increments`` chunks of (almost)
    equal length, heated linearly from ``start_temperature`` in the first
    chunk to ``temperature`` in the last. The chunk boundaries depend only on
    the stage, so a stage resumed from a checkpoint continues at the
    temperature of the chunk it stopped in.

    Parameters
    ----------
    progress : StageProgress
      How far the simulation has progressed through the stage.
    temperature : openff.units.Quantity
      The protocol temperature.

    Returns
    -------
    list[tuple[int, openff.units.Quantity]]
      The steps to run and their temperature, for each chunk that still has
      steps to run, in order.
    """
    stage = progress.stage
    if stage.start_temperature is None:
        if progress.steps_remaining == 0:
            return []
        return [(progress.steps_remaining, temperature)]

    n_chunks = stage.heating_increments
    start_kelvin = stage.start_temperature.m_as("kelvin")
    end_kelvin = temperature.m_as("kelvin")
    chunks = []
    for i in range(n_chunks):
        chunk_start = i * stage.steps // n_chunks
        chunk_end = (i + 1) * stage.steps // n_chunks
        steps = chunk_end - max(chunk_start, progress.steps_completed)
        if steps <= 0:
            continue
        fraction = i / (n_chunks - 1)
        chunk_temperature = (start_kelvin + (end_kelvin - start_kelvin) * fraction) * unit.kelvin
        chunks.append((steps, chunk_temperature))
    return chunks
