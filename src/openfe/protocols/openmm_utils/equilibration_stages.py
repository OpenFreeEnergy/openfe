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
    final_restraint_spring_constant : openff.units.Quantity | None
      If given, the spring constant changes linearly from
      ``restraint_spring_constant`` in the first chunk to this value in the
      last. ``None`` keeps ``restraint_spring_constant`` for the whole stage.
    start_temperature : openff.units.Quantity | None
      If given, the stage heats linearly from this temperature in the first
      chunk to the protocol temperature in the last. ``None`` runs the whole
      stage at the protocol temperature.
    n_increments : int
      The number of chunks a stage that heats or ramps its restraints runs
      in. Ignored otherwise.
    """

    name: str
    steps: int
    barostat: bool
    reinitialize_velocities: bool
    restraint_spring_constant: Quantity | None = None
    final_restraint_spring_constant: Quantity | None = None
    start_temperature: Quantity | None = None
    n_increments: int = 10

    def __post_init__(self):
        if self.steps < 0:
            raise ValueError(f"Stage {self.name!r} has a negative number of steps: {self.steps}")
        if self.restraint_spring_constant is not None:
            self._verify_spring_constant(
                name="restraint_spring_constant", spring_constant=self.restraint_spring_constant
            )
        if self.final_restraint_spring_constant is not None:
            if self.restraint_spring_constant is None:
                errmsg = (
                    f"Stage {self.name!r} has a final_restraint_spring_constant "
                    "but no restraint_spring_constant to start from"
                )
                raise ValueError(errmsg)
            self._verify_spring_constant(
                name="final_restraint_spring_constant",
                spring_constant=self.final_restraint_spring_constant,
            )
        if self.start_temperature is not None:
            self._verify_start_temperature()
        if self.is_chunked and self.n_increments < 2:
            errmsg = (
                f"Stage {self.name!r} needs at least 2 n_increments to heat or ramp "
                f"its restraints, got {self.n_increments}"
            )
            raise ValueError(errmsg)

    @property
    def is_chunked(self) -> bool:
        """Whether the stage heats or ramps its restraints, so runs in chunks."""
        return (
            self.start_temperature is not None or self.final_restraint_spring_constant is not None
        )

    def _verify_spring_constant(self, *, name: str, spring_constant: Quantity) -> None:
        expected_units = "kilojoule_per_mole / nanometer ** 2"
        if not isinstance(spring_constant, Quantity) or not spring_constant.is_compatible_with(
            expected_units
        ):
            errmsg = (
                f"Stage {self.name!r} {name} must be a Quantity compatible with "
                f"kilojoule/mole/nm**2, got {spring_constant}"
            )
            raise ValueError(errmsg)
        value = spring_constant.m_as(expected_units)
        if np.ndim(value) != 0:
            errmsg = f"Stage {self.name!r} {name} must be a scalar, got {spring_constant}"
            raise ValueError(errmsg)
        if not np.isfinite(value):
            errmsg = f"Stage {self.name!r} {name} must be finite, got {spring_constant}"
            raise ValueError(errmsg)
        if value < 0:
            errmsg = f"Stage {self.name!r} {name} cannot be negative {spring_constant}"
            raise ValueError(errmsg)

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
    minimization_spring_constant: Quantity | None
      The minimization spring constant.
    Returns
    -------
    openff.units.Quantity | None
      The largest spring constant, or ``None`` if no stage is restrained
      (all spring constants are ``None`` or zero).
    """
    spring_constants = [minimization_spring_constant]
    for stage in stages:
        if stage.steps > 0:
            spring_constants += [
                stage.restraint_spring_constant,
                stage.final_restraint_spring_constant,
            ]
    restrained: list[Quantity] = [k for k in spring_constants if k is not None and k.m > 0]
    if not restrained:
        return None

    return max(restrained, key=lambda k: k.m_as("kilojoule_per_mole / nanometer ** 2"))


def get_positional_restraint_scale(
    spring_constant: Quantity | None, max_spring_constant: Quantity
) -> float:
    """
     Get the positional restraint scaling.

     Parameters
     ----------
    spring_constant : openff.units.Quantity | None
       The spring constant to apply, e.g. a stage's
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


@dataclass(frozen=True)
class StageChunk:
    """A run of steps at constant temperature and restraint strength."""

    steps: int
    temperature: Quantity
    restraint_spring_constant: Quantity | None


def get_stage_chunks(
    *,
    progress: StageProgress,
    temperature: Quantity,
) -> list[StageChunk]:
    """
    Split the remaining steps of a stage into chunks at constant temperature
    and restraint strength.

    A stage that neither heats nor ramps its restraints is one chunk at
    ``temperature`` and its ``restraint_spring_constant``. Otherwise the stage
    is split into ``n_increments`` chunks of (almost) equal length. The
    temperature goes linearly from ``start_temperature`` in the first chunk
    to ``temperature`` in the last, and the spring constant from
    ``restraint_spring_constant`` to ``final_restraint_spring_constant``. The
    chunk boundaries depend only on the stage, so a stage resumed from a
    checkpoint continues with the chunk it stopped in.

    Parameters
    ----------
    progress : StageProgress
      How far the simulation has progressed through the stage.
    temperature : openff.units.Quantity
      The protocol temperature.

    Returns
    -------
    list[StageChunk]
      The chunks that still have steps to run, in order.
    """
    stage = progress.stage
    if not stage.is_chunked:
        if progress.steps_remaining == 0:
            return []
        return [
            StageChunk(
                steps=progress.steps_remaining,
                temperature=temperature,
                restraint_spring_constant=stage.restraint_spring_constant,
            )
        ]

    end_kelvin = temperature.m_as("kelvin")
    start_kelvin = (
        stage.start_temperature.m_as("kelvin")
        if stage.start_temperature is not None
        else end_kelvin
    )
    # interpolate in the units the stage was given in, so logs read naturally
    k_range = None
    if stage.restraint_spring_constant is not None:
        k_units = stage.restraint_spring_constant.units
        start_k = stage.restraint_spring_constant.m
        final_k = stage.final_restraint_spring_constant
        end_k = final_k.m_as(k_units) if final_k is not None else start_k
        k_range = (start_k, end_k, k_units)

    n_chunks = stage.n_increments
    chunks = []
    for i in range(n_chunks):
        chunk_start = i * stage.steps // n_chunks
        chunk_end = (i + 1) * stage.steps // n_chunks
        steps = chunk_end - max(chunk_start, progress.steps_completed)
        if steps <= 0:
            continue
        fraction = i / (n_chunks - 1)
        spring_constant = None
        if k_range is not None:
            start_k, end_k, k_units = k_range
            spring_constant = (start_k + (end_k - start_k) * fraction) * k_units
        chunks.append(
            StageChunk(
                steps=steps,
                temperature=(start_kelvin + (end_kelvin - start_kelvin) * fraction) * unit.kelvin,
                restraint_spring_constant=spring_constant,
            )
        )
    return chunks
