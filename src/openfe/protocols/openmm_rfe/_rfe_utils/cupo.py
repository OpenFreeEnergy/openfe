# This code is part of OpenFE and is licensed under the MIT license.
# For details, see https://github.com/OpenFreeEnergy/openfe
#
# The replica minimization override adapts the OpenMMTools FIRE workflow.
# Copyright (c) 2015-2019 Chodera lab // Memorial Sloan Kettering Cancer Center
# Modifications Copyright (c) 2026 NVIDIA CORPORATION
# See THIRD_PARTY_NOTICES.md for the OpenMMTools MIT license.
"""Serializable RBFE adapters for the optional cuPO plugin."""

import copy
import logging
from typing import TYPE_CHECKING

import mpiplus
import numpy as np
from openmm import LocalEnergyMinimizer, unit
from openmmtools.integrators import FIREMinimizationIntegrator
from openmmtools.mcmc import LangevinDynamicsMove
from openmmtools.states import CompoundThermodynamicState, ThermodynamicState

from openfe.protocols.openmm_utils._cupo_geometry import check_exception_geometry, exception_pairs
from openfe.protocols.openmm_utils.cupo_backend import validate_cupo_configuration

from .lambdaprotocol import RelativeAlchemicalState
from .multistate import HybridRepexSampler

if TYPE_CHECKING:
    from typing import Self

    from openmm import Integrator, System
    from openmmtools.multistate import MultiStateReporter

    from .lambdaprotocol import LambdaProtocol

logger = logging.getLogger(__name__)

FIRE_MINIMIZATION_BATCH_STEPS = 50
# Reduced potential (kT) substituted for non-finite energy evaluations; large
# enough to give zero weight in MBAR while remaining a finite float64.
OVERFLOW_REDUCED_POTENTIAL = 1.0e20
# Reduced potentials (kT) below this are printed for debugging.
NEGATIVE_ENERGY_REPORT_THRESHOLD = -1.0e10
RESTART_MINIMIZATION_ERROR = (
    "Post-restart minimization requires rebuilding standard-force states with setup(); "
    "normal checkpoint continuation does not require minimization"
)


class CuPOLangevinDynamicsMove(LangevinDynamicsMove):
    """Select the plugin integrator with the inherited move settings.

    Notes
    -----
    The original system retains its CMMotionRemover, when present. The plugin
    integrator is created with its own COM removal disabled.
    """

    def _get_integrator(self, thermodynamic_state: ThermodynamicState) -> "Integrator":
        """Construct the cuPO Langevin-middle integrator for this move.

        Parameters
        ----------
        thermodynamic_state : openmmtools.states.ThermodynamicState
            State providing the integration temperature.

        Returns
        -------
        openmm.Integrator
            Plugin integrator using this move's timestep, collision rate and
            constraint tolerance, with no additional COM removal.
        """
        import nv_openmm_plugin as nv

        integrator = nv.LangevinMiddleIntegrator(
            thermodynamic_state.temperature, self.collision_rate, self.timestep, comFrequency=0
        )
        # Original CMMotionRemover, if any, stays in the System; do not add COM removal.
        integrator.setConstraintTolerance(self.constraint_tolerance)
        return integrator


class CuPOHybridRepexSampler(HybridRepexSampler):
    """Adapt replica exchange to cuPO forces and native exception geometry.

    Notes
    -----
    Initial and explicitly requested minimization use retained standard-force
    states. Direct checkpoint restoration does not retain these states; the
    protocol rebuilds them when restarting before the first production step.
    """

    @classmethod
    def from_storage(cls, storage: "MultiStateReporter | str") -> "Self":
        """Register plugin XML types and restore a stored sampler.

        Parameters
        ----------
        storage : openmmtools.multistate.MultiStateReporter or str
            Reporter or storage filename accepted by OpenMMTools.

        Returns
        -------
        CuPOHybridRepexSampler
            Restored sampler, without setup-only standard minimization states.

        Notes
        -----
        Normal checkpoint continuation does not require standard-force states.
        Minimization requires those states to be rebuilt separately.
        """
        # OpenMMTools restores XML directly, bypassing OpenFE's deserialize helper.
        import nv_openmm_plugin  # Register plugin types in a fresh process.

        return super().from_storage(storage)

    def minimize(self, *args: object, **kwargs: object) -> None:
        """Minimize replicas only when standard-force states are available.

        Parameters
        ----------
        *args : object
            Positional arguments forwarded unchanged to OpenMMTools minimization.
        **kwargs : object
            Keyword arguments forwarded unchanged, including the force tolerance
            and maximum iteration count.

        Raises
        ------
        RuntimeError
            If standard-force minimization states have not been retained or rebuilt.
        """
        # Fail on every calling rank before OpenMMTools distributes replica work.
        if not hasattr(self, "_cupo_standard_states"):
            raise RuntimeError(RESTART_MINIMIZATION_ERROR)
        return super().minimize(*args, **kwargs)

    def setup(
        self,
        reporter: "MultiStateReporter | str",
        lambda_protocol: "LambdaProtocol",
        temperature: unit.Quantity = 298.15 * unit.kelvin,
        n_replicas: int | None = None,
        endstates: bool = True,
        minimization_steps: int | None = 100,
        minimization_platform: str = "CPU",
        *,
        stock_system: "System | None" = None,
    ) -> None:
        """Set up cuPO dynamics and retain the original minimization Hamiltonian.

        Parameters
        ----------
        reporter : openmmtools.multistate.MultiStateReporter or str
            Reporter or storage location passed to shared sampler setup.
        lambda_protocol : LambdaProtocol
            Lambda schedule and alchemical parameter functions.
        temperature : openmm.unit.Quantity
            Temperature assigned to all prepared thermodynamic states.
        n_replicas : int, optional
            Replica count. ``None`` uses the number of lambda states.
        endstates : bool, optional
            Must be ``False``. ``True`` raises ``UnsupportedCuPOSystem``,
            which is a ``ValueError``.
        minimization_steps : int, optional
            Initial minimization iteration limit. ``None`` skips minimization.
        minimization_platform : str, optional
            OpenMM platform used for initial standard-force minimization.
        stock_system : openmm.System
            Original OpenMM system required for standard-force minimization.

        Raises
        ------
        ValueError
            If the original system is missing or endpoint settings are
            unsupported by this adapter.

        Notes
        -----
        Partial state lists from a failed or interrupted shared setup are
        discarded. The temporary minimization template is released afterward.
        """
        if stock_system is None:
            raise ValueError("cuPO RBFE requires the original OpenMM system for minimization")
        validate_cupo_configuration(endstates=endstates)
        self._cupo_stock_template = CompoundThermodynamicState(
            ThermodynamicState(stock_system, temperature=temperature),
            composable_states=[RelativeAlchemicalState.from_system(stock_system)],
        )
        self._cupo_standard_states: list[CompoundThermodynamicState] = []
        try:
            return super().setup(
                reporter,
                lambda_protocol,
                temperature,
                n_replicas,
                endstates,
                minimization_steps,
                minimization_platform,
            )
        except BaseException:
            del self._cupo_standard_states
            raise
        finally:
            del self._cupo_stock_template

    def _prepare_minimization_state(
        self,
        state: CompoundThermodynamicState,
        lambda_value: float,
        lambda_protocol: "LambdaProtocol",
    ) -> CompoundThermodynamicState:
        """Retain a standard-force state for a prepared lambda state.

        Parameters
        ----------
        state : openmmtools.states.CompoundThermodynamicState
            Shared-setup state; the standard-force template is used instead.
        lambda_value : float
            Lambda value assigned to the copied standard-force template.
        lambda_protocol : LambdaProtocol
            Functions mapping lambda to alchemical parameters.

        Returns
        -------
        openmmtools.states.CompoundThermodynamicState
            Configured state, also retained for subsequent minimization.
        """
        standard = copy.deepcopy(self._cupo_stock_template)
        standard.set_alchemical_parameters(lambda_value, lambda_protocol)
        self._cupo_standard_states.append(standard)
        return standard

    def _rebuild_standard_minimization_states(
        self, stock_system: "System", lambda_protocol: "LambdaProtocol"
    ) -> None:
        """Rebuild standard-force minimization states before resumed production.

        Parameters
        ----------
        stock_system : openmm.System
            Original standard-force system.
        lambda_protocol : LambdaProtocol
            Lambda schedule and alchemical parameter functions.

        Raises
        ------
        ValueError
            If stored states and lambda schedule have different lengths.

        Notes
        -----
        Each rebuilt state retains the corresponding stored temperature.
        """
        rebuilt = []
        for state, value in zip(
            self._thermodynamic_states, lambda_protocol.lambda_schedule, strict=True
        ):
            standard = CompoundThermodynamicState(
                ThermodynamicState(stock_system, temperature=state.temperature),
                composable_states=[RelativeAlchemicalState.from_system(stock_system)],
            )
            standard.set_alchemical_parameters(value, lambda_protocol)
            rebuilt.append(standard)
        self._cupo_standard_states = rebuilt

    def _minimize_replica(
        self, replica_id: int, tolerance: unit.Quantity, max_iterations: int
    ) -> unit.Quantity:
        """Minimize one replica using its retained standard-force Hamiltonian.

        Parameters
        ----------
        replica_id : int
            Index of the replica whose coordinates are updated in place.
        tolerance : openmm.unit.Quantity
            Force tolerance passed to the FIRE minimization integrator.
        max_iterations : int
            Step limit; zero iterates in fixed batches until FIRE converges.

        Returns
        -------
        openmm.unit.Quantity
            Updated replica positions with length units.

        Raises
        ------
        RuntimeError
            If standard-force minimization states are unavailable.

        Notes
        -----
        Pressure control is disabled on a copied minimization state. The stored
        dynamics state is not modified. As in OpenMMTools, a FIRE coordinate-NaN
        failure resets the input coordinates and falls back to L-BFGS with the
        same tolerance and iteration limit. Other failures propagate unchanged.
        """
        # setup() already used standard forces. Subsequent sampler.minimize calls
        # must also avoid the plugin force path. Recover the original system from
        # the setup-only standard state if available; after restart fail explicitly.
        if not hasattr(self, "_cupo_standard_states"):
            raise RuntimeError(RESTART_MINIMIZATION_ERROR)
        index = self._replica_thermodynamic_states[replica_id]
        state = copy.deepcopy(self._cupo_standard_states[index])
        state.pressure = None
        sample = self._sampler_states[replica_id]
        fire = FIREMinimizationIntegrator(tolerance=tolerance)
        context, fire = self.energy_context_cache.get_context(state, fire)
        sample.apply_to_context(context)
        try:
            if max_iterations == 0:
                while fire.getGlobalVariableByName("converged") < 1:
                    fire.step(FIRE_MINIMIZATION_BATCH_STEPS)
            else:
                fire.step(max_iterations)
        except Exception as error:
            if "particle coordinate is nan" not in str(error).lower():
                raise
            # Match OpenMMTools recovery on the same standard-force Hamiltonian.
            sample.apply_to_context(context)
            LocalEnergyMinimizer.minimize(context, tolerance, max_iterations)
        sample.update_from_context(context)
        return sample.positions

    def _check_replica_geometry(self, replica_id: int) -> bool:
        """Check the current coordinates and cell of one replica.

        Parameters
        ----------
        replica_id : int
            Replica index to inspect.

        Returns
        -------
        bool
            ``True`` if the native-exception geometry check succeeds.

        Raises
        ------
        ValueError
            If coordinates, cell or exception distances fail validation.

        Notes
        -----
        Native exception pairs are cached from the first thermodynamic state.
        """
        if not hasattr(self, "_cupo_pairs"):
            self._cupo_pairs = exception_pairs(self._thermodynamic_states[0].system)
        sample = self._sampler_states[replica_id]
        check_exception_geometry(self._cupo_pairs, sample.positions, sample.box_vectors)
        return True

    def _propagate_replicas(self) -> None:
        """Validate geometry before and after the shared propagation step.

        Raises
        ------
        ValueError
            If replica geometry validation fails on any participating rank.
        """
        # Equilibration may propagate before its first energy evaluation.
        self._validate_replica_geometry()
        super()._propagate_replicas()
        self._validate_replica_geometry()

    def _compute_energies(self) -> None:
        """Validate geometry and update the shared cross-state energy arrays.

        Raises
        ------
        ValueError
            If replica geometry validation fails on any participating rank.

        Notes
        -----
        The check also covers initial or restored states before propagation.
        """
        # OpenMMTools can evaluate initial/restored states before propagation.
        self._validate_replica_geometry()
        super()._compute_energies()
        # Report before clamping so the raw values are visible.
        self._print_large_negative_energies()
        self._clamp_overflowed_energies()

    def _print_large_negative_energies(self) -> None:
        """Print reduced potentials below ``NEGATIVE_ENERGY_REPORT_THRESHOLD``.

        Notes
        -----
        Covers sampled and unsampled states, including ``-inf``. Each line gives
        the replica, its current state, the evaluated state and the raw value.
        """
        threshold = NEGATIVE_ENERGY_REPORT_THRESHOLD
        for label, energies in (
            ("state", self._energy_thermodynamic_states),
            ("unsampled state", self._energy_unsampled_states),
        ):
            energies = np.atleast_2d(energies)
            for replica_id, state_id in zip(*np.nonzero(energies < threshold)):
                print(
                    f"cuPO: reduced potential < {threshold:g} kT: replica {replica_id} "
                    f"(in state {self._replica_thermodynamic_states[replica_id]}), "
                    f"evaluated at {label} {state_id}: {energies[replica_id, state_id]}",
                    flush=True,
                )

    def _clamp_overflowed_energies(self) -> None:
        """Replace overflowed reduced potentials with a large positive value.

        Notes
        -----
        NaN, infinite (either sign) and any value with magnitude above
        ``OVERFLOW_REDUCED_POTENTIAL`` are set to ``+OVERFLOW_REDUCED_POTENTIAL``.
        A failed evaluation must never look favourable: a huge negative
        reduced potential would receive unbounded weight in MBAR.
        """
        for energies in (self._energy_thermodynamic_states, self._energy_unsampled_states):
            with np.errstate(invalid="ignore"):
                overflowed = ~(np.abs(energies) <= OVERFLOW_REDUCED_POTENTIAL)
            if overflowed.any():
                logger.warning(
                    f"{int(overflowed.sum())} reduced potential(s) overflowed; "
                    f"setting them to {OVERFLOW_REDUCED_POTENTIAL:g}"
                )
                energies[overflowed] = OVERFLOW_REDUCED_POTENTIAL

    def _validate_replica_geometry(self) -> None:
        """Collect replica geometry results and raise consistently across ranks.

        Raises
        ------
        ValueError
            If any replica reports invalid geometry.

        Notes
        -----
        Serializable error results are collected on all ranks before raising.
        Distributed execution failures are also propagated to all ranks.
        """
        errors = mpiplus.distribute(
            self._replica_geometry_error,
            range(self.n_replicas),
            send_results_to="all",
            propagate_exceptions_to="all",
        )
        failures = [error for error in errors if error is not None]
        if failures:
            raise ValueError("cuPO replica geometry validation failed: " + "; ".join(failures))

    def _replica_geometry_error(self, replica_id: int) -> str | None:
        """Return a serializable result for one replica geometry check.

        Parameters
        ----------
        replica_id : int
            Replica index to inspect.

        Returns
        -------
        str or None
            Replica index, exception type and message on failure; otherwise ``None``.

        Notes
        -----
        Ordinary exceptions become error strings for collective reporting.
        Process interruptions are not caught.
        """
        # Return serializable errors so all ranks finish the collective before
        # raising the same failure, including failures found away from rank zero.
        try:
            self._check_replica_geometry(replica_id)
        except Exception as error:
            return f"replica {replica_id}: {type(error).__name__}: {error}"
        return None
