# This code is part of OpenFE and is licensed under the MIT license.
# For details, see https://github.com/OpenFreeEnergy/openfe
"""
Result classes for the Absolute Free Energy Protocols
=====================================================

This module implements :class:`gufe.ProtocolResult` classes for the absolute
free energy Protocols.

Specifically it implements:
  * AbsoluteBindingProtocolResult
  * AbsoluteSolvationProtocolResult
"""

import itertools
import logging
import pathlib
import warnings
from typing import Optional, Union

import gufe
import numpy as np
import numpy.typing as npt
from openff.units import Quantity
from openff.units import unit as offunit
from openmmtools import multistate

from openfe.protocols.restraint_utils.geometry.boresch import BoreschRestraintGeometry

logger = logging.getLogger(__name__)


class AbsoluteProtocolResultMixin:
    bound_state = "solvent"
    unbound_state = "vacuum"

    def __init__(self, **data):
        super().__init__(**data)
        # TODO: Detect when we have extensions and stitch these together?
        if any(
            len(pur_list) > 2
            for pur_list in itertools.chain(
                self.data.get(self.bound_state, {}).values(),  # type: ignore[attr-defined]
                self.data.get(self.unbound_state, {}).values(),  # type: ignore[attr-defined]
            )
        ):
            raise NotImplementedError("Can't stitch together results yet")

    def get_forward_and_reverse_energy_analysis(
        self,
    ) -> dict[str, list[Optional[dict[str, Union[npt.NDArray, Quantity]]]]]:
        """
        Get the reverse and forward analysis of the free energies.

        Returns
        -------
        forward_reverse : dict[str, list[Optional[dict[str, Union[npt.NDArray, openff.units.Quantity]]]]]
            A dictionary, keyed for each leg of the thermodynamic cycle,
            either ``solvent`` and ``vacuum` for a solvation free energy or
          ``solvent`` and ``complex`` for a binding free energy,
            with each containing a list of dictionaries containing the forward
            and reverse analysis of each repeat of that simulation type.

            The forward and reverse analysis dictionaries contain:
              - `fractions`: npt.NDArray
                  The fractions of data used for the estimates
              - `forward_DGs`, `reverse_DGs`: openff.units.Quantity
                  The forward and reverse estimates for each fraction of data.
                  A fraction at which MBAR failed to converge is recorded as
                  ``NaN`` in both directions.
              - `forward_dDGs`, `reverse_dDGs`: openff.units.Quantity
                  The forward and reverse estimate uncertainty for each
                  fraction of data (``NaN`` wherever the estimate is ``NaN``).

            A cycle leg list entry is ``None`` only when MBAR could not obtain
            an estimate from the *full* set of uncorrelated samples (the
            fraction 1.0 estimate, i.e. the reported free energy). If MBAR
            fails only at a lower fraction, that fraction is recorded as ``NaN``
            (see ``forward_DGs`` above) and the remaining fractions are
            retained, so the entry is still a dictionary.

        Raises
        ------
        UserWarning
          * If any of the forward and reverse dictionaries are ``None`` in a
            given thermodynamic cycle leg.
        """

        forward_reverse: dict[str, list[Optional[dict[str, Union[npt.NDArray, Quantity]]]]] = {}

        for key in [self.bound_state, self.unbound_state]:
            forward_reverse[key] = [
                pus[0].outputs["forward_and_reverse_energies"]
                for pus in self.data[key].values()  # type: ignore[attr-defined]
            ]

            if None in forward_reverse[key]:
                wmsg = (
                    "One or more ``None`` entries were found in the forward "
                    f"and reverse dictionaries of the repeats of the {key} "
                    "calculations. This indicates that MBAR could not obtain a "
                    "free energy estimate from the full set of uncorrelated "
                    "samples for that repeat."
                )
                warnings.warn(wmsg)

        return forward_reverse

    def get_overlap_matrices(self) -> dict[str, list[dict[str, npt.NDArray]]]:
        """
        Get a the MBAR overlap estimates for all legs of the simulation.

        Returns
        -------
        overlap_stats : dict[str, list[dict[str, npt.NDArray]]]
          A dictionary keyed for each leg of the thermodynamic cycle, either
          ``solvent`` and ``vacuum` for a solvation free energy or
          ``solvent`` and ``complex`` for a binding free energy,
          with each containing a list of dictionaries with the MBAR overlap
          estimates of each repeat of that simulation type.

          The underlying MBAR dictionaries contain the following keys:
            * ``scalar``: One minus the largest nontrivial eigenvalue
            * ``eigenvalues``: The sorted (descending) eigenvalues of the
              overlap matrix
            * ``matrix``: Estimated overlap matrix of observing a sample from
              state i in state j
        """
        # Loop through and get the repeats and get the matrices
        overlap_stats: dict[str, list[dict[str, npt.NDArray]]] = {}

        for key in [self.bound_state, self.unbound_state]:
            overlap_stats[key] = [
                pus[0].outputs["unit_mbar_overlap"]
                for pus in self.data[key].values()  # type: ignore[attr-defined]
            ]

        return overlap_stats

    def get_replica_transition_statistics(self) -> dict[str, list[dict[str, npt.NDArray]]]:
        """
        Get the replica exchange transition statistics for all
        legs of the simulation.

        Note
        ----
        This is currently only available in cases where a replica exchange
        simulation was run.

        Returns
        -------
        repex_stats : dict[str, list[dict[str, npt.NDArray]]]
          A dictionary with keys for each leg of the thermodynamic cycle, either
          ``solvent`` and ``vacuum` for a solvation free energy or
          ``solvent`` and ``complex`` for a binding free energy,
          with each containing a list of dictionaries containing the replica
          transition statistics for each repeat of that simulation type.

          The replica transition statistics dictionaries contain the following:
            * ``eigenvalues``: The sorted (descending) eigenvalues of the
              lambda state transition matrix
            * ``matrix``: The transition matrix estimate of a replica switching
              from state i to state j.
        """
        repex_stats: dict[str, list[dict[str, npt.NDArray]]] = {}
        try:
            for key in [self.bound_state, self.unbound_state]:
                repex_stats[key] = [
                    pus[0].outputs["replica_exchange_statistics"]
                    for pus in self.data[key].values()  # type: ignore[attr-defined]
                ]
        except KeyError:
            errmsg = "Replica exchange statistics were not found, did you run a repex calculation?"
            raise ValueError(errmsg)

        return repex_stats

    def get_replica_states(self) -> dict[str, list[npt.NDArray]]:
        """
        Get the timeseries of replica states for all simulation legs.

        Returns
        -------
        replica_states : dict[str, list[npt.NDArray]]
          Dictionary keyed for each leg of the thermodynamic cycle, either
          `solvent` and `vacuum` for solvation free energies,
          or `complex` and `solvent` for binding free energies,
          with lists of replica states timeseries for each repeat of that
          simulation type.
        """
        replica_states: dict[str, list[npt.NDArray]] = {
            self.bound_state: [],
            self.unbound_state: [],
        }

        def is_file(filename: str):
            p = pathlib.Path(filename)

            if not p.exists():
                errmsg = f"File could not be found {p}"
                raise ValueError(errmsg)

            return p

        def get_replica_state(nc, chk):
            nc = is_file(nc)
            dir_path = nc.parents[0]
            chk = is_file(dir_path / chk).name

            reporter = multistate.MultiStateReporter(
                storage=nc, checkpoint_storage=chk, open_mode="r"
            )

            retval = np.asarray(reporter.read_replica_thermodynamic_states())
            reporter.close()

            return retval

        for key in [self.bound_state, self.unbound_state]:
            for pus in self.data[key].values():  # type: ignore[attr-defined]
                states = get_replica_state(
                    pus[0].outputs["trajectory"],
                    pus[0].outputs["checkpoint"],
                )
                replica_states[key].append(states)

        return replica_states

    def equilibration_iterations(self) -> dict[str, list[float]]:
        """
        Get the number of equilibration iterations for each simulation.

        Returns
        -------
        equilibration_lengths : dict[str, list[float]]
          Dictionary keyed for each leg of the thermodynamic cycle, either
         `solvent` and `vacuum` for solvation free energies,
          or `complex` and `solvent` for binding free energies,
          with lists containing the number of equilibration iterations for
          each repeat of that simulation type.
        """
        equilibration_lengths: dict[str, list[float]] = {}

        for key in [self.bound_state, self.unbound_state]:
            equilibration_lengths[key] = [
                pus[0].outputs["equilibration_iterations"]
                for pus in self.data[key].values()  # type: ignore[attr-defined]
            ]

        return equilibration_lengths

    def production_iterations(self) -> dict[str, list[float]]:
        """
        Get the number of production iterations for each simulation.
        Returns the number of uncorrelated production samples for each
        repeat of the calculation.

        Returns
        -------
        production_lengths : dict[str, list[float]]
          Dictionary keyed for each leg of the thermodynamic cycle, either
         `solvent` and `vacuum` for solvation free energies,
          or `complex` and `solvent` for binding free energies,
          with lists containing the number of equilibration iterations for
          each repeat of that simulation type.
        """
        production_lengths: dict[str, list[float]] = {}

        for key in [self.bound_state, self.unbound_state]:
            production_lengths[key] = [
                pus[0].outputs["production_iterations"]
                for pus in self.data[key].values()  # type: ignore[attr-defined]
            ]

        return production_lengths

    def selection_indices(self) -> dict[str, list[Optional[npt.NDArray]]]:
        """
        Get the system selection indices used to write PDB and
        trajectory files.

        Returns
        -------
        indices : dict[str, list[npt.NDArray]]
          A dictionary keyed for each state, either
         `solvent` and `vacuum` for solvation free energies,
          or `complex` and `solvent` for binding free energies,
          each containing a list of NDArrays containing the corresponding
          full system atom indices for each atom written in the production
          trajectory files for each replica.
        """
        indices: dict[str, list[Optional[npt.NDArray]]] = {}

        for key in [self.bound_state, self.unbound_state]:
            indices[key] = []
            for pus in self.data[key].values():  # type: ignore[attr-defined]
                indices[key].append(pus[0].outputs["selection_indices"])

        return indices

    def get_individual_estimates(self) -> dict[str, list[tuple[Quantity, Quantity]]]:
        """
        Get the individual estimate of the free energies.

        Returns
        -------
        dGs : dict[str, list[tuple[openff.units.Quantity, openff.units.Quantity]]]
          A dictionary keyed for each leg of the thermodynamic cycle, either
          ``solvent`` and ``vacuum`` for a solvation free energy or
          ``complex`` and ``solvent`` for a binding free energy, along with
          a ``{leg}_standard_state_correction`` entry for each leg.
          Each entry is a list of tuples containing the individual
          free energy estimate and associated MBAR uncertainty for each
          repeat of that simulation type.

        Notes
        -----
        * Standard state corrections have no error and so will return an
          error value of 0.
        * Legs for which no standard state correction was calculated
          will have a correction of 0 kcal/mol.
        """
        dGs: dict[str, list[tuple[Quantity, Quantity]]] = {}

        for state in [self.bound_state, self.unbound_state]:
            dGs[state] = []
            dGs[f"{state}_standard_state_correction"] = []

            for pus in self.data[state].values():  # type: ignore[attr-defined]
                outputs = pus[0].outputs
                dGs[state].append((outputs["unit_estimate"], outputs["unit_estimate_error"]))
                # Older results may not store a correction; if it was
                # not calculated it is equivalent to 0 kcal/mol.
                corr = outputs.get("standard_state_correction", None)
                if corr is None:
                    corr = 0 * offunit.kilocalorie_per_mole
                dGs[f"{state}_standard_state_correction"].append(
                    (corr, 0 * offunit.kilocalorie_per_mole)  # correction has no error
                )

        return dGs

    @staticmethod
    def _get_state_combined_estimate(
        individual_estimates: dict[str, list[tuple[Quantity, Quantity]]],
        state: str,
    ) -> list[tuple[Quantity, Quantity]]:
        """
        Helper method to combine a leg's free energy estimates with
        their standard state corrections.

        Parameters
        ----------
        individual_estimates : dict[str, list[tuple[openff.units.Quantity, openff.units.Quantity]]]
          The individual estimates, as returned by
          :meth:`get_individual_estimates`.
        state : str
          The thermodynamic cycle leg to combine.

        Returns
        -------
        combined_dG : list[tuple[openff.units.Quantity, openff.units.Quantity]]
          A list of dG estimates & MBAR errors for the combined
          leg & standard state correction of each repeat.

        Notes
        -----
        We assume that both list of items are in the right order.
        """
        combined_dG: list[tuple[Quantity, Quantity]] = []
        for est, corr in zip(
            individual_estimates[state],
            individual_estimates[f"{state}_standard_state_correction"],
            strict=True,
        ):
            # No need to convert unit types, since pint takes care of that
            # except that mypy hates it because pint isn't typed properly...
            # No need to add errors since the correction has none
            combined_dG.append((est[0] + corr[0], est[1]))  # type: ignore[operator]

        return combined_dG

    @staticmethod
    def _get_dG_magnitudes(estimates: list[tuple[Quantity, Quantity]]) -> Quantity:
        """
        Get the dG values of a list of estimates in the unit of the first entry.
        """
        u = estimates[0][0].u
        return np.array([i[0].to(u).m for i in estimates]) * u

    @classmethod
    def compute_estimate(
        cls,
        individual_estimates: dict[str, list[tuple[Quantity, Quantity]]],
        bound_state: str,
        unbound_state: str,
    ) -> Quantity:
        """
        Compute the free energy estimate from a set of individual estimates.

        Parameters
        ----------
        individual_estimates : dict[str, list[tuple[openff.units.Quantity, openff.units.Quantity]]]
          The individual estimates, as returned by
          :meth:`get_individual_estimates`.
        bound_state : str
          The name of the leg where the alchemical species is "bound"
          (i.e. ``complex`` for binding, ``solvent`` for solvation).
        unbound_state : str
          The name of the leg where the alchemical species is "unbound"
          (i.e. ``solvent`` for binding, ``vacuum`` for solvation).

        Returns
        -------
        dG : openff.units.Quantity
          The average free energy over repeats, defined as
          ``dG_unbound - dG_bound``, with each leg including its standard
          state correction.
        """
        bound_dG = cls._get_dG_magnitudes(
            cls._get_state_combined_estimate(individual_estimates, bound_state)
        ).mean()
        unbound_dG = cls._get_dG_magnitudes(
            cls._get_state_combined_estimate(individual_estimates, unbound_state)
        ).mean()

        return unbound_dG - bound_dG

    @classmethod
    def compute_uncertainty(
        cls,
        individual_estimates: dict[str, list[tuple[Quantity, Quantity]]],
        bound_state: str,
        unbound_state: str,
    ) -> Quantity:
        """
        Compute the free energy uncertainty from a set of individual estimates.

        Parameters
        ----------
        individual_estimates : dict[str, list[tuple[openff.units.Quantity, openff.units.Quantity]]]
          The individual estimates, as returned by
          :meth:`get_individual_estimates`.
        bound_state : str
          The name of the leg where the alchemical species is "bound".
        unbound_state : str
          The name of the leg where the alchemical species is "unbound".

        Returns
        -------
        err : openff.units.Quantity
          The unbiased standard deviations of each leg (including
          standard state corrections) combined in quadrature.
        """

        def _get_stdev(estimates):
            dGs = cls._get_dG_magnitudes(estimates)
            # use the unbiased sample standard deviation (ddof=1) as the repeats are sampled from the
            # (inaccessible) population of possible repeats.
            if len(dGs) < 2:
                return 0.0 * dGs.u
            return np.std(dGs.m, ddof=1) * dGs.u

        bound_err = _get_stdev(cls._get_state_combined_estimate(individual_estimates, bound_state))
        unbound_err = _get_stdev(
            cls._get_state_combined_estimate(individual_estimates, unbound_state)
        )

        # return the combined error
        return np.sqrt(bound_err**2 + unbound_err**2)

    def get_estimate(self) -> Quantity:
        """Get the free energy estimate for this calculation.

        Returns
        -------
        dG : openff.units.Quantity
          The binding or solvation free energy.
          This is a Quantity defined with units.
        """
        return self.compute_estimate(
            self.get_individual_estimates(), self.bound_state, self.unbound_state
        )

    def get_uncertainty(self) -> Quantity:
        """Get the free energy error for this calculation.

        Returns
        -------
        err : openff.units.Quantity
          The unbiased standard deviation between estimates of the
          binding or solvation free energy, combined in quadrature
          across legs. This is a Quantity defined with units.
        """
        return self.compute_uncertainty(
            self.get_individual_estimates(), self.bound_state, self.unbound_state
        )


class AbsoluteSolvationProtocolResult(AbsoluteProtocolResultMixin, gufe.ProtocolResult):
    """
    Protocol results with the output of a AbsoluteSolvationProtocol.

    The solvation free energy is obtained as ``dG_vacuum - dG_solvent``.
    """

    bound_state = "solvent"
    unbound_state = "vacuum"


class AbsoluteBindingProtocolResult(AbsoluteProtocolResultMixin, gufe.ProtocolResult):
    """
    Protocol results with the output of a AbsoluteBindingProtocol.

    The binding free energy is obtained as
    ``dG_solvent - (dG_complex + dG_standard_state_correction)``.
    """

    bound_state = "complex"
    unbound_state = "solvent"

    def restraint_geometries(self) -> list[BoreschRestraintGeometry]:
        """
        Get a list of the restraint geometries for the
        complex simulations. These define the atoms that have
        been restrained in the system.

        Returns
        -------
        geometries : list[dict[str, Any]]
          A list of dictionaries containing the details of the atoms
          in the system that are involved in the restraint.
        """
        geometries = [
            BoreschRestraintGeometry.model_validate(pus[0].outputs["restraint_geometry"])
            for pus in self.data[self.bound_state].values()
        ]

        return geometries
