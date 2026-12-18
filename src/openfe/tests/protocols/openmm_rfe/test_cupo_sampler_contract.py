# Copyright (c) 2026 NVIDIA CORPORATION
# SPDX-License-Identifier: MIT
"""Detect changes to the OpenMMTools hooks used by the optional adapter.

These interface checks supplement the real-plugin preparation and CUDA tests;
they cannot prove that upstream method semantics are unchanged.
"""

import inspect

import pytest
from openmmtools.mcmc import LangevinDynamicsMove
from openmmtools.multistate import ReplicaExchangeSampler


@pytest.mark.parametrize(
    "owner,name,parameters",
    [
        (LangevinDynamicsMove, "_get_integrator", ("self", "thermodynamic_state")),
        (ReplicaExchangeSampler, "_propagate_replicas", ("self",)),
        (ReplicaExchangeSampler, "_compute_energies", ("self",)),
        (
            ReplicaExchangeSampler,
            "_minimize_replica",
            ("self", "replica_id", "tolerance", "max_iterations"),
        ),
    ],
)
def test_openmmtools_adapter_hook_contract(owner, name, parameters):
    signature = inspect.signature(getattr(owner, name))
    assert tuple(signature.parameters) == parameters, (
        f"OpenMMTools {owner.__name__}.{name}{signature} changed; "
        "review the cuPO override and rerun preparation, CUDA and restart checks"
    )
    assert all(
        parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
        for parameter in signature.parameters.values()
    )


def test_cupo_setup_signature_matches_shared_sampler():
    from openfe.protocols.openmm_rfe._rfe_utils.cupo import CuPOHybridRepexSampler
    from openfe.protocols.openmm_rfe._rfe_utils.multistate import HybridCompatibilityMixin

    shared = inspect.signature(HybridCompatibilityMixin.setup).parameters
    candidate = dict(inspect.signature(CuPOHybridRepexSampler.setup).parameters)
    stock = candidate.pop("stock_system")
    assert stock.kind is inspect.Parameter.KEYWORD_ONLY
    assert stock.default is None
    assert list(candidate) == list(shared)
    for name, parameter in shared.items():
        assert candidate[name].kind == parameter.kind, name
        assert candidate[name].default == parameter.default, name
