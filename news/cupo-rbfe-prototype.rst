.. Copyright (c) 2026 NVIDIA CORPORATION
.. SPDX-License-Identifier: MIT

Experimental cuPO backend
-------------------------
* Add an optional cuPO RBFE integration and prepared-input fresh/restart/analysis
  example. Standard OpenMM remains the default.
* Support the pinned public cuPO 0.3.5 build without local cuPO patches, preserve
  source exception-distance policy, and register plugin types before cold
  checkpoint restore. Unsupported legacy force-increment requests fail explicitly.
* See examples/cupo_rbfe for source pins, measured validation, performance,
  unsupported configurations and remaining sampling limitations.
