**Added:**

* <news item>

**Changed:**

* The keys returned by ``AbsoluteBindingProtocolResult``
  and ``AbsoluteSolvationProtocolResult``'s ``get_individual_estimates()``
  method have changed. A standard state correction is now reported for
  each leg instead of only reporting one for the protein-ligand complex
  state simulated by ``AbsoluteBindingProtocol``. For ``AbsoluteBindingProtocolResults``
  this means that the ``standard_state_correction`` key is being replaced
  by ``complex_standard_state_correction`` and ``solvent_standard_state_correction``.
  Similarly for ``AbsoluteSolvationProtocolResult`` there is now a
  ``solvent_standard_state_correction`` and a ``vacuum_standard_state_correction``.
  A value of 0 kcal/mol is reported when no standard state correction is applied for that leg.
  Practically this means that only ``complex_standard_state_correction`` in
  ``AbsoluteBindingProtocolResults`` has a non-0 kcal/mol value.
  The values returned by ``get_estimate()`` and ``get_uncertainty()``
  are unchanged. (`PR #2412 <https://github.com/OpenFreeEnergy/openfe/pull/2412>`_).

**Deprecated:**

* <news item>

**Removed:**

* <news item>

**Fixed:**

* <news item>

**Security:**

* <news item>
