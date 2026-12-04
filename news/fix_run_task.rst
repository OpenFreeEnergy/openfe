**Added:**

* <news item>

**Changed:**

* <news item>

**Deprecated:**

* <news item>

**Removed:**

* <news item>

**Fixed:**

* Improved ``openfe.Worker.execute_unit()`` and ``openfe run-task`` behavior to handle more error and exception types.
More failure modes (such as errors while loading protocol units) will occur before a task is marked as ``IN_PROGRESS`` (`PR #2303 <https://github.com/OpenFreeEnergy/openfe/pull/2303>`_).

* Addressed several common error cases in ``openfe.Worker.execute_unit()`` and ``openfe run-task`` where tasks would be left as ``IN_PROGRESS``, which are now appropriately handled as failed (`PR #2303 <https://github.com/OpenFreeEnergy/openfe/pull/2303>`_).

**Security:**

* <news item>
