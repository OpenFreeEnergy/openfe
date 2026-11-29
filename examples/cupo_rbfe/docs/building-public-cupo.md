# Building the pinned public cuPO OpenMM plugin

This guide reconstructs the recorded source-build layout for public cuPO 0.3.5.
The **core runtime is an official release binary**. Only the **OpenMM plugin is
compiled locally** from the public checkout. It is not a source build of the
core runtime. Read the [bounded qualification record](validation.md)
and [source/library pins](dependencies.md) separately from these instructions.

These commands describe a measured historical runtime layout, not a portable
resolved environment or validation of a rebuilt candidate. Record your actual
libraries and repeat the relevant checks.

## Prepare an isolated environment and pinned source

Use an existing isolated scientific environment containing OpenFE's required
dependencies, OpenMM development headers/libraries, Python, CMake, SWIG, a
compatible C++ compiler, and the CUDA compiler components. Set these variables
to your own locations; they are not paths from the measurement workstation:

```bash
export CUPO_SOURCE=/path/to/pinned/cuPotential
export OPENFE_ENV=/path/to/isolated/openfe-environment
export OPENFE_ROOT=/path/to/openfe-checkout
```

The recorded environment used Python 3.12.16, OpenMM distribution 8.4.0,
OpenMMTools 0.26.0 and SWIG from the isolated prefix. The loaded OpenMM runtime
also reported `8.4.0.dev-4768436`; retain both distribution and runtime build
identities. Package versions alone are not a solved portable environment lock.

For a new source directory, pin the public repository explicitly:

```bash
git clone https://github.com/NVIDIA/cuPotential.git "$CUPO_SOURCE"
git -C "$CUPO_SOURCE" checkout --detach fbfc4cb6282cd52d33f7adbbcbaeaa5c19b47d74
git -C "$CUPO_SOURCE" rev-parse HEAD
```

The pinned source's `.cuda-version` contains `13.4.3`. This source toolchain
release marker is distinct from the component version reported by `nvcc`.
The actual isolated build used **nvcc 13.4.92**, with NVRTC/nvJitLink 13.4.92
and cuFFT 12.4.0.43. No separate `cuda-toolkit=13.4.3` metapackage was recorded.
Record the resolved components rather than substituting the source marker
for the compiler's observed version.

## Fetch the official core runtime with upstream verification

Use the pinned checkout's
[`fetch_cupo`](https://github.com/NVIDIA/cuPotential/blob/fbfc4cb6282cd52d33f7adbbcbaeaa5c19b47d74/fetch_cupo).
The following selects the official repository and release explicitly:

```bash
env -u CUPO_RELEASE_URL CUPO_REPOSITORY=NVIDIA/cuPotential CUPO_RELEASE_TAG=v0.3.5 \
  "$OPENFE_ENV/bin/python" "$CUPO_SOURCE/fetch_cupo" "$CUPO_SOURCE"
```

Upstream reads the release's `SHA256SUMS`, identifies the cuPO tarball, verifies
the downloaded archive against its listed checksum, then extracts its runtime
payload into the checkout. Preserve that fetch log and release identity.
Archive verification and the individual loaded-library hashes are separate
records. Do not replace this step with an unchecked binary download.

The fetched payload supplies `build/libcupo.so` and
`build/runtime_build.json`. In the recorded build the versioned core library
was `libcupo.so.0.3.5`, SHA256
`da4f3a289acc208f08c1fd3212f51de4260a0a3b408a61d63b5a284995f4e966`.
Its availability in a public release does not change its own license terms.

## Compile the OpenMM plugin

These CMake arguments mirror the recorded build. They select the isolated
OpenMM installation explicitly instead of upstream `plugins/openmm/run_build`'s
default OpenMM prefix. Architecture `120` matches the measured SM120 GPU;
another architecture is a different build requiring its own validation.

```bash
export PATH="$OPENFE_ENV/bin:/usr/bin:/bin"
export LD_LIBRARY_PATH="$OPENFE_ENV/lib"

cmake -S "$CUPO_SOURCE/plugins/openmm" \
  -B "$CUPO_SOURCE/plugins/openmm/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DCMAKE_CUDA_COMPILER="$OPENFE_ENV/bin/nvcc" \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++ \
  -DCUDAToolkit_ROOT="$OPENFE_ENV" \
  -DOPENMM_INCLUDE_DIR="$OPENFE_ENV/include" \
  -DOPENMM_CORE_LIBRARY="$OPENFE_ENV/lib/libOpenMM.so" \
  -DOPENMM_CUDA_LIBRARY="$OPENFE_ENV/lib/plugins/libOpenMMCUDA.so" \
  -DOPENMM_EXTRA_INCLUDE_DIRS="$OPENFE_ENV/include/openmm/cuda" \
  -DCUPO_RUNTIME_DIR="$CUPO_SOURCE" \
  -DSWIG_EXECUTABLE="$OPENFE_ENV/bin/swig" \
  -DPython3_EXECUTABLE="$OPENFE_ENV/bin/python"

cmake --build "$CUPO_SOURCE/plugins/openmm/build" --parallel 8
```

The recorded outputs are:

| Output relative to cuPO source | Recorded SHA256 |
|---|---|
| `plugins/openmm/build/cpp/libOpenMMNvidia.so` | `7394616b5dfb5d265c9fffe6a1fd778f012fac8de0827453e8e86dcabd5be346` |
| `plugins/openmm/build/cpp/platforms/cuda/libOpenMMNvidiaCUDA.so` | `1e1f46b89bafbec0f23e860e613dec3a7e13e0d6102b53b8d33b294e5557822e` |
| `plugins/openmm/cpp/swig/_nvplugin.so` | `a1f92ca62547c02fa5bde4d58945e9a904d936302f247f04ef2796e1cd046645` |

A rebuild can have different hashes. Record the actual compiler, build options,
OpenMM ABI and resulting binaries; source equality does not establish binary
equality. This layout uses the plugin directly from the checkout and does not
require editing an installed package or running a privileged installation.

## Select only the required OpenMM platform plugins

The final runtime qualification candidate is
`d44e5bf95cd8ad47489633b65f2de1655270101988beadaf0e73be360fb6b861`.
It retains all earlier 851 source/library/input pins, with runtime/runner and
selected-directory verification added. The physical CUDA/cuPO binaries are
unchanged; the OpenMM platform-plugin lookup selection changes.

The earlier full platform-plugin directory stalled under MPS before cuPO import
or sampling. A bounded one-process full-selection startup probe timed out after
30 seconds; selecting only CPU/CUDA/PME passed, as did four concurrent cuPO
imports under the minimal selection. The exact extra component responsible is
not localized. This does not prove OpenCL alone was the cause, and no MPS binary
version replacement was adopted. Startup probes are not dynamics validation.

Create a fresh, isolated directory and point it to the original libraries:

```bash
export OPENMM_SELECTED_PLUGIN_DIR=/path/to/new/selected-platform-plugins
mkdir "$OPENMM_SELECTED_PLUGIN_DIR"
ln -s "$OPENFE_ENV/lib/plugins/libOpenMMCPU.so" "$OPENMM_SELECTED_PLUGIN_DIR/libOpenMMCPU.so"
ln -s "$OPENFE_ENV/lib/plugins/libOpenMMCUDA.so" "$OPENMM_SELECTED_PLUGIN_DIR/libOpenMMCUDA.so"
ln -s "$OPENFE_ENV/lib/plugins/libOpenMMPME.so" "$OPENMM_SELECTED_PLUGIN_DIR/libOpenMMPME.so"
```

Keep only those three entries in this directory; do not remove or rewrite the
installed plugin files. The recorded launcher validates their names, symlink
targets and target hashes. Record the actual selected CPU/CUDA/PME and cuPO
library hashes. This is an existing `OPENMM_PLUGIN_DIR` configuration workaround
with additional preflight checks, not a kernel or numerical-threshold change.

## Select the runtime environment

The recorded host driver remained **595.99.02**. The isolated runtime used
**`libcuda.so.615.71.10` as a user-space forward-compatibility library**; this
was not a host driver upgrade. If reproducing that exact runtime arrangement,
set `CUPO_COMPAT_LIBDIR` to the already provisioned directory containing that
library. Its recorded SHA256 is
`cbb5066afe62a76570d1d8100b94ad0d691327917bd51f3be917241855bba2a1`.
Provisioning or changing host drivers is outside this guide.

```bash
# Empty when no user-space compatibility directory is selected.
export CUPO_COMPAT_LIBDIR=/path/to/provisioned/compatibility-libraries

export PATH="$OPENFE_ENV/bin:/usr/bin:/bin:$PATH"
export LD_LIBRARY_PATH="${CUPO_COMPAT_LIBDIR:+$CUPO_COMPAT_LIBDIR:}$OPENFE_ENV/lib:$CUPO_SOURCE/build:$CUPO_SOURCE/plugins/openmm/build/cpp:$CUPO_SOURCE/plugins/openmm/build/cpp/platforms/cuda"
export PYTHONPATH="$OPENFE_ROOT/src:$CUPO_SOURCE/plugins/openmm/python:$CUPO_SOURCE/plugins/openmm/cpp/swig"
export OPENMM_PLUGIN_DIR="$OPENMM_SELECTED_PLUGIN_DIR"
export OPENFE_CUPO_SOURCE="$CUPO_SOURCE"
export OPENFE_CUPO_CONVERTER_SHA256=2bc0dc4652e8961eac10776848e2225958579195a29120f42916df4223293cb3
export OPENFE_CUPO_HELPERS_SHA256="$(cat "$OPENFE_ROOT/examples/cupo_rbfe/converter-helpers.json")"
export OMP_NUM_THREADS=8 OPENMM_CPU_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export PYTHONDONTWRITEBYTECODE=1
```

These library-path changes apply to this shell and its child processes. Keep
them out of global environment configuration. The converter pin is an expected
value for the selected public source, not a hash computed from arbitrary code
and then treated as independently trusted. The wrapper also records the
declared helper fingerprints. The current loader also requires the trusted
helper manifest before execution and compares fingerprints on restart.

A CPU-only import check does not create an OpenMM Context:

```bash
CUDA_VISIBLE_DEVICES='' "$OPENFE_ENV/bin/python" -c \
  'import openmm, nv_openmm_plugin; print(openmm.__version__); print(nv_openmm_plugin.__file__)'
```

An import pass establishes neither CUDA ABI operation nor force accuracy. Record
the actual shared libraries loaded by the subsequent process, not only the
directories selected above. Allocate a GPU through the local scheduler before
following the [run and validation guide](running.md). Preserve the original
cutoff, sampling, force policies and numerical criteria; leave the legacy
force-increment option unset. Build/import checks alone do not establish
restart qualification, matched speedup, convergence or complete binding results.

Keep full machine-specific environment/source manifests local. A portable
evidence export should contain relative filenames, compact source/library pins,
the actual result summary, and raw timing CSV only if timings were executed.
