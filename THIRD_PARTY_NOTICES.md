# Third-party notices for the cuPO integration

The original OpenFE [MIT license](LICENSE) and existing source attribution are
retained. This file records attribution for the minimization adaptation added
by the integration; it is not a complete inventory of every installed runtime
dependency.

## OpenMMTools

Project: https://github.com/choderalab/openmmtools

The replica minimization override in
`src/openfe/protocols/openmm_rfe/_rfe_utils/cupo.py` adapts the FIRE minimization
workflow from `openmmtools.multistate.MultiStateSampler._minimize_replica`.
The implementation retains NVIDIA attribution for its modifications and the
following upstream license, reproduced verbatim from the installed OpenMMTools
0.26.0 distribution's `licenses/LICENSE`:

```text
MIT License

Copyright (c) 2015-2019 Chodera lab // Memorial Sloan Kettering Cancer Center

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Existing Perses attribution

`src/openfe/protocols/openmm_rfe/_rfe_utils/multistate.py` already identifies its
Perses origin and links the upstream license. Its existing attribution is
preserved; the NVIDIA modifications do not claim authorship of that upstream
implementation.

## External cuPO dependency

The integration calls a separately installed cuPO converter and plugin. Their
implementation and compiled libraries are not redistributed here and remain
subject to their own terms.
