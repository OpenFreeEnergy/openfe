# Licensing and attribution

This integration is contributed under the project's [MIT license](../../../LICENSE).
The original OpenFreeEnergy copyright and license text remain unchanged.
[NOTICE](../../../NOTICE) identifies NVIDIA-authored additions and modifications.
[THIRD_PARTY_NOTICES.md](../../../THIRD_PARTY_NOTICES.md) includes the OpenMMTools
MIT notice for the adapted minimization routine.

Original source acknowledgements are retained, including the existing Perses
attribution in `multistate.py`. NVIDIA modifications receive a separate copyright
line. New NVIDIA-authored helper modules, example and tests use MIT SPDX headers;
the mixed-origin sampler adapter retains explicit upstream attribution.

LICENSE, NOTICE and THIRD_PARTY_NOTICES.md are included in distribution metadata.
The integration's license does not relicense the separately installed cuPO
converter, kernels, plugin or libraries, which are not included here.

The contribution imports existing OpenMM/OpenMMTools/mpiplus dependencies and
adapts the attributed OpenMMTools minimization workflow. It does not claim that
every line has a single origin.

Follow the [contribution guide](../../../CONTRIBUTING.md) and
[AI policy](../../../AI_POLICY.md). Human contributors must understand and review
the contributed code/documentation, disclose AI assistance and satisfy the
Developer Certificate of Origin. Public issues, PR prose and replies must follow
the policy's separate restrictions. License notices do not constitute contributor
attestation or company authorization.
