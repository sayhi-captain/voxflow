# voxflow documentation

This directory keeps a copy of the architecture records for voxflow so that design decisions are traceable from the code. The working copies are also kept in the "AI Call System" project (paths below); when the two differ, the newer file with the later date wins, and the ADR log below says which decision superseded which.

## Index

| File | What it is | Project copy |
| :-- | :-- | :-- |
| [design/in-call-verification-service-design-v2.md](design/in-call-verification-service-design-v2.md) | Architecture design v2 (implementation-ready draft; supersedes v1) | `claude/in-call-verification-service-design-v2.md` |
| [reviews/design-review-in-call-verification-service-v1.md](reviews/design-review-in-call-verification-service-v1.md) | Review of design v1 that produced v2 (blocking items B1-B6) | `claude/design-review-in-call-verification-service-v1.md` |
| [status/2026-12-17-progress-and-next-steps.md](status/2026-12-17-progress-and-next-steps.md) | Progress audit against the design and the Phase 1 plan | `claude/voxflow-progress-and-next-steps-2026-12-17.md` |
| [adr/0001-silero-runtime-and-g1-language-scope.md](adr/0001-silero-runtime-and-g1-language-scope.md) | Decision: Silero via ONNX Runtime + cgo; Tier 1 languages English and Mandarin | `claude/adr-silero-runtime-and-language-scope.md` |

Other documentation that lives elsewhere in the repo: [`README.md`](../README.md) (status, quick start, configuration), [`eval/schema/annotation-guide.md`](../eval/schema/annotation-guide.md) and [`eval/datasets/README.md`](../eval/datasets/README.md) (dataset annotation).

## Decision log

| ADR | Date | Status | Decision |
| :-- | :-- | :-- | :-- |
| 0001 | 2026-12-17 | accepted | Silero VAD runs in-process via ONNX Runtime through cgo (build tag `ort`), with crash-handling guardrails; G1 Tier 1 languages are English and Mandarin Chinese; audio recording for dataset building is permitted. Supersedes the initial recommendation of a pure-Go port (kept in the ADR as the rejected alternative). Pinned: ONNX Runtime 1.32.0, `yalue/onnxruntime_go` v1.38.0 (compatibility gate and fallback in the ADR). |

## Conventions

- Add a new numbered ADR under `adr/` for every architecture selection; do not rewrite an accepted ADR, supersede it with a new one and update the log above.
- Date status snapshots in `status/` in the file name.
- Keep design and review files verbatim; put changes and deviations in ADRs or in a new design version.
