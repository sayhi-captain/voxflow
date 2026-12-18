# ADR 0001: Silero VAD runtime and G1 language scope

Date: 2026-12-17
Status: **accepted** (owner decision, 2026-12-17)
Related: design v2 sections 3.1, 4.2, 4.4, 7.4, 11, Appendix C; repo `sayhi-captain/voxflow` @ `1365393`.

## 1. Decision

1. **Silero VAD runs in-process through ONNX Runtime (ORT) called via cgo.** Rationale from the owner: all future deployments are Docker images with one OS and one CPU architecture, so cgo and a shared library are not a portability problem; and Silero model releases change capability materially, so dropping a new ONNX file in is worth more than owning a hand-written port.
2. **Tier 1 (gating) languages for G1: English and Mandarin Chinese.**
3. Audio recording for dataset building is permitted (consent text, `store_audio` default `none` outside eval sets, retention TTL; design section 11).

The first version of this ADR recommended a pure-Go port (option A below). It was overruled for the reasons in item 1. Option A stays recorded as the rejected alternative with its measurements.

## 2. Facts gathered (measured or checked on 2026-12-17)

- Silero VAD wheel 6.3 is MIT licensed in its package metadata. The "CC BY-NC" badge on the PyPI page belongs to other Silero products; confirm the LICENSE file at whichever version is pinned.
- The wheel ships a 16 kHz-only export `silero_vad_16k_op15.onnx` (opset 15, 310k parameters, plain ops: Conv x6, Gemm x2, Relu, Sigmoid, Tanh). Inputs `input[batch, seq]`, `state[2, batch, 128]`, `sr`; outputs `output[batch, 1]`, `stateN`. The default `silero_vad.onnx` wraps both sample rates in an `If` node.
- ONNX Runtime 1.29.0 (Python), 1 thread, AVX-512 Xeon sandbox (2 vCPU): about 75 us per 32 ms block at batch 1, about 47 us per block at batch 32.
- **Batch composition does not change results.** Running the same session alone and inside batches of 2, 8 and 32 (any slot) over 300 blocks gave bit-identical probabilities (max abs diff 0, no threshold flips), and repeated runs were identical. This holds for this ORT build and CPU only; different CPUs or ORT versions can pick different kernels, so the ORT version and CPU flags must go into the run manifest.
- Pure-Go proxy (scalar float32 dot products with the real layer shapes, 1 thread): about 215 us per block with the STFT as conv, about 130-150 us with an FFT STFT. Proxy benchmark, not a finished port.

| Load | Blocks/s | ORT b=1 | ORT b=32 | Pure Go (215 us) |
| :-- | :-- | :-- | :-- | :-- |
| Tier A, 200 streams | 6,250 | 0.5 core | 0.3 core | 1.3 cores |
| Tier B, 1000 streams | 31,250 | 2.3 cores | 1.5 cores | 6.7 cores |

## 3. Options considered

| | A. Pure-Go port (rejected) | **B. ORT via cgo, in-process (chosen)** | C. Remote Python worker |
| :-- | :-- | :-- | :-- |
| Repo policy (stdlib-only, `CGO_ENABLED=0`) | Fits | Breaks it for the `ort` build; first third-party dependency | Fits Go side, adds a service |
| Model upgrades | Re-port and re-verify per architecture change | Drop-in, subject to the adapter contract (section 5) | Drop-in |
| Compute | About 2-3x ORT | Lowest | Lowest, but 31k RPC/s on the critical path at Tier B |
| Reproducibility | Deterministic Go math on any CPU | Same machine and ORT version reproduce exactly; differs across CPUs/versions | Same as B |
| Failure domain | Recoverable panics | Native fault kills the process (section 4) | Remote failure for every call |
| Status | Rejected: re-port cost on every model change | Accepted | Rejected for production; used as the reference oracle for golden vectors |

## 4. Crash handling for native code (required guardrails)

What can and cannot be handled:
- Ordinary ORT errors (bad input shape, load failure) come back as a status from the C API and become Go errors. These are handled normally.
- A native fault inside C code (SIGSEGV, SIGBUS, SIGILL, `abort()` on out-of-memory) **cannot** be caught with `recover()`; the Go runtime terminates the whole process. A hung native call cannot be cancelled either. So "handling" means prevent, contain, detect, recover.

| Layer | Requirement |
| :-- | :-- |
| Prevent | Validate every input before the call (length 512 + 64 context, all samples finite, state shape). Verify the model's input/output names and shapes at load and fail fast. Pin the ORT shared library and wrapper versions and check their SHA-256 in the Dockerfile and CI. One session per shard created at start-up, `intra_op=1`, `inter_op=1`. Use a small fixed set of batch sizes (1, 2, 4, 8, 16, 32) so shape variety is bounded. Soak and fuzz tests under the `ort` tag in CI. |
| Contain | Run several kernel processes per host so a native crash drops about 1/N of calls, not all of them. Keep a **sidecar mode** open as a configuration switch behind the same `vad.Model` interface: the same ORT code in a separate `vad-sidecar` process, one tick-batched message per shard per tick over a Unix socket (about 31 messages/s per shard, not per session), with the LSTM state held by the Go kernel so the sidecar is stateless and restartable. Enable it in production if soak tests or production show any native crash, or if the blast radius is unacceptable. |
| Detect | A per-shard watchdog on tick duration. If a native call exceeds its deadline, mark the shard unhealthy, switch its sessions to the energy VAD (already implemented), emit `VADLag` / `InferenceDegraded`, mark the run `degraded`. |
| Recover and diagnose | Container restart policy (`restart: always` or orchestrator equivalent); clients reconnect. `GOTRACEBACK=crash` and `debug.SetCrashOutput` to a file on a mounted volume; core dumps enabled where the host allows. Log ORT version, model SHA-256 and CPU flags at start-up and in the manifest. Per-call recording (design 4.7 and 7.2) is the reproducer for a crashing input. |

## 5. Allocation and performance impact

- The repo's zero-allocation guards (re-framer, ring, pacer, `vad.Engine` with the energy model) are **not weakened**: the per-session hot path stays at 0 allocs/op. `TestProcessTickAllocs` keeps asserting 0 for the energy model.
- C-side allocations inside ORT are not Go heap allocations, so they do not add GC pauses, but they do count toward container memory. Bound them with session options and fixed batch buckets.
- The Go wrapper may make a few small allocations per `Run`. Because there is one `Run` per shard per tick (about 31 per second per shard), not one per session, this does not scale with session count. New invariant for the ORT adapter: **allocations per tick are O(1) per shard and independent of the number of sessions**, enforced by a budget test under the `ort` tag instead of `== 0`. Pre-allocate input, state and output tensors per batch bucket and reuse them; copy each session's 1 KB LSTM state into and out of the batch tensor every tick.
- If the wrapper's per-`Run` allocations prove too high, replace it with a small own cgo shim over the ORT C API (about 100 lines) without changing the Go interface.
- cgo call overhead is sub-microsecond, but each `Run` (75 us to about 1.5 ms) is long enough that Go may give a blocked shard its own OS thread. Keep ORT `intra_op=1` and set `GOMAXPROCS` so ORT threads and Go threads do not oversubscribe cores; Tier A and Tier B gates measure this.

## 6. Build, packaging and interface changes in the repo

- ORT adapter behind a build tag `ort` (for example `internal/vad/ortvad`). Default `go build` and `go test ./...` stay cgo-free and dependency-free; Docker and CI jobs build with `-tags ort`. The factory `vad.NewModel("silero", ...)` returns a clear "not compiled in" error without the tag.
- `go.mod` gains the first third-party dependency (an ORT Go wrapper). Update the README statement that the module is stdlib-only.
- `vad.Model.Probs(batch, out)` has no error return today. It must return an error (or expose a health flag) so failures, timeouts and the watchdog reach the engine. Its doc comment ("must be allocation-free per call") is relaxed for the ORT adapter as in section 5.
- `Release(session)` frees that session's state slot.

## 7. Model-version iteration process (the reason for this choice)

1. `models.yaml` entry per version: path, SHA-256, `languages`, `license_note`, input/output signature.
2. Adapter contract checked at load: input name and shape, state shape, context length, sample rate. A new Silero version with the same contract is a file swap; a changed contract needs only an adapter change, not kernel changes.
3. Golden vectors generated with the reference Python onnxruntime (fixtures committed): per-block probability tolerance 1e-3 and identical `VADSpeechStart/End` events on the pause set between ORT-in-Go and the reference.
4. New versions are compared against the previous one on the pause set as an experiment arm (`vad.silero.model_version`) and a regression report is produced before the default changes.
5. Evaluation and replay runs record ORT version and CPU flags in `run_manifest.json`; gate comparisons run on a fixed image and hardware class.

## 8. Language scope for G1

Language-independent: Silero VAD, inference worker, `W(p)` endpoint, calibration harness, recording and replay, scorers.
Per-language: dataset and native annotation (design 7.4: 300 pause + 300 end-of-turn each), lexicons, chunker punctuation rules, calibration and reporting, TTS voice checks.

Coverage (checked 2026-12-17):
- Smart Turn v3.x supports 23 languages: Arabic, Bengali, Chinese, Danish, Dutch, German, English, Finnish, French, Hindi, Indonesian, Italian, Japanese, Korean, Marathi, Norwegian, Polish, Portuguese, Russian, Spanish, Turkish, Ukrainian, Vietnamese. No per-language accuracy is published.
- Deepgram Nova-3 lists all 23; the page did not state streaming support per language, so verify each in a coverage matrix.
- Cartesia Sonic 3.6 covers 44 languages including all 23. The repo currently uses `sonic-3`.
- Languages with ASR and TTS but no Smart Turn: for example Thai, Hebrew, Greek, Czech, Romanian, Hungarian, Swedish, Tagalog, Malay, Urdu, Persian, Tamil, Telugu.

| Tier | Languages | Data | Gate |
| :-- | :-- | :-- | :-- |
| **1 gating (decided)** | **English, Mandarin Chinese** | TTS-synth + human recordings, native annotation, 300+300 target | Full G1: relative PIR reduction >= 50%, response gap within +100 ms of baseline |
| 2 reported | The other 21 Smart Turn languages, in commercial priority order | TTS-synth + small native-speaker spot set | No-regression guard vs fixed baseline; reported, not blocking |
| 3 pipeline-only | Languages outside Smart Turn's 23 | Smoke tests | `fixed` or lexical arm only; no turn-model claim |

Code findings affecting multilingual work (as read in the repo): `arbiter.isFarewellSuffix` is a hard-coded switch of English and Chinese farewells; hesitation counting uses `strings.Fields`, which does not segment Chinese, Japanese or Thai; the chunker only has CJK-specific thresholds; the ASR language and the TTS voice come from single settings rather than per-language ones. Tier 1 needs the Mandarin segmentation fix first; Tier 2 and 3 need the rest.

## 9. Pinned versions (owner instruction 2026-12-17: latest stable)

Checked on 2026-12-17 against PyPI (ORT) and pkg.go.dev (wrapper).

| Component | Pin | Notes |
| :-- | :-- | :-- |
| ONNX Runtime shared library | **1.32.0** (latest stable; C API version 32) | Linux CPU build from the official GitHub release |
| Go wrapper | **`github.com/yalue/onnxruntime_go` v1.38.0** (latest tag, 2026-10-23) | Its README states it was written against the 1.31.0 C API headers and "will probably only work" with the same shared-library version |
| Reference oracle for golden vectors | Python `onnxruntime` 1.32.0 | The measurements in section 2 used Python ORT 1.29.0; regenerate them on 1.32.0 when the fixtures are created |

SHA-256 of the release tarballs (verify in the Dockerfile and CI before unpacking):

| Asset | SHA-256 |
| :-- | :-- |
| `onnxruntime-linux-x64-1.32.0.tgz` | `bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503` |
| `onnxruntime-linux-aarch64-1.32.0.tgz` | `81a46251dd90da4122f4b9ceb4433f836fbc79ee1eddffca7c09033af81a1939` |
| `onnxruntime-linux-x64-1.31.1.tgz` (fallback) | `c849e36a1ef3e22d4ff217b9d1ce4a3cf5b9467b975610913ae959ad5b16bdc9` |
| `onnxruntime-linux-aarch64-1.31.1.tgz` (fallback) | `5317505e2da99be65f8e2775ba3c2afd6d2961fd78aba1bd8f56159f48820c78` |

**Compatibility gate (not yet verified).** The newest wrapper targets ORT 1.31.0 headers while the newest ORT is 1.32.0. ORT's versioned C API is designed so a newer library serves requests for older API versions, but the wrapper authors do not promise it, and this pairing could not be run in the analysis sandbox (the Go module proxy is blocked there). Therefore the first `-tags ort` CI run on 1.32.0 must pass: model load with signature check, golden-vector parity, the allocation-budget test and a soak run. If any fails, pin ORT **1.31.1** (same API line as the wrapper's headers; hashes above) and record that in this ADR.

Update policy: bump ORT or the wrapper only in a dedicated change that re-runs the `ort` test suite, the golden-vector parity test and the pause-set regression report (section 7); update the table above and the Dockerfile together.

## 10. Open items
- Confirm sidecar-mode trigger criteria after the first soak test.
- Run the compatibility gate in section 9 on the first `ort` build.
