# ada-conversation

Standalone Go 1.27+ and bounded **Fari 5** conversation runtime (`module github.com/WillBeebe/ada-conversation`).

`ada-conversation` packages the pure, reusable runtime foundations and Wave 1–3
feature implementations extracted from the Ada 07 voice-loop architecture behind
stable Go interfaces and independent default-off switches on `turn.Engine`.
Study runners, datasets, corpus generators, and scoring harnesses remain in
`catena-labs`; `ada-conversation` has **zero** imports of `catena-labs`.

## Package Layout

| Package | Role | Fari 5 Policy |
|---|---|---|
| `capture` | WASM-compatible 20 ms frame-cursor detector, canonical 16 kHz mono PCM16 WAV codec, sinc resampler | `capture/policy.fari` (`capolicy`) |
| `f1` | Bounded RAM-only session memory, opener intent matcher, streaming output guard, provider context builder | `f1/policy.fari` (`f1policy`) |
| `f2` | First-frame capture readiness handshake, truthful UI/ready-cue gating, track lifecycle cleanup, monotonic traces | `f2/policy.fari` (`f2policy`) |
| `turn` | Conversation `Engine`, isolated `DraftRegistry`, provider contracts (`ASRProvider`, `LLMProvider`), HTTP/NDJSON `Server`, loopback `RelayHandler`, feature switch wiring | `turn/policy.fari` (`turnpolicy`) |
| `features` | `Switches` registry (all default-off `S0`), single-flag rollback, `D3` isolation helper, retired `A3`/`E4` guards | — |
| `features/listen` | **A1** dual-threshold quiet-speech detector & **A2** calibrated pause continuation predictor (+ frozen fallbacks) | `features/listen/policy.fari` (`listenpolicy`) |
| `features/a3` | **A3** fixed 560 ms endpoint fallback contract (adaptive threshold retest deferred & non-reopenable) | `features/a3/policy.fari` (`a3policy`) |
| `features/plan` | **B1** syntactic first-clause splitter & **B2** typed dependency `PlanDAG` with transitive invalidation | `features/plan/policy.fari` (`planpolicy`) |
| `features/b3` | **B3** bounded dual-sketch hypothesis planner & 1-slot `InferenceSlotGuard` (+ single-job fallback) | `features/b3/policy.fari` (`b3policy`) |
| `features/memory` | **C1** semantic repeat-question `IntentMatcher` & **C2** ACK-gated bounded `FactIndex` | `features/memory/policy.fari` (`mempolicy`) |
| `features/c3` | **C3** token-budgeted `ContextSelector` & `ContextPacket` (+ recent-turns fallback) | `features/c3/policy.fari` (`c3policy`) |
| `features/voice` | Frozen 64-specialist parametric voice primitives & versioned `million.Word` control wire codec | `features/voice/policy.fari` (`voicepolicy`) |
| `features/d3` | **D3** isolated silent speculative RAM voice worker (6-invariant promotion, zero predictor leak, outside foundation comparison) | `features/d3/policy.fari` (`d3policy`) |
| `features/c4` | **C4** bounded session-local living glyph codec & store | `features/c4/policy.fari` (`c4policy`) |
| `features/runtime` | **E1** speculative admission/backpressure gate & **E2** verified prefix/tail audio transport + windowed-sinc join | `features/runtime/policy.fari` (`rtpolicy`) |
| `features/e3` | **E3** priority-capped browser audio deadline scheduler & load shedding | `features/e3/policy.fari` (`e3policy`) |
| `features/e4` | **E4** fail-closed learning-off guard (`learning_enabled=false` -> `Defer`; retired & non-reopenable) | `features/e4/policy.fari` (`e4policy`) |

## Feature Switches & Single-Flag Rollback

`turn.DefaultEngineConfig()` starts in the frozen **S0** baseline:
- `Arm: capture.ArmS0`, `SpeculationEnabled: false`
- `Features: features.Switches{}` (every Wave 1–3 feature switch is `false`)

Enable individual treatments explicitly via `EngineConfig.Features` or
`Engine.SetFeatures(sw)`. Roll back any single treatment atomically without
affecting other switches via `Engine.RollbackFeature("B1")`, or return to
frozen S0 via `Engine.RollbackAllFeatures()`.

- **D3 Isolation:** `Features.D3` controls only the isolated silent voice
  render lane (`Engine.SubmitSilentClauseDraft` / `Engine.FinalizeSilentClause`).
  It is stripped from `Engine.FoundationFeatures()` and never perturbs
  foundation `/ask` streams or comparison telemetry.
- **A3 & E4 Guards:** Attempting to enable `A3Adaptive` or `E4Learning` fails
  validation (`features.ErrA3AdaptiveDeferred`, `features.ErrE4LearningRetired`)
  and is unconditionally coerced fail-closed to 560 ms fixed endpointing and
  learning-off `Defer`.

## Deterministic Regeneration & Testing

Every Fari 5 policy pins its compiler dependency, source SHA-256, interface
digest, plan digest, and generated Go output SHA-256 in unit tests.

```bash
cd ada-conversation
GOWORK=off go generate ./...
GOWORK=off go build ./...
GOWORK=off go vet ./...
GOWORK=off go test -race -count=1 ./...
GOOS=js GOARCH=wasm GOWORK=off go build ./capture/...
```
