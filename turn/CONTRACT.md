# Ada Conversation Canonical Runtime Contract (`ada-conversation/v1`)

This document freezes the reusable turn engine, capture, provider, session,
streaming, partial-caption, cancellation, and redaction contracts owned by
`github.com/WillBeebe/ada-conversation`.

## 1. Module & Dependency Boundary

- **Module:** `github.com/WillBeebe/ada-conversation` (Go 1.27+, stdlib + pinned
  `github.com/WillBeebe/fari/wire` only).
- **Strictly one-way dependency:** `ada-conversation` MUST NEVER import
  `github.com/WillBeebe/ada`, `github.com/WillBeebe/catena-labs`, or
  `github.com/WillBeebe/nectere`.
- **WebAssembly capture boundary:** `ada-conversation/capture` has zero OS,
  filesystem, network, or subprocess imports and compiles cleanly for
  `GOOS=js GOARCH=wasm`.
- **Zero command authority:** `ada-conversation` owns audio capture, turn
  coordination, bounded RAM session state, provider lifecycle interfaces, and
  redacted telemetry. Task parsing, swarm selection, signed approvals, and
  graph/TurnLoop effects remain exclusively in host adapters.

## 2. Frozen Baseline & Retired Guards

- `turn.DefaultEngineConfig()` starts in frozen baseline **S0**:
  - `Arm: capture.ArmS0`, `SpeculationEnabled: false`
  - `F1Enabled: true`, `F2Enabled: true`
  - `Features: features.Switches{}` (all 13 opt-in Wave 1-3 switches `false`)
- `turn.NewEngineChecked(cfg)` rejects deferred/retired switches before startup:
  - `Features.A3Adaptive = true` -> `features.ErrA3AdaptiveDeferred` (endpoint
    locked to `features.FixedA3EndpointMS = 560` ms).
  - `Features.E4Learning = true` -> `features.ErrE4LearningRetired` (learning
    permanently off via Fari 5 `e4policy` -> fail-closed `Defer`).
- `Engine.Features()` and `Engine.SetFeatures` coerce retired switches off;
  `Engine.FoundationFeatures()` strips isolated `D3` from foundation comparisons.
- Programmatic contract check: `turn.FrozenContract()` returns the frozen bounds
  and pinned Fari 5 policy source SHA-256 digests (`capture`, `f1`, `f2`, `turn`).

## 3. Capture Contract (`capture`)

- **Frame cursor:** `capture.Detector` steps strictly on `FrameMS = 20` ms
  aligned frames without peeking ahead into oversized callback chunks.
- **Canonical audio:** `BuildCanonicalWAV` copies the trimmed window
  (`OnsetMarginMS = 220` ms, `ReleaseTailMS = 160` ms), applies Blackman-windowed
  sinc resampling (`ResampleSinc`), and encodes 16 kHz mono PCM16 RIFF/WAVE
  (`CanonicalSampleRate = 16000`, `WAVHeaderBytes = 44`, `DefaultMaxWAVBytes = 2 MiB`).
- **Silence:** Pure silence or sub-threshold frames never activate speech and
  emit zero events (`preview`, `revoke`, `final`).
- **Speculation & revisions:** Governed by Fari 5 `capolicy` (`CanPreview`,
  `ShouldRevoke`, `EndpointReached`, `IsEligibleForSpeculation`):
  - Requires `MinVoicedFrames = 5`, `MaxPreviewsPerTurn = 2`, private mic route,
    and no pending playback ACK.
  - Resumed speech revokes the active preview locally first (`EventRevoke`) and
    advances `Revision` monotonically (`NextRevision = Revision + 1`).
  - Automatic endpoint fires at `EndpointGateMS = 550` ms (560 ms on the 20 ms
    grid), emitting `EventFinal` with `EligibleRevision` (`nil` if revoked or
    unpreviewed) and canonical WAV bytes verified via `EqualPCM16WAV`.

## 4. Turn Engine, Session & Partial-Caption Contracts (`turn`)

- **Single final owner per turn:** `Engine.Ask` atomically claims final
  ownership for `(sessionID, turnID)` under session lock. Duplicate `/ask`
  requests fail closed with `ErrDuplicateFinal` (HTTP 409) without re-running
  ASR/LLM or mutating history.
- **Bounded RAM state:** `MaxSessionHistory = 5` acknowledged exchanges,
  `MaxActiveDrafts = 1`, `MaxBacklog = 0`, `MaxAttemptsPerTurn = 2`,
  `UnclaimedTTLNS = 2s`, `MaxBufferedBytes = 64 KiB`, `MaxAnswerTokens = 128`,
  `MaxFences = 4096`.
- **Atomic promotion & exact WAV parity:** `DraftRegistry.ClaimFinal` seals the
  turn and evaluates Fari 5 `CanPromote` requiring exact `SessionGeneration`,
  `Epoch`, `HistoryVersion`, `F1StateVersion`, `Model`, `PromptFingerprint`,
  foundation feature switches, and byte-identical `capture.EqualPCM16WAV`.
- **Empty/silence transcript:** If mic ASR returns empty/whitespace text, the
  turn terminates cleanly with `ErrEmptyTranscript` (`Disposition = "no_speech"`,
  `ErrorCode = "empty_transcript"`), zero LLM calls, zero history commit, and
  no spurious speculation degradation.
- **Partial captions & revisions:** `CaptionWindow` tracks per-turn monotonic
  revisions (`CaptionUpdate{Epoch, Revision, Text, Partial}`). Partials never
  commit; stale lower revisions are ignored (`Stale = true`); stale finals fail
  with `ErrStaleRevision`; blank finals fail with `ErrEmptyTranscript`; at most
  one final commits (`CommittedFinal = true`); `Cancel()` permanently blocks
  subsequent commits; `TelemetrySummary()` omits raw text.
- **History ACK & F1 presentation:** Exchanges remain pending until confirmed
  playback `Engine.Ack` (`CanCommitAck`). Duplicate ACKs in the same epoch are
  idempotent no-ops (`Committed = false, Duplicate = true`). Drafts can never
  call `MarkPresented` (`ErrDraftPresented`, HTTP 403).

## 5. Streaming, Transport & Cancellation Contracts (`turn`, `relay`)

- **Outward stream (`StreamEvent`):** Strictly `Final = true`, `IsDraft = false`,
  contiguous `Seq` (`1, 2, 3...`), monotonic `TimestampNS`, types `heard`,
  `delta`, `phrase`, terminal `end` or `error`. `RendererSink` enforces zero
  pre-final emissions, zero events after `end`/`error`/`Stop`, and zero restart
  after partial playback.
- **HTTP/NDJSON `ada07/v1` (`turn.Server`, `relay.HTTPRelay`):** Allowlisted
  routes (`/health`, `/preview`, `/revoke`, `/ask`, `/presented`, `/stop`,
  `/clear`, `/ack`), strict JSON field allowlists, loopback-only defaults,
  embedded URL credentials rejected, single-step local alias remapping separate
  from `PrivateModels`, and fail-closed HTTP 403 on hosted `/preview`.
- **Cancellation & lifecycle:**
  - `Engine.Stop`: cancels active final/promoted work, fences the turn, discards
    pending history (even after `EventEnd` before `/ack`), and discards unseen
    F1 reservations.
  - `Engine.Clear`: cancels active work, releases all session drafts/PCM, clears
    history/pending exchanges, and increments both `Generation` and `Epoch`.
  - `Engine.Close`: idempotently marks engine closed, clears unpromoted drafts,
    cancels all active final/promoted turns, retires isolated D3 workers, and
    causes subsequent `Preview`/`Ask`/`SetFeatures` calls to fail with
    `ErrEngineClosed` (HTTP 503).
- **Adopted draft retry:** Governed by Fari 5 `CanRetryAdopted` — at most one
  fresh retry when an adopted draft fails strictly before the first outward
  event; failures after first outward event emit terminal `EventError`.

## 6. Provider Contracts (`turn`, `providers`)

- `turn.ASRProvider` (`Recognize(ctx, ASRRequest) (ASRResult, error)`, `ModelID()`)
  and `turn.LLMProvider` (`Stream(ctx, LLMRequest, emit) (LLMResult, error)`,
  `ModelID()`) decouple the engine from concrete backends.
- `providers.LiveASR`: loopback-by-default whisper.cpp HTTP (`/inference`) with
  optional serialized CLI fallback, canonical WAV check before single-slot
  `prioritySlot` (finals preempt queued drafts), non-interruptible active
  inference bounded by `CallTimeout`, discarding transcripts on caller cancel
  while preserving busy/discard telemetry.
- `providers.LiveLLM`: loopback-by-default OpenAI/llama-server SSE
  (`/v1/chat/completions`), 128-token hard cap, single-slot `prioritySlot`, and
  provider-confirmed slot unwind (`auto` / `poll_slots` / `unwind_eof`). Unconfirmed
  unwind marks the slot uncertain (`SlotUncertain() == true`) fail-closed until
  `/slots` confirms idle.

## 7. Telemetry Redaction Invariants

- `TurnTelemetry`, `ASRCallRecord`, `LLMCallRecord`, `CaptionSummary`, and
  `browser.RedactedTelemetry` MUST NEVER contain raw speech/PCM/WAV bytes,
  base64 WAV headers, audio hashes, raw transcripts, assistant replies, or
  credentials (Bearer tokens, API keys, passwords, URL userinfo).
- Repeated draft failure diagnostics record only bounded coded error reasons
  (`speculation_fallback_s0: repeated draft failures (<code>)`).
- Provider and relay error wrappers scrub configured auth tokens, Bearer/Basic
  headers, key-value secrets, URL userinfo, and base64 WAV headers before
  storing `rec.Err` or writing HTTP error responses.
- Programmatic audit helpers: `turn.AuditTurnTelemetry`, `turn.AuditASRStats`,
  `turn.AuditLLMStats`.

## 8. Consumer Integration Map (Ada, Labs, Nectere)

| Consumer | Uses from `ada-conversation` | Stays in Consumer |
|---|---|---|
| **Ada host (V02)** | `turn.Engine`, `turn.Server`, `providers`, `relay`, `capture` | Local host CLI mode, single session/provider lifecycle owner, Mater/Tatrix state |
| **Labs harnesses (V02)** | Canonical `capture`, `turn`, `f1`, `f2`, `features`, `relay` | Study runners, datasets, corpus generators, scoring, frozen historical controls |
| **Nectere voice adapter (V03)** | `capture.Detector`, `capture.BuildCanonicalWAV`, `turn.Engine` / `turn.CaptionWindow` / local transport | `voicegraph` task parsing, swarm selection, preview continuation binding, signed Fari approvals, TurnLoop effects, `activeconv` |
