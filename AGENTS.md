# ada-conversation — Agent & Contributor Rules

`ada-conversation` (`github.com/WillBeebe/ada-conversation`) is the standalone,
device-agnostic Go 1.26+ and Fari 5 conversation runtime extracted from the Ada
voice-loop foundations and reusable Wave 1–3 treatments.

## 1. Go 1.26+ and Fari 5 Only (Zero Python)

- Write all runtime logic, HTTP/NDJSON handlers, audio codecs, schedulers, and
  tests in standard-library Go 1.26+.
- Author all safety, admission, promotion, ACK, endpoint, and guard decision
  predicates in bounded **Fari 5** (`fari 5` with explicit `profile` limits:
  `max_loop_steps`, `max_alloc_bytes`, `max_call_depth`).
- Regenerate `internal/*policy/policy_gen.go` strictly via the pinned
  `github.com/WillBeebe/fari/wire/cmd/faric` compiler (`go generate ./...`).
- **Never hand-edit generated `policy_gen.go` files.**
- **Never add Python scripts, `.py` files, or inline `python3` invocations.**

## 2. Clean Module Boundary (Zero Lab Imports)

- `ada-conversation` MUST NEVER import `github.com/WillBeebe/catena-labs` or
  any study runner, corpus generator, dataset, scorer, or blind-panel package.
- Research harnesses in `catena-labs` may import a pinned version of
  `ada-conversation`; the dependency arrow is strictly one-way.
- Keep `capture/` free of OS or filesystem dependencies so browser clients can
  compile it directly to WebAssembly (`GOOS=js GOARCH=wasm`).

## 3. Device-Agnostic & Redaction Hygiene

- Never embed personal device names, private hostnames, local `.local` domains,
  or browser/hardware names in source code, comments, tests, or documentation.
- Configure endpoints, audio backends, and model identifiers explicitly at
  runtime.
- Never persist raw transcripts, raw PCM audio, or private credentials in
  telemetry structs.

## 4. Safety, Rollback & Retired-Treatment Invariants

- **S0 is the frozen default baseline:** `turn.DefaultEngineConfig()` defaults
  to `ArmS0`, `SpeculationEnabled: false`, and all `EngineConfig.Features`
  switches set to `false`.
- **Single-flag rollback:** Every opt-in feature switch (`A1`, `A2`, `B1`, `B2`,
  `B3`, `C1`, `C2`, `C3`, `C4`, `D3`, `E1`, `E2`, `E3`) is independently
  selectable and reversible back to frozen `S0` via a single flag toggle.
- **D3 isolation:** Silent speculative voice rendering (`D3`) runs exclusively
  on its isolated render lane (`features/d3`) outside foundation comparison and
  cannot mutate `RealPredictor` or foundation `/ask` streams without passing
  all 6 promotion invariants.
- **Retired / deferred controls stay closed:**
  - `A3` adaptive endpoint retest remains deferred; runtime endpointing stays
    locked to the 560 ms fixed fallback contract (`features/a3.Fixed560Fallback`).
  - `E4` online adaptive speculation learning remains disabled (`learning_enabled=false`
    in Fari 5 `e4policy`, forcing fail-closed `Defer`).
  - Neither control may be silently reopened or bypassed by renaming.

## 5. Verification

Run from the `ada-conversation/` module root:

```bash
GOWORK=off go build ./...
GOWORK=off go vet ./...
GOWORK=off go test -race -count=1 ./...
GOOS=js GOARCH=wasm GOWORK=off go build ./capture/...
```
