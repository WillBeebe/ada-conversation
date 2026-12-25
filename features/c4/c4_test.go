package c4

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"os"
	"os/exec"
	"strings"
	"testing"

	"github.com/WillBeebe/ada-conversation/features/c3"
	"github.com/WillBeebe/ada-conversation/features/c4/internal/c4policy"
	"github.com/WillBeebe/ada-conversation/features/d3"
)

const c4PinnedCompilerDep = "github.com/WillBeebe/fari/wire v0.0.0-20261224061007-f0b860dd2fc2"

func TestFari5C4PinnedRegeneration(t *testing.T) {
	goModRaw, err := os.ReadFile("../../go.mod")
	if err != nil {
		t.Fatalf("read ../../go.mod: %v", err)
	}
	if !strings.Contains(string(goModRaw), c4PinnedCompilerDep) {
		t.Fatalf("../../go.mod missing pinned compiler requirement %q", c4PinnedCompilerDep)
	}
	if c4policy.FariEdition != "fari 5" || c4policy.FariTarget != "go_lib" {
		t.Fatalf("unexpected Fari metadata: edition=%q target=%q", c4policy.FariEdition, c4policy.FariTarget)
	}
	srcRaw, err := os.ReadFile("policy.fari")
	if err != nil {
		t.Fatalf("read policy.fari: %v", err)
	}
	sum := sha256.Sum256(srcRaw)
	srcHex := hex.EncodeToString(sum[:])
	if srcHex != c4policy.FariSourceDigest || srcHex != PolicySHA256() {
		t.Fatalf("digest mismatch: disk=%s gen=%s wrapper=%s", srcHex, c4policy.FariSourceDigest, PolicySHA256())
	}
	committed, err := os.ReadFile("internal/c4policy/policy_gen.go")
	if err != nil {
		t.Fatalf("read policy_gen.go: %v", err)
	}
	cmd := exec.Command("go", "run", "-mod=readonly", "github.com/WillBeebe/fari/wire/cmd/faric", "app", "-experimental-app", "-profile", "go", "-target", "go_lib", "-package", "c4policy", "-o", "-", "policy.fari")
	cmd.Env = append(os.Environ(), "GOWORK=off")
	regen, err := cmd.Output()
	if err != nil {
		t.Fatalf("pinned faric regen failed: %v", err)
	}
	if !bytes.Equal(regen, committed) {
		t.Fatal("internal/c4policy/policy_gen.go out of sync with policy.fari")
	}
}

func TestC4GlyphRoundTripAndCrossSessionIsolation(t *testing.T) {
	cfg := DictConfig{Name: ArmLRU256, Enabled: true, Cap: Cap256, Eviction: EvictionLRU, MinRepeats: DefaultMinRepeats}
	enc := NewSideChannelEncoder(cfg)
	dec := NewSideChannelDecoder(cfg)

	sc := d3.NewSideChannelEpoch("t1", "s1", 1, 1, true, true)
	pkt := c3.ContextPacket{
		SessionID: "s1",
		Epoch:     1,
		Text:      "Discuss polyphonic fugue exposition and baroque harpsichord continuo with polyphonic fugue exposition.",
	}
	frame, err := enc.EncodeContextPacket(pkt, sc, "t1")
	if err != nil {
		t.Fatalf("EncodeContextPacket: %v", err)
	}
	got, coldReq, err := dec.DecodeFrame(frame.Wire, sc)
	if err != nil || coldReq != nil {
		t.Fatalf("DecodeFrame = (%q, %v, %v)", got, coldReq, err)
	}
	if got != pkt.Text {
		t.Fatalf("round-trip text mismatch:\ngot:  %q\nwant: %q", got, pkt.Text)
	}
	// Cross-session decode must fail closed.
	scOther := d3.NewSideChannelEpoch("t1", "s-other", 1, 1, true, true)
	if _, _, err := dec.DecodeFrame(frame.Wire, scOther); err == nil {
		t.Fatal("cross-session DecodeFrame must fail closed")
	}
}
