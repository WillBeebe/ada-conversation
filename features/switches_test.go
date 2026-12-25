package features

import (
	"errors"
	"reflect"
	"testing"
)

func TestDefaultSwitchesIsFrozenS0Baseline(t *testing.T) {
	var zero Switches
	def := DefaultSwitches()
	if zero != def {
		t.Fatalf("DefaultSwitches() != zero value: got %+v", def)
	}
	if !def.IsS0Baseline() {
		t.Fatal("DefaultSwitches must report IsS0Baseline() == true")
	}
	if err := def.Validate(); err != nil {
		t.Fatalf("DefaultSwitches().Validate() unexpected err: %v", err)
	}
	if ids := def.EnabledIDs(); len(ids) != 0 {
		t.Fatalf("DefaultSwitches().EnabledIDs() = %v, want empty", ids)
	}
	if FixedA3EndpointMS != 560 {
		t.Fatalf("FixedA3EndpointMS = %d, want 560", FixedA3EndpointMS)
	}
}

func TestRetiredAndDeferredGuardsFailClosed(t *testing.T) {
	swA3 := Switches{A3Adaptive: true}
	if err := swA3.Validate(); !errors.Is(err, ErrA3AdaptiveDeferred) {
		t.Fatalf("A3Adaptive Validate = %v, want ErrA3AdaptiveDeferred", err)
	}
	if eff := swA3.Effective(); eff.A3Adaptive {
		t.Fatal("Effective() must unconditionally force A3Adaptive=false")
	}

	swE4 := Switches{E4Learning: true}
	if err := swE4.Validate(); !errors.Is(err, ErrE4LearningRetired) {
		t.Fatalf("E4Learning Validate = %v, want ErrE4LearningRetired", err)
	}
	if eff := swE4.Effective(); eff.E4Learning {
		t.Fatal("Effective() must unconditionally force E4Learning=false")
	}

	// Ensure renamed aliases cannot bypass either guard.
	a3Aliases := []string{"A3", "a3", "A3_ADAPTIVE", "a3-endpoint", "adaptive_endpoint"}
	for _, alias := range a3Aliases {
		var sw Switches
		if err := sw.Set(alias, true); !errors.Is(err, ErrA3AdaptiveDeferred) {
			t.Fatalf("Set(%q, true) = %v, want ErrA3AdaptiveDeferred", alias, err)
		}
		if sw.A3Adaptive {
			t.Fatalf("Set(%q, true) mutated A3Adaptive=true", alias)
		}
	}

	e4Aliases := []string{"E4", "e4", "E4_LEARNING", "e4-adaptive", "adaptive_speculation", "online_learning"}
	for _, alias := range e4Aliases {
		var sw Switches
		if err := sw.Set(alias, true); !errors.Is(err, ErrE4LearningRetired) {
			t.Fatalf("Set(%q, true) = %v, want ErrE4LearningRetired", alias, err)
		}
		if sw.E4Learning {
			t.Fatalf("Set(%q, true) mutated E4Learning=true", alias)
		}
	}
}

func TestSingleFlagToggleRollbackAndD3Isolation(t *testing.T) {
	allOptIn := []string{"A1", "A2", "B1", "B2", "B3", "C1", "C2", "C3", "C4", "D3", "E1", "E2", "E3"}

	var sw Switches
	for _, id := range allOptIn {
		if err := sw.Set(id, true); err != nil {
			t.Fatalf("Set(%q, true) failed: %v", id, err)
		}
	}
	if err := sw.Validate(); err != nil {
		t.Fatalf("Validate with all 13 opt-in switches failed: %v", err)
	}
	if !reflect.DeepEqual(sw.EnabledIDs(), allOptIn) {
		t.Fatalf("EnabledIDs() = %v, want %v", sw.EnabledIDs(), allOptIn)
	}

	// D3 must be stripped from FoundationSwitches and EnabledFoundationIDs.
	found := sw.FoundationSwitches()
	if found.D3 {
		t.Fatal("FoundationSwitches() must strip D3")
	}
	for _, id := range sw.EnabledFoundationIDs() {
		if id == "D3" {
			t.Fatal("EnabledFoundationIDs() must exclude D3")
		}
	}
	if len(sw.EnabledFoundationIDs()) != len(allOptIn)-1 {
		t.Fatalf("EnabledFoundationIDs len = %d, want %d", len(sw.EnabledFoundationIDs()), len(allOptIn)-1)
	}

	// Single-flag rollback removes ONLY the targeted switch.
	for _, id := range allOptIn {
		cp := sw
		if err := cp.Rollback(id); err != nil {
			t.Fatalf("Rollback(%q) failed: %v", id, err)
		}
		if len(cp.EnabledIDs()) != len(allOptIn)-1 {
			t.Fatalf("Rollback(%q) left %d enabled, want %d", id, len(cp.EnabledIDs()), len(allOptIn)-1)
		}
		for _, rem := range cp.EnabledIDs() {
			if rem == id {
				t.Fatalf("Rollback(%q) failed to disable %q", id, id)
			}
		}
	}

	// Unknown feature fails closed.
	if err := sw.Set("Z9", true); !errors.Is(err, ErrUnknownFeature) {
		t.Fatalf("Set(Z9, true) = %v, want ErrUnknownFeature", err)
	}

	// RollbackAll restores exact S0 baseline.
	sw.RollbackAll()
	if !sw.IsS0Baseline() {
		t.Fatalf("RollbackAll did not restore S0 baseline: %+v", sw)
	}
}

func TestCatalogCompleteness(t *testing.T) {
	cat := Catalog()
	if len(cat) != 15 {
		t.Fatalf("Catalog len = %d, want 15", len(cat))
	}
	seen := make(map[string]FeatureKind, len(cat))
	for _, d := range cat {
		if d.DefaultEnabled {
			t.Fatalf("catalog entry %s must default to false", d.ID)
		}
		if d.FallbackSummary == "" {
			t.Fatalf("catalog entry %s missing fallback summary", d.ID)
		}
		seen[d.ID] = d.Kind
	}
	if seen["D3"] != KindIsolated {
		t.Fatalf("D3 kind = %q, want %q", seen["D3"], KindIsolated)
	}
	if seen["A3"] != KindDeferred {
		t.Fatalf("A3 kind = %q, want %q", seen["A3"], KindDeferred)
	}
	if seen["E4"] != KindRetired {
		t.Fatalf("E4 kind = %q, want %q", seen["E4"], KindRetired)
	}
}
