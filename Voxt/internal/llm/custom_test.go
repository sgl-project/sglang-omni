package llm

import "testing"

// TestIsCustom: "custom-N" (N ≥ 2, no leading zero) is an added custom
// server, looked up as Custom's preset under its own id.
func TestIsCustom(t *testing.T) {
	for id, want := range map[string]bool{"custom": true, "custom-2": true, "custom-12": true,
		"custom-1": false, "custom-02": false, "custom-x": false, "custom-": false, "customer": false, "openai": false} {
		if got := IsCustom(id); got != want {
			t.Errorf("IsCustom(%q) = %v", id, got)
		}
	}
	p, ok := LookupPreset("custom-3")
	if !ok || p.ID != "custom-3" || p.BaseURL != "" || !p.KeyOptional {
		t.Fatalf("LookupPreset(custom-3) = %+v, %v", p, ok)
	}
	if _, ok := LookupPreset("custom-1"); ok {
		t.Error("custom-1 has a preset")
	}
}
