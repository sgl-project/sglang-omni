package settings

import "testing"

// TestProviderPrefill: a prefill check counts for the setup it checked
// only; another address, model or API is unchecked again.
func TestProviderPrefill(t *testing.T) {
	p := Provider{ID: "custom", Endpoint: "https://a.example/v1", Model: "m"}
	if !p.PrefillUnchecked() || p.CanPrefill() {
		t.Fatalf("a new setup counts as checked")
	}
	p.Prefill, p.PrefillFor = PrefillYes, p.PrefillServer()
	if p.PrefillUnchecked() || !p.CanPrefill() {
		t.Fatalf("a checked setup does not count")
	}
	for _, change := range []func(*Provider){
		func(q *Provider) { q.Endpoint = "https://b.example/v1" },
		func(q *Provider) { q.Model = "n" },
		func(q *Provider) { q.APIFormat = "responses" },
	} {
		q := p
		change(&q)
		if !q.PrefillUnchecked() || q.CanPrefill() {
			t.Errorf("%+v: a check of another setup counts", q)
		}
	}
	p.Prefill = PrefillNo
	if p.PrefillUnchecked() || p.CanPrefill() {
		t.Errorf("a setup checked as unable can prefill")
	}
}
