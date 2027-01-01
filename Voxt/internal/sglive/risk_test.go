package sglive

import (
	"encoding/json"
	"os"
	"testing"
)

// TestRisk: the gateway's test_client_risk.py reads the same table, so the two
// cannot come to ask about different clicks.
func TestRisk(t *testing.T) {
	data, err := os.ReadFile("testdata/risk.json")
	if err != nil {
		t.Fatal(err)
	}
	var table struct {
		Asks       []string `json:"asks"`
		DoesNotAsk []string `json:"does_not_ask"`
	}
	if err := json.Unmarshal(data, &table); err != nil {
		t.Fatal(err)
	}
	if len(table.Asks) == 0 || len(table.DoesNotAsk) == 0 {
		t.Fatal("the table is empty")
	}
	for want, labels := range map[bool][]string{true: table.Asks, false: table.DoesNotAsk} {
		for _, label := range labels {
			if Risky([]string{"Row 3", label}, "") != want || Risky(nil, label) != want {
				t.Errorf("%q asks: %v, want %v", label, !want, want)
			}
		}
	}
}
