package sglive

import (
	"context"
	"encoding/json"
	"os"
	"slices"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

// TestSettingsRisk: the gateway's test_client_risk.py reads the same table.
func TestSettingsRisk(t *testing.T) {
	data, err := os.ReadFile("testdata/risk_settings.json")
	if err != nil {
		t.Fatal(err)
	}
	var table struct {
		Asks       [][4]string `json:"asks"` // app, title, role, name
		DoesNotAsk [][4]string `json:"does_not_ask"`
	}
	if err := json.Unmarshal(data, &table); err != nil {
		t.Fatal(err)
	}
	if len(table.Asks) == 0 || len(table.DoesNotAsk) == 0 {
		t.Fatal("the table is empty")
	}
	for want, rows := range map[bool][][4]string{true: table.Asks, false: table.DoesNotAsk} {
		for _, r := range rows {
			if changesSecurity(r[0], r[1], r[2], r[3:], "") != want {
				t.Errorf("%q asks: %v, want %v", r, !want, want)
			}
		}
	}
}

// settingsScreen shows one control of System Settings as number 3.
type settingsScreen struct {
	clickScreen
	title, role string
}

func (s *settingsScreen) Look(context.Context) (Look, error) {
	return Look{View: "v1", App: "System Settings", Title: s.title, Controls: []proto.ScreenControl{{}, {}, {Role: s.role, Name: s.labels[0]}}}, nil
}

// The page and the kind of a control are from the look that the click was planned on.
func TestHandAsksBeforeASecuritySwitch(t *testing.T) {
	for name, tc := range map[string]struct{ title, role, label, element, ask string }{
		"a switch":                          {"Network", "checkbox", "Firewall", "", "Firewall"},
		"a switch named by its page":        {"Full Disk Access", "checkbox", "Terminal", "", "Terminal (Full Disk Access)"},
		"a button in place of one":          {"Privacy & Security", "button", "Turn Off…", "", "Turn Off… (Privacy & Security)"},
		"only the model names it":           {"Network", "checkbox", "Active", "the Firewall switch", "Active (Network)"},
		"a row that opens the page":         {"Network", "row", "Firewall", "Firewall", ""},
		"a switch of a new page":            {"Device Control and Data Access", "checkbox", "Terminal", "", "Terminal (Device Control and Data Access)"},
		"a switch of something else":        {"Displays", "checkbox", "True Tone", "", ""},
		"a row that the model misses":       {"Network", "row", "Wi-Fi", "the Firewall switch", ""},
		"a button that the model describes": {"Displays", "button", "Night Shift", "Turn On…", ""},
	} {
		t.Run(name, func(t *testing.T) {
			var h Hand
			screen := &settingsScreen{clickScreen{labels: []string{tc.label}, press: Result{Result: Done}}, tc.title, tc.role}
			h.Begin("a", screen)
			outcome(&h, Event{Request: "a", Name: "look"})
			got := outcome(&h, clicking("v1", tc.element))
			// Confirmed tells the gateway that the act cannot be undone, and a switch can.
			if want := (Result{Result: Done}); got != want {
				t.Errorf("%+v, want %+v", got, want)
			}
			steps := []string{"watch", "front", "target", "press t1"}
			if tc.ask != "" {
				steps = []string{"watch", "front", "target", "confirm " + tc.ask, "front", "press t1"}
			}
			if !slices.Equal(screen.steps[2:], steps) { // after the look
				t.Errorf("steps %q, want %q", screen.steps, steps)
			}
		})
	}
}
