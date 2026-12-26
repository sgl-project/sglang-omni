package settings

import (
	"encoding/json"
	"testing"
)

// TestMigratePanelPlace: a document with the default place of a while, 152
// from the top, gets the default one; a place the user chose stays.
func TestMigratePanelPlace(t *testing.T) {
	for _, tc := range []struct {
		doc, position string
		margin        float64
	}{
		{``, "bottom", 96},
		{`{"version":8,"overlay":{"position":"bottom","margin":96}}`, "bottom", 96},
		{`{"version":8}`, "bottom", 96},
		{`{"version":8,"overlay":{"position":"bottom","margin":120}}`, "bottom", 120},
		{`{"version":8,"overlay":{"position":"top","margin":96}}`, "top", 96},
		{`{"version":8,"overlay":{"position":"top","margin":152},"panel":{}}`, "bottom", 96},
		{`{"version":8,"overlay":{"position":"bottom","margin":96},"panel":{}}`, "bottom", 96},
	} {
		s, err := Migrate([]byte(tc.doc))
		if err != nil || s.Overlay.Position != tc.position || s.Overlay.Margin != tc.margin {
			t.Errorf("%s: %s %v %v, want %s %v", tc.doc, s.Overlay.Position, s.Overlay.Margin, err, tc.position, tc.margin)
		}
		s.Overlay.Position, s.Overlay.Margin = "bottom", 96 // picked now
		s.Panel = s.Panel.Moved("Built-in", PanelPlace{X: 0.5, Y: 0.25})
		out, _ := json.Marshal(s)
		again, err := Migrate(out)
		if at, ok := again.Panel.Place("Other"); err != nil || again.Overlay.Position != "bottom" || !ok || at != (PanelPlace{X: 0.5, Y: 0.25}) {
			t.Errorf("%s: read back %s %+v %v", tc.doc, again.Overlay.Position, again.Panel, err)
		}
	}
}
