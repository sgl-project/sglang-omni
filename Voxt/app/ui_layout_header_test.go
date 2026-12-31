package main

import (
	"slices"
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func TestDictionaryHeaderFitsWithWideSidebar(t *testing.T) {
	a, _, tt := newTestApp(t)
	tt.SetSize(windowMinWidth, windowMinHeight)
	a.updateSettings(func(s *settings.Settings) {
		s.Appearance.Rail = false
		s.Appearance.RailChosen = true
		s.Appearance.SidebarWidth = settings.MaxSidebarWidth
		s.Appearance.Scale = 1.25
	})
	seedTerms(t, a) // the header's buttons show once the dictionary has words
	a.navigate("/dictionary")
	a.loadDict()
	frames(tt)

	for _, label := range []string{"More actions", "Add a word"} {
		r, ok := tt.Find(label)
		if !ok || r.W <= 0 || r.X+r.W > windowMinWidth {
			t.Errorf("%s is outside the window: %+v (found %v)", label, r, ok)
		}
	}
	clickControl(t, tt, "More actions")
	frames(tt)
	for _, label := range []string{"Import…", "Export as CSV…"} {
		if !slices.Contains(tt.Menu(), label) {
			t.Errorf("the menu lacks %q: %q", label, tt.Menu())
		}
	}
	tt.Key(0, ui.KeyEscape)
	frames(tt)
	click(t, tt, "Add a word")
	if !a.dictUI.editOpen {
		t.Error("Add a word did not open the editor")
	}
}
