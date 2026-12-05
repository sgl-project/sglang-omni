package settings

import "testing"

// TestOverlayFace: the overlays follow the Appearance theme unless their
// colours are chosen (wall 181), and an earlier Colours → Dark is kept.
func TestOverlayFace(t *testing.T) {
	s := Defaults()
	if s.Overlay.Face != "" {
		t.Fatalf("default face %q, want the Appearance theme's", s.Overlay.Face)
	}
	for _, tc := range []struct {
		face, theme  string
		system, want bool
	}{
		{"", ThemeSystem, true, true}, {"", ThemeSystem, false, false}, {"", ThemeTransparent, true, true},
		{"", ThemeDark, false, true}, {"", ThemeLight, true, false},
		{FaceLight, ThemeDark, true, false}, {FaceDark, ThemeLight, false, true},
	} {
		s.Overlay.Face, s.Appearance.Theme = tc.face, tc.theme
		if got := OverlayDark(s, tc.system); got != tc.want {
			t.Errorf("face %q theme %q system dark %v: dark %v", tc.face, tc.theme, tc.system, got)
		}
	}
	old := Defaults()
	old.Overlay.OldDark = true
	if got := normalize(old).Overlay; got.Face != FaceDark || got.OldDark {
		t.Fatalf("an earlier Colours → Dark became face %q (old %v)", got.Face, got.OldDark)
	}
}
