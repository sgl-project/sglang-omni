package settings

// The overlays' Face choices; "" follows the Appearance theme.
const (
	FaceLight = "light"
	FaceDark  = "dark"
)

// AlignLeft is Overlay.Align's left; "" is centred.
const AlignLeft = "left"

// OverlayDark is whether the overlays draw their dark face: s's
// Overlay.Face, else its Appearance theme, a system or transparent one
// dark when the system is (systemDark).
func OverlayDark(s Settings, systemDark bool) bool {
	switch s.Overlay.Face {
	case FaceDark:
		return true
	case FaceLight:
		return false
	}
	switch s.Appearance.Theme {
	case ThemeDark, ThemeBlack:
		return true
	case ThemeLight:
		return false
	}
	return systemDark
}
