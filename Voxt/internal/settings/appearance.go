package settings

// Appearance: the main window's visual settings.
type Appearance struct {
	Theme              string  `json:"theme"`                  // "system" | "light" | "dark" | "transparent"
	CardTint           string  `json:"cardTint,omitempty"`     // optional #rrggbb tint for floating cards
	Palette            string  `json:"palette"`                // user-selected color as #rrggbb
	CardMaterial       string  `json:"cardMaterial,omitempty"` // "frosted" (the existing material) | "opaque"
	WindowTransparency int     `json:"windowTransparency"`     // percent, used in transparent mode
	Scale              float64 `json:"scale"`                  // UI scale, 0.9–1.25 (1 = 100 %)
	Font               string  `json:"font,omitempty"`         // "serif" (fresh default) | "" (sans) | "mono"
	ReduceMotion       bool    `json:"reduceMotion"`           // in addition to the system setting
	// Opening plays Voxt's mark at each start of the app (on by default),
	// in OpeningMillis: one of OpeningLengths.
	Opening       bool `json:"opening"`
	OpeningMillis int  `json:"openingMillis"`
	// Rail shows the sidebar as icons only. Without it the sidebar is
	// automatic (icons only in a narrow window) unless RailChosen: the
	// user chose names and icons. SidebarWidth is its width in DIPs at
	// 100 % (0 = the default).
	Rail               bool    `json:"rail,omitempty"`
	RailChosen         bool    `json:"railChosen,omitempty"`
	SidebarWidth       float64 `json:"sidebarWidth,omitempty"`
	HistoryDetailWidth float64 `json:"historyDetailWidth,omitempty"` // DIPs at 100 %, 0 = default
	// SidebarHidden only hides navigation links. The features and shortcuts stay available.
	SidebarHidden []string `json:"sidebarHidden,omitempty"`
	// HomeHidden are the features Home no longer suggests ("meetings").
	HomeHidden     []string `json:"homeHidden,omitempty"`
	HomeStatsRange string   `json:"homeStatsRange,omitempty"` // 7d, empty (30 days), 90d or all
}
