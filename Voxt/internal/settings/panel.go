package settings

import "maps"

// Panel is where the user dragged the voice panel: the recording's bar, the
// notices, the result card and Ask have one place between them.
type Panel struct {
	// Places is the middle of the panel's top edge by the screen's name.
	Places map[string]PanelPlace `json:"places,omitempty"`
	// Last is the screen the panel was dragged on last: a screen without a
	// place of its own takes that one's.
	Last string `json:"last,omitempty"`
}

// PanelPlace is a point of a screen in parts of its work area, 0 to 1, so
// that it holds when the resolution changes.
type PanelPlace struct {
	X float64 `json:"x"`
	Y float64 `json:"y"`
}

// Place is where the panel goes on screen; not ok, where Overlay says.
func (p Panel) Place(screen string) (PanelPlace, bool) {
	at, ok := p.Places[screen]
	if !ok {
		at, ok = p.Places[p.Last]
	}
	return at, ok
}

// Moved is p with the panel dragged to at on screen.
func (p Panel) Moved(screen string, at PanelPlace) Panel {
	places := maps.Clone(p.Places)
	if places == nil {
		places = map[string]PanelPlace{}
	}
	places[screen] = at
	return Panel{Places: places, Last: screen}
}

// migratePanelPlace gives a document with the default place of a while, 152
// from the top, the default one. No choice in Settings is that distance.
func migratePanelPlace(s *Settings) {
	if s.Overlay.Position == "top" && s.Overlay.Margin == 152 {
		d := Defaults().Overlay
		s.Overlay.Position, s.Overlay.Margin = d.Position, d.Margin
	}
}
