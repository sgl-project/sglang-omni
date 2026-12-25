package settings

import (
	"encoding/json"
	"maps"
)

// Panel is where the user dragged the voice panel: the recording's bar, the
// notices, the result card and Ask have one place between them. Always
// written, as a document without it is one of an earlier Voxt
// (migratePanelPlace).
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

// migratePanelPlace gives a document of before Panel the default place,
// near the top, when it still has the one of then, 96 from the bottom.
// Another place is the user's own and stays.
func migratePanelPlace(data []byte, s *Settings) {
	var doc struct {
		Panel   json.RawMessage `json:"panel"`
		Overlay struct {
			Position string  `json:"position"`
			Margin   float64 `json:"margin"`
		} `json:"overlay"`
	}
	doc.Overlay.Position, doc.Overlay.Margin = "bottom", 96
	if json.Unmarshal(data, &doc) != nil || doc.Panel != nil {
		return
	}
	if doc.Overlay.Position != "bottom" || doc.Overlay.Margin != 96 {
		s.Overlay.Position, s.Overlay.Margin = doc.Overlay.Position, doc.Overlay.Margin
		return
	}
	d := Defaults().Overlay
	s.Overlay.Position, s.Overlay.Margin = d.Position, d.Margin
}
