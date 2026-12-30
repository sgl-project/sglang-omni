package main

import (
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

type sessionPillViewState struct {
	Kind         string `json:"kind"`
	Title        string `json:"title"`
	WorkingLabel string `json:"working_label"`
	WaitingLabel string `json:"waiting_label,omitempty"`
	SceneText    string `json:"scene_text,omitempty"`
	SceneLabel   string `json:"scene_label,omitempty"`
	// Quote is the selection the recording goes over, on one line, or
	// "Selected text" when its text was not read; empty without one.
	Quote string `json:"quote,omitempty"`
	// TabHint is "Tab to switch mode" while the user is learning it
	// (tabHints); LangText Translate's "→ English"; CanSwitch: the
	// recording may change: the mode's icon switches the mode, the
	// language opens its menu.
	TabHint   string `json:"tab_hint,omitempty"`
	LangText  string `json:"lang_text,omitempty"`
	CanSwitch bool   `json:"can_switch,omitempty"`
	Session   int    `json:"session,omitempty"` // its number, in SceneText too
	LiveText  string `json:"live_text,omitempty"`
	// LockedText is the live text as the recording ended, which stays in
	// place while the session works on it (Overlay.LiveLines).
	LockedText    string                `json:"locked_text,omitempty"`
	Frame         settings.CardFrame    `json:"frame,omitzero"` // the size the user dragged the lines to
	ElapsedText   string                `json:"elapsed_text"`
	ThinkingLabel string                `json:"thinking_label,omitempty"`
	Levels        [session.Bars]float64 `json:"levels"`
	LiveHint      bool                  `json:"live_hint,omitempty"`
	LivePreview   bool                  `json:"live_preview,omitempty"` // LiveText is livePreview's: drawn dim
	Heard         bool                  `json:"heard"`
	Starting      bool                  `json:"starting"`
	Waiting       string                `json:"waiting"`
	CanThink      bool                  `json:"can_think"`
	// CanSkip: the language model is polishing the recognised text, so the
	// pill can put that text in as heard. Slow: the work has run
	// pillSlowAfter, so × shows too.
	CanSkip bool `json:"can_skip,omitempty"`
	Slow    bool `json:"slow,omitempty"`
	// ReadOnly and Replace tell the result-width reservation which main
	// action the finished card will have.
	ReadOnly bool `json:"read_only,omitempty"`
	Replace  bool `json:"replace,omitempty"`
	// CancelTip is the × button's tooltip, with the cancel shortcut.
	CancelTip string `json:"cancel_tip,omitempty"`
}
