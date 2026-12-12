package main

import "github.com/sgl-project/sglang-omni/Voxt/internal/pages/home"

// The hat studio's view state (share_studio.go): the board, its tools and
// the wardrobe. The drawing itself is internal/pages/home (hats.go).

// The view files name the drawing's types by these names: a view imports
// no domain package (internal/archtest's TestViewFiles).
type shareStroke = home.Stroke

var shareHatBox = home.HatBox

type shareStudioViewState struct {
	// Base is under the strokes: "outfit:<key>" (a built-in hat) or
	// "hat:<name>" (a drawn one); "" for none.
	Base    string        `json:"base,omitempty"`
	Strokes []shareStroke `json:"strokes,omitempty"`
	Color   string        `json:"color"`
	Brush   int           `json:"brush"`
	Erasing bool          `json:"erasing,omitempty"`
	CanUndo bool          `json:"can_undo,omitempty"`
	// Peek shows a small Voxt wearing the board's hat; Closet the
	// wardrobe in place of the tools.
	Peek   bool `json:"peek,omitempty"`
	Closet bool `json:"closet,omitempty"`
	// Wardrobe is what the closet offers: the built-in hats first
	// ("outfit:<key>"), then the drawn ones ("hat:<name>"), newest first.
	Wardrobe []string `json:"wardrobe,omitempty"`
}
