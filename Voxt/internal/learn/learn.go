// Package learn proposes dictionary terms from history and corrections.
// With explicit opt-in, close spelling corrections can also become aliases.
//
// Imports: compose, core, deliver, dict, helper/proto, lang, llm, local, store.
package learn

import (
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// Source is where a suggestion came from.
type Source string

const (
	FromEdit    Source = "edit"
	FromHistory Source = "history"
)

// Suggestion is a term waiting for the user. It keeps no app, time or
// history entry: only what the row shows.
type Suggestion struct {
	Term   string   `json:"term"`            // as the user wrote it
	Heard  []string `json:"heard,omitempty"` // what Voxt wrote instead: shown, never added as aliases
	Source Source   `json:"source"`
}

// Key is the folded Term, the suggestion's identity.
func (s Suggestion) Key() string { return fold(s.Term) }

// AsTerm is the term "Add" saves: Term only, enabled, no aliases (Voxt 1.x's).
func (s Suggestion) AsTerm() store.Term { return store.Term{Term: s.Term, Enabled: true} }

// fold is dict.Merge's comparison: spelling, ignoring case.
func fold(term string) string { return strings.ToLower(strings.TrimSpace(term)) }
