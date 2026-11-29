package session

import "strings"

// polishInstruction runs a spoken Rewrite instruction through
// Transcribe's clean-up first when the user turned that on (wall 148):
// its prompt, dictionary and glossary fix the terms before the
// instruction is followed. A failure keeps the instruction as heard.
func (r *run) polishInstruction(text string) string {
	if !r.settings.Features.Rewrite.PolishInstruction || r.svc.LLM == nil || strings.TrimSpace(text) == "" {
		return text
	}
	cleaned, _, err := r.cleanUp(text, nil)
	// The clean-up drafts into the card; the instruction is not the answer.
	r.m.update(r, func(s *Snapshot) { s.Draft = "" })
	if err != nil || strings.TrimSpace(cleaned) == "" {
		r.logf("warn", "the instruction stays as heard: %v", err)
		return text
	}
	return strings.TrimSpace(cleaned)
}
