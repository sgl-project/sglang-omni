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
	images, clip, shot, onDraft := r.req.Images, r.clip, r.shot, r.onDraft
	r.req.Images, r.clip, r.shot, r.onDraft = nil, nil, nil, nil
	cleaned, _, err := r.cleanUp(text, nil)
	r.req.Images, r.clip, r.shot, r.onDraft = images, clip, shot, onDraft
	// The clean-up drafts into the card; the instruction is not the answer.
	r.m.update(r, func(s *Snapshot) { s.Draft = "" })
	if err != nil || strings.TrimSpace(cleaned) == "" {
		r.logf("warn", "the instruction stays as heard: %v", err)
		return text
	}
	return strings.TrimSpace(cleaned)
}
