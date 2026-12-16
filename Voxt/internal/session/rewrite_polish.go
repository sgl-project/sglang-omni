package session

import "strings"

// polishInstruction runs a spoken Rewrite instruction through
// Transcribe's clean-up first when the user turned that on (wall 148):
// its prompt, dictionary and glossary fix the terms before the
// instruction is followed. A failure keeps the instruction as heard.
// The card keeps the polished instruction, so its retries send it again
// as the first run did.
func (r *run) polishInstruction(text string) string {
	if !r.settings.Features.Rewrite.PolishInstruction || r.svc.LLM == nil || strings.TrimSpace(text) == "" {
		return text
	}
	r.m.update(r, func(s *Snapshot) { s.Polishing = true })
	// Text only: the pictures go with the rewrite request alone.
	clip, shot, images := r.clip, r.shot, r.req.Images
	r.clip, r.shot, r.req.Images = nil, nil, nil
	cleaned, _, err := r.cleanUp(text, nil)
	// A failed model gives way to the next one, as Transcribe's clean-up
	// and the rewrite itself do; the rewrite then asks the one that answered.
	for r.useFallback(err) && r.swapFallback(err) {
		cleaned, _, err = r.cleanUp(text, nil)
	}
	r.clip, r.shot, r.req.Images = clip, shot, images
	cleaned = strings.TrimSpace(cleaned)
	failed := err != nil || cleaned == ""
	if failed {
		r.logf("warn", "the instruction stays as heard: %v", err)
		cleaned = text
	}
	// The clean-up drafts into the card; the instruction is not the answer.
	r.m.update(r, func(s *Snapshot) {
		s.Draft, s.Raw, s.Polishing, s.PolishFailed = "", cleaned, false, failed && r.ctx.Err() == nil
	})
	return cleaned
}
