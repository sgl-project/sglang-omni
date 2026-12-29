package session

import "context"

// shootWindow is the disabled legacy automatic-capture hook. Callers may
// remain in old retry paths, but every feature now captures nothing here.
func (r *run) shootWindow() {
	// Automatic window capture is disabled for every feature. Opening a
	// shortcut never captures a picture, including with a selection.
	// Images enter through the composer's paste or drop path only.
}

// readClipboardImage is the disabled legacy automatic-clipboard hook.
func (r *run) readClipboardImage() {
	// Automatic clipboard reads are disabled for every feature. Only the
	// composer's own paste action reads the clipboard to attach a picture.
}

// previewClip shows the clipboard's picture in the box once it is known
// to go with the request: a selection drops it (readSelection), and the
// box never shows a picture that will not be sent (VX-141).
func (r *run) previewClip() {
	if r.clip != nil {
		r.previewImage("clipboard", r.clip)
	}
}

// previewImage publishes display-only bytes without changing which image
// the language model receives; llmChat's ImageHint remains that record.
func (r *run) previewImage(kind string, jpeg []byte) {
	r.m.update(r, func(s *Snapshot) {
		s.ImagePreviewKind, s.ImagePreview = kind, jpeg
	})
}

func (r *run) previewImageContext(ctx context.Context, kind string, jpeg []byte) {
	r.m.updateIf(r, func(s *Snapshot) bool {
		if ctx.Err() != nil || r.ctx.Err() != nil || !r.cleanupDecisionOpenLocked() {
			return false
		}
		s.ImagePreviewKind, s.ImagePreview = kind, jpeg
		return true
	})
}
