package session

import (
	"context"
	"sync"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// windowTimeout bounds taking the picture: the language model never
// waits longer for it.
const windowTimeout = 3 * time.Second

// shootWindow starts taking a picture of the target app's window for
// Translate or Transcribe clean-up when Privacy.SendWindow is on. Rewrite
// returns before any capture: its pictures come only from the composer.
// Not for a try, nor in Voxt itself, nor for Transcribe without its
// clean-up (no language model), nor when the picture would not be sent.
func (r *run) shootWindow() {
	// Rewrite takes pictures only from the composer's paste or drop path.
	// In particular, opening its shortcut must not capture the target window.
	if r.kindNow() == store.KindRewrite {
		return
	}
	cfg := r.m.cfg
	t := r.req.Target
	noLLM := r.req.Kind == store.KindTranscribe && !r.windowCleanup()
	if r.shot != nil || !r.settings.Privacy.SendWindow || noLLM || cfg.Window == nil || r.req.Try || t.PID == 0 || t.PID == cfg.Self ||
		len(r.req.Images) > 0 || r.clip != nil {
		return
	}
	done := make(chan []byte, 1)
	go func() {
		ctx, cancel := context.WithTimeout(r.ctx, windowTimeout)
		defer cancel()
		jpeg, err := cfg.Window(ctx, t.PID)
		if err != nil {
			r.logf("warning", "no picture of the window: %v", err)
		}
		done <- jpeg
	}()
	r.shot = sync.OnceValue(func() []byte { return <-done })
}

// readClipboardImage is the legacy automatic-image hook. Rewrite returns
// before any clipboard access; manual paste and drop use the composer's
// own helper call instead.
func (r *run) readClipboardImage() {
	// A Rewrite shortcut is not permission to inspect the clipboard. Only
	// the composer's own paste action attaches a picture to a Rewrite.
	if r.kindNow() == store.KindRewrite {
		return
	}
	cfg := r.m.cfg
	if !r.settings.Privacy.SendClipboardImage || cfg.ClipboardImage == nil {
		return
	}
	ctx, cancel := context.WithTimeout(r.ctx, windowTimeout)
	defer cancel()
	jpeg, err := cfg.ClipboardImage(ctx)
	if err != nil {
		r.logf("warning", "no picture from the clipboard: %v", err)
		return
	}
	if jpeg != nil {
		r.logf("info", "the clipboard's picture goes to the language model (%d bytes)", len(jpeg))
	}
	r.clip = jpeg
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
