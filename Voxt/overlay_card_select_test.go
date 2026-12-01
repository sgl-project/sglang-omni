package main

// Selecting the part of an answer the card has shown while the rest of it
// is still being paced in (#4151).

import (
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/deliver"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestCardRevealedTextSelectable: while the card paces an ended answer in,
// the text already shown can be selected and copied (#4151). Transcribe's
// answer is plain text, Rewrite's is Markdown.
func TestCardRevealedTextSelectable(t *testing.T) {
	const answer = "First sentence stays here. Second sentence follows."
	const shown = 32 // runes shown: part of the first sentence and the start of the second
	for _, kind := range []store.Kind{store.KindTranscribe, store.KindRewrite} {
		t.Run(string(kind), func(t *testing.T) {
			a, _, _ := newTestApp(t)
			new(fakeTimers).install(a)
			snap(a, session.Snapshot{ID: "s1", Kind: kind, State: session.Recording})
			snap(a, session.Snapshot{ID: "s1", Kind: kind, State: session.Done, Card: true,
				Delivery: deliver.ReasonNotEditable, Result: answer})
			if !a.answer.open {
				t.Fatal("the answer card did not open")
			}
			a.ov.stream = streamReveal{id: a.answer.id, shown: shown}
			a.overlaySync()
			revealed := string([]rune(answer)[:shown])
			tt := cardTester(t, a)
			frames(tt)
			var rect ui.Rect
			ok := false
			for _, text := range tt.Texts() {
				if strings.Contains(text, "First sentence") {
					if rect, ok = tt.Find(text); ok {
						break
					}
				}
			}
			if !ok {
				t.Fatalf("no revealed text in %q", tt.Texts())
			}
			tt.Press(rect.X+2, rect.Y+rect.H/2)
			tt.Move(rect.X+rect.W/2, rect.Y+rect.H/2)
			tt.Move(rect.X+rect.W-2, rect.Y+rect.H/2)
			tt.Release(rect.X+rect.W-2, rect.Y+rect.H/2)
			frames(tt)
			tt.Key(ui.Cmd, ui.KeyC)
			frames(tt)
			copied := tt.Clipboard()
			if copied == "" {
				t.Fatalf("nothing selected and copied from %q (shown %q)", tt.Texts(), revealed)
			}
			if !strings.HasPrefix(revealed, copied) && !strings.HasPrefix(answer, copied) {
				t.Errorf("copied %q, which is not part of the shown answer %q", copied, revealed)
			}
			if utf8.RuneCountInString(copied) >= utf8.RuneCountInString(answer) {
				t.Errorf("copied the whole answer %q, not the part shown", copied)
			}
			// The rest of the answer arriving keeps the selection: the same
			// text copies again with more of the answer on the card.
			a.ov.stream.shown = shown + 12
			a.overlaySync()
			frames(tt)
			tt.Key(ui.Cmd, ui.KeyC)
			frames(tt)
			if again := tt.Clipboard(); again != copied {
				t.Errorf("after more text arrived the copy is %q, not %q", again, copied)
			}
		})
	}
}
