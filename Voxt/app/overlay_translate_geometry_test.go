package main

import (
	"fmt"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/deliver"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

type translateGeometryFrame struct {
	step       string
	mode       overlayMode
	x, y, w, h int
}

// TestSelectedTranslationGeometrySequence records the overlay through a
// selected translation and its redo. The preview is stable before the first
// words, then the answer card streams them without a working capsule or a
// hidden frame and keeps its geometry when the result arrives.
func TestSelectedTranslationGeometrySequence(t *testing.T) {
	for _, liveLines := range []bool{false, true} {
		t.Run(fmt.Sprintf("live-lines-%v", liveLines), func(t *testing.T) {
			a, _, _ := newTestApp(t)
			a.updateSettings(func(s *settings.Settings) { s.Overlay.LiveLines = liveLines })
			previewH := layout.PillH
			if liveLines {
				previewH = layout.LiveH
			}
			var sequence []translateGeometryFrame
			record := func(step string) translateGeometryFrame {
				t.Helper()
				a.overlaySync()
				frame := translateGeometryFrame{step: step, mode: a.ov.mode, x: a.ov.frame.X, y: a.ov.frame.Y, w: a.ov.w, h: a.ov.h}
				sequence = append(sequence, frame)
				t.Logf("%-18s %-9s content=%dx%d frame=(%d,%d %dx%d)", step, frame.mode, frame.w, frame.h,
					frame.x, frame.y, a.ov.frame.Width, a.ov.frame.Height)
				if !a.ov.shown {
					t.Errorf("%s: the overlay closed instead of changing in place: %+v", step, sequence)
				}
				return frame
			}
			preview := func(step string) translateGeometryFrame {
				t.Helper()
				frame := record(step)
				if frame.mode != ovRecording || a.answer.open {
					t.Errorf("%s: mode=%s answer=%v, want the transcription preview: %+v", step, frame.mode, a.answer.open, sequence)
				}
				if n := len(sequence); n > 1 && (frame.w != sequence[0].w || frame.h != sequence[0].h) {
					t.Errorf("%s: preview resized from %+v to %+v: %+v", step, sequence[0], frame, sequence)
				}
				if frame.h != previewH {
					t.Errorf("%s: preview height = %d, want %d", step, frame.h, previewH)
				}
				if step != "reading" && a.ov.projection.view.Pill.Title != "Translating" {
					t.Errorf("%s: preview title = %q, want Translating", step, a.ov.projection.view.Pill.Title)
				}
				return frame
			}
			stream := func(step, draft string) translateGeometryFrame {
				frame := record(step)
				if frame.mode != ovAnswer {
					t.Errorf("%s: mode=%s, want the streaming answer card: %+v", step, frame.mode, sequence)
				}
				card := a.cachedCard()
				if shown := cardTextForTest(card); !card.Writing || shown == "" || !strings.HasPrefix(draft, shown) {
					t.Errorf("%s: card shows %q (writing %v), want the streamed draft %q", step, shown, card.Writing, draft)
				}
				return frame
			}
			checkResult := func(step string, streamed, done translateGeometryFrame) {
				t.Helper()
				if done.w != streamed.w || done.h != streamed.h || done.x != streamed.x || done.y != streamed.y {
					t.Errorf("%s resized the finished card: streamed=%+v done=%+v; sequence=%+v", step, streamed, done, sequence)
				}
			}

			s := session.Snapshot{ID: "t1", Kind: store.KindTranslate, State: session.Reading, ReadingSelection: true,
				Selection: "A goroutine is a lightweight thread managed by the Go runtime.", TargetLanguage: "zh-Hans"}
			snap(a, s)
			reading := preview("reading")
			if !liveLines && reading.w != 332 {
				// The preview reserves the finished footer, including More.
				t.Errorf("one-line preview width = %d, want 332", reading.w)
			}
			s.State, s.Card, s.ReadingSelection = session.Composing, true, false
			snap(a, s)
			preview("composing")
			for _, n := range []int{8, 64, 152} {
				s.Draft = strings.Repeat("早上好，团队。", n)
				snap(a, s)
				stream("stream", s.Draft)
			}
			s.State, s.Result, s.Delivery = session.Done, s.Draft, deliver.ReasonCard
			snap(a, s)
			done := record("done")
			if done.mode != ovAnswer || !a.answer.open || a.answer.text != s.Result {
				t.Errorf("result did not open the answer card in place: %+v answer=%+v", done, a.answer)
			}

			a.answer.redo, a.answer.redoLang = "t2", "ja"
			s = session.Snapshot{ID: "t2", Kind: store.KindTranslate, State: session.Composing, Card: true,
				Selection: s.Selection, TargetLanguage: "ja"}
			snap(a, s)
			record("again-composing")
			s.Draft = "朝会を始めましょう。"
			snap(a, s)
			streamed := record("again-stream")
			s.State, s.Result, s.Delivery = session.Done, s.Draft, deliver.ReasonCard
			snap(a, s)
			checkResult("redo result", streamed, record("again-done"))
		})
	}
}
