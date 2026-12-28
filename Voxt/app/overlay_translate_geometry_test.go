package main

import (
	"fmt"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/deliver"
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
// selected translation and its redo. Growing a streaming card is expected;
// replacing its result must not resize or move the same card a second time.
func TestSelectedTranslationGeometrySequence(t *testing.T) {
	for _, liveLines := range []bool{false, true} {
		t.Run(fmt.Sprintf("live-lines-%v", liveLines), func(t *testing.T) {
			a, _, _ := newTestApp(t)
			a.updateSettings(func(s *settings.Settings) { s.Overlay.LiveLines = liveLines })
			var sequence []translateGeometryFrame
			record := func(step string) translateGeometryFrame {
				t.Helper()
				a.overlaySync()
				frame := translateGeometryFrame{step: step, mode: a.ov.mode, x: a.ov.frame.X, y: a.ov.frame.Y, w: a.ov.w, h: a.ov.h}
				sequence = append(sequence, frame)
				t.Logf("%-18s %-9s content=%dx%d frame=(%d,%d %dx%d)", step, frame.mode, frame.w, frame.h,
					frame.x, frame.y, a.ov.frame.Width, a.ov.frame.Height)
				return frame
			}
			checkResult := func(step string, streamed, done translateGeometryFrame) {
				t.Helper()
				if done.w != streamed.w || done.h != streamed.h || done.x != streamed.x || done.y != streamed.y {
					t.Errorf("%s resized the finished card: streamed=%+v done=%+v; sequence=%+v", step, streamed, done, sequence)
				}
			}

			s := session.Snapshot{ID: "t1", Kind: store.KindTranslate, State: session.Reading, Card: true,
				Selection: "A goroutine is a lightweight thread managed by the Go runtime.", TargetLanguage: "zh-Hans"}
			snap(a, s)
			record("reading")
			s.State = session.Composing
			snap(a, s)
			record("composing")
			for _, n := range []int{8, 64, 152} {
				s.Draft = strings.Repeat("早上好，团队。", n)
				snap(a, s)
				frame := record("stream")
				if frame.mode != ovAnswer {
					t.Fatalf("streaming mode = %s, want answer card", frame.mode)
				}
			}
			streamed := sequence[len(sequence)-1]
			s.State, s.Result, s.Delivery = session.Done, s.Draft, deliver.ReasonCard
			snap(a, s)
			checkResult("result", streamed, record("done"))

			a.answer.redo, a.answer.redoLang = "t2", "ja"
			s = session.Snapshot{ID: "t2", Kind: store.KindTranslate, State: session.Composing, Card: true,
				Selection: s.Selection, TargetLanguage: "ja"}
			snap(a, s)
			record("again-composing")
			s.Draft = "朝会を始めましょう。"
			snap(a, s)
			streamed = record("again-stream")
			s.State, s.Result, s.Delivery = session.Done, s.Draft, deliver.ReasonCard
			snap(a, s)
			checkResult("redo result", streamed, record("again-done"))
		})
	}
}
