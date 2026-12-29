package main

import (
	"fmt"
	"math"
	"strings"
	"testing"
	"time"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/deliver"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

func TestScaledCardViewScalesTextAndHitTesting(t *testing.T) {
	measure := func(scale float64) (ui.Rect, ui.Rect, bool) {
		t.Helper()
		clicked := false
		tt := ui.NewTester(func(c *ui.Context) {
			scaledCardView(scale, func(c *ui.Context) {
				if ui.Button(c.Key("open"), "Open").Clicked() {
					clicked = true
				}
				ui.Text(c, "A transcript line").FixedLineHeight(20)
			})(c)
		}, 400, 300)
		frames(tt)
		button, ok := tt.Find("Open")
		if !ok {
			t.Fatal("Open is not drawn")
		}
		text, ok := tt.Find("A transcript line")
		if !ok {
			t.Fatal("the transcript is not drawn")
		}
		if err := tt.ClickControl("Open"); err != nil {
			t.Fatalf("Open does not take a click at scale %.2f: %v", scale, err)
		}
		return button, text, clicked
	}
	_, baseText, baseClicked := measure(1)
	if !baseClicked {
		t.Fatal("the unscaled control was not clicked")
	}
	for _, scale := range []float64{0.9, 1.25} {
		button, text, clicked := measure(scale)
		if !clicked {
			t.Errorf("the control at scale %.2f was not clicked", scale)
		}
		if want := baseText.H * float32(scale); text.H < want-0.05 || text.H > want+0.05 {
			t.Errorf("text height at scale %.2f = %.2f, want %.2f", scale, text.H, want)
		}
		if button.X < 0 || button.Y < 0 || button.X+button.W > 400 || button.Y+button.H > 300 {
			t.Errorf("the control at scale %.2f is outside its window: %+v", scale, button)
		}
	}
}

// TestSessionCardsFollowAppearanceScale exercises the production card content
// path, including its native window size. It intentionally uses only the app
// entry point so it fails on a tree where Appearance scale does not reach cards.
func TestSessionCardsFollowAppearanceScale(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.measureHook = nil
	now := time.Now()
	snap(a, session.Snapshot{ID: "s1", Kind: store.KindTranscribe, State: session.Recording, StartedAt: now})
	snap(a, session.Snapshot{ID: "s1", Kind: store.KindTranscribe, State: session.Done, Result: "Card text", Card: true, Delivery: deliver.ReasonNotEditable})
	textAt := func(scale float64) ui.Rect {
		t.Helper()
		a.updateSettings(func(s *settings.Settings) { s.Appearance.Scale = scale })
		w, h := a.ov.w+2*layout.Pad, a.ov.h+2*layout.Pad
		nativeW, nativeH := int(float64(w)*scale), int(float64(h)*scale)
		tt := hudTester(a.overlayView, nativeW, nativeH)
		frames(tt)
		text, ok := tt.Find("Card text")
		if !ok {
			t.Fatalf("the answer card is not drawn at scale %.2f: %q", scale, tt.Texts())
		}
		return text
	}
	base := textAt(1)
	large := textAt(1.25)
	if large.H < base.H*1.2 {
		t.Fatalf("the card text did not follow Appearance scale: base %.2f, 125%% %.2f", base.H, large.H)
	}
}

func TestPointerOnCardUsesScaledCardFrame(t *testing.T) {
	for _, scale := range scaleGeometryScales {
		t.Run(fmt.Sprintf("scale-%.2f", scale), func(t *testing.T) {
			a := &app{}
			a.prefs.Appearance.Scale = scale
			a.ov.native = true
			a.ov.shown = true
			a.ov.mode = ovAnswer
			a.ov.frame = mygo.Rectangle{X: 100, Y: 100, Width: 400, Height: 300}
			stillPointer(t, func(*app, mygo.Point) bool { return true })

			frame := scaledCardFrame(a.ov.frame, scale)
			pad := scaledCardFrame(mygo.Rectangle{Width: layout.Pad, Height: layout.Pad}, scale)
			rightEdge := frame.X + frame.Width - pad.Width
			bottomEdge := frame.Y + frame.Height - pad.Height
			for _, test := range []struct {
				name string
				at   mygo.Point
				want bool
			}{
				{name: "inside right edge", at: mygo.Point{X: rightEdge - 1, Y: frame.Y + frame.Height/2}, want: true},
				{name: "outside right edge", at: mygo.Point{X: rightEdge, Y: frame.Y + frame.Height/2}},
				{name: "inside bottom edge", at: mygo.Point{X: frame.X + frame.Width/2, Y: bottomEdge - 1}, want: true},
				{name: "outside bottom edge", at: mygo.Point{X: frame.X + frame.Width/2, Y: bottomEdge}},
			} {
				overlayCursor = func() mygo.Point { return test.at }
				if got := a.pointerOnCard(); got != test.want {
					t.Errorf("%s at scale %.2f: pointerOnCard = %t at %+v, want %t (scaled card %+v, pad %+v)", test.name, scale, got, test.at, test.want, frame, pad)
				}
			}
		})
	}
}

func TestScaledPreviewUsesNativeMetricsAndCardHeights(t *testing.T) {
	request := sessionOverlayPreviewRequest{key: "card", text: ovSized{size: 16}, blockIndex: -1}
	for _, scale := range scaleGeometryScales {
		input := request.previewInput(scale)
		if want := request.text.size * float32(scale); input.size != want {
			t.Errorf("native preview font at scale %.2f = %.2f, want %.2f", scale, input.size, want)
		}
		if want := layout.CardInset * float32(scale); input.rightPadding != want {
			t.Errorf("native preview padding at scale %.2f = %.2f, want %.2f", scale, input.rightPadding, want)
		}
	}

	// The WebView measures its native page. The size pass beside it uses card
	// units, so the same measurement must not be multiplied by scale again.
	a := &app{}
	a.prefs.Appearance.Scale = 1.25
	a.overlayTranscript = transcriptPreview{
		input: transcriptPreviewInput{key: "card", source: "so $$x^2$$"},
		ready: true, height: 150,
	}
	state := &sessionOverlayViewState{Card: &sessionCardViewState{
		ID:     "card",
		Blocks: []sessionCardBlock{{Kind: sessionCardBody, Text: "so $$x^2$$"}},
	}}
	heights := a.sessionOverlayPreviewHeights(state)
	if heights["card"] != 120 {
		t.Errorf("preview height in card units = %d, want 120 (native 150 at 125%%)", heights["card"])
	}
}

var scaleGeometryScales = []float64{0.9, 1, 1.1, 1.25}

func TestScaledVoiceDefaultPlacement(t *testing.T) {
	saved := ovTestArea
	t.Cleanup(func() { ovTestArea = saved })
	for _, scale := range scaleGeometryScales {
		for _, side := range []string{"top", "bottom"} {
			t.Run(fmt.Sprintf("%.2f/%s", scale, side), func(t *testing.T) {
				a := &app{prefs: settings.Defaults()}
				a.prefs.Appearance.Scale = scale
				a.prefs.Overlay.Position = side
				a.prefs.Overlay.Margin = 64
				a.panel.open = true
				for _, area := range []mygo.Rectangle{{Width: 1536, Height: 912}, {X: -1379, Y: -193, Width: 1379, Height: 927}} {
					ovTestArea, a.box.area, a.panel.win.area = area, area, area
					pad := int(math.Round(layout.Pad * scale))
					for name, logical := range map[string]mygo.Rectangle{
						"answer": a.voiceFrame(area, 601, 327), "rewrite": a.boxFrame(), "task": a.panelFrame(),
					} {
						f := scaledCardFrame(logical, scale)
						distance := f.Y + pad - area.Y
						if side == "bottom" {
							distance = area.Y + area.Height - f.Y - f.Height + pad
						}
						if abs(2*(f.X-area.X)+f.Width-area.Width) > 1 || distance != 64 {
							t.Errorf("%s in %+v: %+v, margin %d", name, area, f, distance)
						}
					}
					a.panel.result = taskResultNotice{rows: []taskResultRow{{id: "synthetic"}}}
					a.drawTaskResults()
					f := scaledCardFrame(a.panel.result.frame, scale)
					if area.X+area.Width-f.X-f.Width+pad != 16 || f.Y+pad-area.Y != 16 {
						t.Errorf("result stack %+v in %+v", f, area)
					}
				}
			})
		}
	}
}

func TestScaledVoiceDragAndResize(t *testing.T) {
	for _, scale := range scaleGeometryScales {
		t.Run(fmt.Sprintf("%.2f", scale), func(t *testing.T) {
			a, _, _ := newTestApp(t)
			a.updateSettings(func(s *settings.Settings) { s.Appearance.Scale = scale })
			area := mygo.Rectangle{X: -1541, Y: -255, Width: 1541, Height: 1050}
			for _, y := range []int{area.Y + 83, area.Y + 634} {
				f := a.voiceFrame(area, 425, 215)
				f.X, f.Y = area.X+208, y
				a.holdVoice(f, area, area)
				if got := a.voiceFrame(area, 425, 215); got != f {
					t.Errorf("drag moved from %+v to %+v", f, got)
				}
				a.releaseVoice()
				if got := a.voiceFrame(area, 425, 215); got != f {
					t.Errorf("release moved from %+v to %+v", f, got)
				}
				r := cardResize{from: f, edges: cardEdgeLeft | cardEdgeTop}
				resized := r.scaledResize(a.voiceFrame(area, 504, 256), scale)
				old, next := scaledCardFrame(f, scale), scaledCardFrame(resized, scale)
				if old.X+old.Width != next.X+next.Width || old.Y+old.Height != next.Y+next.Height {
					t.Errorf("opposite edge moved from %+v to %+v", old, next)
				}
				a.keepVoicePlace(resized, area, !a.voiceOpensDown(area), false)
				if got := a.voiceFrame(area, 504, 256); got != resized {
					t.Errorf("resize release moved from %+v to %+v", resized, got)
				}
			}
		})
	}
}

func TestScaledTaskAndRewriteAcrossDisplays(t *testing.T) {
	for _, scale := range scaleGeometryScales {
		t.Run(fmt.Sprintf("%.2f", scale), func(t *testing.T) {
			a := &app{prefs: settings.Defaults()}
			a.prefs.Appearance.Scale = scale
			a.prefs.Features.SessionsOn, a.prefs.Features.TasksOn = true, true
			a.panel.open, a.box.open = true, true
			large := settings.CardFrame{W: 1460, H: 860}
			a.prefs.Features.CardFrames = map[string]settings.CardFrame{"task": large, hotkey.Rewrite: large}
			big := mygo.Rectangle{X: 1379, Width: 2560, Height: 1400}
			small := mygo.Rectangle{X: -1093, Y: -180, Width: 1093, Height: 582}
			var original mygo.Rectangle
			for _, area := range []mygo.Rectangle{big, small, big} {
				a.panel.win.area, a.box.area = area, area
				task, rewrite := a.panelFrame(), a.boxFrame()
				if task != rewrite {
					t.Errorf("task %+v and rewrite %+v differ", task, rewrite)
				}
				f := scaledCardFrame(task, scale)
				pad := int(math.Round(layout.Pad * scale))
				if f.X+pad < area.X || f.Y+pad < area.Y || f.X+f.Width-pad > area.X+area.Width || f.Y+f.Height-pad > area.Y+area.Height {
					t.Errorf("restored card %+v outside %+v", f, area)
				}
				if area == big && original.Width == 0 {
					original = task
				} else if area == big && task != original {
					t.Errorf("return changed from %+v to %+v", original, task)
				}
			}
		})
	}
}

// scaleGeometryCard isolates the shared native resize path without creating
// platform windows. Its frame is in card units, as every real floatingCard's is.
type scaleGeometryCard struct {
	resize cardResize
	base   mygo.Rectangle
}

func (c *scaleGeometryCard) resizing() *cardResize { return &c.resize }
func (c *scaleGeometryCard) face() (mygo.Rectangle, int, int) {
	return c.base, c.base.Width, c.base.Height
}
func (c *scaleGeometryCard) minFace() (int, int)   { return 0, 0 }
func (c *scaleGeometryCard) sizeKey() string       { return "" }
func (c *scaleGeometryCard) placed(mygo.Rectangle) {}
func (c *scaleGeometryCard) sync()                 {}

// TestScaledCardNativeResizeSync: a native cursor travels in screen points;
// the size stored for a card is in card units. The scaled edge must follow the
// pointer by the same number of screen points at every Appearance scale.
func TestScaledCardNativeResizeSync(t *testing.T) {
	for _, scale := range scaleGeometryScales {
		t.Run(fmt.Sprintf("scale-%.2f", scale), func(t *testing.T) {
			a, _, _ := newTestApp(t)
			a.prefs.Appearance.Scale = scale
			a.ov.native = true
			cursor := mygo.Point{X: 500, Y: 400}
			oldCursor := overlayCursor
			overlayCursor = func() mygo.Point { return cursor }
			t.Cleanup(func() { overlayCursor = oldCursor })

			for _, edges := range []uint8{cardEdgeRight | cardEdgeBottom, cardEdgeLeft | cardEdgeTop} {
				cursor = mygo.Point{X: 500, Y: 400}
				card := &scaleGeometryCard{base: mygo.Rectangle{X: 100, Y: 100, Width: 400, Height: 300}}
				a.resizeCardBy(card, edges, 0, 0)
				cursor.X, cursor.Y = 600, 440
				if edges&cardEdgeLeft != 0 {
					cursor.X, cursor.Y = 400, 360
				}
				a.resizeCardBy(card, edges, 0, 0)
				from := scaledCardFrame(card.base, scale)
				resized := card.base
				resized.Width, resized.Height = card.resize.frame.W, card.resize.frame.H
				got := scaledCardFrame(card.resize.resizedFrame(resized), scale)
				if abs(got.Width-from.Width-100) > 1 || abs(got.Height-from.Height-40) > 1 ||
					edges&cardEdgeLeft == 0 && (got.X != from.X || got.Y != from.Y) {
					t.Errorf("edges %d: native frame %+v -> %+v, want a 100 x 40 point resize (base %+v)", edges, from, got, card.base)
				}
			}
		})
	}
}

// TestScaledCardMenuStaysClearOfCard: the language menu is its own unscaled
// native window, but its visible face is placed from the card's scaled frame.
func TestScaledCardMenuStaysClearOfCard(t *testing.T) {
	for _, scale := range scaleGeometryScales {
		t.Run(fmt.Sprintf("scale-%.2f", scale), func(t *testing.T) {
			a, _, _ := newTestApp(t)
			a.updateSettings(func(s *settings.Settings) {
				s.Appearance.Scale = scale
				s.Overlay.Position = "top"
			})
			snap(a, session.Snapshot{ID: "menu-scale", Kind: store.KindTranslate, State: session.Done, Card: true,
				Delivery: deliver.ReasonCard, TargetLanguage: "zh-Hans", Result: "菜单不应遮挡卡片。"})
			a.toggleLangMenu()
			if !a.voiceOpensDown(a.ov.area) || !a.ov.lang.shown {
				t.Fatalf("the test needs a card opening down with its menu shown: down=%t shown=%t", a.voiceOpensDown(a.ov.area), a.ov.lang.shown)
			}
			card := scaledCardFrame(a.ov.frame, scale)
			pad := scaledCardFrame(mygo.Rectangle{Width: layout.Pad, Height: layout.Pad}, scale)
			visibleBottom := card.Y + card.Height - pad.Height
			menu := a.ov.lang.frame
			visibleTop := menu.Y + layout.Pad
			if visibleTop < visibleBottom {
				t.Errorf("menu face starts at y=%d, before the scaled card face bottom %d (card %+v, menu %+v)", visibleTop, visibleBottom, card, menu)
			}
			if menu.Width != ovLangW+2*layout.Pad {
				t.Errorf("menu width = %d, want its own unscaled width %d", menu.Width, ovLangW+2*layout.Pad)
			}
		})
	}
}

// TestScaledCardsStayOnScreen: clamping uses the size the native window will
// actually have, including the result stack's top-right anchor and a card that
// opens up from the bottom of the display.
func TestScaledCardsStayOnScreen(t *testing.T) {
	area := mygo.Rectangle{Y: 25, Width: 1440, Height: 875}
	for _, scale := range scaleGeometryScales {
		t.Run(fmt.Sprintf("scale-%.2f", scale), func(t *testing.T) {
			a, _, _ := newTestApp(t)
			a.prefs.Appearance.Scale = scale
			for _, test := range []struct {
				name  string
				frame mygo.Rectangle
			}{
				{name: "result-stack", frame: a.onScreen(taskResultFrame(area, 1), area)},
				{name: "bottom-card", frame: a.voiceFrame(area, 372, 600)},
			} {
				native := scaledCardFrame(test.frame, scale)
				if native.X < area.X-layout.Pad || native.Y < area.Y-layout.Pad ||
					native.X+native.Width > area.X+area.Width+layout.Pad || native.Y+native.Height > area.Y+area.Height+layout.Pad {
					t.Errorf("%s at scale %.2f is outside the work area: native %+v, area %+v (logical %+v)", test.name, scale, native, area, test.frame)
				}
			}
		})
	}
}

// A fill card and a size saved on a larger monitor must fit before placement.
// The screen already reports DIPs. The tester's 120 DPI affects only raster
// pixels and the conversion of a simulated click back to client DIPs.
func TestScaledCardFillAndRestoredSize(t *testing.T) {
	saved := ovTestArea
	t.Cleanup(func() { ovTestArea = saved })
	for _, area := range []mygo.Rectangle{{Width: 1536, Height: 824}, {X: -1093, Y: -180, Width: 1093, Height: 582}} {
		for _, scale := range []float64{1, 1.25} {
			for _, restore := range []bool{false, true} {
				t.Run(fmt.Sprintf("%d/scale-%.2f/restore-%t", area.Width, scale, restore), func(t *testing.T) {
					ovTestArea = area
					a, _, _ := newTestApp(t)
					a.updateSettings(func(s *settings.Settings) {
						s.Appearance.Scale = scale
						if restore {
							s.Features.CardFrames = map[string]settings.CardFrame{hotkey.Rewrite: {W: 1460, H: 860}}
						} else {
							s.Features.CardSizes = map[string]int{hotkey.Rewrite: len(layout.CardSizes) - 1}
						}
					})
					text := strings.Repeat("An answer on a smaller display. ", 120)
					a.answer = answerCard{open: true, kind: store.KindRewrite, text: text}
					a.overlaySync()
					if a.ov.area != area || (scale == 1 && overlayLayoutArea(area, scale) != area) {
						t.Fatalf("work area changed: %+v, want %+v", a.ov.area, area)
					}
					frame := scaledCardFrame(a.ov.frame, scale)
					pad := int(math.Round(layout.Pad * scale))
					if frame.X+pad < area.X || frame.Y+pad < area.Y ||
						frame.X+frame.Width-pad > area.X+area.Width || frame.Y+frame.Height-pad > area.Y+area.Height {
						t.Fatalf("scaled card %+v outside %+v", frame, area)
					}
					tt := hudTester(a.overlayView, frame.Width, frame.Height)
					const dpiScale = 1.25
					tt.SetScale(dpiScale)
					frames(tt)
					button, ok := tt.Find("Copy")
					if !ok {
						t.Fatal("missing Copy button")
					}
					client := func(v float32) float32 {
						return float32(math.Round(float64(v)*dpiScale) / dpiScale)
					}
					tt.ClickAt(client(button.X+button.W/2), client(button.Y+button.H/2))
					if tt.Clipboard() != text {
						t.Fatal("Copy missed after scaling")
					}
				})
			}
		}
	}
}

// TestScaledFoldedCapsuleUsesLayoutBounds: measureTaskCapsule stores a base
// size for panelFrame, so the production view must measure before MyGo's scale
// transform, not after it.
func TestScaledFoldedCapsuleUsesLayoutBounds(t *testing.T) {
	for _, scale := range scaleGeometryScales {
		t.Run(fmt.Sprintf("scale-%.2f", scale), func(t *testing.T) {
			r := newPanelRig(t)
			a := r.a
			a.updateSettings(func(s *settings.Settings) { s.Appearance.Scale = scale })
			state := a.taskPanelModel(r.clock)
			base := hudTester(func(c *ui.Context) {
				taskPanelView(c, &state, a, &a.tasksUI, taskPanelLook{Radius: 16, Alpha: 0.92})
			}, 600, 200)
			frames(base)
			wantW, wantH := a.panel.win.capsuleW, a.panel.win.capsuleH
			if wantW <= 0 || wantH <= 0 {
				t.Fatalf("the unscaled capsule was not measured: %d x %d", wantW, wantH)
			}

			a.panel.win.capsuleW, a.panel.win.capsuleH = 0, 0
			scaled := hudTester(func(c *ui.Context) {
				scaledCardView(scale, func(c *ui.Context) {
					taskPanelView(c, &state, a, &a.tasksUI, a.taskPanelLook())
				})(c)
			}, 600, 200)
			frames(scaled)
			if a.panel.win.capsuleW != wantW || a.panel.win.capsuleH != wantH {
				t.Errorf("scaled measurement stored %d x %d, want the base %d x %d", a.panel.win.capsuleW, a.panel.win.capsuleH, wantW, wantH)
			}
		})
	}
}
