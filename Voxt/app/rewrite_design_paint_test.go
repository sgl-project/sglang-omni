package main

import (
	"image/color"
	"slices"
	"strings"
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/helpertest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
)

// designPaint checks what of the design has no words: that every part is
// drawn, not only laid out, and the colours that tell parts apart.
func designPaint(t *testing.T, a *app, tt *ui.Tester, rows []string) {
	t.Helper()
	tt.SetScale(2) // a hairline between two points of a coarser screen is not drawn
	frames(tt)
	defer tt.SetScale(1)
	img := tt.Image()
	// at is a point of the card over a white window.
	at := func(x, y float32) color.RGBA {
		c := img.RGBAAt(int(2*x), int(2*y))
		return color.RGBA{R: c.R + 255 - c.A, G: c.G + 255 - c.A, B: c.B + 255 - c.A, A: 255}
	}
	near := func(x, y color.RGBA, by int) bool {
		d := func(p, q uint8) int { return max(int(p)-int(q), int(q)-int(p)) }
		return d(x.R, y.R) <= by && d(x.G, y.G) <= by && d(x.B, y.B) <= by
	}
	// count is how many points of r look like c.
	count := func(r ui.Rect, c color.RGBA, by int) (n int) {
		for y := r.Y; y < r.Y+r.H; y++ {
			for x := r.X; x < r.X+r.W; x++ {
				if near(at(x, y), c, by) {
					n++
				}
			}
		}
		return n
	}
	white := color.RGBA{R: 255, G: 255, B: 255, A: 255}
	differ := func(r ui.Rect, by int) bool {
		return count(r, at(r.X+r.W/2, r.Y+r.H/2), 5) < count(r, white, 255)-by
	}
	var k *tokens
	frames(hudTester(func(c *ui.Context) { k = tok(c.Theme()) }, 10, 10))
	flat := func(c ui.Color) color.RGBA {
		return color.RGBA{R: c.R, G: c.G, B: c.B, A: 255}
	}
	line := func(r ui.Rect) bool {
		for y := r.Y; y < r.Y+r.H; y += .5 {
			if !near(at(r.X, y), at(r.X, r.Y+r.H+2), 8) {
				return true
			}
		}
		return false
	}
	accent, warning, paper := flat(k.Accent), flat(k.Warning), at(layout.Pad+4, layout.Pad+60)
	black := color.RGBA{A: 255}

	if over := slices.Index(rows, "---"); over >= 0 {
		rows = rows[over+1:]
	}
	if strings.HasPrefix(rows[0], "改写|") && designCount(tt, "改写") != 2 {
		t.Error("the sign of Rewrite or its name is missing")
	}
	problem := false
	for _, row := range rows {
		for i, label := range strings.Split(strings.ReplaceAll(row, "KEYS", i18n.Keys("⌘↵")), "|") {
			r, ok := tt.Find(label)
			if !ok {
				continue // designRows says so
			}
			if !strings.HasPrefix(label, "预览 图") && label != "整张图片" && !differ(r, 8) {
				t.Errorf("%q at %+v is not drawn", label, r)
			}
			middle := at(r.X+r.W/2, r.Y+r.H/2)
			switch label {
			case "PDF", "MD":
				tint := color.RGBA{R: 196, G: 62, B: 52, A: 255}
				if label == "MD" {
					tint = color.RGBA{R: 88, G: 88, B: 96, A: 255}
				}
				if got := at(r.X+r.W/2, r.Y-8); !near(got, tint, 12) {
					t.Errorf("the %s badge is %v, want %v", label, got, tint)
				}
			case "停止并发送":
				if got := at(r.X+4, r.Y+r.H/2); !near(got, accent, 12) {
					t.Errorf("the stop square is %v while it listens, want %v", got, accent)
				}
			case "停止":
				if got := at(r.X+4, r.Y+r.H/2); near(got, accent, 60) || near(got, at(r.X-6, r.Y+r.H/2), 3) || !near(middle, flat(k.Text), 60) {
					t.Errorf("the stop square is %v with %v in it", got, middle)
				}
			case "发送":
				state := a.boxViewState()
				if got := at(r.X+4, r.Y+r.H/2); near(got, accent, 12) != (state.CanSend || state.CanInterrupt) {
					t.Errorf("Send is %v; it can be clicked: %v", got, state.CanSend)
				}
			case "移除这张图片", "移除这个文件":
				if count(ui.Rect{X: r.X + 5, Y: r.Y + 5, W: 6, H: 6}, white, 90) < 4 || count(r, color.RGBA{R: 38, G: 38, B: 38, A: 255}, 40) < 40 {
					t.Errorf("the cross of %q is not white on black", row)
				}
			case dField: // more than the caret and the scroll bar
				if !differ(ui.Rect{X: r.X, Y: r.Y, W: r.W - 20, H: r.H}, 60) {
					t.Error("the field's words are not drawn")
				}
			case "写作中":
				if !differ(r, 8) {
					t.Error("the glowing words are not drawn")
				}
			}
			if strings.HasPrefix(label, "预览 ") && !strings.Contains(label, ".pdf") && !strings.Contains(label, ".md") || label == "整张图片" {
				if !near(middle, black, 30) {
					t.Errorf("%q does not show its picture: %v", label, middle)
				}
			}
			// The texts from another place have a line at their left.
			if i == 0 && (label == dSelected && strings.Contains(row, "删除") || label == dCopied) {
				if near(at(layout.Pad+layout.CardPadX, r.Y+r.H/2), paper, 6) {
					t.Errorf("no line beside %q", label)
				}
			}
			if a.box.err != "" && label == a.box.err {
				problem = true
				if count(ui.Rect{X: layout.Pad + layout.CardPadX, Y: r.Y, W: 14, H: 20}, warning, 60) < 6 {
					t.Error("no warning sign before the reason")
				}
			}
		}
	}
	if a.box.err != "" && !problem {
		t.Errorf("the reason %q is in no row", a.box.err)
	}
	if words, ok := tt.Find("松开就添加"); ok {
		designOverlay(t, tt, words, at, near, count, accent, flat(k.Pop))
		return
	}
	if bubble, ok := tt.Find(dShort); ok && slices.Contains(rows, dShort) && near(at(bubble.X-6, bubble.Y+bubble.H/2), paper, 3) {
		t.Error("no bubble around what was sent")
	}

	field, ok := tt.Find(dField)
	if !ok || a.box.ui.addOpen {
		return
	}
	if near(at(field.X+field.W/2, field.Y+field.H-2), paper, 3) {
		t.Error("the field has no box")
	}
	w, _ := a.boxFace()
	edge := float32(layout.Pad+w) - layout.CardPadX - hairline - 6 // the middle of a bar at the box's edge
	bar := func(x float32, r ui.Rect) bool {
		run := 0
		for y := r.Y; y < r.Y+r.H; y++ {
			if near(at(x, y), at(x-7, y), 4) {
				run = 0
			} else if run++; run >= 20 {
				return true
			}
		}
		return false
	}
	local := &a.box.ui
	lists := []struct {
		name    string
		scroll  ui.ScrollState
		x       float32
		r       ui.Rect
		present bool
	}{
		{"the text", local.fieldScroll, edge, field, true},
		{"the pictures", local.addedScroll, edge, ui.Rect{}, false},
	}
	if items := boxAddedItems(a.boxViewState(), rewriteBoxActions{}, false); len(items) > 0 && items[0].file == nil {
		first, _ := tt.Find(i18n.T("Preview %s", a.box.imageInfo[items[0].image].Source))
		lists[1].r, lists[1].present = ui.Rect{Y: first.Y, H: field.Y - first.Y - 8}, true
	}
	if state := a.boxViewState(); state.VoiceLive {
		words := state.VoiceLine
		if words == "" {
			words = i18n.T("Listening")
		}
		r, _ := tt.Find(words)
		lists = append(lists, struct {
			name    string
			scroll  ui.ScrollState
			x       float32
			r       ui.Rect
			present bool
		}{"the speech", local.heardScroll, edge - 8, r, true})
		icon, _ := tt.Find("说的指令")
		if over := (ui.Rect{X: field.X + 40, Y: icon.Y - 12, W: 1, H: 5}); !line(over) {
			t.Error("no line over the speech")
		}
	}
	for _, list := range lists {
		if drawn := bar(list.x, list.r); list.present && drawn != (list.scroll.MaxY > .5) {
			t.Errorf("%s: a scroll bar is drawn %v, and there is more by %v", list.name, drawn, list.scroll.MaxY)
		}
	}
}

// designOverlay checks that the words for files over the window lie on an opaque sheet with
// a green edge that covers the whole field.
func designOverlay(t *testing.T, tt *ui.Tester, words ui.Rect, at func(x, y float32) color.RGBA, near func(x, y color.RGBA, by int) bool, count func(ui.Rect, color.RGBA, int) int, accent, paper color.RGBA) {
	t.Helper()
	field, _ := tt.Find(dField)
	stop, _ := tt.Find("停止并发送")
	for _, r := range []ui.Rect{field, stop} {
		inside := ui.Rect{X: r.X + 8, Y: r.Y + 4, W: min(r.W-10, 120), H: 14}
		if n := count(inside, paper, 6); n < int(inside.W)*int(inside.H) {
			t.Errorf("what is at %+v shows through", r)
		}
	}
	middle := words.X + words.W/2
	green := 0
	for y := field.Y - 8; y < stop.Y+stop.H+12; y++ {
		if near(at(middle+80, y), accent, 24) {
			green++
		}
	}
	if green < 3 || count(ui.Rect{X: middle - 13, Y: words.Y - 32, W: 26, H: 26}, accent, 60) < 30 {
		t.Errorf("the green edge or the arrow is missing: %d", green)
	}
}

// designSent says dShort, adds what add gives and dMore typed, sends it all,
// and returns the app with dDraft of the answer written.
func designSent(t *testing.T, add func(*testing.T, *app)) *app {
	t.Helper()
	chat := &fakeChat{text: dDraft, stall: true}
	set, keys, _ := fileSetup(t, dShort, chat)
	a := newSessionApp(t, helpertest.Opt("selection", dSelected)+","+script(t, hotkeyLine(0, "rewrite/0", proto.PhaseTrigger)), set, keys)
	setGeometryLanguage("zh-Hans")(t, a.app)
	a.pump("the selection and the microphone", func() bool { return a.boxSelection() == dSelected && a.sess.State == session.Recording })
	a.speak()
	add(t, a.app)
	a.typeNextInCard(dMore)
	a.boxSendNow()
	a.pump("the draft", func() bool { return a.boxSent() && a.sess.Draft == dDraft })
	return a.app
}
