package main

import (
	"fmt"
	"image"
	"image/png"
	"os"
	"path/filepath"
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

type cardLook struct {
	name        string
	theme       string
	dark, black bool
}

var cardLooks = []cardLook{
	{"light", settings.ThemeLight, false, false},
	{"dark", settings.ThemeDark, true, false},
	{"black", settings.ThemeBlack, true, true},
	{"translucent", settings.ThemeTransparent, false, false},
}

func (look cardLook) set(a *app) {
	a.prefs.Appearance.Theme = look.theme
	a.prefs.Overlay.Dark = look.dark
	a.prefs.Overlay.Radius = 23
	a.prefs.Overlay.Opacity = 0.71
}

func (look cardLook) alpha() float32 {
	return 0.71
}

func setCardLookPreferences(tt *ui.Tester, reduceTransparency bool) {
	tt.SetPreferences(ui.Preferences{ReduceTransparency: reduceTransparency})
}

func cardLookPixel(want ui.Color) uint32 {
	// The tester paints straight-alpha colours over a transparent root.
	r := uint8(float32(want.R)*float32(want.A)/255 + 0.5)
	g := uint8(float32(want.G)*float32(want.A)/255 + 0.5)
	b := uint8(float32(want.B)*float32(want.A)/255 + 0.5)
	return uint32(r)<<24 | uint32(g)<<16 | uint32(b)<<8 | uint32(want.A)
}

func assertCardLookPixel(t *testing.T, img *image.RGBA, look cardLook, alpha float32, where string) {
	t.Helper()
	if look.black && img.RGBAAt(layout.Pad+2, layout.Pad+2).A == 255 {
		t.Fatalf("%s: card corner is opaque at its rounded edge", where)
	}
	got := img.RGBAAt(img.Bounds().Dx()/2, layout.Pad+4)
	want := cardLookPixel(voiceFaceFill(overlayThemeMode("", look.dark, look.black), alpha))
	r, g, b, a := got.RGBA()
	packed := uint32(uint8(r>>8))<<24 | uint32(uint8(g>>8))<<16 | uint32(uint8(b>>8))<<8 | uint32(uint8(a>>8))
	if packed != want {
		t.Errorf("%s: face fill %08x, want %08x (the shared overlay material at alpha %.2f)", where, packed, want, alpha)
	}
}

// TestSessionCardsShareOneFaceLook drives every session card through its real
// view and compares the painted face with the one shared overlay material.
func TestSessionCardsShareOneFaceLook(t *testing.T) {
	for _, material := range []string{settings.CardMaterialFrosted, settings.CardMaterialOpaque} {
		for _, look := range cardLooks {
			for _, reduced := range []bool{false, true} {
				name := fmt.Sprintf("%s/%s/reduce-transparency=%v", material, look.name, reduced)
				t.Run(name, func(t *testing.T) {
					a, _, _ := newTestApp(t)
					look.set(a)
					a.prefs.Appearance.CardMaterial = material
					alpha := look.alpha()
					if material == settings.CardMaterialOpaque {
						alpha = 1
					}
					if reduced {
						alpha = 1
					}
					for _, kind := range []store.Kind{store.KindTranscribe, store.KindTranslate} {
						snap(a, session.Snapshot{ID: "look-" + string(kind), Kind: kind, State: session.Done, Card: true,
							Result: "A finished answer with enough text to paint a complete result card."})
						tt := hudTester(a.overlayView, a.ov.w+2*layout.Pad, a.ov.h+2*layout.Pad)
						setCardLookPreferences(tt, reduced)
						frames(tt)
						assertCardLookPixel(t, tt.Image(), look, alpha, string(kind))
					}

					a.box = rewriteBox{open: true, shown: true, session: "look-box"}
					snap(a, session.Snapshot{ID: "look-box", Kind: store.KindRewrite, State: session.Recording,
						Selection: "the selected text"})
					box := hudTester(a.boxView, boxWinW, boxWinH)
					setCardLookPreferences(box, reduced)
					frames(box)
					assertCardLookPixel(t, box.Image(), look, alpha, "rewrite")

					state := taskPanelViewState{Open: true, Width: panelCardW, Height: panelCardH,
						Card: &taskViewState{ID: "look-task", Title: "Task result", Give: "A finished task answer."}}
					panel := hudTester(func(c *ui.Context) {
						taskPanelView(c, &state, a, &a.tasksUI, a.taskPanelLook())
					}, panelCardW+2*layout.Pad, panelCardH+2*layout.Pad)
					setCardLookPreferences(panel, reduced)
					frames(panel)
					assertCardLookPixel(t, panel.Image(), look, alpha, "vocode")
				})
			}
		}
	}
}

func TestVocodeUsesSessionCardButtonSize(t *testing.T) {
	a, _, _ := newTestApp(t)
	state := taskPanelViewState{Open: true, Width: panelCardW, Height: panelCardH,
		Card: &taskViewState{ID: "look-task", Title: "Task result", Give: "A finished task answer.",
			CanInsert: true, CanContinue: true, Reports: true}}
	tt := hudTester(func(c *ui.Context) {
		taskPanelView(c, &state, a, &a.tasksUI, a.taskPanelLook())
	}, panelCardW+2*layout.Pad, panelCardH+2*layout.Pad)
	frames(tt)
	for _, label := range []string{"Resume task", "Add instructions", "Insert", "Copy"} {
		r, ok := tt.Find(label)
		if !ok {
			t.Errorf("Vocode has no %q action: %q", label, tt.Texts())
			continue
		}
		if r.H != layout.CardBtn {
			t.Errorf("Vocode %q height %v, want the session card's %d", label, r.H, layout.CardBtn)
		}
	}
}

// TestCardLookShots is an opt-in before/after render of the requested states.
// Set VOXTNEW_CARD_LOOK_SHOTS to a directory to write the four-theme matrix.
func TestCardLookShots(t *testing.T) {
	out := os.Getenv("VOXTNEW_CARD_LOOK_SHOTS")
	if out == "" {
		t.Skip("set VOXTNEW_CARD_LOOK_SHOTS to a directory")
	}
	if err := os.MkdirAll(out, 0o755); err != nil {
		t.Fatal(err)
	}
	for _, look := range cardLooks {
		for _, material := range []string{settings.CardMaterialFrosted, settings.CardMaterialOpaque} {
			a, _, _ := newTestApp(t)
			look.set(a)
			a.prefs.Appearance.CardMaterial = material
			save := func(name string, tt *ui.Tester) {
				t.Helper()
				frames(tt)
				path := filepath.Join(out, name+"-"+look.name+"-"+material+".png")
				f, err := os.Create(path)
				if err != nil {
					t.Fatal(err)
				}
				defer f.Close()
				if err := png.Encode(f, tt.Image()); err != nil {
					t.Fatal(err)
				}
			}
			for _, st := range []struct {
				name string
				s    session.Snapshot
			}{
				{"transcribe", session.Snapshot{ID: "shot-transcribe", Kind: store.KindTranscribe, State: session.Done, Card: true, Result: "The transcript result card."}},
				{"translate", session.Snapshot{ID: "shot-translate", Kind: store.KindTranslate, State: session.Done, Card: true, Result: "The translation result card."}},
			} {
				snap(a, st.s)
				save(st.name, hudTester(a.overlayView, a.ov.w+2*layout.Pad, a.ov.h+2*layout.Pad))
			}

			a.box = rewriteBox{open: true, shown: true}
			snap(a, session.Snapshot{ID: "shot-empty", Kind: store.KindRewrite, State: session.Recording})
			save("rewrite-empty", hudTester(a.boxView, boxWinW, boxWinH))
			a.box.session = "shot-empty"
			snap(a, session.Snapshot{ID: "shot-empty", Kind: store.KindRewrite, State: session.Recording, Selection: "the selected text"})
			save("rewrite-selection", hudTester(a.boxView, boxWinW, boxWinH))
			a.box.thumbs = []*ui.Bitmap{shotBitmap(t)}
			a.box.images = [][]byte{{1}}
			save("rewrite-image", hudTester(a.boxView, boxWinW, boxWinH))
			a.box = rewriteBox{open: true, shown: true}
			snap(a, session.Snapshot{ID: "shot-long", Kind: store.KindRewrite, State: session.Done, Card: true,
				Result: "First paragraph of a long rewrite answer.\n\nSecond paragraph with enough words to make the answer scroll rather than shrink into an unreadable card."})
			save("rewrite-long", hudTester(a.boxView, boxWinW, boxWinH))

			state := taskPanelViewState{Open: true, Width: panelCardW, Height: panelCardH,
				Card: &taskViewState{ID: "shot-task", Title: "Task result", Give: "A finished task answer."}}
			save("vocode", hudTester(func(c *ui.Context) {
				taskPanelView(c, &state, a, &a.tasksUI, a.taskPanelLook())
			}, panelCardW+2*layout.Pad, panelCardH+2*layout.Pad))
		}
	}
}
