package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/transfer"
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

const boxField = "More text for the rewrite"

// addBoxFile puts a file that was read into the card.
func addBoxFile(a *app, text, name string) {
	id := a.boxAddFileCard(name, false)
	a.boxLandFile(slices.IndexFunc(a.box.textSegments, func(s boxTextSegment) bool { return s.ID == id }), boxLanding{card: id, text: text, source: name})
}

// stubBoxPDF is every PDF: text and pictures of pages without text.
func stubBoxPDF(t *testing.T, text string, scans, pages int) {
	t.Helper()
	old := boxReadPDF
	boxReadPDF = func(context.Context, string) (string, [][]byte, int, error) {
		var out [][]byte
		for i := range scans {
			out = append(out, boxTestPNG(t, 8+i))
		}
		return text, out, pages, nil
	}
	t.Cleanup(func() { boxReadPDF = old })
}

// stubBoxPicture is the system's reader, for what Go cannot decode.
func stubBoxPicture(t *testing.T, read func([]byte) ([]byte, error)) {
	t.Helper()
	old := boxReadPicture
	boxReadPicture = func(data []byte, _ float64) ([]byte, error) { return read(data) }
	t.Cleanup(func() { boxReadPicture = old })
}

// An iPhone's pictures, dropped or chosen, go through the system's reader and
// stay in their place among the others.
func TestBoxAddsHEICFiles(t *testing.T) {
	for _, way := range []string{"drop", "choose"} {
		t.Run(way, func(t *testing.T) {
			a, tt := recordingBox(t)
			phone := boxJPEGOf(t, 60, 90)
			files := boxTestFiles(t, "a.png", "IMG_1.HEIC", "IMG_2.heif", "b.png")
			for _, path := range files[1:3] {
				if err := os.WriteFile(path, []byte("\x00\x00\x00\x18ftypheic"), 0o600); err != nil {
					t.Fatal(err)
				}
			}
			var read int
			stubBoxPicture(t, func([]byte) ([]byte, error) {
				read++
				return phone, nil
			})
			if way == "drop" {
				tt.DropFiles(50, 50, files...)
			} else {
				a.boxAddFiles(files, false)
			}
			waitFor(t, func() { frames(tt) }, func() bool { return a.boxPending == 0 && len(a.box.images) == 4 })
			if read != 2 || !slices.Equal(a.box.images[1], phone) || !slices.Equal(a.box.images[2], phone) || a.box.err != "" {
				t.Errorf("read %d, error %q", read, a.box.err)
			}
			for i, name := range []string{"a.png", "IMG_1.HEIC", "IMG_2.heif", "b.png"} {
				if a.box.imageInfo[i].Source != name || !has(tt, "Preview "+name) {
					t.Errorf("picture %d is %q", i, a.box.imageInfo[i].Source)
				}
			}
		})
	}
}

// boxTestFiles are files of these names, each holding its name, a picture a
// real one.
func boxTestFiles(t *testing.T, names ...string) []string {
	t.Helper()
	dir := t.TempDir()
	var paths []string
	for _, name := range names {
		data := []byte("text of " + name)
		if boxIsPicture(name) {
			data = boxJPEGOf(t, 90, 60)
		}
		path := filepath.Join(dir, name)
		if err := os.WriteFile(path, data, 0o600); err != nil {
			t.Fatal(err)
		}
		paths = append(paths, path)
	}
	return paths
}

// recordingBox is the card while it listens, and the window fitted to it.
func recordingBox(t *testing.T) (*app, *ui.Tester) {
	t.Helper()
	a, fs, _ := newTestApp(t)
	fs.handlers[proto.MethodClipboardImage] = func(json.RawMessage) (any, error) {
		return proto.ClipboardImageResult{JPEG: boxJPEGOf(t, 90, 60)}, nil
	}
	a.box = rewriteBox{open: true, shown: true, focusText: true, session: "v1", area: ovTestArea}
	snap(a, session.Snapshot{ID: "v1", Kind: store.KindRewrite, State: session.Recording, Partial: "make it red"})
	tt := hudTester(func(c *ui.Context) { scaledCardView(a.prefs.Appearance.Scale, a.boxView)(c) }, boxWinW, boxWinH)
	fitBox(a, tt)
	return a, tt
}

// fitBox sizes the window to the card, as boxFit does.
func fitBox(a *app, tt *ui.Tester) {
	if a.box.area.Height == 0 {
		a.box.area = ovTestArea
	}
	for range 6 {
		frames(tt)
		a.box.fitH, a.box.leastH = int(math.Ceil(float64(a.box.ui.fit.posted))), int(math.Ceil(float64(a.box.ui.fit.postedLeast)))
		w, h := a.boxFace()
		window := scaledCardFrame(mygo.Rectangle{Width: w + 2*layout.Pad, Height: h + 2*layout.Pad}, a.prefs.Appearance.Scale)
		tt.SetSize(window.Width, window.Height)
	}
	frames(tt)
}

func boxFind(t *testing.T, tt *ui.Tester, label string) ui.Rect {
	t.Helper()
	r, ok := tt.Find(label)
	if !ok {
		t.Fatalf("no %q in %q", label, tt.Texts())
	}
	return r
}

// boxAdds is what the card holds: file names and how many pictures.
func boxAdds(a *app) string {
	var names []string
	for _, s := range a.box.textSegments {
		names = append(names, s.Source)
	}
	return fmt.Sprintf("%d %v", len(a.box.images), names)
}

// A5, A6: what was copied before the card opened shows above the field with
// where it is from, and its cross takes it out.
func TestBoxClipboardShowsAboveTheField(t *testing.T) {
	stubBoxPDF(t, "report", 0, 12)
	for _, tc := range []struct {
		name  string
		clip  transfer.Item
		item  string
		texts []string
		cross string
	}{
		{"picture", transfer.NewItem(transfer.Bytes(transfer.PNG, []byte("png"))), "Preview Clipboard", []string{"Picture from the clipboard", "Click to see it whole"}, "Remove this image"},
		{"file", transfer.NewItem(transfer.Bytes(transfer.FileList, []byte("file:///Users/me/report.pdf"))), "Preview report.pdf", []string{"File from the clipboard", "Click to read it", "report.pdf", "PDF, 12 pages"}, "Remove this file"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			a, tt := recordingBox(t)
			a.box.clip.wanted = true
			tt.SetClipboardData(transfer.New(tc.clip))
			fitBox(a, tt)
			waitFor(t, func() { frames(tt) }, func() bool { return a.boxPending == 0 && boxAdds(a) != "0 []" })
			fitBox(a, tt)
			item, field := boxFind(t, tt, tc.item), boxFind(t, tt, boxField)
			for _, text := range tc.texts {
				if !hasExact(tt, text) {
					t.Errorf("no %q in %q", text, tt.Texts())
				}
			}
			// The field's box starts 8 under it; inside, the field would follow at 2.
			if note := boxFind(t, tt, tc.texts[0]); item.H != boxThumb || item.Y+item.H+8 > field.Y || note.X < item.X+item.W || note.Y > item.Y+item.H {
				t.Errorf("the item %+v, its note %+v, the field %+v", item, note, field)
			}
			if err := tt.ClickControl(tc.cross); err != nil {
				t.Fatal(err)
			}
			frames(tt)
			if boxAdds(a) != "0 []" || hasExact(tt, tc.texts[0]) {
				t.Errorf("after its cross the card holds %s", boxAdds(a))
			}
		})
	}
}

// C1, C2: pasted, or chosen with the + menu's one entry, several pictures and
// files at once land in the field's box, above its text.
func TestBoxAddsPicturesAndFiles(t *testing.T) {
	for _, way := range []string{"paste", "menu", "menu paste"} {
		t.Run(way, func(t *testing.T) {
			stubBoxPDF(t, "report", 0, 12)
			a, tt := recordingBox(t)
			files := boxTestFiles(t, "a.png", "b.pdf", "c.md", "d.txt", "e.jpg")
			var urls []string
			for _, path := range files {
				urls = append(urls, "file:///"+strings.TrimPrefix(filepath.ToSlash(path), "/"))
			}
			tt.SetClipboardData(transfer.New(transfer.NewItem(
				transfer.Bytes(transfer.FileList, []byte(strings.Join(urls, "\n"))), transfer.Bytes(transfer.Text, []byte("a.png")))))
			options := stubBoxDialog(t, files)
			if way == "paste" {
				tt.Command("paste")
			} else {
				click(t, tt, "Add")
				if !hasExact(tt, "Upload pictures or files") || !hasExact(tt, "Paste clipboard") || has(tt, "Choose") {
					t.Fatalf("the menu %q", tt.Texts())
				}
				click(t, tt, map[string]string{"menu": "Upload pictures or files", "menu paste": "Paste clipboard"}[way])
			}
			waitFor(t, func() { frames(tt) }, func() bool { return boxAdds(a) == "2 [b.pdf c.md d.txt]" && a.boxPending == 0 })
			if way == "menu" && !(<-options).Multiple {
				t.Error("the chooser takes one file")
			}
			fitBox(a, tt)
			field, foot := boxFind(t, tt, boxField), boxFind(t, tt, "Send")
			for _, name := range []string{"Preview a.png", "Preview b.pdf"} {
				if r := boxFind(t, tt, name); r.H != boxThumb || r.X != field.X+10 || r.Y+r.H > field.Y || foot.Y < field.Y {
					t.Errorf("%s at %+v, the field %+v", name, r, field)
				}
			}
			if a.box.text != "" || a.box.err != "" {
				t.Errorf("text %q, error %q", a.box.text, a.box.err)
			}
		})
	}
}

// C3: files dragged anywhere over the window show what letting go does, and
// each is taken once.
func TestBoxDropFiles(t *testing.T) {
	stubBoxPDF(t, "report", 0, 12)
	a, tt := recordingBox(t)
	field := boxFind(t, tt, boxField)
	files := boxTestFiles(t, "a.png", "b.pdf", "c.png")
	for _, at := range [][2]float32{{1, 1}, {field.X + 20, field.Y + 10}} {
		tt.DragFiles(at[0], at[1])
		frames(tt)
		note := boxFind(t, tt, "Release to add")
		if !has(tt, "several at once") || note.Y < field.Y || note.X < field.X || note.X+note.W > field.X+field.W {
			t.Fatalf("dragged over %v: %+v over the field %+v", at, note, field)
		}
	}
	a.box.ui.previewImage = 1
	tt.DropFiles(1, 1, files...)
	waitFor(t, func() { frames(tt) }, func() bool { return a.boxPending == 0 && len(a.box.textSegments) == 1 })
	if boxAdds(a) != "2 [b.pdf]" || has(tt, "Release to add") || a.box.ui.previewImage != 0 {
		t.Errorf("dropped: %s, texts %q", boxAdds(a), tt.Texts())
	}
}

// C4: each picture and file has its own cross.
func TestBoxEachItemHasItsCross(t *testing.T) {
	for _, tc := range []struct{ item, cross, left string }{
		{"Preview one", "Remove this image", "1 [r.pdf n.md]"},
		{"Preview two", "Remove this image", "1 [r.pdf n.md]"},
		{"Preview r.pdf", "Remove this file", "2 [n.md]"},
		{"Preview n.md", "Remove this file", "2 [r.pdf]"},
	} {
		t.Run(tc.item, func(t *testing.T) {
			a, tt := recordingBox(t)
			a.boxAttach(boxJPEGOf(t, 90, 60), "one")
			a.boxAttach(boxJPEGOf(t, 60, 90), "two")
			addBoxFile(a, "report", "r.pdf")
			addBoxFile(a, "notes", "n.md")
			fitBox(a, tt)
			if !hasExact(tt, "MD, 5 characters") {
				t.Errorf("no length of the file: %q", tt.Texts())
			}
			r := boxFind(t, tt, tc.item)
			tt.ClickAt(r.X+r.W-4, r.Y+4)
			frames(tt)
			if got := boxAdds(a); got != tc.left || has(tt, tc.item) {
				t.Errorf("left %s, want %s", got, tc.left)
			}
		})
	}
}

// C5: a file's card shows while it is read. Its pages without text are its
// own: they go to the model, and with the card. Its cross drops a file that
// is still being read.
func TestBoxFileReading(t *testing.T) {
	for _, removed := range []bool{false, true} {
		t.Run(fmt.Sprintf("removed-%t", removed), func(t *testing.T) {
			a, tt := recordingBox(t)
			var card ui.Rect
			old := boxReadPDF
			boxReadPDF = func(context.Context, string) (string, [][]byte, int, error) { // an app under test reads on its main thread
				frames(tt)
				card = boxFind(t, tt, "Preview scan.pdf")
				if !hasExact(tt, "Reading…") || !hasExact(tt, "scan.pdf") || a.boxPending != 1 {
					t.Errorf("no file being read: %q", tt.Texts())
				}
				if removed {
					click(t, tt, "Remove this file")
				}
				return "", [][]byte{boxTestPNG(t, 8), boxTestPNG(t, 9), boxTestPNG(t, 10)}, 3, nil
			}
			t.Cleanup(func() { boxReadPDF = old })
			a.boxAddFiles([]string{"/tmp/scan.pdf"}, false)
			frames(tt)
			if removed {
				if boxAdds(a) != "0 []" || a.box.err != "" {
					t.Errorf("a file taken out came back: %s, %q", boxAdds(a), a.box.err)
				}
				return
			}
			if got := boxFind(t, tt, "Preview scan.pdf"); boxAdds(a) != "3 [scan.pdf]" || got != card || !hasExact(tt, "PDF, 3 pages") || has(tt, "Remove this image") {
				t.Errorf("read: %s at %+v, was %+v, texts %q", boxAdds(a), got, card, tt.Texts())
			}
			if _, images, err := a.boxShare.load(t.Context()); len(images) != 3 || err != nil {
				t.Errorf("the model gets %d pages, %v", len(images), err)
			}
			click(t, tt, "Remove this file")
			if boxAdds(a) != "0 []" {
				t.Errorf("the pages outlived their card: %s", boxAdds(a))
			}
		})
	}
}

// C6: a thumbnail has its picture's proportions, within bounds.
func TestBoxThumbnailProportions(t *testing.T) {
	for _, tc := range []struct{ w, h, want int }{{700, 2600, 48}, {100, 100, 72}, {900, 600, 108}, {1600, 366, 128}} {
		a, tt := recordingBox(t)
		a.boxAttach(boxJPEGOf(t, tc.w, tc.h), "pic")
		fitBox(a, tt)
		if r := boxFind(t, tt, "Preview pic"); int(r.W) != tc.want || r.H != 72 {
			t.Errorf("%dx%d: %+v, want %d wide", tc.w, tc.h, r, tc.want)
		}
	}
}

// D1, D2, D3: a click shows the whole picture as wide as the card, or the
// file's text; the button and Escape go back to the input.
func TestBoxPreviews(t *testing.T) {
	for _, tc := range []struct {
		name          string
		width, height int
		size          string
		scrolls       bool
	}{
		{"wide.png", 900, 560, "900 × 560", false},
		{"long.png", 700, 2600, "700 × 2600", true},
		{"report.pdf", 0, 0, "12 pages", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			a, tt := recordingBox(t)
			if tc.width > 0 {
				a.boxAttach(boxJPEGOf(t, tc.width, tc.height), tc.name)
			} else {
				addBoxFile(a, "All of the report.", tc.name)
				a.box.textSegments[0].Pages = 12
			}
			fitBox(a, tt)
			for _, back := range []string{"button", "Escape"} {
				click(t, tt, "Preview "+tc.name)
				fitBox(a, tt)
				if !hasExact(tt, tc.size) || has(tt, boxField) {
					t.Fatalf("texts %q", tt.Texts())
				}
				if tc.width == 0 {
					boxFind(t, tt, "All of the report.")
				} else {
					face, _ := a.boxFace()
					picture := boxFind(t, tt, "Whole picture")
					if w := float32(face - 2*layout.CardPadX); picture.W != w || abs32(picture.H+a.box.ui.previewScroll.MaxY-w*float32(tc.height)/float32(tc.width)) > 1 { // Find gives what is in view
						t.Errorf("the picture %+v, want %v wide", picture, w)
					}
				}
				if got := a.box.ui.previewScroll.MaxY > 1; got != tc.scrolls {
					t.Errorf("scrolls %v, want %v (%+v)", got, tc.scrolls, a.box.ui.previewScroll)
				}
				if back == "button" {
					click(t, tt, "Back to input")
				} else {
					tt.Key(0, ui.KeyEscape)
				}
				fitBox(a, tt)
				if !a.box.open || !has(tt, boxField) || !has(tt, "Preview "+tc.name) {
					t.Fatalf("%s did not go back: open %v, %q", back, a.box.open, tt.Texts())
				}
			}
		})
	}
}

// E1: any number of pictures, in a list that scrolls, Send in reach.
func TestBoxManyPicturesScroll(t *testing.T) {
	a, tt := recordingBox(t)
	for i := range 12 {
		a.boxAttach(boxJPEGOf(t, 90, 60), fmt.Sprint("p", i))
	}
	fitBox(a, tt)
	field, send, first := boxFind(t, tt, boxField), boxFind(t, tt, "Send"), boxFind(t, tt, "Preview p0")
	_, h := a.boxFace()
	if len(a.box.images) != 12 || a.box.ui.addedScroll.MaxY <= 0 || field.Y != first.Y-12+boxAddedMax+6 || send.Y+send.H > float32(layout.Pad+h) || a.box.err != "" {
		t.Errorf("%d pictures, scroll %+v, first %+v, field %+v, Send %+v in %d", len(a.box.images), a.box.ui.addedScroll, first, field, send, h)
	}
	tt.Scroll(first.X+20, first.Y+20, 0, 2000)
	frames(tt)
	if last := boxFind(t, tt, "Preview p11"); last.Y+last.H > field.Y {
		t.Errorf("the last picture %+v is not in view above %+v", last, field)
	}
}

// E3: a file of another type is refused by name, and nothing else changes.
func TestBoxUnsupportedFile(t *testing.T) {
	for name, want := range map[string]string{
		"budget.xlsx": "This file type is not supported: budget.xlsx",
		"broken.png":  "This file could not be read: broken.png",
		"broken.heic": "This file could not be read: broken.heic",
		"IMG_1.HEIC":  "IMG_1.HEIC cannot be added from a file. Copy it by itself, then paste it (⌘V).",
	} {
		stubBoxPicture(t, func([]byte) ([]byte, error) {
			if name == "IMG_1.HEIC" {
				return nil, errors.ErrUnsupported // not a Mac
			}
			return nil, errors.New("cannot read picture")
		})
		a, tt := recordingBox(t)
		a.box.text = "sum it up"
		files := boxTestFiles(t, name, "a.png")
		if err := os.WriteFile(files[0], []byte("no picture"), 0o600); err != nil {
			t.Fatal(err)
		}
		tt.DropFiles(50, 50, files...)
		waitFor(t, func() { frames(tt) }, func() bool { return a.boxPending == 0 && len(a.box.images) == 1 })
		fitBox(a, tt)
		if a.box.err != platformText(want) || !has(tt, a.box.err) || a.box.text != "sum it up" {
			t.Errorf("error %q, want %q; text %q", a.box.err, platformText(want), a.box.text)
		}
	}
}

// H1 to H4: a height the user set is empty room over the composer, or shows
// more of the pictures; under an answer, Copy stays. It holds when the card
// opens again.
func TestBoxUserHeight(t *testing.T) {
	size := func(a *app, h int) {
		a.setCardFrame(string(store.KindRewrite), settings.CardFrame{W: 720, H: h})
	}
	t.Run("H1 H2 field", func(t *testing.T) {
		a, tt := recordingBox(t)
		fitBox(a, tt)
		_, own := a.boxFace()
		before, foot := boxFind(t, tt, boxField), boxFind(t, tt, "Add")
		for range 2 {
			size(a, own+200)
			fitBox(a, tt)
			field, now := boxFind(t, tt, boxField), boxFind(t, tt, "Add")
			if field.H != before.H || field.Y != before.Y+200 || now.Y != foot.Y+200 {
				t.Errorf("200 higher: the field %+v, was %+v; Add at %v, was %v", field, before, now.Y, foot.Y)
			}
			frame := a.prefs.Features.CardFrames
			a, tt = recordingBox(t) // a restart
			a.prefs.Features.CardFrames = frame
			fitBox(a, tt)
			if _, h := a.boxFace(); h != own+200 {
				t.Errorf("after a restart %d high, want %d", h, own+200)
			}
		}
	})
	t.Run("H3 answer", func(t *testing.T) {
		a, tt := recordingBox(t)
		a.box = rewriteBox{open: true, shown: true, area: ovTestArea}
		snap(a, session.Snapshot{})
		a.answer = answerCard{open: true, id: "r0", kind: store.KindRewrite, text: "A red square.", conversation: true, turns: []compose.Turn{{Instruction: "draw", Answer: compose.Answer{Content: "A red square."}}}}
		a.followUp = "r0"
		fitBox(a, tt)
		_, own := a.boxFace()
		answer, copied, field := boxFind(t, tt, "A red square."), boxFind(t, tt, "Copy"), boxFind(t, tt, boxField)
		size(a, own+150)
		fitBox(a, tt)
		gap := boxFind(t, tt, "Copy").Y - boxFind(t, tt, "A red square.").Y
		if got := boxFind(t, tt, boxField); abs32(gap-copied.Y+answer.Y) > 1 || got.Y != field.Y+150 || got.H != field.H {
			t.Errorf("Copy %v under the answer, was %v; the field %+v, was %+v", gap, copied.Y-answer.Y, got, field)
		}
	})
	t.Run("H4 pictures", func(t *testing.T) {
		a, tt := recordingBox(t)
		for i := range 20 {
			a.boxAttach(boxJPEGOf(t, 90, 60), fmt.Sprint("p", i))
		}
		size(a, 620)
		fitBox(a, tt)
		first, field, send := boxFind(t, tt, "Preview p0"), boxFind(t, tt, boxField), boxFind(t, tt, "Send")
		if got := field.Y - first.Y + 12; got <= boxAddedMax || send.Y+send.H > layout.Pad+620 {
			t.Errorf("the list is %v high, Send %+v", got, send)
		}
	})
}

// What the design's states (rewrite_design_test.go) are made with.

func designPicture(t *testing.T, a *app, name string, w, h int, copied bool) {
	t.Helper()
	a.boxAttach(boxJPEGOf(t, w, h), name)
	if n := len(a.box.imageInfo); n > 0 {
		a.box.imageInfo[n-1].Copied = copied
	}
}

func designFile(a *app, name, text string, pages int, copied bool) {
	addBoxFile(a, text, name)
	s := &a.box.textSegments[len(a.box.textSegments)-1]
	s.Pages, s.Copied = pages, copied
}

func designReading(a *app, name string) { a.boxAddFileCard(name, false) }

func designOpenFile(_ *testing.T, a *app) { a.box.ui.previewFile = a.box.textSegments[0].ID }

func designAdd(a *app, path string) { a.boxAddFiles([]string{path}, false) }

func designProblem(p *session.Problem) string { return boxProblemText(p) }

func designDrag(tt *ui.Tester) {
	tt.DragFiles(100, 100)
	frames(tt)
}
