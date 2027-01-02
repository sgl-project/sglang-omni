package main

import (
	"errors"
	"strings"
	"testing"

	"github.com/egoist/mygo/transfer"
)

// D2, D3: each picture and file opens at its top, wherever the one before was
// scrolled to.
func TestBoxPreviewsOpenAtTheTop(t *testing.T) {
	a, tt := recordingBox(t)
	for _, name := range []string{"a.png", "b.png"} {
		a.boxAttach(boxJPEGOf(t, 700, 2600), name)
	}
	for _, name := range []string{"a.txt", "b.txt"} {
		addBoxFile(a, boxLines("start of "+name, 12000), name)
	}
	fitBox(a, tt)
	for _, names := range [][2]string{{"a.png", "b.png"}, {"a.txt", "b.txt"}} {
		top := func(name string) bool {
			if strings.HasSuffix(name, "png") {
				return a.box.ui.previewScroll.Y == 0
			}
			first, _ := a.box.ui.previewList.Visible()
			return first == 0
		}
		click(t, tt, "Preview "+names[0])
		fitBox(a, tt)
		w, h := a.boxFace()
		tt.Scroll(float32(w)/2, float32(h)/2, 0, 400)
		a.box.ui.previewList.ScrollToEnd()
		frames(tt)
		if top(names[0]) {
			t.Fatalf("%s did not scroll", names[0])
		}
		click(t, tt, "Back to input")
		fitBox(a, tt)
		click(t, tt, "Preview "+names[1])
		fitBox(a, tt)
		if !top(names[1]) {
			t.Errorf("%s opens at %+v", names[1], a.box.ui.previewScroll)
		}
		click(t, tt, "Back to input")
		fitBox(a, tt)
	}
}

// A5: each of several copied pictures keeps its note beside it.
func TestBoxCopiedPicturesKeepTheirNotes(t *testing.T) {
	a, tt := recordingBox(t)
	for _, name := range []string{"p0", "p1", "p2", "p3"} {
		a.boxAttach(boxJPEGOf(t, 900, 560), name)
		a.box.imageInfo[len(a.box.imageInfo)-1].Copied = true
	}
	fitBox(a, tt)
	first := boxFind(t, tt, "Preview p0")
	for _, name := range []string{"p1", "p2"} { // a row that begins with a note has its picture above
		at, ok := tt.Find("Preview " + name)
		if ok && at.Y > first.Y+first.H && at.X != first.X {
			t.Errorf("%s is at %+v, not where its row begins: %+v", name, at, first)
		}
	}
}

// A copied picture that MyGo refuses for its size is read from the pasteboard
// itself, whole, and the helper is not asked.
func TestBoxPastesAPictureOverMyGosLimit(t *testing.T) {
	a, tt := recordingBox(t)
	old := boxReadPasteboard
	boxReadPasteboard = func() []byte { return boxJPEGOf(t, 5000, 40) }
	t.Cleanup(func() { boxReadPasteboard = old })
	tt.SetClipboardData(transfer.New(transfer.NewItem(transfer.Lazy(transfer.PNG, func() ([]byte, error) {
		return nil, errors.New("mygo: clipboard representation exceeds 64 MiB")
	}))))
	tt.Command("paste")
	waitFor(t, func() { frames(tt) }, func() bool { return a.boxPending == 0 && len(a.box.images) == 1 })
	if info := a.box.imageInfo[0]; info.Width != 5000 || a.box.err != "" {
		t.Errorf("%+v, error %q", info, a.box.err)
	}
}
