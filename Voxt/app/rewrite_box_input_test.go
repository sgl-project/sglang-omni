package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/transfer"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

// fakeBoxDropWindow is the native window newBoxWindow makes: its drop
// and move handlers, its level, how often it was raised and focused.
type fakeBoxDropWindow struct {
	fakeBoxWindow
	onDrop  func(*mygo.FileDropEvent)
	onMove  func()
	onTop   bool
	raised  int
	focused int
}

func (f *fakeBoxDropWindow) OnFileDrop(fn func(*mygo.FileDropEvent)) func() {
	f.onDrop = fn
	return func() { f.onDrop = nil }
}

func (f *fakeBoxDropWindow) OnMove(fn func()) func() {
	f.onMove = fn
	return func() { f.onMove = nil }
}

func (f *fakeBoxDropWindow) SetAlwaysOnTop(on bool) { f.onTop = on }

func (f *fakeBoxDropWindow) ShowInactive() { f.raised++ }

func (f *fakeBoxDropWindow) Focus() { f.focused++ }

func (f *fakeBoxWindow) SetAlwaysOnTop(bool) {}

func (f *fakeBoxWindow) SetOpacity(float64) {}

func (f *fakeBoxWindow) SetIgnoreMouseEvents(bool) {}

func (f *fakeBoxWindow) SetVisibleOnAllWorkspaces(bool) {}

func (f *fakeBoxWindow) ContentBounds() mygo.Rectangle { return f.bounds }

func (f *fakeBoxWindow) NativeHandle() uintptr { return 0 }

func (f *fakeBoxWindow) ShowInactive() {}

func TestRewriteBoxWindowAcceptsFileDrops(t *testing.T) {
	native := &fakeBoxDropWindow{}
	previous := newBoxNativeWindow
	newBoxNativeWindow = func(mygo.WindowOptions) boxDropWindow { return native }
	defer func() { newBoxNativeWindow = previous }()

	var dropped []string
	newBoxWindow(
		func() (rewriteBoxViewState, *rewriteBoxLocalUI) { return rewriteBoxViewState{}, &rewriteBoxLocalUI{} },
		func() rewriteBoxActions {
			return rewriteBoxActions{addFiles: func(paths []string) { dropped = paths }}
		},
		floatingWindowOptions("Rewrite", boxWinW, boxWinH, nil),
	)
	if native.onDrop == nil {
		t.Fatal("the panel does not accept file drops")
	}
	want := []string{"/tmp/picture.png"}
	native.onDrop(&mygo.FileDropEvent{Paths: want})
	if !slices.Equal(dropped, want) {
		t.Fatalf("dropped %v, want %v", dropped, want)
	}
}

func TestRewriteBoxWindowKeepsComposerAfterSlotSwitch(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.prefs.Features.SessionsOn = true
	a.sessions()
	a.slots[0].title = "First tab"
	a.box = rewriteBox{open: true, shown: true, focusText: true}
	a.box.text = "tab zero draft"

	tt := hudTester(boxWindowContent(func() (rewriteBoxViewState, *rewriteBoxLocalUI) {
		return a.boxViewState(), &a.box.ui
	}, a.boxActions), boxWinW, boxWinH)
	frames(tt)
	if !tt.HasText("Send") {
		t.Fatalf("initial tab does not draw the composer send button: texts=%q", tt.Texts())
	}

	if undo := a.freshSession(); undo == nil {
		t.Fatal("freshSession did not open a new tab in the open box")
	}
	tab2 := a.slot
	frames(tt)
	if !tt.HasText("Send") {
		t.Fatalf("after opening a tab in the same box window, composer is not drawn: texts=%q", tt.Texts())
	}
	tt.Type("second tab draft")
	frames(tt)
	if !strings.Contains(a.box.text, "second tab draft") {
		t.Fatalf("typed text after tab switch did not reach box text: %q", a.box.text)
	}

	a.switchSlot(0, true)
	frames(tt)
	if !tt.HasText("Send") || !strings.Contains(a.box.text, "tab zero draft") {
		t.Fatalf("switching back to first tab lost composer or draft: text=%q texts=%q", a.box.text, tt.Texts())
	}

	a.switchSlot(tab2, true)
	frames(tt)
	if !tt.HasText("Send") || !strings.Contains(a.box.text, "second tab draft") {
		t.Fatalf("switching to second tab lost composer or its draft: text=%q texts=%q", a.box.text, tt.Texts())
	}
}

// A picture that is still converting keeps its place before later ones, and
// no number of pictures is too many.
func TestRewriteBoxHeldImageKeepsItsPlace(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.box = rewriteBox{open: true, shown: true}
	gen := a.boxGen
	first := a.boxReserve()
	second := a.boxReserve()
	a.boxConvertedLanding(gen, second, boxLanding{picture: testBoxPicture(boxJPEG(t), "")})

	dir := t.TempDir()
	var files []string
	for _, name := range []string{"first.png", "second.png", "third.png"} {
		name = filepath.Join(dir, name)
		if err := os.WriteFile(name, boxPNG(t), 0o600); err != nil {
			t.Fatal(err)
		}
		files = append(files, name)
	}
	a.boxAddFiles(files, false)
	if len(a.box.images) != 0 {
		t.Fatalf("%d pictures landed before the first", len(a.box.images))
	}
	held := boxJPEGOf(t, 16, 16)
	a.boxConvertedLanding(gen, first, boxLanding{picture: testBoxPicture(held, "")})
	if len(a.box.images) != 5 || !bytes.Equal(a.box.images[0], held) || a.box.err != "" {
		t.Fatalf("images %d, error %q", len(a.box.images), a.box.err)
	}
}

func TestRewriteBoxHTMLAndPNGClipboardPastesImage(t *testing.T) {
	a, fs, _ := newTestApp(t)
	fs.handlers[proto.MethodClipboardImage] = func(json.RawMessage) (any, error) {
		return proto.ClipboardImageResult{JPEG: boxJPEG(t)}, nil
	}
	a.box = rewriteBox{open: true, shown: true, focusText: true}
	tt := hudTester(a.boxView, boxWinW, boxWinH)
	frames(tt)
	tt.SetClipboardData(transfer.New(transfer.NewItem(
		transfer.Bytes(transfer.HTML, []byte("<img src=\"picture.png\">")),
		transfer.Bytes(transfer.PNG, boxPNG(t)),
	)))
	tt.Command("paste")
	frames(tt)
	if len(a.box.images) != 1 {
		t.Fatalf("%d images after an HTML+PNG paste, want 1", len(a.box.images))
	}
}

func TestRewriteBoxUnreadableClipboardImageShowsError(t *testing.T) {
	for _, format := range []transfer.Format{transfer.PNG, transfer.FileList} {
		t.Run(string(format), func(t *testing.T) {
			a, fs, _ := newTestApp(t)
			fs.handlers[proto.MethodClipboardImage] = func(json.RawMessage) (any, error) {
				return proto.ClipboardImageResult{}, nil
			}
			a.box = rewriteBox{open: true, shown: true, focusText: true, text: "keep me", images: [][]byte{boxJPEG(t)}}
			tt := hudTester(a.boxView, boxWinW, boxWinH)
			frames(tt)
			value, want := "clipboard", "This image could not be read."
			if format == transfer.FileList {
				value, want = "file:///Users/me/Desktop/photo.png", "This file could not be read: photo.png"
			}
			tt.SetClipboardData(transfer.New(transfer.NewItem(transfer.Bytes(format, []byte(value)))))
			tt.Command("paste")
			frames(tt)
			if a.box.err != want || !has(tt, want) {
				t.Fatalf("unreadable clipboard image has the wrong error: box error %q, texts %q", a.box.err, firstTexts(tt))
			}
			if a.box.text != "keep me" || len(a.box.images) != 1 || a.boxPending != 0 {
				t.Fatalf("failure changed the input: text %q, images %d, pending %d", a.box.text, len(a.box.images), a.boxPending)
			}
		})
	}
}

func TestRewriteBoxClipboardImageFailureShowsError(t *testing.T) {
	a, fs, _ := newTestApp(t)
	fs.handlers[proto.MethodClipboardImage] = func(json.RawMessage) (any, error) {
		return nil, errors.New("clipboard read failed")
	}
	a.box = rewriteBox{open: true, shown: true, focusText: true}
	tt := hudTester(a.boxView, boxWinW, boxWinH)
	frames(tt)
	tt.SetClipboardData(transfer.New(transfer.NewItem(transfer.Lazy(transfer.PNG, func() ([]byte, error) {
		return nil, errors.New("clipboard read failed")
	}))))
	tt.Command("paste")
	frames(tt)
	if a.box.err == "" || !has(tt, "This image could not be read.") {
		t.Fatalf("clipboard failure is silent: box error %q, texts %q", a.box.err, firstTexts(tt))
	}
}

// TestRewriteBoxPastesCopiedPictures: ⌘V puts a picture in the card from
// every clipboard with one, not only a PNG. An image file copied
// in Finder is the picture although Finder puts its name there as text
// (it pasted the name), and a clipboard holding only a JPEG is a picture
// too (it pasted nothing). A copied file the card cannot take pastes its name, and a
// spreadsheet range's text wins over the picture of itself it brings.
func TestRewriteBoxPastesCopiedPictures(t *testing.T) {
	stubBoxPicture(t, func([]byte) ([]byte, error) { return boxJPEG(t), nil })
	finder := func(name string) transfer.Data {
		path := filepath.ToSlash(boxTestFiles(t, name)[0])
		if strings.HasSuffix(name, "HEIC") {
			if err := os.WriteFile(path, []byte("ftypheic"), 0o600); err != nil {
				t.Fatal(err)
			}
		}
		return transfer.New(transfer.NewItem(
			transfer.Bytes(transfer.FileList, []byte("file:///"+strings.TrimPrefix(path, "/"))),
			transfer.Bytes(transfer.Text, []byte(name)),
			transfer.Bytes(transfer.PNG, boxPNG(t)), // the file's icon
		))
	}
	for _, c := range []struct {
		name      string
		clipboard transfer.Data
		image     bool
		text      string
	}{
		{"an image file copied in Finder", finder("photo.png"), true, ""},
		{"a HEIC file copied in Finder", finder("IMG_0042.HEIC"), true, ""},
		{"a JPEG alone", transfer.New(transfer.NewItem(transfer.Bytes("image/jpeg", boxJPEG(t)))), true, ""},
		{"another file copied in Finder", finder("notes.xlsx"), false, "notes.xlsx"},
		{"a spreadsheet range", transfer.New(transfer.NewItem(
			transfer.Bytes(transfer.Text, []byte("Q3 revenue")),
			transfer.Bytes(transfer.PNG, boxPNG(t)),
		)), false, "Q3 revenue"},
	} {
		t.Run(c.name, func(t *testing.T) {
			a, fs, _ := newTestApp(t)
			asked := 0
			fs.handlers[proto.MethodClipboardImage] = func(json.RawMessage) (any, error) {
				asked++
				return proto.ClipboardImageResult{JPEG: boxJPEG(t)}, nil
			}
			a.box = rewriteBox{open: true, shown: true, focusText: true}
			tt := hudTester(a.boxView, boxWinW, boxWinH)
			frames(tt)
			tt.SetClipboardData(c.clipboard)
			tt.Command("paste")
			frames(tt)
			if got := len(a.box.images) == 1 && asked == 0; got != c.image {
				t.Errorf("%d images, the helper asked %d times; want a picture %v", len(a.box.images), asked, c.image)
			}
			if got := a.boxTextContent(); got != c.text {
				t.Errorf("the card's text %q, want %q", got, c.text)
			}
		})
	}
}
