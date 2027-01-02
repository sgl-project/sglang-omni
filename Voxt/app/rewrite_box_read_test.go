package main

import (
	"bytes"
	"context"
	"errors"
	"image"
	"image/color"
	"image/draw"
	"image/png"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/transfer"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/helpertest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/macx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
)

// whileReading runs do each time a PDF is read, before it gives a page.
func whileReading(t *testing.T, do func(context.Context)) {
	t.Helper()
	old := boxReadPDF
	boxReadPDF = func(ctx context.Context, _ string) (string, [][]byte, int, error) {
		do(ctx)
		return "report", [][]byte{boxTestPNG(t, 8)}, 2, nil
	}
	t.Cleanup(func() { boxReadPDF = old })
}

// C5: the cross of a file that is being read frees Send and what was added
// after it at once, and stops the reading.
func TestBoxRemovedReadGivesUpItsPlace(t *testing.T) {
	a, _ := recordingBox(t)
	read := 0
	whileReading(t, func(ctx context.Context) {
		if read++; read > 1 {
			return
		}
		a.boxRemoveText(0)
		if a.boxPending != 1 || ctx.Err() == nil {
			t.Errorf("%d still waited for, reading stopped: %v", a.boxPending, ctx.Err())
		}
	})
	a.boxAddFiles([]string{"/tmp/slow.pdf", "/tmp/next.pdf"}, false)
	if boxAdds(a) != "1 [next.pdf]" || a.boxPending != 0 || len(a.boxReads) != 0 || a.box.err != "" {
		t.Errorf("%s, %d waited for, %d read, error %q", boxAdds(a), a.boxPending, len(a.boxReads), a.box.err)
	}
	if text, images, err := a.boxShare.load(t.Context()); text != "File: next.pdf\nreport" || len(images) != 1 || err != nil {
		t.Errorf("the model gets %q, %d pictures, %v", text, len(images), err)
	}
}

// 6.11b: a card closed while a file is read does not hold up the next card,
// and the file is read again there.
func TestBoxClosedWhileReadingKeepsTheFile(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.boxIn(textEditApp)
	read := 0
	whileReading(t, func(ctx context.Context) {
		if read++; read > 1 {
			return
		}
		a.closeBox()
		if a.box.open || a.boxPending != 0 || ctx.Err() == nil {
			t.Errorf("open %v, %d waited for, reading stopped: %v", a.box.open, a.boxPending, ctx.Err())
		}
	})
	a.box.text = "sum it up"
	a.boxAddFiles([]string{"/tmp/report.pdf"}, false)
	a.boxIn(textEditApp)
	if boxAdds(a) != "1 [report.pdf]" || a.box.textSegments[0].Reading || a.box.textSegments[0].Pages != 2 || a.box.text != "sum it up" || read != 2 {
		t.Errorf("reopened: %s, %+v, read %d times", boxAdds(a), a.box.textSegments, read)
	}
	if a.box.imageInfo[0].File != a.box.textSegments[0].ID {
		t.Error("the page is not its file's")
	}
}

// A new tab opened in the same window while a file is read stays empty, and
// the file is read again in its own tab.
func TestBoxNewTabWhileReadingKeepsTheFile(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.prefs.Features.SessionsOn = true
	a.sessions()
	a.slots[0].title = "First tab"
	a.boxIn(textEditApp)
	var back func()
	read := 0
	whileReading(t, func(context.Context) {
		if read++; read == 1 {
			back = a.freshSession()
		}
	})
	a.boxAddFiles([]string{"/tmp/report.pdf"}, false)
	if back == nil || !a.box.open || a.boxPending != 0 || len(a.box.textSegments)+len(a.box.images) != 0 {
		t.Fatalf("new tab: open %v, %d waited for, %s", a.box.open, a.boxPending, boxAdds(a))
	}
	back()
	if boxAdds(a) != "1 [report.pdf]" || a.box.textSegments[0].Reading || read != 2 {
		t.Errorf("its own tab: %s, %+v, read %d times", boxAdds(a), a.box.textSegments, read)
	}
}

// 6.11b: what was added for the next question while an answer is written
// comes back after the card closed: pictures, and a file with its pages.
func TestBoxClosedWhileAnsweringKeepsTheNextInput(t *testing.T) {
	stubBoxPDF(t, "", 3, 3)
	chat := &fakeChat{text: "A long answer, streamed in many small pieces, one after another.", chunkDelay: 60 * time.Millisecond}
	a := newBoxApp(t, boxScript(t), chat)
	a.pump("the answer's first words", func() bool { return a.boxSent() && a.sess.CanStop() })
	a.boxAddFiles(boxTestFiles(t, "a.png", "scan.pdf"), false)
	a.pump("the files", func() bool { return a.boxPending == 0 && len(a.box.images) == 4 })
	a.typeNextInCard("sum it up")
	a.boxCloseCard()
	a.pump("the end", func() bool { return !a.sess.State.Live() })
	a.boxIn(textEditApp)
	if boxAdds(a.app) != "4 [scan.pdf]" || a.box.text != "sum it up" {
		t.Fatalf("reopened: %s, %q", boxAdds(a.app), a.box.text)
	}
	a.pump("the thumbnail", func() bool { return a.box.thumbs[0] != nil })
	for i, info := range a.box.imageInfo {
		if page := info.File == a.box.textSegments[0].ID; page != (i > 0) || (a.box.thumbs[i] == nil) != page {
			t.Errorf("picture %d: %+v, thumbnail %v", i, info, a.box.thumbs[i] != nil)
		}
	}
}

// Send while a file is read ends the recording at once; the request waits for
// the file.
func TestBoxSendWhileReadingStopsTheRecording(t *testing.T) {
	a, tr, server := boxServerApp(t, "")
	startSaying(a, tr, "rewrite/0", helpertest.Apps["com.tinyspeck.slackmacgap"], "sum it up")
	whileReading(t, func(context.Context) {
		a.boxSendNow()
		if a.boxSendQueued || a.sess.State == session.Recording && !a.boxShare.sent {
			t.Error("the microphone waits for the file")
		}
	})
	a.boxAddFiles([]string{"/tmp/report.pdf"}, false)
	a.pump("the answer", func() bool { return a.answer.open && !a.sess.State.Live() })
	if got := sentText(server.requests()[0]); !strings.Contains(got, "File: report.pdf\nreport") || !strings.Contains(got, "sum it up") || !strings.Contains(got, "1 pictures") {
		t.Errorf("sent %s", got)
	}
}

// Files chosen while an answer comes to its end go into the same card.
func TestBoxChoosesFilesAcrossTheAnswersEnd(t *testing.T) {
	chat := &fakeChat{text: "Kurz und gut.", chunkDelay: 60 * time.Millisecond}
	a := newBoxApp(t, boxScript(t), chat)
	a.pump("the answer's first words", func() bool { return a.boxSent() && a.sess.CanStop() })
	files, chosen := boxTestFiles(t, "a.png"), make(chan struct{})
	old := boxDialogOpen
	boxDialogOpen = func(mygo.OpenDialogOptions) ([]string, error) { <-chosen; return files, nil }
	t.Cleanup(func() { boxDialogOpen = old })
	a.boxChooseFile()
	a.pump("the answer", func() bool { return a.answer.open && !a.sess.State.Live() && a.boxAnswered() })
	close(chosen)
	a.pump("the picture", func() bool { return a.boxPending == 0 && len(a.box.images) == 1 })
}

// E3: every file that could not be added is named, those with the same reason
// together; the next files start anew. A copied one says nothing.
func TestBoxNamesEveryFileItCouldNotAdd(t *testing.T) {
	a, tt := recordingBox(t)
	whileReading(t, func(context.Context) {})
	pdf := boxReadPDF
	boxReadPDF = func(ctx context.Context, path string) (string, [][]byte, int, error) {
		if filepath.Base(path) == "locked.pdf" {
			return "", nil, 0, macx.ErrPDFLocked
		}
		return pdf(ctx, path)
	}
	tt.DropFiles(50, 50, boxTestFiles(t, "a.docx", "ok.pdf", "locked.pdf", "b.xlsx", "c.png")...)
	waitFor(t, func() { frames(tt) }, func() bool { return a.boxPending == 0 && len(a.box.images) == 2 })
	fitBox(a, tt)
	want := "This file type is not supported: a.docx, b.xlsx This PDF is protected by a password: locked.pdf"
	if a.box.err != want || !hasExact(tt, want) || boxAdds(a) != "2 [ok.pdf]" {
		t.Errorf("says %q, holds %s", a.box.err, boxAdds(a))
	}
	a.boxAddFiles(boxTestFiles(t, "d.zip"), false)
	if a.box.err != "This file type is not supported: d.zip" {
		t.Errorf("the next files: %q", a.box.err)
	}
	a.boxAddFiles(boxTestFiles(t, "e.md"), false)
	if a.box.err != "" {
		t.Errorf("after a file it takes: %q", a.box.err)
	}
}

// A page that is white all over is not sent.
func TestBoxSkipsBlankPages(t *testing.T) {
	a, _ := recordingBox(t)
	blank := image.NewRGBA(image.Rect(0, 0, 40, 60))
	draw.Draw(blank, blank.Rect, image.White, image.Point{}, draw.Src)
	var page bytes.Buffer
	if err := png.Encode(&page, blank); err != nil {
		t.Fatal(err)
	}
	old := boxReadPDF
	text := "report"
	boxReadPDF = func(context.Context, string) (string, [][]byte, int, error) {
		return text, [][]byte{slices.Clone(page.Bytes())}, 2, nil
	}
	t.Cleanup(func() { boxReadPDF = old })
	a.boxAddFiles([]string{"/tmp/report.pdf"}, false)
	if boxAdds(a) != "0 [report.pdf]" || a.box.err != "" {
		t.Errorf("a blank page went: %s, %q", boxAdds(a), a.box.err)
	}
	text = ""
	a.boxAddFiles([]string{"/tmp/empty.pdf"}, false)
	if boxAdds(a) != "0 [report.pdf]" || a.box.err != "This file has no text: empty.pdf" {
		t.Errorf("an empty file: %s, %q", boxAdds(a), a.box.err)
	}
}

// longScreenshot is a PNG as a phone makes of a whole page, red over blue.
func longScreenshot(t *testing.T, w, h int) []byte {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	draw.Draw(img, img.Rect, image.NewUniform(color.RGBA{B: 255, A: 255}), image.Point{}, draw.Src)
	draw.Draw(img, image.Rect(0, 0, w, h/2), image.NewUniform(color.RGBA{R: 255, A: 255}), image.Point{}, draw.Src)
	var out bytes.Buffer
	if err := png.Encode(&out, img); err != nil {
		t.Fatal(err)
	}
	return out.Bytes()
}

// D1, D2: however a picture comes, its own bytes go to the model, and its
// preview is the whole of it, as wide as the card, with its own size.
func TestBoxPictureKeepsItsSize(t *testing.T) {
	for _, way := range []string{"drop", "choose", "paste", "paste file", "opening"} {
		t.Run(way, func(t *testing.T) {
			a, tt := recordingBox(t)
			data := longScreenshot(t, 700, 2600)
			path := filepath.Join(t.TempDir(), "long.png")
			if err := os.WriteFile(path, data, 0o600); err != nil {
				t.Fatal(err)
			}
			tt.SetClipboardData(transfer.New(transfer.NewItem(transfer.Bytes(transfer.PNG, data))))
			switch way {
			case "drop":
				tt.DropFiles(50, 50, path)
			case "choose":
				stubBoxDialog(t, []string{path})
				a.boxChooseFile()
			case "paste file":
				files, err := transfer.FileData(path)
				if err != nil {
					t.Fatal(err)
				}
				tt.SetClipboardData(files)
				tt.Command("paste")
			case "paste":
				tt.Command("paste")
			case "opening":
				a.box.clip.wanted = true
			}
			waitFor(t, func() { frames(tt) }, func() bool { return a.boxPending == 0 && len(a.box.images) == 1 })
			if !bytes.Equal(a.box.images[0], data) {
				t.Errorf("%d other bytes go to the model", len(a.box.images[0]))
			}
			thumb := a.box.thumbs[0]
			if w, h := thumb.Size(); max(w, h) > 1024 {
				t.Errorf("the thumbnail is %d by %d", w, h)
			}
			fitBox(a, tt)
			label := "Preview " + a.box.imageInfo[0].Source
			click(t, tt, label)
			fitBox(a, tt)
			if w, h := a.boxViewState().Whole.Size(); w != 700 || h != 2600 {
				t.Errorf("the preview has %d by %d", w, h)
			}
			whole := boxFind(t, tt, "Whole picture")
			if !hasExact(tt, "700 × 2600") || whole.W != 472 {
				t.Errorf("the preview is %v wide; texts %q", whole.W, tt.Texts())
			}
			click(t, tt, "Back to input")
			frames(tt)
			if a.box.whole != nil {
				t.Error("the whole picture stays in memory")
			}
		})
	}
}

// What the app cannot read of the clipboard's picture the helper may.
func TestBoxPastedPictureFallsBackToTheHelper(t *testing.T) {
	a, tt := recordingBox(t) // its helper gives a picture 90 by 60
	tt.SetClipboardData(transfer.New(transfer.NewItem(transfer.Bytes("image/heic", []byte("no picture")), transfer.Bytes(transfer.PNG, []byte("nor this")))))
	stubBoxPicture(t, func([]byte) ([]byte, error) { return nil, errors.ErrUnsupported })
	tt.Command("paste")
	waitFor(t, func() { frames(tt) }, func() bool { return a.boxPending == 0 })
	if len(a.box.images) != 1 || a.box.imageInfo[0].Width != 90 || a.box.err != "" {
		t.Errorf("%d pictures, %+v, error %q", len(a.box.images), a.box.imageInfo, a.box.err)
	}
}

// Copied with other files, pictures are read by their own paths, whatever
// comes first, and of every type.
func TestBoxPastesPicturesAmongOtherFiles(t *testing.T) {
	a, tt := recordingBox(t)
	files, err := transfer.FileData(boxTestFiles(t, "report.docx", "a.webp", "b.bmp", "c.gif", "d.tiff")...)
	if err != nil {
		t.Fatal(err)
	}
	tt.SetClipboardData(files)
	tt.Command("paste")
	waitFor(t, func() { frames(tt) }, func() bool { return a.boxPending == 0 && len(a.box.images) == 4 })
	for i, name := range []string{"a.webp", "b.bmp", "c.gif", "d.tiff"} {
		if a.box.imageInfo[i].Source != name {
			t.Errorf("picture %d is %+v", i, a.box.imageInfo[i])
		}
	}
	if a.box.err != "" {
		t.Error(a.box.err)
	}
}

// Without a PDF reader the card offers none, and says a PDF is not taken.
func TestBoxWithoutPDFReaderOffersNone(t *testing.T) {
	old := boxTextFileExtensions
	boxTextFileExtensions = boxTextFiles(false)
	t.Cleanup(func() { boxTextFileExtensions = old })
	a, tt := recordingBox(t)
	options := stubBoxDialog(t, nil)
	a.boxChooseFile()
	if opts := <-options; slices.Contains(opts.Filters[0].Extensions, "pdf") || !slices.Contains(opts.Filters[0].Extensions, "md") {
		t.Errorf("offers %v", opts.Filters)
	}
	tt.DragFiles(100, 100)
	frames(tt)
	if !hasExact(tt, "Pictures and text files, several at once") {
		t.Errorf("while dragging: %q", tt.Texts())
	}
	tt.DropFiles(100, 100, boxTestFiles(t, "report.pdf")...)
	waitFor(t, func() { frames(tt) }, func() bool { return a.boxPending == 0 && a.box.err != "" })
	if a.box.err != "This file type is not supported: report.pdf" || len(a.box.textSegments) != 0 {
		t.Errorf("says %q, holds %s", a.box.err, boxAdds(a))
	}
}

// D3: a long file can be read to its end.
func TestBoxLongFileShowsToItsEnd(t *testing.T) {
	lines := strings.Repeat("one line of a long file\n", 4000)
	text := lines + "the very end"
	if got := boxTextParts(text); strings.Join(got, "\n") != text || len(got) < 2 || slices.ContainsFunc(got, func(s string) bool { return len(s) > boxTextShownChars }) {
		t.Fatalf("%d parts lose text or are too long", len(got))
	}
	if got := boxTextParts(strings.Repeat("长", 9000)); strings.Join(got, "") != strings.Repeat("长", 9000) || !strings.HasPrefix(got[1], "长") {
		t.Error("a text without line ends is cut inside a character")
	}
	a, tt := recordingBox(t)
	addBoxFile(a, text, "long.txt")
	fitBox(a, tt)
	click(t, tt, "Preview long.txt")
	fitBox(a, tt)
	shown := func(end string) bool {
		return slices.ContainsFunc(tt.Texts(), func(s string) bool { return strings.HasSuffix(s, end) && strings.HasPrefix(s, "one line") })
	}
	if shown("the very end") || !has(tt, "one line") {
		t.Fatalf("it does not open at its top")
	}
	for range 40 {
		tt.Scroll(200, 200, 0, 100000)
		frames(tt)
	}
	if !shown("the very end") {
		t.Error("the end does not show")
	}
}

// A copied file the draft holds already does not come a second time.
func TestBoxCopiedFileComesOnceBesideTheDraft(t *testing.T) {
	a, _ := recordingBox(t)
	files := boxTestFiles(t, "a.png", "notes.md")
	a.boxAddFiles(files, false)
	a.boxAddFiles(files, true)
	if boxAdds(a) != "1 [notes.md]" || a.boxPending != 0 {
		t.Errorf("the card holds %s", boxAdds(a))
	}
	a.boxAddFiles(files, false) // the user may
	if boxAdds(a) != "2 [notes.md notes.md]" {
		t.Errorf("added again, the card holds %s", boxAdds(a))
	}
}
