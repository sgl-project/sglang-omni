package main

import (
	"bytes"
	"context"
	"errors"
	"image"
	"image/png"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/transfer"
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
)

func stubBoxDialog(t *testing.T, paths []string) chan mygo.OpenDialogOptions {
	t.Helper()
	old := boxDialogOpen
	options := make(chan mygo.OpenDialogOptions, 1)
	boxDialogOpen = func(opts mygo.OpenDialogOptions) ([]string, error) {
		options <- opts
		return paths, nil
	}
	t.Cleanup(func() { boxDialogOpen = old })
	return options
}

func boxTestPNG(t *testing.T, side int) []byte {
	t.Helper()
	var out bytes.Buffer
	if err := png.Encode(&out, image.NewRGBA(image.Rect(0, 0, side, side))); err != nil {
		t.Fatal(err)
	}
	return out.Bytes()
}

func TestRewriteBoxAddMenuKeyboardAndVoiceOver(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.box = rewriteBox{open: true, shown: true, focusText: true}
	tt := hudTester(a.boxView, boxWinW, boxWinH)
	frames(tt)
	tt.Key(0, ui.KeyTab)
	tt.Key(0, ui.KeyEnter)
	frames(tt)
	if !a.box.ui.addOpen {
		t.Fatal("Tab and Enter did not open Add")
	}
	for _, label := range []string{"Upload pictures or files", "Paste clipboard"} {
		if !slices.Contains(tt.AccessLabels(), label) {
			t.Errorf("menu has no accessible %q control: %q", label, tt.AccessLabels())
		}
	}
	tt.Key(0, ui.KeyEscape)
	frames(tt)
	if a.box.ui.addOpen || !a.box.open {
		t.Fatalf("Escape closed the box instead of only its menu: addOpen %v, open %v", a.box.ui.addOpen, a.box.open)
	}
}

func TestRewriteBoxAddMenuPastesClipboardText(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.box = rewriteBox{open: true, shown: true}
	tt := hudTester(a.boxView, boxWinW, boxWinH)
	text := "first line\nsecond line\nthird line\nfourth line"
	tt.SetClipboardData(transfer.TextData(text))
	click(t, tt, "Add")
	if err := tt.ClickControl("Paste clipboard"); err != nil {
		t.Fatal(err)
	}
	frames(tt)
	if got := a.boxTextContent(); got != text {
		t.Fatalf("clipboard text %q, want %q", got, text)
	}
	if a.box.ui.addOpen || len(a.box.textSegments) != 1 || !a.box.textSegments[0].Pasted {
		t.Fatalf("clipboard did not land as one closed pasted block: %+v", a.box)
	}
}

func TestBoxChooseImagesLandsLikeDrop(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.box = rewriteBox{open: true, shown: true}
	drain := queuePosts(a)
	var files []string
	var want [][]byte
	for _, side := range []int{8, 16, 24, 32, 40} {
		encoded := boxJPEGOf(t, side, side)
		path := filepath.Join(t.TempDir(), "image-"+string(rune('a'+side/8-1))+".jpg")
		if err := os.WriteFile(path, encoded, 0o600); err != nil {
			t.Fatal(err)
		}
		files = append(files, path)
		want = append(want, encoded)
	}
	options := stubBoxDialog(t, files)
	a.boxChooseFile()
	waitFor(t, drain, func() bool { return a.boxPending == 0 && len(a.box.images) == len(want) })
	for index, expected := range want {
		if !bytes.Equal(a.box.images[index], expected) {
			t.Errorf("image %d does not follow selection order", index)
		}
	}
	opts := <-options
	if !opts.Multiple || opts.Directory {
		t.Fatalf("image picker options %+v", opts)
	}
	if got, expected := opts.Filters[0].Extensions, slices.Concat(boxImageFileExtensions, boxTextFileExtensions); !slices.Equal(got, expected) {
		t.Fatalf("image filters %v, want %v", got, expected)
	}
}

func TestBoxChooseTextFileBecomesPastedText(t *testing.T) {
	for _, test := range []struct {
		name     string
		filename string
		text     string
		want     string
	}{
		{name: "long text", filename: "notes.txt", text: "First 中🙂\r\nSecond\r\nThird\r\nFourth", want: "First 中🙂\nSecond\nThird\nFourth"},
		{name: "short markdown", filename: "notes.md", text: "**short**", want: "**short**"},
	} {
		t.Run(test.name, func(t *testing.T) {
			a, _, _ := newTestApp(t)
			a.box = rewriteBox{open: true, shown: true}
			drain := queuePosts(a)
			path := filepath.Join(t.TempDir(), test.filename)
			if err := os.WriteFile(path, []byte(test.text), 0o600); err != nil {
				t.Fatal(err)
			}
			options := stubBoxDialog(t, []string{path})
			a.boxChooseFile()
			waitFor(t, drain, func() bool { return a.boxPending == 0 && a.boxTextContent() == "File: "+test.filename+"\n"+test.want })
			if len(a.box.textSegments) != 1 {
				t.Fatalf("%d text segments, want one file block", len(a.box.textSegments))
			}
			segment := a.box.textSegments[0]
			if !segment.File || !segment.Pasted || segment.Source != test.filename || segment.Text != test.want {
				t.Fatalf("file segment %+v", segment)
			}
			opts := <-options
			if !opts.Multiple || opts.Directory {
				t.Fatalf("document picker options %+v", opts)
			}
			if got, expected := opts.Filters[0].Extensions, slices.Concat(boxImageFileExtensions, boxTextFileExtensions); !slices.Equal(got, expected) {
				t.Fatalf("document filters %v, want %v", got, expected)
			}
		})
	}
}

func TestBoxChooseTextPDFBecomesPastedText(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.box = rewriteBox{open: true, shown: true}
	drain := queuePosts(a)
	path := filepath.Join("testdata", "rewrite-box", "text.pdf")
	old := boxReadPDF
	boxReadPDF = func(_ context.Context, gotPath string) (string, [][]byte, int, error) {
		if gotPath != path {
			t.Fatalf("ReadPDF(%q)", gotPath)
		}
		return "First line\nSecond line\nThird line\nFourth line", nil, 2, nil
	}
	t.Cleanup(func() { boxReadPDF = old })
	stubBoxDialog(t, []string{path})
	a.boxChooseFile()
	want := "File: text.pdf\nFirst line\nSecond line\nThird line\nFourth line"
	waitFor(t, drain, func() bool { return a.boxPending == 0 && a.boxTextContent() == want })
	if len(a.box.images) != 0 || len(a.box.textSegments) != 1 || !a.box.textSegments[0].File {
		t.Fatalf("text PDF landed as images or not as a file block: %+v", a.box)
	}
}

func TestBoxChooseScannedPDFKeepsEveryPage(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.box = rewriteBox{open: true, shown: true}
	existing := boxJPEGOf(t, 8, 8)
	a.boxAttach(existing, "existing.png")
	drain := queuePosts(a)
	path := filepath.Join("testdata", "rewrite-box", "scanned.pdf")
	var pages [][]byte
	var want [][]byte
	for _, side := range []int{16, 24, 32, 40, 48, 56} {
		page := boxTestPNG(t, side)
		pages = append(pages, page)
		want = append(want, page)
	}
	old := boxReadPDF
	boxReadPDF = func(_ context.Context, gotPath string) (string, [][]byte, int, error) {
		if gotPath != path {
			t.Fatalf("ReadPDF(%q)", gotPath)
		}
		return "", pages, 6, nil
	}
	t.Cleanup(func() { boxReadPDF = old })
	stubBoxDialog(t, []string{path})
	a.boxChooseFile()
	waitFor(t, drain, func() bool { return a.boxPending == 0 && len(a.box.images) == 1+len(want) })
	if !bytes.Equal(a.box.images[0], existing) {
		t.Fatal("the PDF displaced the existing image")
	}
	for index, expected := range want {
		if !bytes.Equal(a.box.images[index+1], expected) {
			t.Errorf("PDF page %d landed out of order", index+1)
		}
	}
	if a.box.err != "" || a.box.textSegments[0].Pages != 6 {
		t.Fatalf("error %q, %d pages", a.box.err, a.box.textSegments[0].Pages)
	}
}

func TestRewriteBoxFileNoticeDoesNotHideModelFailure(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.box = rewriteBox{open: true, shown: true, sending: "rewrite-1", err: "This file type is not supported: a.xlsx"}
	a.boxEnded(session.Snapshot{ID: "rewrite-1", State: session.Failed, Problem: &session.Problem{Code: session.ProblemLLM, Err: errors.New("fallback failed")}})
	if a.box.err == "This file type is not supported: a.xlsx" || !strings.Contains(a.box.err, "The language model failed") {
		t.Fatalf("model failure was hidden by the file notice: %q", a.box.err)
	}
}

func TestRewriteBoxAddMenuPastesShortClipboardText(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.box = rewriteBox{open: true, shown: true}
	tt := hudTester(a.boxView, boxWinW, boxWinH)
	tt.SetClipboardData(transfer.TextData("short"))
	click(t, tt, "Add")
	if err := tt.ClickControl("Paste clipboard"); err != nil {
		t.Fatal(err)
	}
	frames(tt)
	if got := a.boxTextContent(); got != "short" {
		t.Fatalf("clipboard text %q, want short", got)
	}
}

func TestRewriteBoxAddMenuPastesLongSingleLineAsBlock(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.box = rewriteBox{open: true, shown: true}
	tt := hudTester(a.boxView, boxWinW, boxWinH)
	text := strings.Repeat("x", 1000)
	tt.SetClipboardData(transfer.TextData(text))
	click(t, tt, "Add")
	if err := tt.ClickControl("Paste clipboard"); err != nil {
		t.Fatal(err)
	}
	frames(tt)
	if got := a.boxTextContent(); got != text {
		t.Fatalf("clipboard text length = %d, want %d", len(got), len(text))
	}
	if !has(tt, "Show all") {
		t.Fatalf("long single-line clipboard text was not collapsed: %q", firstTexts(tt))
	}
}

func TestBoxPasteClearsAnEarlierError(t *testing.T) {
	long := "hello world\nsecond\nthird\nfourth"
	for _, route := range []string{"Add menu", "keyboard"} {
		for _, tc := range []struct{ name, text, want string }{
			{name: "short", text: "hello", want: "keep mehello"},
			{name: "collapsed block", text: long, want: "keep me\n" + long},
		} {
			t.Run(route+"/"+tc.name, func(t *testing.T) {
				a, _, _ := newTestApp(t)
				a.box = rewriteBox{open: true, shown: true, focusText: true}
				tt := hudTester(a.boxView, boxWinW, boxWinH)
				frames(tt)
				tt.Type("keep me")
				paste := func(text string) {
					tt.SetClipboardData(transfer.TextData(text))
					if route == "Add menu" {
						click(t, tt, "Add")
						if err := tt.ClickControl("Paste clipboard"); err != nil {
							t.Fatal(err)
						}
					} else {
						tt.Command("paste")
					}
					frames(tt)
				}
				a.box.err = "This image could not be read."
				paste(tc.text)
				if a.box.err != "" {
					t.Fatalf("successful paste kept the old error %q", a.box.err)
				}
				if got := a.boxTextContent(); got != tc.want {
					t.Fatalf("request text %q, want %q", got, tc.want)
				}
			})
		}
	}
}

func TestRewriteBoxAddMenuPastesAtTheCaret(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.box = rewriteBox{open: true, shown: true, focusText: true}
	tt := hudTester(a.boxView, boxWinW, boxWinH)
	frames(tt)
	tt.Type("hello world")
	frames(tt)
	for range 6 {
		tt.Key(0, ui.KeyLeft)
	}
	frames(tt)
	long := "one\ntwo\nthree\nfour"
	tt.SetClipboardData(transfer.TextData(long))
	click(t, tt, "Add")
	if err := tt.ClickControl("Paste clipboard"); err != nil {
		t.Fatal(err)
	}
	frames(tt)
	if got, want := a.boxTextContent(), "hello\n"+long+"\n world"; got != want {
		t.Fatalf("clipboard text %q, want %q", got, want)
	}
	tt.Type("X")
	frames(tt)
	if got, want := a.boxTextContent(), "hello\n"+long+"\nX world"; got != want {
		t.Fatalf("text after typing past the collapsed block %q, want %q", got, want)
	}
}

func TestRewriteBoxAddMenuReplacesSelectedText(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.box = rewriteBox{open: true, shown: true, focusText: true}
	tt := hudTester(a.boxView, boxWinW, boxWinH)
	frames(tt)
	tt.Type("abc")
	tt.Key(ui.Cmd, ui.KeyA)
	frames(tt)
	tt.SetClipboardData(transfer.TextData("short"))
	click(t, tt, "Add")
	if err := tt.ClickControl("Paste clipboard"); err != nil {
		t.Fatal(err)
	}
	frames(tt)
	if got := a.boxTextContent(); got != "short" {
		t.Fatalf("clipboard replacement %q, want short", got)
	}
}

func TestBoxPasteClipboardTextAtEarlierSegment(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.box = rewriteBox{open: true, shown: true, text: "before "}
	first := "one\ntwo\nthree\nfour"
	if !a.boxPasteText(first) {
		t.Fatal("the fixture paste did not collapse")
	}
	second := "five\nsix\nseven\neight"
	a.boxPasteClipboardTextAt(second, 0, 0, 0)
	if got, want := a.boxTextContent(), second+"\nbefore \n"+first; got != want {
		t.Fatalf("earlier-segment paste %q, want %q", got, want)
	}
	if a.box.ui.pasteCaret != 0 {
		t.Fatalf("caret after a collapsed earlier-segment paste is %d, want 0 in the suffix", a.box.ui.pasteCaret)
	}
}

func TestRewriteBoxAddMenuPasteFollowsEditorAfterBlockRemoval(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.box = rewriteBox{open: true, shown: true, text: "before "}
	first := "one\ntwo\nthree\nfour"
	second := "five\nsix\nseven\neight"
	if !a.boxPasteText(first) || !a.boxPasteTextAt(0, second, 0, 0) {
		t.Fatal("the fixture pastes did not collapse")
	}
	a.box.ui.editorID = a.box.textSegments[2].ID
	a.box.ui.editorStart, a.box.ui.editorEnd = 0, 0
	a.box.ui.editorActive = true
	a.boxRemoveText(1)
	index, start, end := boxClipboardEditor(a.boxViewState(), &a.box.ui)
	a.boxPasteClipboardTextAt("X", index, start, end)
	if got, want := a.boxTextContent(), "Xbefore \n"+first; got != want {
		t.Fatalf("paste after removing an earlier block %q, want %q", got, want)
	}
}

func TestRewriteBoxAddMenuActivatesItemWithKeyboard(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.box = rewriteBox{open: true, shown: true, focusText: true}
	tt := hudTester(a.boxView, boxWinW, boxWinH)
	tt.SetClipboardData(transfer.TextData("short"))
	frames(tt)
	tt.Key(0, ui.KeyTab)
	tt.Key(0, ui.KeyEnter)
	for range 2 {
		tt.Key(0, ui.KeyTab)
	}
	tt.Key(0, ui.KeyEnter)
	frames(tt)
	if got := a.boxTextContent(); got != "short" {
		t.Fatalf("keyboard clipboard paste %q, want short", got)
	}
}

func TestBoxChooseTextFileKeepsExistingTextOrder(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.box = rewriteBox{open: true, shown: true, text: "before\n"}
	drain := queuePosts(a)
	path := filepath.Join(t.TempDir(), "notes.txt")
	if err := os.WriteFile(path, []byte("file body"), 0o600); err != nil {
		t.Fatal(err)
	}
	stubBoxDialog(t, []string{path})
	a.boxChooseFile()
	waitFor(t, drain, func() bool { return a.boxPending == 0 && a.boxTextContent() == "File: notes.txt\nfile body\nbefore\n" })
	if len(a.box.textSegments) != 1 || a.box.text != "before\n" {
		t.Fatalf("the file moved the typed text: %q, %+v", a.box.text, a.box.textSegments)
	}
}

func TestRewriteBoxAddStaysReachableAfterFileBlocks(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.box = rewriteBox{open: true, shown: true, err: "This file type is not supported: a.xlsx"}
	for range 3 {
		addBoxFile(a, "first\nsecond\nthird\nfourth", "notes.txt")
	}
	tt := hudTester(a.boxView, boxWinW, boxWinH)
	frames(tt)
	for _, text := range []string{a.box.err} {
		bounds, ok := tt.Find(text)
		if !ok || bounds.Y < 0 || bounds.Y+bounds.H > boxWinH {
			t.Fatalf("%q is clipped: bounds %+v, present %v", text, bounds, ok)
		}
	}
	if err := tt.ClickControl("Add"); err != nil {
		t.Fatalf("Add is not reachable after three file blocks: %v (controls %q)", err, tt.AccessLabels())
	}
	frames(tt)
	if !a.box.ui.addOpen {
		t.Fatal("Add did not open after three file blocks")
	}
}

func TestBoxReadInputFileSeparatesFiles(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.box = rewriteBox{open: true, shown: true}
	drain := queuePosts(a)
	for _, name := range []string{"first.txt", "second.txt"} {
		path := filepath.Join(t.TempDir(), name)
		if err := os.WriteFile(path, []byte(strings.TrimSuffix(name, ".txt")), 0o600); err != nil {
			t.Fatal(err)
		}
		a.boxAddFiles([]string{path}, false)
		waitFor(t, drain, func() bool { return a.boxPending == 0 })
	}
	if got, want := a.boxTextContent(), "File: first.txt\nfirst\nFile: second.txt\nsecond"; got != want {
		t.Fatalf("file blocks fused in the request: %q, want %q", got, want)
	}
}

func TestBoxReadInputFileSuccessClearsError(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.box = rewriteBox{open: true, shown: true}
	drain := queuePosts(a)
	unsupported := filepath.Join(t.TempDir(), "notes.docx")
	if err := os.WriteFile(unsupported, []byte("not a supported input"), 0o600); err != nil {
		t.Fatal(err)
	}
	a.boxAddFiles([]string{unsupported}, false)
	waitFor(t, drain, func() bool { return a.boxPending == 0 && a.box.err != "" })
	path := filepath.Join(t.TempDir(), "notes.txt")
	if err := os.WriteFile(path, []byte("good file"), 0o600); err != nil {
		t.Fatal(err)
	}
	a.boxAddFiles([]string{path}, false)
	waitFor(t, drain, func() bool { return a.boxPending == 0 })
	if a.box.err != "" {
		t.Fatalf("a successful import kept the earlier error %q", a.box.err)
	}
	if _, _, err := a.boxShare.load(context.Background()); err != nil {
		t.Fatalf("the session kept the earlier import error: %v", err)
	}
}

func TestBoxAddFileTextSeparatesExistingText(t *testing.T) {
	for _, test := range []struct {
		name   string
		pasted bool
	}{{"typed", false}, {"pasted", true}} {
		t.Run(test.name, func(t *testing.T) {
			a, _, _ := newTestApp(t)
			a.box = rewriteBox{open: true, shown: true}
			want := "File: notes.txt\nfile body\nbefore"
			if test.pasted {
				long := "before\nsecond\nthird\nfourth"
				if !a.boxPasteText(long) {
					t.Fatal("the fixture paste did not collapse")
				}
				want = long + "\nFile: notes.txt\nfile body"
			} else {
				a.box.text = "before"
			}
			addBoxFile(a, "file body", "notes.txt")
			if got := a.boxTextContent(); got != want {
				t.Fatalf("existing text fused with the file: %q, want %q", got, want)
			}
		})
	}
}

func TestBoxConvertedLandingKeepsBatchErrorAfterLaterSuccess(t *testing.T) {
	for _, badLandsFirst := range []bool{true, false} {
		a, _, _ := newTestApp(t)
		a.box = rewriteBox{open: true, shown: true, err: "an earlier failure"}
		gen := a.boxGen
		bad := a.boxReserve()
		good := a.boxReserve()
		a.boxSend()
		if !a.boxSendQueued {
			t.Fatal("Enter during the conversion did not queue the send")
		}
		if badLandsFirst {
			a.boxConvertedLanding(gen, bad, boxLanding{errText: "bad.png could not be read"})
			a.boxConvertedLanding(gen, good, boxLanding{picture: testBoxPicture(boxJPEGOf(t, 4, 4), "good.jpg")})
		} else {
			a.boxConvertedLanding(gen, good, boxLanding{picture: testBoxPicture(boxJPEGOf(t, 4, 4), "good.jpg")})
			a.boxConvertedLanding(gen, bad, boxLanding{errText: "bad.png could not be read"})
		}
		if a.box.err != "bad.png could not be read" || len(a.box.images) != 1 {
			t.Fatalf("bad first %v: error %q, %d images; want the batch error and the good image", badLandsFirst, a.box.err, len(a.box.images))
		}
		if _, _, err := a.boxShare.load(context.Background()); err == nil {
			t.Fatalf("bad first %v: the session lost the batch error", badLandsFirst)
		}
		if a.boxSendQueued || a.box.sending != "" {
			t.Fatalf("bad first %v: the batch error did not hold the send for confirmation", badLandsFirst)
		}
	}
}

func TestBoxAddFileTextSeparatesAfterEmptyTypedSuffix(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.box = rewriteBox{open: true, shown: true, text: "first"}
	if !a.boxPasteText("one\ntwo\nthree\nfour") {
		t.Fatal("the first fixture paste did not collapse")
	}
	if !a.boxPasteTextAt(0, "five\nsix\nseven\neight", 0, 5) {
		t.Fatal("the second fixture paste did not collapse")
	}
	a.boxRemoveText(3)
	addBoxFile(a, "file body", "notes.txt")
	if got, want := a.boxTextContent(), "five\nsix\nseven\neight\nFile: notes.txt\nfile body"; got != want {
		t.Fatalf("an empty typed suffix fused the file: %q, want %q", got, want)
	}
}

// The card has no size limit of its own: the model's service says what it
// does not take.
func TestBoxTakesFilesOfAnySize(t *testing.T) {
	for _, tc := range []struct {
		extension string
		size      int64
	}{{".txt", 1<<20 + 1}, {".pdf", 32<<20 + 1}} {
		t.Run(tc.extension, func(t *testing.T) {
			a, _, _ := newTestApp(t)
			a.box = rewriteBox{open: true, shown: true}
			drain := queuePosts(a)
			path := filepath.Join(t.TempDir(), "huge"+tc.extension)
			if err := os.WriteFile(path, nil, 0o600); err != nil {
				t.Fatal(err)
			}
			if err := os.Truncate(path, tc.size); err != nil {
				t.Fatal(err)
			}
			old := boxReadPDF
			boxReadPDF = func(context.Context, string) (string, [][]byte, int, error) {
				return strings.Repeat("x", 1<<20+1), nil, 1, nil
			}
			t.Cleanup(func() { boxReadPDF = old })
			a.boxAddFiles([]string{path}, false)
			waitFor(t, drain, func() bool { return a.boxPending == 0 })
			if a.box.err != "" || len(a.box.textSegments) != 1 || len(a.box.textSegments[0].Text) != 1<<20+1 {
				t.Fatalf("error %q, %d files", a.box.err, len(a.box.textSegments))
			}
		})
	}
}

func TestBoxChooseThinTextPDFKeepsTextAndPages(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.box = rewriteBox{open: true, shown: true}
	drain := queuePosts(a)
	path := filepath.Join("testdata", "rewrite-box", "thin-text.pdf")
	pages := [][]byte{boxTestPNG(t, 16), boxTestPNG(t, 24)}
	old := boxReadPDF
	boxReadPDF = func(_ context.Context, gotPath string) (string, [][]byte, int, error) {
		if gotPath != path {
			t.Fatalf("ReadPDF(%q)", gotPath)
		}
		return "1\n2", pages, 2, nil
	}
	t.Cleanup(func() { boxReadPDF = old })
	a.boxAddFiles([]string{path}, false)
	waitFor(t, drain, func() bool { return a.boxPending == 0 })
	if got, want := a.boxTextContent(), "File: thin-text.pdf\n1\n2"; got != want {
		t.Fatalf("thin text %q, want %q", got, want)
	}
	if len(a.box.images) != 2 {
		t.Fatalf("a thin text layer lost the scanned pages: %d images", len(a.box.images))
	}
}

func TestBoxReadInputPDFAcceptsLargeContainerWithSmallText(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.box = rewriteBox{open: true, shown: true}
	drain := queuePosts(a)
	path := filepath.Join(t.TempDir(), "pages.pdf")
	if err := os.WriteFile(path, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Truncate(path, (1<<20)+1); err != nil {
		t.Fatal(err)
	}
	old := boxReadPDF
	boxReadPDF = func(context.Context, string) (string, [][]byte, int, error) {
		return "short text", nil, 20, nil
	}
	t.Cleanup(func() { boxReadPDF = old })
	a.boxAddFiles([]string{path}, false)
	waitFor(t, drain, func() bool { return a.boxPending == 0 })
	if a.box.err != "" {
		t.Fatalf("a large PDF container with small text was rejected: %q", a.box.err)
	}
	if got, want := a.boxTextContent(), "File: pages.pdf\nshort text"; got != want {
		t.Fatalf("PDF text %q, want %q", got, want)
	}
}

func TestBoxTextContentKeepsFilesOnTheirOwnLines(t *testing.T) {
	for _, test := range []struct {
		name  string
		files []string
		after string
		want  string
	}{
		{name: "two files without newline", files: []string{"first", "second"}, want: "File: notes.txt\nfirst\nFile: notes.txt\nsecond"},
		{name: "file already ends with newline", files: []string{"first\n", "second\n"}, want: "File: notes.txt\nfirst\nFile: notes.txt\nsecond\n"},
		{name: "typed text after a file", files: []string{"body"}, after: "after", want: "File: notes.txt\nbody\nafter"},
	} {
		t.Run(test.name, func(t *testing.T) {
			a, _, _ := newTestApp(t)
			a.box = rewriteBox{open: true, shown: true}
			for _, text := range test.files {
				addBoxFile(a, text, "notes.txt")
			}
			a.box.text = test.after
			if got := a.boxTextContent(); got != test.want {
				t.Fatalf("content %q, want %q", got, test.want)
			}
		})
	}
}

func TestBoxReadInputFileClearsAnEarlierFailure(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.box = rewriteBox{open: true, shown: true}
	drain := queuePosts(a)
	dir := t.TempDir()
	bad, good := filepath.Join(dir, "notes.docx"), filepath.Join(dir, "notes.txt")
	for _, path := range []string{bad, good} {
		if err := os.WriteFile(path, []byte("body"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	a.boxAddFiles([]string{bad}, false)
	waitFor(t, drain, func() bool { return a.boxPending == 0 && a.box.err != "" })
	a.boxAddFiles([]string{good}, false)
	waitFor(t, drain, func() bool { return a.boxPending == 0 && len(a.box.textSegments) == 1 })
	if a.box.err != "" {
		t.Fatalf("error %q stayed after a file landed", a.box.err)
	}
}
