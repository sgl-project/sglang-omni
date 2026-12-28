//go:build windows

package main

import (
	"fmt"
	"os"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"golang.org/x/sys/windows"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

// TestWPSWriterSelectionLive reads and replaces a selection in a real WPS
// Writer, by hand: open a document of at least three paragraphs in Writer,
// leave its window in front, then run the test from a shell that does not
// take the front (docs/development.md, VOXTNEW_WPS_LIVE). It selects the
// third paragraph, reads it as Translate does, pastes over it, checks the
// other paragraphs, and undoes the paste.
func TestWPSWriterSelectionLive(t *testing.T) {
	if os.Getenv("VOXTNEW_WPS_LIVE") == "" {
		t.Skip("VOXTNEW_WPS_LIVE is unset: needs WPS Writer in front")
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := windows.CoInitializeEx(0, windows.COINIT_APARTMENTTHREADED); err != nil {
		t.Fatal(err)
	}
	defer windows.CoUninitialize()
	application, err := runningObject(wpsWriterProgID)
	if err != nil {
		t.Fatalf("WPS Writer is not running: %v", err)
	}
	defer application.release()
	document := liveChild(t, application, "ActiveDocument")
	defer document.release()
	server := &helperServer{shutdown: make(chan struct{})}
	// Writer answers some calls with nothing while it is busy, as after an
	// earlier run's paste and undo.
	before, err := paragraphTexts(document)
	for waited := time.Duration(0); err != nil && waited < 3*time.Second; waited += 50 * time.Millisecond {
		server.waitPaste(50 * time.Millisecond)
		before, err = paragraphTexts(document)
	}
	if err != nil {
		t.Fatal(err)
	}
	if len(before) < 3 {
		t.Fatalf("the document has %d paragraphs, want at least 3", len(before))
	}
	thread, err := startAutomationThread()
	if err != nil {
		t.Fatal(err)
	}
	defer thread.close()
	read := func() proto.SelectionResult {
		var result proto.SelectionResult
		thread.call(func(automation *comObject) {
			result = server.selection(automation, proto.SelectionParams{AllowCopy: true})
		})
		return result
	}
	selection := liveChild(t, application, "Selection")
	defer selection.release()
	paragraph, err := paragraphRange(document, 3)
	if err != nil {
		t.Fatal(err)
	}
	start, end := liveInteger(t, paragraph, "Start"), liveInteger(t, paragraph, "End")
	paragraph.release()
	sentence := strings.TrimSuffix(before[2], "\r")

	// A caret: nothing selected, and no Ctrl+C either.
	liveSetRange(t, selection, start, start)
	if result := read(); result.Text != "" || result.Via != proto.ViaNone || slices.ContainsFunc(result.Steps, isCopyStep) {
		t.Fatalf("caret: %+v, want no text and no copy", result)
	}

	// The sentence without its paragraph mark, as a drag selects it.
	liveSetRange(t, selection, start, end-1)
	if result := read(); result.Text != sentence || result.Via != proto.ViaAXRange || !slices.Contains(result.Steps, "wps=selection") {
		t.Fatalf("drag: %+v, want %q via %s", result, sentence, proto.ViaAXRange)
	}

	// The whole paragraph, mark included, as a triple click selects it:
	// the read leaves the mark out of the selection too.
	liveSetRange(t, selection, start, end)
	result := read()
	if result.Text != sentence || result.Via != proto.ViaAXRange {
		t.Fatalf("paragraph: %+v, want %q via %s", result, sentence, proto.ViaAXRange)
	}
	if got := liveInteger(t, selection, "End"); got != end-1 {
		t.Fatalf("selection ends at %d after the read, want %d (before the paragraph mark)", got, end-1)
	}

	// The translation goes over the sentence only.
	const translation = "Please send me the quarterly report before Friday, thanks."
	wantBefore := strings.Join(before, "")
	want := strings.Replace(wantBefore, sentence+"\r", translation+"\r", 1)
	var pasteErr error
	thread.call(func(automation *comObject) {
		_, pasteErr = server.paste(automation, proto.PasteParams{Text: translation})
	})
	if pasteErr != nil {
		t.Fatal(pasteErr)
	}
	// WPS takes the paste on its own thread: wait for it, as long as a
	// person would, before the text is compared.
	var after string
	for waited := time.Duration(0); waited < 3*time.Second && after != want; waited += 50 * time.Millisecond {
		server.waitPaste(50 * time.Millisecond)
		after = liveText(document)
	}
	if after != "" && after != wantBefore {
		defer func() {
			if value, err := document.invoke("Undo", dispatchMethod); err == nil {
				value.clear()
			}
		}()
	}
	if after != want {
		t.Fatalf("document after the paste:\n%q\nwant\n%q", after, want)
	}
}

func isCopyStep(step string) bool { return strings.HasPrefix(step, "copy:") }

func liveChild(t *testing.T, object *comObject, name string) *comObject {
	t.Helper()
	child, err := object.child(name)
	if err != nil {
		t.Fatal(err)
	}
	return child
}

func liveInteger(t *testing.T, object *comObject, name string) int64 {
	t.Helper()
	number, err := object.integerProperty(name)
	if err != nil {
		t.Fatal(err)
	}
	return number
}

func liveSetRange(t *testing.T, selection *comObject, start, end int64) {
	t.Helper()
	value, err := selection.invoke("SetRange", dispatchMethod, int32Variant(int32(start)), int32Variant(int32(end)))
	value.clear()
	if err != nil {
		t.Fatal(err)
	}
}

func paragraphRange(document *comObject, number int32) (*comObject, error) {
	paragraphs, err := document.child("Paragraphs")
	if err != nil {
		return nil, err
	}
	defer paragraphs.release()
	value, err := paragraphs.invoke("Item", dispatchMethod, int32Variant(number))
	if err != nil {
		return nil, err
	}
	if value.kind != variantDispatch || value.data == nil {
		value.clear()
		return nil, fmt.Errorf("Paragraphs.Item(%d) is not an object", number)
	}
	paragraph := (*comObject)(value.data)
	defer paragraph.release()
	return paragraph.child("Range")
}

func paragraphTexts(document *comObject) ([]string, error) {
	paragraphs, err := document.child("Paragraphs")
	if err != nil {
		return nil, err
	}
	count, err := paragraphs.integerProperty("Count")
	paragraphs.release()
	if err != nil {
		return nil, err
	}
	texts := make([]string, 0, count)
	for number := int32(1); number <= int32(count); number++ {
		paragraph, err := paragraphRange(document, number)
		if err != nil {
			return nil, err
		}
		text, err := paragraph.stringProperty("Text")
		paragraph.release()
		if err != nil {
			return nil, err
		}
		texts = append(texts, text)
	}
	return texts, nil
}

// liveText is the document's whole text, "" while Writer cannot answer.
func liveText(document *comObject) string {
	content, err := document.child("Content")
	if err != nil {
		return ""
	}
	defer content.release()
	text, _ := content.stringProperty("Text") // "" while busy: the caller reads again
	return text
}
