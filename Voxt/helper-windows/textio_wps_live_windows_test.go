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
	"unsafe"

	"golang.org/x/sys/windows"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

const (
	liveParagraphs = "First paragraph stays.\r请在周五之前把季度报告发给我，谢谢。\rThe last paragraph stays too.\r"
	liveCell       = "单元格文字"
	liveFrontWait  = 60 * time.Second
)

// TestWPSWriterSelectionLive reads and replaces selections in a real WPS
// Writer, by hand (docs/development.md, VOXTNEW_WPS_LIVE): run it from a
// shell while nobody types. It opens a new document in Writer, starting
// Writer if it is not running, with three paragraphs and a table, and waits
// for that document's window to be in front. It closes the document without
// saving, and quits a Writer it started once no document is left.
//
// It reads a caret, a drag and a whole paragraph, the paragraph several
// times as Rewrite's card does: reading leaves the selection as it is. A
// paste over the paragraph keeps its paragraph break. A selected table cell
// reads without its mark, and a paste over it replaces all its text and
// keeps the table's cells.
func TestWPSWriterSelectionLive(t *testing.T) {
	if os.Getenv("VOXTNEW_WPS_LIVE") == "" {
		t.Skip("VOXTNEW_WPS_LIVE is unset: needs WPS Writer and the front window")
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := windows.CoInitializeEx(0, windows.COINIT_APARTMENTTHREADED); err != nil {
		t.Fatal(err)
	}
	defer windows.CoUninitialize()
	application, document, table := liveWriterDocument(t)
	server := &helperServer{shutdown: make(chan struct{})}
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
	paste := func(text string) {
		var pasteErr error
		thread.call(func(automation *comObject) {
			_, pasteErr = server.paste(automation, proto.PasteParams{Text: text})
		})
		if pasteErr != nil {
			t.Fatal(pasteErr)
		}
	}
	selection := liveChild(t, application, "Selection")
	defer selection.release()
	paragraph, err := paragraphRange(document, 2)
	if err != nil {
		t.Fatal(err)
	}
	start, end := liveInteger(t, paragraph, "Start"), liveInteger(t, paragraph, "End")
	paragraph.release()
	before := liveText(document)
	sentence := strings.Split(liveParagraphs, "\r")[1]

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

	// The whole paragraph, mark included, as a triple click selects it,
	// read as Rewrite's card reads it while it is open.
	liveSetRange(t, selection, start, end)
	for count := 1; count <= 3; count++ {
		if result := read(); result.Text != sentence || result.Via != proto.ViaAXRange {
			t.Fatalf("paragraph, read %d: %+v, want %q via %s", count, result, sentence, proto.ViaAXRange)
		}
		if got := liveInteger(t, selection, "End"); got != end {
			t.Fatalf("paragraph, read %d: the selection ends at %d, want %d: reading moved it", count, got, end)
		}
	}

	t.Logf("paragraph: read 3 times as %q, the selection still [%d, %d)", sentence, start, end)

	// The translation goes over the sentence and keeps the paragraph break.
	const translation = "Please send me the quarterly report before Friday, thanks."
	paste(translation)
	want := strings.Replace(before, sentence+"\r", translation+"\r", 1)
	if after := liveWaitText(server, document, want); after != want {
		t.Fatalf("document after the paste:\n%q\nwant\n%q", after, want)
	}
	t.Log("paragraph: the paste replaced the sentence and kept its paragraph break")
	liveUndo(t, server, document, before)

	// A whole table cell: its text without the mark, and a paste over it
	// that replaces all of it, the last letter too.
	cell := liveCellObject(t, table, 1, 1)
	defer cell.release()
	liveInvoke(t, cell, "Select", dispatchMethod)
	selected := [2]int64{liveInteger(t, selection, "Start"), liveInteger(t, selection, "End")}
	if result := read(); result.Text != liveCell || result.Via != proto.ViaAXRange {
		t.Fatalf("cell: %+v, want %q via %s", result, liveCell, proto.ViaAXRange)
	}
	if got := [2]int64{liveInteger(t, selection, "Start"), liveInteger(t, selection, "End")}; got != selected {
		t.Fatalf("cell: the selection is %v after the read, want %v", got, selected)
	}
	t.Logf("cell: read as %q, the selection still %v", liveCell, selected)
	const replacement = "替换文字"
	paste(replacement)
	want = strings.Replace(before, liveCell+"\r\a", replacement+"\r\a", 1)
	if after := liveWaitText(server, document, want); after != want {
		t.Fatalf("document after the paste over the cell:\n%q\nwant\n%q", after, want)
	}
	if cells := liveTableCells(t, table); cells != 4 {
		t.Fatalf("the table has %d cells after the paste, want 4", cells)
	}
	t.Log("cell: the paste replaced all its text, the last letter too, and the table kept its 4 cells")
	liveUndo(t, server, document, before)
}

// liveWriterDocument opens the test's document in front and closes it when
// the test ends.
func liveWriterDocument(t *testing.T) (application, document, table *comObject) {
	t.Helper()
	application, started := liveWriter(t)
	t.Cleanup(func() {
		application.release()
		liveCloseTestDocuments(t, started)
	})
	documents := liveChild(t, application, "Documents")
	document = liveObject(t, documents, "Add", dispatchMethod)
	documents.release()
	t.Cleanup(document.release)
	content := liveChild(t, document, "Content")
	liveSetText(t, content, liveParagraphs)
	end := liveInteger(t, content, "End")
	content.release()
	at := liveObject(t, document, "Range", dispatchMethod, int32Variant(int32(end-1)), int32Variant(int32(end-1)))
	tables := liveChild(t, document, "Tables")
	table = liveObject(t, tables, "Add", dispatchMethod, variant{kind: variantDispatch, data: unsafe.Pointer(at)}, int32Variant(2), int32Variant(2))
	tables.release()
	at.release()
	t.Cleanup(table.release)
	cell := liveCellObject(t, table, 1, 1)
	cellRange := liveChild(t, cell, "Range")
	liveSetText(t, cellRange, liveCell)
	cellRange.release()
	cell.release()
	if started {
		liveInvoke(t, application, "Visible", dispatchPropertyPut, boolVariant(true))
	}
	liveInvoke(t, document, "Activate", dispatchMethod)
	waiter := &helperServer{shutdown: make(chan struct{})}
	for waited := time.Duration(0); wpsWindowInFront(application, 0) != nil; waited += 100 * time.Millisecond {
		if waited == 0 {
			t.Log("put the new WPS Writer document in front")
		}
		if waited > liveFrontWait {
			t.Fatalf("the WPS Writer document was not in front within %s", liveFrontWait)
		}
		waiter.waitPaste(100 * time.Millisecond)
	}
	return application, document, table
}

// liveCloseTestDocuments closes, without saving, every document that was
// never saved and starts with the test's text, this run's or one a failed
// run left, and quits a Writer the test started once nothing is left. It
// asks Writer again: an activated document moves into a process of its own,
// and the objects the test held before stop answering.
func liveCloseTestDocuments(t *testing.T, quit bool) {
	t.Helper()
	application, err := runningObject(wpsWriterProgID)
	if err != nil {
		t.Errorf("the test's documents stay open: %v", err)
		return
	}
	defer application.release()
	documents := liveChild(t, application, "Documents")
	defer documents.release()
	for number := int32(liveInteger(t, documents, "Count")); number >= 1; number-- {
		document := liveObject(t, documents, "Item", dispatchMethod, int32Variant(number))
		path, _ := document.stringProperty("Path")
		if path == "" && strings.HasPrefix(liveText(document), liveParagraphs) {
			liveInvoke(t, document, "Close", dispatchMethod, int32Variant(0))
		}
		document.release()
	}
	if quit && liveInteger(t, documents, "Count") == 0 {
		liveInvoke(t, application, "Quit", dispatchMethod)
	}
}

// liveWriter is the running Writer, or a new one, and whether it is new.
func liveWriter(t *testing.T) (*comObject, bool) {
	t.Helper()
	if application, err := runningObject(wpsWriterProgID); err == nil {
		return application, false
	}
	name, err := windows.UTF16PtrFromString(wpsWriterProgID)
	if err != nil {
		t.Fatal(err)
	}
	var class windows.GUID
	if result, _, _ := procCLSIDFromProgID.Call(uintptr(unsafe.Pointer(name)), uintptr(unsafe.Pointer(&class))); int32(result) < 0 {
		t.Fatalf("WPS Writer is not installed: %v", hresultError("CLSIDFromProgID", result))
	}
	var application *comObject
	result, _, _ := procCoCreateInstance.Call(uintptr(unsafe.Pointer(&class)), 0, windows.CLSCTX_LOCAL_SERVER, uintptr(unsafe.Pointer(&interfaceDispatch)), uintptr(unsafe.Pointer(&application)))
	if int32(result) < 0 || application == nil {
		t.Fatalf("WPS Writer did not start: %v", hresultError("CoCreateInstance", result))
	}
	return application, true
}

func liveWaitText(server *helperServer, document *comObject, want string) string {
	// WPS takes the paste on its own thread: wait for it, as long as a
	// person would, before the text is compared.
	var after string
	for waited := time.Duration(0); waited < 3*time.Second && after != want; waited += 50 * time.Millisecond {
		server.waitPaste(50 * time.Millisecond)
		after = liveText(document)
	}
	return after
}

func liveUndo(t *testing.T, server *helperServer, document *comObject, want string) {
	t.Helper()
	liveInvoke(t, document, "Undo", dispatchMethod)
	if after := liveWaitText(server, document, want); after != want {
		t.Fatalf("document after the undo:\n%q\nwant\n%q", after, want)
	}
}

func liveTableCells(t *testing.T, table *comObject) int64 {
	t.Helper()
	tableRange := liveChild(t, table, "Range")
	defer tableRange.release()
	cells := liveChild(t, tableRange, "Cells")
	defer cells.release()
	return liveInteger(t, cells, "Count")
}

func liveCellObject(t *testing.T, table *comObject, row, column int32) *comObject {
	t.Helper()
	return liveObject(t, table, "Cell", dispatchMethod, int32Variant(row), int32Variant(column))
}

func liveSetText(t *testing.T, object *comObject, text string) {
	t.Helper()
	value := bstrVariant(t, text)
	defer value.clear()
	liveInvoke(t, object, "Text", dispatchPropertyPut, value)
}

func bstrVariant(t *testing.T, text string) variant {
	t.Helper()
	characters, err := windows.UTF16PtrFromString(text)
	if err != nil {
		t.Fatal(err)
	}
	bstr, _, _ := procSysAllocString.Call(uintptr(unsafe.Pointer(characters)))
	if bstr == 0 {
		t.Fatal("SysAllocString failed")
	}
	value := variant{kind: variantBSTR}
	*(*uintptr)(unsafe.Pointer(&value.data)) = bstr
	return value
}

func boolVariant(on bool) variant {
	value := variant{kind: variantBool}
	if on {
		*(*uint16)(unsafe.Pointer(&value.data)) = 0xffff
	}
	return value
}

func liveInvoke(t *testing.T, object *comObject, name string, flags uint16, arguments ...variant) {
	t.Helper()
	value, err := object.invoke(name, flags, arguments...)
	value.clear()
	if err != nil {
		t.Fatal(err)
	}
}

func liveObject(t *testing.T, object *comObject, name string, flags uint16, arguments ...variant) *comObject {
	t.Helper()
	value, err := object.invoke(name, flags, arguments...)
	if err != nil {
		t.Fatal(err)
	}
	if value.kind != variantDispatch || value.data == nil {
		value.clear()
		t.Fatalf("%s is not an object (VARIANT type %d)", name, value.kind)
	}
	return (*comObject)(value.data)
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
	liveInvoke(t, selection, "SetRange", dispatchMethod, int32Variant(int32(start)), int32Variant(int32(end)))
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
