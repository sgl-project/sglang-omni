//go:build windows

package main

import (
	"fmt"
	"path/filepath"
	"strings"

	"golang.org/x/sys/windows"
)

// WPS Writer draws its document itself: UI Automation finds only a group
// there, with no text pattern (#6048). Writer's own automation server, the
// Word object model under another name, reads the selection instead, but
// only for the window in front and only when it is Writer's.
const (
	wpsWriterProgID     = "KWPS.Application"
	wpsWriterImage      = "wps.exe"
	wordSelectionNone   = 0
	wordSelectionCaret  = 1
	wordParagraphMark   = "\r"
	wordCellMark        = "\r\a"
	wordCellEnd         = "\a"
	gaRoot              = 2
	wpsSelectionMaxText = maxFieldTextUnits
)

var procGetAncestor = user32.NewProc("GetAncestor")

// wpsWriterProcess says whether processID runs WPS Writer.
func wpsWriterProcess(processID int) bool {
	path := processExecutablePath(uint32(processID))
	return path != "" && strings.EqualFold(filepath.Base(path), wpsWriterImage)
}

// readWPSProbe reads the selection of the WPS Writer document in front,
// whose process is processID, with the window that has the focus.
func readWPSProbe(processID int, focusWindow uintptr) (selectionProbe, string) {
	if processID == 0 || !wpsWriterProcess(processID) {
		return selectionProbe{}, ""
	}
	application, err := runningObject(wpsWriterProgID)
	if err != nil {
		return selectionProbe{}, "wps=unavailable"
	}
	defer application.release()
	if err := wpsWindowInFront(application, focusWindow); err != nil {
		return selectionProbe{}, "wps=" + err.Error()
	}
	selection, err := application.child("Selection")
	if err != nil {
		return selectionProbe{}, "wps=no-selection"
	}
	defer selection.release()
	probe, err := wpsSelection(selection)
	if err != nil {
		return selectionProbe{}, "wps=unreadable"
	}
	return probe, "wps=selection"
}

// wpsWindowInFront refuses a Writer whose active window is not in the
// window in front: another WPS window, or Writer behind a spreadsheet tab
// of the same window. Writer draws a document in a process of its own,
// inside the frame of another, so the windows are compared, not the
// processes.
func wpsWindowInFront(application *comObject, focusWindow uintptr) error {
	window, err := application.child("ActiveWindow")
	if err != nil {
		return fmt.Errorf("no-window")
	}
	defer window.release()
	handle, err := window.integerProperty("Hwnd")
	if err != nil || handle == 0 {
		return fmt.Errorf("no-hwnd")
	}
	if !wpsWriterWindow(uintptr(handle)) {
		return fmt.Errorf("other-app")
	}
	front, _, _ := procGetForegroundWindow.Call()
	activeRoot := rootWindow(uintptr(handle))
	if front == 0 || activeRoot != rootWindow(front) {
		return fmt.Errorf("not-in-front")
	}
	if focusWindow != 0 && rootWindow(focusWindow) != activeRoot {
		return fmt.Errorf("not-focused")
	}
	return nil
}

// wpsWriterWindow says whether window belongs to a WPS process.
func wpsWriterWindow(window uintptr) bool {
	var owner uint32
	if _, err := windows.GetWindowThreadProcessId(windows.HWND(window), &owner); err != nil || owner == 0 {
		return false
	}
	return wpsWriterProcess(int(owner))
}

func rootWindow(window uintptr) uintptr {
	root, _, _ := procGetAncestor.Call(window, gaRoot)
	if root == 0 {
		return window
	}
	return root
}

// wpsSelection reads a Word-model selection and leaves it as it is:
// Rewrite's card reads it again every 0.4 s while it is open, so a read that
// moved it would shorten it a little each time. The text leaves out the
// paragraph or cell mark the selection ends with; the paste takes the mark
// out of the selection itself (wpsKeepParagraphMark).
func wpsSelection(selection *comObject) (selectionProbe, error) {
	kind, err := selection.integerProperty("Type")
	if err != nil {
		return selectionProbe{}, err
	}
	if kind == wordSelectionNone || kind == wordSelectionCaret {
		return selectionProbe{available: true}, nil
	}
	start, err := selection.integerProperty("Start")
	if err != nil {
		return selectionProbe{}, err
	}
	end, err := selection.integerProperty("End")
	if err != nil {
		return selectionProbe{}, err
	}
	if end <= start {
		return selectionProbe{available: true}, nil
	}
	if end-start > wpsSelectionMaxText {
		// Too long to read whole; the caller does not copy it either.
		return selectionProbe{available: true, hasSelection: true}, nil
	}
	text, err := selection.stringProperty("Text")
	if err != nil {
		return selectionProbe{}, err
	}
	kept := trimParagraphMark(text)
	if kept == "" {
		return selectionProbe{available: true}, nil
	}
	return selectionProbe{available: true, hasSelection: true, text: normalizeWordText(kept)}, nil
}

// trimParagraphMark is text without the paragraph or cell mark it ends
// with. WPS writes a selected cell's mark as "\r", Word as "\r\a".
func trimParagraphMark(text string) string {
	for _, mark := range []string{wordCellMark, wordParagraphMark, wordCellEnd} {
		if trimmed, found := strings.CutSuffix(text, mark); found {
			return trimmed
		}
	}
	return text
}

// wpsKeepParagraphMark takes the paragraph or cell mark that ends the
// selection of the WPS Writer document in front out of the selection, just
// before a paste goes over it, so that the text put there keeps the
// paragraph break and the table its cell.
func wpsKeepParagraphMark(processID int, focusWindow uintptr) error {
	if processID == 0 || !wpsWriterProcess(processID) {
		return nil
	}
	application, err := runningObject(wpsWriterProgID)
	if err != nil {
		return err
	}
	defer application.release()
	if err := wpsWindowInFront(application, focusWindow); err != nil {
		return err
	}
	selection, err := application.child("Selection")
	if err != nil {
		return err
	}
	defer selection.release()
	return dropParagraphMark(selection)
}

// dropParagraphMark ends selection before its last character when that
// character is a paragraph or cell mark. The positions come from the
// document: a cell's mark is one position however its text reads, so
// counting the text's characters would take the cell's last letter too.
func dropParagraphMark(selection *comObject) error {
	kind, err := selection.integerProperty("Type")
	if err != nil || kind == wordSelectionNone || kind == wordSelectionCaret {
		return err
	}
	start, err := selection.integerProperty("Start")
	if err != nil {
		return err
	}
	characters, err := selection.child("Characters")
	if err != nil {
		return err
	}
	defer characters.release()
	last, err := characters.child("Last")
	if err != nil {
		return err
	}
	defer last.release()
	mark, err := last.stringProperty("Text")
	if err != nil {
		return err
	}
	markStart, err := last.integerProperty("Start")
	if err != nil {
		return err
	}
	end, ok := endBeforeMark(start, markStart, mark)
	if !ok {
		return nil
	}
	return selection.setIntegerProperty("End", int32(end))
}

// endBeforeMark is where a selection from start ends without its last
// character, at markStart, when that character is a paragraph or cell mark,
// and false when it is not one or is all the selection holds.
func endBeforeMark(start, markStart int64, mark string) (int64, bool) {
	if trimParagraphMark(mark) != "" || mark == "" || markStart <= start {
		return 0, false
	}
	return markStart, true
}

// normalizeWordText writes the Word model's paragraph marks and manual
// line breaks as the newlines the rest of Voxt reads.
func normalizeWordText(text string) string {
	text = strings.ReplaceAll(text, "\r\a", "\n")
	text = strings.ReplaceAll(text, "\r", "\n")
	return strings.ReplaceAll(text, "\v", "\n")
}
