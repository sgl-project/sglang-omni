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

// wpsSelection reads a Word-model selection. A selection that ends with its
// paragraph's mark gives it up, there and in the document, so that the text
// put over it keeps the paragraph break (a table cell's mark too).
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
	kept, dropped := trimParagraphMark(text)
	if kept == "" {
		return selectionProbe{available: true}, nil
	}
	if dropped > 0 {
		if err := selection.setIntegerProperty("End", int32(end)-int32(dropped)); err != nil {
			return selectionProbe{}, err
		}
	}
	return selectionProbe{available: true, hasSelection: true, text: normalizeWordText(kept)}, nil
}

// trimParagraphMark is text without the paragraph or cell mark it ends
// with, and how many characters that took off.
func trimParagraphMark(text string) (string, int) {
	for _, mark := range []string{wordCellMark, wordParagraphMark} {
		if trimmed, found := strings.CutSuffix(text, mark); found {
			return trimmed, len([]rune(mark))
		}
	}
	return text, 0
}

// normalizeWordText writes the Word model's paragraph marks and manual
// line breaks as the newlines the rest of Voxt reads.
func normalizeWordText(text string) string {
	text = strings.ReplaceAll(text, "\r\a", "\n")
	text = strings.ReplaceAll(text, "\r", "\n")
	return strings.ReplaceAll(text, "\v", "\n")
}
