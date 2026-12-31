package main

import (
	"slices"
	"unicode/utf8"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

var boxDialogOpen = mygo.Dialog.Open

// boxChooseFile opens the system picker off the UI thread and returns to the
// same card before changing its content.
func (a *app) boxChooseFile() {
	if !a.box.open {
		return
	}
	slot, last := a.slot, a.box.last // the card: its answer may end while the user chooses
	options := mygo.OpenDialogOptions{Parent: a.win, Title: i18n.T("Upload pictures or files"), Multiple: true,
		Filters: []mygo.FileFilter{{Name: i18n.T("Pictures and files"), Extensions: slices.Concat(boxImageFileExtensions, boxTextFileExtensions)}}}
	if native, ok := a.box.win.(*mygo.Window); ok {
		options.Parent = native
	}
	go func() {
		files, err := boxDialogOpen(options)
		a.post(func() {
			if !a.box.open || a.slot != slot || a.box.last != last {
				return
			}
			if err != nil {
				a.box.err = i18n.T("Could not choose files: %v", err)
				a.boxSync()
				return
			}
			a.boxAddFiles(files, false)
		})
	}()
}

// boxPasteClipboard completes the text half of Paste clipboard after
// boxPaste has declined image and Finder clipboard formats.
func (a *app) boxPasteClipboard(services uiServices, index, start, end int) {
	a.boxPasteClipboardTextAt(services.ReadClipboard(), index, start, end)
}

func (a *app) boxPasteClipboardTextAt(text string, index, start, end int) {
	if !a.box.open || text == "" || index < -1 || index >= len(a.box.textSegments) {
		return
	}
	if index >= 0 && a.box.textSegments[index].Pasted {
		return
	}
	editor := a.box.text
	focusID := -1
	if index >= 0 {
		editor = a.box.textSegments[index].Text
		focusID = a.box.textSegments[index].ID
	}
	runes := []rune(editor)
	start, end = max(0, min(start, len(runes))), max(0, min(end, len(runes)))
	if start > end {
		start, end = end, start
	}
	collapsed := a.boxPasteTextAt(index, text, start, end)
	if collapsed && index >= 0 {
		focusID = a.box.textSegments[index+2].ID
	}
	if !collapsed {
		inserted := string(runes[:start]) + text + string(runes[end:])
		if index == -1 {
			a.box.text = inserted
		} else {
			a.boxSegmentChanged(index, inserted)
		}
		a.boxSync()
	}
	caret := start + utf8.RuneCountInString(text)
	if collapsed {
		caret = 0
	}
	a.box.ui.pasteFocusID = focusID
	a.box.ui.pasteCaret = caret
}
