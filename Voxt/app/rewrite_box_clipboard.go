package main

// What was copied before the Rewrite shortcut goes into the card by itself.

import (
	"slices"
	"strings"

	"github.com/egoist/mygo/transfer"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

type boxClip struct {
	wanted bool // the card has just opened and has not looked yet
}

// boxSecretFormats mark a copied password (nspasteboard.org; Windows).
var boxSecretFormats = []string{"org.nspasteboard.ConcealedType", "org.nspasteboard.TransientType", "ExcludeClipboardContentFromMonitorProcessing"}

// boxTakeClipboard puts the clipboard's text, picture or files into the card
// that has just opened, each with a cross to take it out. Text that is
// selected too, or in the draft that came back, comes once, and a copied
// password never goes in. The user did not ask for this paste, so one that
// does not work says nothing.
func (a *app) boxTakeClipboard(svc uiServices) {
	if !a.box.open || !a.box.clip.wanted {
		return
	}
	a.box.clip.wanted = false
	formats := svc.ClipboardFormats()
	has := func(f transfer.Format) bool { return slices.Contains(formats, f) }
	if slices.ContainsFunc(formats, func(f transfer.Format) bool {
		return slices.ContainsFunc(boxSecretFormats, func(name string) bool { return strings.EqualFold(name, string(f)) })
	}) {
		return
	}
	switch {
	case has(transfer.FileList):
		a.boxAddFiles(boxCopiedFiles(svc), true)
	case has(transfer.Text):
		text := svc.ReadClipboard()
		if strings.TrimSpace(text) == "" || strings.TrimSpace(text) == strings.TrimSpace(a.boxSelection()) || strings.Contains(a.boxTextContent(), strings.TrimSpace(text)) {
			return
		}
		block := a.newBoxTextSegment(text, i18n.T("Clipboard"), true)
		block.Copied = true
		a.boxInsertSegment(block)
		a.boxSync()
	case slices.ContainsFunc(boxClipboardImages, has):
		a.boxPastePicture(svc, true)
	}
}
