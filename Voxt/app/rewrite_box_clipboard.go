package main

// What was copied before the Rewrite shortcut goes into the card by itself.

import (
	"bytes"
	"slices"
	"strings"
	"time"

	"github.com/egoist/mygo/transfer"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/imgconv"
)

type boxClip struct {
	wanted bool   // the card has just opened and has not looked yet
	image  []byte // the picture it took
}

// boxSecretFormats mark a copied password (nspasteboard.org; Windows).
var boxSecretFormats = []string{"org.nspasteboard.ConcealedType", "org.nspasteboard.TransientType", "ExcludeClipboardContentFromMonitorProcessing"}

// boxTakeClipboard puts the clipboard's text or picture into the card that
// has just opened, as a block with a cross to take it out. Text that is
// selected too, or in the draft that came back, comes once, and a copied password never goes in. The user did
// not ask for this paste, so one that does not work says nothing.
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
		if boxCopiedImageFile(svc) {
			a.boxTakeCopiedImage()
		}
	case has(transfer.Text):
		text := svc.ReadClipboard()
		if strings.TrimSpace(text) == "" || boxTextTooLarge(text) || strings.TrimSpace(text) == strings.TrimSpace(a.boxSelection()) || strings.Contains(a.boxTextContent(), strings.TrimSpace(text)) {
			return
		}
		block := a.newBoxTextSegment(text, i18n.T("Clipboard"), true)
		block.Copied = true
		a.box.textSegments = slices.Insert(a.box.textSegments, 0, block)
		a.box.textSegmentsDirty = true
		a.boxSync()
	case slices.ContainsFunc(boxClipboardImages, has):
		a.boxTakeCopiedImage()
	}
}

func (a *app) boxTakeCopiedImage() {
	if a.boxImageCount()+a.boxPending >= boxMaxImages {
		return
	}
	gen, seq := a.boxGen, a.boxReserve()
	helperCall(a, proto.MethodClipboardImage, proto.ClipboardImageParams{}, 3*time.Second, func(res proto.ClipboardImageResult, err error) {
		if err != nil || res.TooLarge || len(res.JPEG) > imgconv.MaxFileBytes {
			res.JPEG = nil
		}
		if slices.ContainsFunc(a.box.images, func(jpeg []byte) bool { return bytes.Equal(jpeg, res.JPEG) }) {
			res.JPEG = nil // the draft that came back has it
		}
		if gen == a.boxGen {
			a.box.clip.image = res.JPEG
		}
		a.boxConverted(gen, seq, res.JPEG, "", i18n.T("Clipboard"))
	})
}
