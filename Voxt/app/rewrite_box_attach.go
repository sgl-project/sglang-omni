package main

// Pictures pasted into or dropped on the Ask card.

import (
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/egoist/mygo/transfer"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/imgconv"
)

// boxClipboardImages are the clipboard's picture formats the helper reads
// (clipboard.image: PNG, JPEG, HEIC, TIFF, WebP; MyGo lists TIFF as PNG).
var boxClipboardImages = []transfer.Format{transfer.PNG, "image/jpeg", "image/heic", "image/webp"}

// boxImageFileExtensions are the copied files the helper turns into a
// picture (an image type ImageIO decodes).
var boxImageFileExtensions = []string{".png", ".jpg", ".jpeg", ".heic", ".heif", ".tif", ".tiff", ".gif", ".webp", ".bmp"}

// boxCopiedImageFile says whether the clipboard's first copied file is a
// picture: the helper reads only that one.
func boxCopiedImageFile(svc uiServices) bool {
	paths, err := svc.ReadClipboardData(transfer.FileList).Files()
	return err == nil && len(paths) > 0 && slices.Contains(boxImageFileExtensions, strings.ToLower(filepath.Ext(paths[0])))
}

// boxPaste is ⌘V in the box: a picture on the clipboard goes into the
// box. An image file copied in Finder is the picture although Finder
// also puts its name there as text (the helper reads the file, HEIC
// too); any other text wins, as with the copied-image setting (a copied
// spreadsheet range or styled text brings a picture of itself along).
// Text pastes as ever. It reports whether the key was taken.
func (a *app) boxPaste(svc uiServices) bool {
	formats := svc.ClipboardFormats()
	has := func(f transfer.Format) bool { return slices.Contains(formats, f) }
	switch {
	case has(transfer.FileList):
		if !boxCopiedImageFile(svc) {
			return false // another file: its name pastes
		}
	case has(transfer.Text), !slices.ContainsFunc(boxClipboardImages, has):
		return false
	}
	switch {
	case a.boxImageBlocked():
		return true
	case len(a.box.images)+a.boxPending >= boxMaxImages:
		a.box.limit = true
		a.boxSync()
		return true
	default:
		gen := a.boxGen
		seq := a.boxReserve()
		helperCall(a, proto.MethodClipboardImage, proto.ClipboardImageParams{}, 3*time.Second, func(res proto.ClipboardImageResult, err error) {
			errText := ""
			switch {
			case err != nil:
				res.JPEG, errText = nil, i18n.T("This image could not be read.")
			case res.TooLarge || len(res.JPEG) > imgconv.MaxFileBytes:
				res.JPEG, errText = nil, i18n.T("This image is too large.")
			case len(res.JPEG) == 0:
				errText = i18n.T("This image could not be read.")
			}
			a.boxConverted(gen, seq, res.JPEG, errText, i18n.T("Clipboard"))
		})
		return true
	}
}

// The sent turn owns the thumbnails until the reply finishes.
func (a *app) boxImageBlocked() bool {
	if !a.boxSent() && !(a.box.typedFollowUp && a.boxSessionID() != "") {
		return false
	}
	a.box.err = i18n.T("Wait for the reply to finish before adding an image.")
	a.boxSync()
	return true
}

// boxDrop takes picture files dropped on the box.
func (a *app) boxDrop(files []string) {
	if !a.box.open || len(files) == 0 || a.boxImageBlocked() {
		return
	}
	remaining := max(0, boxMaxImages-len(a.box.images)-a.boxPending)
	rejected := len(files) > remaining
	files = files[:min(len(files), remaining)]
	if len(files) == 0 {
		if rejected {
			a.box.limit = true
			a.boxSync()
		}
		return
	}
	gen := a.boxGen
	seqs := make([]int, len(files))
	for i := range files {
		seqs[i] = a.boxReserve()
	}
	a.async(func() {
		for i, f := range files {
			jpeg, err := imgconv.JPEGFile(f)
			seq := seqs[i]
			a.post(func() {
				errText := ""
				if err != nil {
					errText, jpeg = i18n.T("This image could not be read; paste it (%s) instead.", i18n.Keys("⌘V")), nil
				}
				a.boxConverted(gen, seq, jpeg, errText, filepath.Base(f))
			})
		}
		if rejected {
			a.post(func() {
				if gen == a.boxGen {
					a.box.limit = true
					a.boxSync()
				}
			})
		}
	})
}
