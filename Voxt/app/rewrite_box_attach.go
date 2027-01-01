package main

// Pictures and files copied, then pasted into the Ask card.

import (
	"context"
	"encoding/json"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/egoist/mygo/transfer"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/macx"
)

// boxClipboardImages are the clipboard's picture formats, those the model
// takes as they are first; MyGo lists TIFF and bitmaps as PNG.
var boxClipboardImages = []transfer.Format{"image/jpeg", "image/heic", "image/webp", transfer.PNG}

// The files the card takes, by their extensions.
var (
	boxImageFileExtensions = []string{"png", "jpg", "jpeg", "gif", "heic", "heif", "webp", "tif", "tiff", "bmp"}
	boxTextFileExtensions  = boxTextFiles(macx.ReadsPDF)
)

func boxTextFiles(pdf bool) []string {
	if pdf {
		return []string{"pdf", "txt", "md"}
	}
	return []string{"txt", "md"}
}

func boxFileExtension(path string) string {
	return strings.ToLower(strings.TrimPrefix(filepath.Ext(path), "."))
}

func boxIsPicture(path string) bool {
	return slices.Contains(boxImageFileExtensions, boxFileExtension(path))
}

// boxCopiedFiles are the files on the clipboard that the card takes.
func boxCopiedFiles(svc uiServices) []string {
	paths, _ := svc.ReadClipboardData(transfer.FileList).Files() // none when it cannot be read
	return slices.DeleteFunc(paths, func(path string) bool {
		return !boxIsPicture(path) && !slices.Contains(boxTextFileExtensions, boxFileExtension(path))
	})
}

// boxPaste is ⌘V in the box: pictures and files on the clipboard go into
// the box. Files copied in Finder are the files although Finder also puts
// their names there as text; any other text wins, as with the copied-image
// setting (a copied spreadsheet range or styled text brings a picture of
// itself along). Text pastes as ever. It reports whether the key was taken.
func (a *app) boxPaste(svc uiServices) bool {
	formats := svc.ClipboardFormats()
	has := func(f transfer.Format) bool { return slices.Contains(formats, f) }
	switch {
	case has(transfer.FileList):
		paths := boxCopiedFiles(svc)
		a.boxAddFiles(paths, false)
		return len(paths) > 0 // else only files it cannot take: their names paste
	case has(transfer.Text), !slices.ContainsFunc(boxClipboardImages, has):
		return false
	}
	a.boxPastePicture(svc, false)
	return true
}

// boxPastePicture takes the clipboard's picture; copied: as the card opens.
func (a *app) boxPastePicture(svc uiServices, copied bool) {
	in := boxInput{Source: i18n.T("Clipboard"), Copied: copied, helper: a.boxHelperPicture}
	formats := svc.ClipboardFormats()
	for _, format := range boxClipboardImages {
		if !slices.Contains(formats, format) {
			continue
		}
		// One by one: a format that cannot be read fails all that are asked for.
		if data, err := svc.ReadClipboardData(format).Read(format); err == nil && len(data) > 0 {
			in.Data = data
			break
		}
	}
	if len(in.Data) == 0 {
		in.Data = boxReadPasteboard()
	}
	a.boxTake([]boxInput{in})
}

// boxHelperPicture reads the clipboard's picture through the helper, for what
// the app cannot read itself, on Windows also one over MyGo's 64 MB. The
// helper makes it as small as its answer has to be.
func (a *app) boxHelperPicture(ctx context.Context) ([]byte, error) {
	ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	var picture proto.ClipboardImageResult
	raw, err := a.host.sup.Call(ctx, "", proto.MethodClipboardImage, proto.ClipboardImageParams{MaxSide: boxAnySide}, nil)
	if err == nil {
		err = json.Unmarshal(raw, &picture)
	}
	return picture.JPEG, err
}

const boxAnySide = 1 << 20 // no smaller than the helper needs
