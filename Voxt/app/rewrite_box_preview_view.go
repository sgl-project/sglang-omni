package main

import (
	"cmp"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

// boxClipText keeps the first chars characters of text: laying out one
// unbroken paragraph takes time that grows faster than its length.
func boxClipText(text string, chars int) string {
	count := 0
	for index := range text {
		if count == chars {
			return text[:index] + "…"
		}
		count++
	}
	return text
}

// boxTextParts cuts a long text at its line ends, into parts that are each
// quick to lay out (boxClipText).
func boxTextParts(text string) []string {
	var parts []string
	for len(text) > boxTextShownChars {
		at := strings.LastIndexByte(text[:boxTextShownChars], '\n')
		next := at + 1
		if at < 0 {
			for at = boxTextShownChars; !utf8.RuneStart(text[at]); at-- {
			}
			next = at
		}
		parts, text = append(parts, text[:at]), text[next:]
	}
	return append(parts, text)
}

// boxPreviewing says whether a picture or a file that is still in the card is
// open in place of the input.
func boxPreviewing(state rewriteBoxViewState, local *rewriteBoxLocalUI) bool {
	i := local.previewImage - 1
	return boxFileAt(state, local.previewFile) >= 0 || i >= 0 && i < len(state.Thumbnails) && state.Thumbnails[i] != nil
}

// boxFileAt is the index of the file with this ID, once it is read, else -1.
func boxFileAt(state rewriteBoxViewState, id int) int {
	return slices.IndexFunc(state.TextSegments, func(s boxTextSegment) bool { return id != 0 && s.ID == id && s.File && !s.Reading })
}

// boxPreview is the whole picture, as wide as the card, or a file's text.
func boxPreview(context *ui.Context, state rewriteBoxViewState, local *rewriteBoxLocalUI) {
	var name, size string
	gap := float32(8)
	var body func()
	var list func() ui.Element // a long text, drawn where it is looked at
	if i := boxFileAt(state, local.previewFile); i >= 0 {
		file := state.TextSegments[i]
		name, size = file.Source, boxFileSize(file)
		parts, color := boxTextParts(file.Text), ovCardText(context)
		if file.Text == "" {
			parts[0], color = i18n.T("No text in this file: its pages go to the model as pictures."), tok(context.Theme()).Text3
		}
		part := func(i int) {
			readingFont(ui.Text(context.Key(i), parts[i]).FontSize(layout.CardTextSize).LineHeight(1.6).TextColor(color).Selectable(), state.ReadingFont)
		}
		if len(parts) > 1 {
			list = func() ui.Element { return ui.List(context.Key("box-preview"), &local.previewList, len(parts), part) }
		}
		body = func() { part(0) }
	} else {
		i := local.previewImage - 1
		gap = 6
		info := state.ImageInfo[i]
		bitmap, w, h := cmp.Or(state.Whole, state.Thumbnails[i]), info.Width, info.Height
		name, size = info.Source, i18n.T("%d × %d", w, h)
		body = func() {
			fit := min(float32(w), float32(state.FaceWidth)-2*layout.CardPadX)
			ui.Image(context, bitmap).Width(fit).Height(fit * float32(h) / float32(max(1, w))).Radius(8).Fit(ui.Contain).Shrink(0).Label(i18n.T("Whole picture"))
		}
	}
	local.fit.fixed = boxFaceH
	ui.Column(context).Grow(1).MinHeight(0).Gap(gap).Children(func() {
		ui.Row(context).Shrink(0).Gap(8).AlignItems(ui.Center).Children(func() {
			if cardCapsule(context.Key("close-preview"), i18n.T("Back to input"), true) {
				local.previewImage, local.previewFile = 0, 0
			}
			cardNote(context, name).SingleLine().Ellipsis("…")
			cardHint(context, size).SingleLine().Shrink(0)
		})
		if list != nil {
			list().Grow(1).MinHeight(0)
			return
		}
		ui.Scroll(context.Key("box-preview")).Grow(1).MinHeight(0).TrackScroll(&local.previewScroll).Children(body)
	})
}
