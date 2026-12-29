package main

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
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

func boxFullImagePreview(context *ui.Context, state rewriteBoxViewState, local *rewriteBoxLocalUI) bool {
	index := local.previewImage - 1
	if index < 0 || index >= len(state.Thumbnails) {
		return false
	}
	bitmap := state.Thumbnails[index]
	if bitmap == nil {
		return false
	}
	info := boxImageInfo{Source: i18n.T("Image")}
	info.Width, info.Height = bitmap.Size()
	if index < len(state.ImageInfo) {
		info = state.ImageInfo[index]
	}
	ui.Column(context).Grow(1).Gap(6).Children(func() {
		ui.Row(context).Shrink(0).Gap(8).AlignItems(ui.Center).Children(func() {
			if cardCapsule(context.Key("close-image-preview"), i18n.T("Back to input"), true) {
				local.previewImage = 0
			}
			cardNote(context, info.Source).SingleLine().Ellipsis("…")
			cardHint(context, i18n.T("%d × %d", info.Width, info.Height)).SingleLine()
		})
		ui.ScrollBoth(context.Key("box-original-image")).Grow(1).TrackScroll(&local.previewScroll).Children(func() {
			ui.Image(context, bitmap).Width(float32(info.Width)).Height(float32(info.Height)).Fit(ui.Contain)
		})
	})
	return true
}
