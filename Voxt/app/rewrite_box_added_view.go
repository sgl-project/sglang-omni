package main

// The pictures and files in the Ask card: the thumbnails and cards inside the
// field's box, those from the clipboard above it, and the drop overlay.

import (
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

// A thumbnail is boxThumb high and as wide as its picture's proportions ask,
// between the other two.
const (
	boxThumb     = 72
	boxThumbMinW = 48
	boxThumbMaxW = 128
)

// boxAddedMax is how high the pictures and files get before they scroll: two
// rows, and the third's top says there is more. boxAddedRest is what the rest
// of a card needs, whose height the user set.
const (
	boxAddedMax  = 196
	boxAddedRest = 264
)

// boxAddedItem is a picture or a file of the card.
type boxAddedItem struct {
	image  int             // the picture's index
	file   *boxTextSegment // nil for a picture
	remove func()
}

// boxAddedItems are the pictures, then the files, that the clipboard brought
// as the card opened (copied) or that the user added.
func boxAddedItems(state rewriteBoxViewState, actions rewriteBoxActions, copied bool) []boxAddedItem {
	var items []boxAddedItem
	for index, info := range state.ImageInfo {
		automatic := index >= state.ManualImages
		if info.File != 0 || (info.Copied || automatic) != copied {
			continue // a page is in its file's card
		}
		remove := func() { actions.remove(index) }
		if automatic {
			remove = actions.removeAutoImage
		}
		items = append(items, boxAddedItem{image: index, remove: remove})
	}
	for index, segment := range state.TextSegments {
		if segment.File && segment.Copied == copied {
			items = append(items, boxAddedItem{file: &segment, remove: func() { actions.removeText(index) }})
		}
	}
	return items
}

func boxHasAdded(state rewriteBoxViewState) bool {
	return len(boxAddedItems(state, rewriteBoxActions{}, false))+len(boxAddedItems(state, rewriteBoxActions{}, true)) > 0
}

// boxAdded draws the pictures and files: inside the field's box, or above it
// with where they are from (copied).
func boxAdded(c *ui.Context, state rewriteBoxViewState, actions rewriteBoxActions, local *rewriteBoxLocalUI, copied bool) {
	items := boxAddedItems(state, actions, copied)
	if len(items) == 0 {
		return
	}
	most := float32(boxAddedMax)
	if state.Sized {
		most = max(float32(state.FaceHeight)-boxAddedRest, boxAddedMax/2)
	}
	if len(boxAddedItems(state, actions, !copied)) > 0 {
		most /= 2
	}
	key, scroll, cut := "box-added", &local.addedScroll, &local.fit.cut[0]
	if copied {
		key, scroll, cut = "box-copied", &local.copiedScroll, &local.fit.cut[3]
	}
	list := ui.Scroll(c.Key(key)).KeepFocus().Shrink(boxGivesFirst).MaxHeight(most).TrackScroll(scroll)
	if copied && items[len(items)-1].file == nil {
		list.Margin(-4, 0, 0, 0) // the crosses' room is in the gap above
	}
	boxScroll(list, tok(c.Theme()), scroll, boxThumb/2, most, cut).Children(func() {
		row := ui.Row(c).Shrink(0).Wrap().Gap(10).AlignItems(ui.Center)
		if copied {
			row.Padding(4, boxBarRoom, 0, 0)
		} else {
			row.Padding(12, boxBarRoom, 2, 10)
		}
		row.Children(func() {
			for i, item := range items {
				if !copied {
					boxAddedView(c, state, local, item)
					continue
				}
				// One row: a picture and its note wrap together.
				ui.Row(c.Key("copied-" + strconv.Itoa(i))).Shrink(0).Gap(10).AlignItems(ui.Center).Children(func() {
					boxAddedView(c, state, local, item)
					note, hint := i18n.T("Picture from the clipboard"), i18n.T("Click to see it whole")
					beside := ui.Column(c).Gap(4)
					if item.file != nil {
						note, hint = i18n.T("File from the clipboard"), i18n.T("Click to read it")
						beside.Margin(0, 0, 0, 2)
					}
					beside.Children(func() {
						cardNote(c, note).SingleLine()
						cardHint(c, hint).SingleLine()
					})
				})
			}
		})
	})
}

// boxAddedView is a picture or a file of the card. A click opens it at its top.
func boxAddedView(c *ui.Context, state rewriteBoxViewState, local *rewriteBoxLocalUI, item boxAddedItem) {
	open := func(image, file int) {
		local.previewImage, local.previewFile = image, file
		local.previewScroll, local.previewList = ui.ScrollState{}, ui.ListState{}
	}
	if item.file != nil {
		boxFileCard(c, *item.file, item.remove, func() { open(0, item.file.ID) })
		return
	}
	boxThumbView(c.Key(item.image), state.Thumbnails[item.image], state.ImageInfo[item.image], item.remove, func() { open(item.image+1, 0) })
}

// boxCross is the cross on the corner of a picture or file, out past it.
func boxCross(c *ui.Context, label string, out float32, remove func()) {
	if ui.ButtonBase(c.Key("rm")).Absolute().Top(-out).Right(-out).Size(16, 16).Radius(8).Center().
		Background(ui.RGBA(0, 0, 0, 0.85)).Border(1, ui.RGBA(255, 255, 255, 0.24)).Label(label).Tooltip(label).
		Children(func() {
			ui.Icon(c, icons.Close.Linear).Size(9, 9).TextColor(ui.RGBA(255, 255, 255, 0.94))
		}).Clicked() {
		remove()
	}
}

// boxThumbView is one picture's thumbnail, with a full-size preview
// (which names its source and pixel size) on click and a remove
// button over the corner.
func boxThumbView(c *ui.Context, bitmap *ui.Bitmap, info boxImageInfo, remove func(), preview func()) {
	width := float32(boxThumb)
	if info.Height > 0 {
		width = min(max(boxThumb*float32(info.Width)/float32(info.Height), boxThumbMinW), boxThumbMaxW)
	}
	ui.Box(c).Width(width).Height(boxThumb).Margin(0, 12, 0, 0).Shrink(0).Children(func() {
		label := i18n.T("Preview %s", info.Source)
		if ui.ButtonBase(c.Key("preview")).Width(width).Height(boxThumb).Radius(6).Label(label).Tooltip(label).Children(func() {
			if bitmap != nil {
				ui.Image(c, bitmap).Width(width).Height(boxThumb).Fit(ui.Cover).Radius(6)
			} else {
				ui.Box(c).Width(width).Height(boxThumb).Radius(6).Background(ovInk(c, 0.1))
			}
		}).Clicked() {
			preview()
		}
		boxCross(c, i18n.T("Remove this image"), 4, remove)
	})
}

// boxFileSize is how much a file holds: a PDF's pages, a text's characters.
func boxFileSize(file boxTextSegment) string {
	if file.Pages > 0 {
		return i18n.N(file.Pages, "%d page", "%d pages", file.Pages)
	}
	return i18n.T("%s characters", strconv.Itoa(file.Chars))
}

// boxFileCard is a file as it lies in the card. A click opens what was read.
func boxFileCard(c *ui.Context, file boxTextSegment, remove, preview func()) {
	k, label := tok(c.Theme()), i18n.T("Preview %s", file.Source)
	ui.Box(c.Key("file-" + strconv.Itoa(file.ID))).Width(boxFileCardW).Height(boxThumb).Shrink(0).Children(func() {
		if ui.ButtonBase(c.Key("preview")).Width(boxFileCardW).Height(boxThumb).Radius(8).Background(k.Pop).Border(hairline, k.PopLine).Padding(0, 10, 0, 10).Label(label).Tooltip(label).
			Children(func() { boxFileFace(c, file) }).Clicked() && !file.Reading {
			preview()
		}
		boxCross(c, i18n.T("Remove this file"), 4-hairline, remove)
	})
}

const boxFileCardW = 206

// boxFileFace is a file's kind, its name and its length.
func boxFileFace(c *ui.Context, file boxTextSegment) {
	k := tok(c.Theme())
	kind, tint := strings.ToUpper(strings.TrimPrefix(filepath.Ext(file.Source), ".")), ui.RGBA(70, 98, 140, 1)
	switch kind {
	case "PDF":
		tint = ui.RGBA(196, 62, 52, 1)
	case "MD":
		tint = ui.RGBA(88, 88, 96, 1)
	}
	note := i18n.T("%s, %s", kind, boxFileSize(file))
	if file.Reading {
		note = i18n.T("Reading…")
	}
	ui.Row(c).Grow(1).MinWidth(0).Gap(10).AlignItems(ui.Center).Children(func() {
		ui.Box(c).Size(36, 44).Radius(5).Shrink(0).Center().Background(tint).Children(func() {
			ui.Text(c, kind).FontSize(11).FontWeight(700).TextColor(ui.RGBA(255, 255, 255, 1))
		})
		ui.Column(c).Grow(1).MinWidth(0).Gap(3).Children(func() {
			ui.Text(c, file.Source).FontSize(13).TextColor(k.Text).SingleLine().Ellipsis("…")
			ui.Text(c, note).FontSize(11).TextColor(k.Text3).SingleLine()
		})
	})
}

// boxDropOverlay covers the field while files are dragged over the window.
func boxDropOverlay(c *ui.Context) {
	k, takes := tok(c.Theme()), i18n.T("Pictures, PDF and text files, several at once")
	if !slices.Contains(boxTextFileExtensions, "pdf") {
		takes = i18n.T("Pictures and text files, several at once")
	}
	ui.Column(c.Key("box-drop")).Absolute().Left(0).Right(0).Top(0).Bottom(0).Radius(vRadiusGroup).Background(popAt(k, 1)).Border(2, k.Accent).Justify(ui.Center).AlignItems(ui.Center).Gap(6).Children(func() {
		ui.Icon(c, icons.UploadMinimalistic.Linear).Size(26, 26).TextColor(k.Accent)
		ui.Text(c, i18n.T("Release to add")).FontSize(14).FontWeight(600).TextColor(k.Text)
		ui.Text(c, takes).FontSize(12).TextColor(k.Text3)
	})
}
