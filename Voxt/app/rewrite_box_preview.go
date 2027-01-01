package main

import (
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

const (
	boxTextCollapseLines = 3
	boxTextCollapseChars = 300
	boxTextShownChars    = 10000
)

// boxTextSegment is one editable typed or removable pasted part, in request order.
type boxTextSegment struct {
	ID      int
	Text    string
	Source  string
	Pasted  bool
	File    bool
	Reading bool // a file still being read
	Copied  bool // from the clipboard as the card opened
	Chars   int
	Lines   int
	Pages   int // a PDF's
}

func newBoxTextSegment(text, source string, pasted bool) boxTextSegment {
	text = strings.ReplaceAll(text, "\r\n", "\n")
	lines := 0
	if text != "" {
		lines = strings.Count(strings.TrimSuffix(text, "\n"), "\n") + 1
	}
	return boxTextSegment{Text: text, Source: source, Pasted: pasted, Chars: utf8.RuneCountInString(text), Lines: lines}
}

func (a *app) newBoxTextSegment(text, source string, pasted bool) boxTextSegment {
	segment := newBoxTextSegment(text, source, pasted)
	a.box.nextTextID++
	segment.ID = a.box.nextTextID
	return segment
}

func (a *app) boxPasteText(text string) bool {
	return a.boxPasteTextAt(-1, text, len([]rune(a.box.text)), len([]rune(a.box.text)))
}

// boxPasteTextAt replaces the selected runes in one editor with a collapsed
// pasted block. Index -1 is the trailing editor; other indexes are typed segments.
func (a *app) boxPasteTextAt(index int, text string, start, end int) bool {
	if !a.box.open {
		return false
	}
	segment := newBoxTextSegment(text, i18n.T("Pasted text"), true)
	if index < -1 || index >= len(a.box.textSegments) {
		return false
	}
	editor := a.box.text
	if index >= 0 {
		if a.box.textSegments[index].Pasted {
			return false
		}
		editor = a.box.textSegments[index].Text
	}
	if segment.Lines <= boxTextCollapseLines && segment.Chars <= boxTextCollapseChars {
		if a.box.err != "" {
			a.box.err = ""
			a.boxSync()
		}
		return false
	}
	runes := []rune(editor)
	start, end = max(0, min(start, len(runes))), max(0, min(end, len(runes)))
	if start > end {
		start, end = end, start
	}
	prefix, suffix := string(runes[:start]), string(runes[end:])
	a.box.err = ""
	pasted := a.newBoxTextSegment(segment.Text, segment.Source, true)
	if index == -1 {
		if prefix != "" {
			a.box.textSegments = append(a.box.textSegments, a.newBoxTextSegment(prefix, "", false))
		}
		a.box.textSegments = append(a.box.textSegments, pasted)
		a.box.text = suffix
	} else {
		typed := a.newBoxTextSegment(prefix, "", false)
		typed.ID = a.box.textSegments[index].ID
		a.box.textSegments[index] = typed
		insert := []boxTextSegment{pasted, a.newBoxTextSegment(suffix, "", false)}
		a.box.textSegments = slices.Insert(a.box.textSegments, index+1, insert...)
	}
	a.box.textSegmentsDirty = true
	a.boxSync()
	return true
}

// boxContent is what a composer of these segments and this text holds.
func boxContent(segments []boxTextSegment, text string) string {
	var content strings.Builder
	afterBlock := false
	add := func(part string, block bool) {
		if part == "" {
			return
		}
		// An imported file or pasted block starts and ends on its own line.
		if (block || afterBlock) && content.Len() > 0 && !strings.HasSuffix(content.String(), "\n") {
			content.WriteByte('\n')
		}
		content.WriteString(part)
		afterBlock = block
	}
	for _, segment := range segments {
		if segment.File && !segment.Reading {
			add("File: "+segment.Source, true) // the model tells files apart by their names
		}
		add(segment.Text, segment.File || segment.Pasted)
	}
	add(text, false)
	return content.String()
}

func (a *app) boxTextContent() string {
	if a.box.textCacheValid && !a.box.textSegmentsDirty && a.box.cachedEditor == a.box.text {
		return a.box.textCache
	}
	a.box.textCache = boxContent(a.box.textSegments, a.box.text)
	a.box.cachedEditor = a.box.text
	a.box.textCacheValid = true
	a.box.textSegmentsDirty = false
	return a.box.textCache
}

func (a *app) boxSegmentChanged(index int, text string) {
	if index < 0 || index >= len(a.box.textSegments) || a.box.textSegments[index].Pasted {
		return
	}
	segment := a.newBoxTextSegment(text, "", false)
	segment.ID = a.box.textSegments[index].ID
	a.box.textSegments[index] = segment
	a.box.textSegmentsDirty = true
	a.boxStoreShare()
}

func (a *app) boxRemoveText(index int) {
	if index < 0 || index >= len(a.box.textSegments) || !a.box.textSegments[index].Pasted {
		return
	}
	id, reading := a.box.textSegments[index].ID, a.box.textSegments[index].Reading
	p := a.box.pictures()
	for i := len(p.info) - 1; i >= 0; i-- { // a file's pages go with its card
		if p.info[i].File == id {
			p.remove(i)
		}
	}
	a.box.setPictures(p)
	a.box.textSegments = slices.Delete(a.box.textSegments, index, index+1)
	a.box.textSegmentsDirty = true
	a.boxSync()
	if reading {
		a.boxStopReading(func(r *boxRead) bool { return r.Card == id })
	}
}

// boxImageInfo is the source and decoded pixel size shown beside one image.
type boxImageInfo struct {
	Source string
	Width  int
	Height int
	Copied bool // from the clipboard as the card opened
	File   int  // the file it is a page of (boxTextSegment.ID), 0 for a picture
}

func boxImageCaption(bitmap *boxBitmap, source string) boxImageInfo {
	info := boxImageInfo{Source: source}
	if bitmap != nil {
		info.Width, info.Height = bitmap.Size()
	}
	return info
}

// insertBoxDictation inserts into the Ask editor that currently has focus.
func (a *app) insertBoxDictation(text string) {
	index, start, end := boxClipboardEditor(rewriteBoxViewState{TextSegments: a.box.textSegments}, &a.box.ui)
	editor := &a.box.text
	editorID := -1
	if index >= 0 {
		editor = &a.box.textSegments[index].Text
		editorID = a.box.textSegments[index].ID
	}
	runes := []rune(*editor)
	start, end = min(max(start, 0), len(runes)), min(max(end, 0), len(runes))
	if start > end {
		start, end = end, start
	}
	*editor = string(runes[:start]) + text + string(runes[end:])
	if index >= 0 {
		if cached := a.box.ui.segmentText[editorID]; cached != nil {
			*cached = *editor
		}
	}
	a.box.textSegmentsDirty = true
	a.box.ui.pasteFocusID, a.box.ui.pasteCaret = editorID, start+len([]rune(text))
	a.boxSync()
}
