package main

import (
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// answerInputPreview keeps one original that went to the language model.
type answerInputPreview struct {
	Label  string
	Text   string
	Image  *boxBitmap
	File   *boxTextSegment // a file of the Rewrite card, its text in Text
	Width  int
	Height int
	Chars  int
	Lines  int
	Turn   int // the conversation turn it went with
}

func answerTextPreview(text, label string) answerInputPreview {
	segment := newBoxTextSegment(text, label, true)
	return answerInputPreview{Label: label, Text: segment.Text, Chars: segment.Chars, Lines: segment.Lines}
}

func answerInputPreviews(snapshot session.Snapshot, box *rewriteBox) []answerInputPreview {
	if snapshot.Kind != store.KindRewrite {
		// A dictation or a translation to go over a selection quotes it.
		if snapshot.Replace && snapshot.Over != "" {
			return []answerInputPreview{answerTextPreview(snapshot.Over, i18n.T("Selected text"))}
		}
		return nil
	}
	owned := box != nil && snapshot.ID != "" && (snapshot.ID == box.session || snapshot.ID == box.sending)
	automatic := snapshot.ImageHint != "" && snapshot.ImageHint == snapshot.ImagePreviewKind && len(snapshot.ImagePreview) > 0
	var previews []answerInputPreview
	if snapshot.Selection != "" {
		previews = append(previews, answerTextPreview(snapshot.Selection, i18n.T("Selected text")))
	}
	var files []answerInputPreview
	if owned {
		for _, file := range box.sentFiles() {
			preview := answerTextPreview(file.Text, file.Source)
			preview.File = &file
			files = append(files, preview)
		}
	}
	if typed := withoutFiles(snapshot.Typed, files); typed != "" {
		previews = append(previews, answerTextPreview(typed, i18n.T("Text")))
	}
	if owned && snapshot.ImageHint == "box" {
		sent := box.turn().pictures
		for index, bitmap := range sent.thumbs {
			if bitmap == nil {
				continue // a page is in its file's card
			}
			info := boxImageInfo{Source: i18n.T("Pasted image")}
			if index < len(sent.info) {
				info = sent.info[index]
			}
			previews = append(previews, answerInputPreview{Label: info.Source, Image: bitmap, Width: info.Width, Height: info.Height})
		}
	}
	previews = append(previews, files...)
	if automatic {
		bitmap, _ := decodeBoxBitmap(snapshot.ImagePreview)
		label := i18n.T("Copied image")
		if snapshot.ImageHint == "window" {
			label = i18n.T("Screenshot")
		}
		info := boxImageCaption(bitmap, label)
		previews = append(previews, answerInputPreview{Label: label, Image: bitmap, Width: info.Width, Height: info.Height})
	}
	return previews
}

// withoutFiles is what a turn sent, without the text of its files: they show
// as their cards.
func withoutFiles(text string, files []answerInputPreview) string {
	for _, preview := range files {
		if preview.File != nil {
			text = strings.Replace(text, strings.TrimSpace(boxContent([]boxTextSegment{*preview.File}, "")), "", 1)
		}
	}
	return strings.TrimSpace(text)
}

func sessionCardInputs(previews []answerInputPreview) []sessionCardInput {
	if len(previews) == 0 {
		return nil
	}
	inputs := make([]sessionCardInput, 0, len(previews))
	for _, preview := range previews {
		inputs = append(inputs, sessionCardInput{Label: preview.Label, Text: preview.Text, Chars: preview.Chars, Lines: preview.Lines,
			Width: preview.Width, Height: preview.Height, Image: preview.Image != nil})
	}
	return inputs
}
