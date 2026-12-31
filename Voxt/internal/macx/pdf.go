package macx

import (
	"errors"
	"unicode/utf8"
)

// ErrPDFLocked says that a PDF opens with a password only.
var ErrPDFLocked = errors.New("macx: the PDF needs a password")

// pdfPictures says which pages, by their text, are to be rendered: those
// without any, and those with next to none where that is all the document
// has, a scan's page numbers or watermark. Beside pages of text a short page
// is a cover or a chapter's title.
func pdfPictures(texts []string) []bool {
	const least = 20
	long, short := 0, 0
	for _, text := range texts {
		switch n := utf8.RuneCountInString(text); {
		case n >= least:
			long++
		case n > 0:
			short++
		}
	}
	pictures := make([]bool, len(texts))
	for i, text := range texts {
		pictures[i] = text == "" || utf8.RuneCountInString(text) < least && short > long && len(texts) > 1
	}
	return pictures
}
