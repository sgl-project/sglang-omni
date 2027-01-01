package main

// A long result opens as a sheet of paper (overlay_card_paper.go): which
// results are long, and what a long translation was made from.

import (
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// longResultWeight is the length that makes a result long however it
// wraps: 280 letters, or 140 Chinese characters.
const longResultWeight = 280

// longResult reports whether a result takes more than two lines of the
// small card.
func longResult(text, font string) bool {
	weight := 0
	for _, r := range text {
		weight++
		if unicode.In(r, unicode.Han, unicode.Hiragana, unicode.Katakana, unicode.Hangul) {
			weight++
		}
	}
	return weight > longResultWeight ||
		len(wrappedLines(text, layout.CardTextSize, readingWeight(font, layout.CardTextWeight), font, layout.CardBodyW-resultCloseSpace)) > 2
}

// longResults remembers what the card's texts measured, by font and text.
type longResults struct {
	long    map[[2]string]bool
	id      string // the card that is long
	rev     uint64 // the session revision last laid out
	writing bool   // that revision was being written
	result  string // the written card whose result keeps its size at rev
	source  struct {
		text, font string
		lines      int
	}
}

func (l *longResults) is(text, font string) bool {
	key := [2]string{font, text}
	long, ok := l.long[key]
	if !ok {
		if l.long == nil || len(l.long) > 64 {
			l.long = map[[2]string]bool{}
		}
		long = longResult(text, font)
		l.long[key] = long
	}
	return long
}

// syncLongResult says whether card's result is long, and what a long
// translation was made from. A card being written, and a conversation,
// stay long once they are. The result of a written card keeps that size too.
func (a *app) syncLongResult(card *sessionCardViewState, input sessionCardProjectionInput) {
	font, l := settings.ResolveFont(a.prefs.Appearance.Font), &a.ov.long
	growing := sessionCardGrowing(card) || card.Conversation
	if input.Snapshot.Rev != l.rev {
		l.result = ""
		if l.writing && !growing && l.id != "" && l.id == card.ID {
			l.result = card.ID // the result arrives: do not resize the card under the reader
		}
		l.rev, l.writing = input.Snapshot.Rev, growing
	}
	long := growing && l.id != "" && l.id == card.ID
	long = long || l.result != "" && l.result == card.ID
	if !card.Failed && !card.Empty {
		for index := 0; index < sessionCardBlockCount(card) && !long; index++ {
			block := sessionCardBlockAt(card, index)
			long = !block.User && (block.Kind == sessionCardBody || block.Kind == sessionCardBubble) && l.is(block.Text, font)
		}
	}
	source := cmpOr(input.Answer.input.Selection, input.Answer.input.Raw)
	if !input.Answer.open {
		source = cmpOr(input.Snapshot.Selection, input.Snapshot.Raw)
	}
	source = strings.TrimSpace(source)
	// A long source makes a long result: the card opens as wide as it will
	// be, or its text would move aside under the reader.
	long = long || card.Writing && !card.Conversation && l.is(source, font)
	l.id = ""
	if long {
		l.id = card.ID
	}
	card.Long, card.Source, card.SourceLine, card.SourceLines, card.SourceOpen = long, "", "", 0, false
	if !long || card.Conversation || card.Kind != string(store.KindTranslate) {
		return
	}
	if l.source.text != source || l.source.font != font {
		l.source.text, l.source.font = source, font
		l.source.lines = len(wrappedLines(source, layout.CardSourceSize, 0, font, layout.CardLongTextW))
	}
	if l.source.lines < 2 {
		return
	}
	card.Source, card.SourceLines, card.SourceOpen = source, min(l.source.lines, layout.CardSourceLines), a.answer.ui.sourceOpen
	general := a.prefs.General
	codes := append([]string{general.MainLanguage}, general.OtherLanguages...)
	count := i18n.T("%s characters", strconv.Itoa(utf8.RuneCountInString(source)))
	if code := compose.WrittenIn(source, append(codes, "zh", "ja", "ko", "en")...); code != "" {
		card.SourceLine = i18n.T("From %s · %s", compose.LanguageName(code, i18n.Locale()), count)
	} else {
		card.SourceLine = count
	}
}

// toggleSource shows or folds what the card's translation was made from.
func (a *app) toggleSource() {
	a.answer.ui.sourceOpen = !a.answer.ui.sourceOpen
	a.overlaySync()
}
