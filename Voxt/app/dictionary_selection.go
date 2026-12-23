package main

// Transcribe shortcut behavior when text is selected in the app in front
// (Features.Transcribe.SelectionAction):
//   - SelectionTranscribe (default): ignore the selection and record immediately.
//   - SelectionRewrite: probe the selection with Accessibility only (never ⌘C,
//     bounded by selectionWait); if non-empty text is selected, start Rewrite,
//     otherwise fall back to Transcribe.
//   - SelectionDictionary: Voxt 1.x's addSelectedShortTextToDictionaryIfPossible
//     — probe with Accessibility only and add a short term (≤ 5 words, ≤ 10
//     consecutive CJK characters, passing dict.Check) to the dictionary while
//     the dictionary is on; otherwise record.

import (
	"context"
	"errors"
	"log"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/dict"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// Voxt 1.x's limits of a selection taken as a term.
const (
	maxCandidateWords  = 5  // separated by white space
	maxCandidateCJKRun = 10 // CJK characters in a row
)

// selectionWait bounds the read of the selection before the transcribe
// shortcut records.
const selectionWait = 300 * time.Millisecond

// selectionProbe is the fast selection read: Accessibility only
// (never ⌘C) and no caret settle — the read must answer inside
// selectionWait, and an omitted caretSettleMs is the helper's 600 ms
// default, so the 0 goes on the wire explicitly (#4469 review).
var selectionProbe = proto.SelectionParams{CaretSettleMS: new(int)}

// selectionSkipped are the apps whose selection Voxt 1.x never took as a
// term (SelectedTextSystemSelectionSupport.ignoresSelectedTextFlow).
var selectionSkipped = map[string]bool{"md.obsidian": true}

// cjkRanges are the characters Voxt 1.x counted as CJK
// (DictionaryMatchingSupport): Han, kana and Hangul.
var cjkRanges = [][2]rune{
	{0x4E00, 0x9FFF}, {0x3400, 0x4DBF}, {0x20000, 0x2A6DF}, {0x2A700, 0x2B73F}, {0x2B740, 0x2B81F}, {0x2B820, 0x2CEAF},
	{0x3040, 0x309F}, {0x30A0, 0x30FF}, {0x31F0, 0x31FF}, {0xFF66, 0xFF9F},
	{0x1100, 0x11FF}, {0x3130, 0x318F}, {0xA960, 0xA97F}, {0xAC00, 0xD7AF}, {0xD7B0, 0xD7FF},
}

// hasSelectionText mirrors the helper's SelectionRead.hasText: a
// selection of only whitespace or U+FFFC (an image-only block
// selection) is not text.
func hasSelectionText(s string) bool {
	return strings.ContainsFunc(s, func(r rune) bool { return !unicode.IsSpace(r) && r != '\uFFFC' })
}

// dictionaryCandidate is the term selected text makes, "" when it is
// none: empty, no letter or digit, more than 5 words, more than 10 CJK
// characters in a row, or what dict.Check refuses.
func dictionaryCandidate(selected string) string {
	text := strings.TrimSpace(selected)
	if !strings.ContainsFunc(text, func(r rune) bool { return unicode.IsLetter(r) || unicode.IsDigit(r) }) ||
		len(strings.Fields(text)) > maxCandidateWords || longestCJKRun(text) > maxCandidateCJKRun {
		return ""
	}
	term := dict.Clean(store.Term{Term: text})
	if dict.Check(term) != nil {
		return ""
	}
	return term.Term
}

// longestCJKRun is the most CJK characters in a row in text.
func longestCJKRun(text string) int {
	longest, run := 0, 0
	for _, r := range text {
		run++
		if !isCJK(r) {
			run = 0
		}
		longest = max(longest, run)
	}
	return longest
}

func isCJK(r rune) bool {
	for _, span := range cjkRanges {
		if r >= span[0] && r <= span[1] {
			return true
		}
	}
	return false
}

// selectionPress is the transcribe shortcut while its selection is read:
// a long press released, or the cancel shortcut, keeps it from recording.
type selectionPress struct {
	req                 session.StartRequest
	mode                string
	slot                int
	answerID            string
	released, cancelled bool
}

// pressDuringSelection takes a shortcut pressed while the selection is
// read; it reports whether there was such a read.
func (a *app) pressDuringSelection(e proto.HotkeyEventParams) bool {
	p := a.selPress
	if p == nil {
		return false
	}
	switch {
	case e.Binding == proto.HotkeyCancel:
		p.cancelled = true
	case e.Phase == proto.PhaseUp && e.Binding == p.req.HoldBinding:
		p.released = true
	}
	return true
}

// transcribeWithSelection runs the Transcribe shortcut according to
// Features.Transcribe.SelectionAction.
func (a *app) transcribeWithSelection(req session.StartRequest) {
	mode := settings.NormalizeSelectionAction(a.prefs.Features.Transcribe.SelectionAction)
	switch mode {
	case settings.SelectionRewrite:
		if selectionSkipped[req.Target.BundleID] || req.Target.PID == 0 || isSelf(req.Target) ||
			a.prefs.Features.IsHidden(settings.HideRewrite) || a.hotkeyPhase() == hotkey.Composing {
			a.startSession(req)
			return
		}
	case settings.SelectionDictionary:
		if !a.prefs.Dictionary.Enabled || selectionSkipped[req.Target.BundleID] {
			a.startSession(req)
			return
		}
	default:
		a.startSession(req)
		return
	}
	a.selPress = &selectionPress{req: req, mode: mode, slot: a.slot, answerID: a.answer.id}
	a.syncHotkeys()
	probe := selectionProbe
	probe.PID = req.Target.PID
	helperCall(a, proto.MethodTextSelection, probe, selectionWait, func(res proto.SelectionResult, err error) {
		p := a.selPress
		a.selPress = nil
		defer a.syncHotkeys()
		if p == nil {
			return
		}
		switch p.mode {
		case settings.SelectionRewrite:
			switch {
			case p.released, p.cancelled, a.slot != p.slot || a.answer.id != p.answerID:
			case err == nil && hasSelectionText(res.Text):
				if a.currentSession().State.Live() || a.bgID != "" && a.bgSess.State.Live() {
					a.startSession(p.req)
				} else {
					a.startRewrite(p.req, hotkey.Transcribe)
				}
			default:
				a.startSession(p.req)
			}
		case settings.SelectionDictionary:
			if p.cancelled {
				return
			}
			term := ""
			if err == nil {
				term = dictionaryCandidate(res.Text)
			}
			switch {
			case term != "":
				a.addSelectedTerm(term)
			case p.released: // over before it could record
			default:
				a.startSession(p.req)
			}
		}
	})
}

// addSelectedTerm adds term to the dictionary, enabled, unless a term of
// the same spelling (ignoring case) is there, and the overlay says which.
func (a *app) addSelectedTerm(term string) {
	repo := a.lib.store.Dictionary()
	a.async(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		existing := ""
		err := withDictionaryLock(repo, func() error {
			have, err := repo.List(ctx, term)
			for _, t := range have {
				if strings.EqualFold(t.Term, term) {
					existing = t.Term
				}
			}
			if err == nil && existing == "" {
				now := time.Now()
				err = repo.Put(ctx, store.Term{ID: core.NewID(now), Term: term, Enabled: true, CreatedAt: now, UpdatedAt: now})
				if errors.Is(err, core.ErrExists) {
					existing, err = term, nil
				}
			}
			return err
		})
		a.post(func() {
			switch {
			case err != nil:
				log.Printf("dictionary: the selection (%d characters): %v", utf8.RuneCountInString(term), err)
				a.showNotice(sessionNotice{text: i18n.T("Could not add it to the dictionary.")})
			case existing != "":
				a.showNotice(sessionNotice{text: i18n.T("Already in the dictionary: %s", existing), ok: true})
			default:
				log.Printf("dictionary: the selection added (%d characters)", utf8.RuneCountInString(term))
				a.showNotice(sessionNotice{text: i18n.T("Added to the dictionary: %s", term), ok: true})
				a.loadDict() // dictionary_page.go
			}
		})
	})
}
