package main

// The pill's view state beyond the session (voice_pill.go draws it): the
// Tab hint and Translate's languages.

import (
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// pillExtras fills what the pill shows beyond the session: the Tab hint
// and Translate's languages ("Auto → English" while the language
// said or selected is not known).
func (a *app) pillExtras(in *sessionOverlayProjectionInput) {
	s := in.Snapshot
	in.TabHint = s.ID != "" && !s.Try && s.Switchable && s.State == session.Recording
	in.CancelTip = i18n.T("Cancel")
	canSkip := s.State == session.Composing && s.CanSkip // the shortcut then puts the text in as heard
	if a.hotkeyPlan().Cancel != nil && !canSkip {
		in.CancelTip = withKeys(i18n.T("Cancel"), tipKeys(a.prefs.Features.Cancel.Keys))
	}
	if s.Kind == store.KindTranslate && s.State.Live() {
		locale := i18n.Locale()
		target := session.TranslateTarget(a.prefs, locale, s.TargetLanguage)
		in.LangText = "→ " + compose.LanguageName(target, locale) // short: the menu says the rest
	}
}

// pillWorkingWord is what the bar says from the recording's end until the
// result is in: one word a feature. Recognising, cleaning up and inserting
// each take a moment, and a word for each only flashed by.
func pillWorkingWord(translator *i18n.Translator, s session.Snapshot) string {
	switch s.Kind {
	case store.KindTranslate:
		return translator.T("Translating")
	case store.KindRewrite:
		return translator.T("Writing")
	}
	return translator.T("Transcribing")
}

// pillSlowAfter is how long the work runs before × shows: a clean-up takes
// well under a second, so it shows only when the language model is stuck,
// most often on a bad network. Esc puts the text in as heard at any time.
const pillSlowAfter = 10 * time.Second

// pillSlow says whether the work has run pillSlowAfter by now, from
// the recording's end (its start for a selection with none).
func pillSlow(s session.Snapshot, now time.Time) bool {
	from := s.StoppedAt
	if from.IsZero() {
		from = s.StartedAt
	}
	return !from.IsZero() && now.Sub(from) >= pillSlowAfter
}
