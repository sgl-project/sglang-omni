package main

// The pill's view state beyond the session (voice_pill.go draws it): the
// Tab hint, while it is being learnt, and Translate's languages.

import (
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// The Tab hint shows until it is learnt: in the first
// tabHintRecordings recordings that may switch, until the user has
// switched tabHintSwitches times, whichever comes first.
const tabHintRecordings, tabHintSwitches = 5, 2

// tabHintCount follows the current session for the count, which the
// settings keep (Setup.TabHintRecordings, TabHintSwitches) so the hint,
// once learnt, stays away after a restart.
type tabHintCount struct {
	id      string
	kind    store.Kind
	counted bool // the session's recording is counted
	shows   bool // and it shows the hint: it came while it was being learnt
}

// see takes the current session and the saved count, and says whether its
// pill shows the hint and what to add to the count: a recording that
// shows it, a switch while it is being learnt.
func (h *tabHintCount) see(s session.Snapshot, saved settings.Setup) (show, recording, switched bool) {
	if s.ID == "" || s.Try {
		return false, false, false
	}
	if s.ID != h.id {
		h.id, h.kind, h.counted, h.shows = s.ID, s.Kind, false, false
	}
	if s.Kind != h.kind {
		h.kind = s.Kind
		switched = saved.TabHintSwitches < tabHintSwitches
	}
	if !h.counted && s.Switchable && s.State == session.Recording {
		h.counted = true
		h.shows = saved.TabHintRecordings < tabHintRecordings && saved.TabHintSwitches < tabHintSwitches
		recording = h.shows
	}
	switches := saved.TabHintSwitches
	if switched {
		switches++
	}
	show = h.shows && s.Switchable && s.State == session.Recording && switches < tabHintSwitches
	return show, recording, switched
}

// pillExtras fills what the pill shows beyond the session: the Tab hint
// and Translate's languages ("Auto → English" while the language
// said or selected is not known).
func (a *app) pillExtras(in *sessionOverlayProjectionInput) {
	s := in.Snapshot
	show, recording, switched := a.tabHints.see(s, a.prefs.Setup)
	in.TabHint = show
	in.CancelTip = i18n.T("Cancel")
	canSkip := s.State == session.Composing && s.CanSkip // the shortcut then puts the text in as heard
	if a.hotkeyPlan().Cancel != nil && !canSkip {
		in.CancelTip = withKeys(i18n.T("Cancel"), tipKeys(a.prefs.Features.Cancel.Keys))
	}
	if recording || switched {
		// After this projection: the settings change outside it.
		a.post(func() {
			a.updateSettings(func(st *settings.Settings) {
				if recording {
					st.Setup.TabHintRecordings = min(st.Setup.TabHintRecordings+1, tabHintRecordings)
				}
				if switched {
					st.Setup.TabHintSwitches = min(st.Setup.TabHintSwitches+1, tabHintSwitches)
				}
			})
		})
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
		return translator.T("Rewriting")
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
