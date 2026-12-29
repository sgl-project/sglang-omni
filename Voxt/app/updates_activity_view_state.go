package main

import (
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

type projectActivityViewState struct {
	Busy    bool                 `json:"busy,omitempty"`
	Limited bool                 `json:"limited,omitempty"`
	Note    string               `json:"note"`
	Rows    []projectActivityRow `json:"rows,omitempty"`
}

type projectActivityRow struct {
	Title   string `json:"title"`
	Detail  string `json:"detail"`
	Address string `json:"address,omitempty"`
}

func (w *projectActivityWatch) view(translator *i18n.Translator, now time.Time) *projectActivityViewState {
	if !w.open {
		return nil
	}
	view := &projectActivityViewState{Busy: w.busy, Limited: now.Before(w.limitedUntil)}
	topics := [activityCount]string{translator.T("Releases"), translator.T("Voxt changes"), translator.T("MLX in Voxt"), translator.T("SGLive changes"), translator.T("MLX upstream")}
	offline := false
	var last time.Time
	for i, page := range w.pages {
		if page.offline {
			offline = true
		}
		if page.checked.After(last) {
			last = page.checked
		}
		if len(page.items) == 0 && page.offline {
			view.Rows = append(view.Rows, projectActivityRow{Title: topics[i], Detail: translator.T("Could not read this list from GitHub")})
		}
		for n, item := range page.items {
			row := projectActivityRow{Title: topics[i], Detail: item.subject, Address: item.address}
			if i == activityReleases {
				if n == 0 {
					row.Title = translator.T("Mac release")
				} else {
					row.Title = translator.T("Windows release")
				}
				if row.Detail == "" {
					row.Detail = translator.T("No matching release in the latest GitHub results")
				}
			} else if !item.when.IsZero() {
				row.Title += " · " + uitext.TimeAgoFor(translator, item.when, now)
			}
			if page.offline {
				row.Title += " · " + translator.T("Saved copy")
			}
			view.Rows = append(view.Rows, row)
		}
	}
	switch {
	case w.busy:
		view.Note = translator.T("Reading GitHub…")
	case view.Limited:
		view.Note = translator.T("GitHub limits how often Voxt can check. Try again in an hour.")
	case offline:
		view.Note = translator.T("Some updates could not be loaded. Saved entries may be out of date.")
	case !last.IsZero():
		view.Note = translator.T("Last checked %s.", uitext.TimeAgoFor(translator, last, now))
	}
	return view
}
