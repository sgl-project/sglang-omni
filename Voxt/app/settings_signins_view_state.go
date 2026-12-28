package main

import (
	"cmp"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

type settingsSignInViewState struct {
	Name  string `json:"name"`  // of the profile
	Hosts string `json:"hosts"` // it is used for
	Note  string `json:"note,omitempty"`
}

func buildSettingsSignIns(translator *i18n.Translator, sites []harness.SavedSite) []settingsSignInViewState {
	var rows []settingsSignInViewState
	for _, site := range sites {
		row := settingsSignInViewState{Name: site.Name, Hosts: cmp.Or(strings.Join(site.Hosts, ", "), site.Name)}
		if site.ID == "" {
			row.Note = translator.T("Kept by an earlier version of Voxt. Tasks do not use it.")
		}
		rows = append(rows, row)
	}
	return rows
}
