package main

import (
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/historyapi"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

type historyAccessViewState struct {
	On       bool   `json:"on"`
	Ask      bool   `json:"ask"`
	LastRead string `json:"last_read,omitempty"`
}

type historyAccessStateInput struct {
	On    bool
	Ask   bool
	Reads []historyapi.Read
	Now   time.Time
}

func buildHistoryAccessViewState(translator *i18n.Translator, input historyAccessStateInput) historyAccessViewState {
	state := historyAccessViewState{On: input.On, Ask: input.Ask}
	if len(input.Reads) > 0 {
		state.LastRead = historyReadLineFor(translator, input.Reads[0], input.Now)
	}
	return state
}

func historyReaderLabelFor(translator *i18n.Translator, read historyapi.Read) string {
	if name := readerName(read); name != "" {
		return name
	}
	return translator.T("Unknown program")
}

func historyReadLineFor(translator *i18n.Translator, read historyapi.Read, now time.Time) string {
	what := translator.T("Status check")
	if read.Op == historyapi.OpExport {
		what = translator.N(read.Count, "%d entry", "%d entries", read.Count)
	}
	return uitext.JoinFor(translator, translator.DateTimeAt(read.At, now), what, historyReaderLabelFor(translator, read))
}
