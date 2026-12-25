package main

import (
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

// Width bounds of the History detail panel in DIPs at 100 %.
const (
	historyPanelW    = settings.MinHistoryDetailWidth
	historyDetailW   = 340 // until the user drags it
	historyPanelMaxW = settings.MaxHistoryDetailWidth
)

type historyRetryViewState struct {
	Available bool   `json:"available"`
	Wanted    bool   `json:"wanted"`
	Active    bool   `json:"active"`
	Label     string `json:"label"`
	Disabled  bool   `json:"disabled"`
	Stage     string `json:"stage"`
	StageText string `json:"stage_text"`
}

type historyRowViewState struct {
	ID          string                `json:"id"`
	Title       string                `json:"title"`
	FailedTitle bool                  `json:"failed_title"`
	Meta        string                `json:"meta"`
	Selected    bool                  `json:"selected"`
	CopyText    string                `json:"copy_text"`
	RawCopyText string                `json:"raw_copy_text"`
	CanReveal   bool                  `json:"can_reveal"`
	Retry       historyRetryViewState `json:"retry"`
}

type historyTextBlockViewState struct {
	Key       string `json:"key"`
	Title     string `json:"title,omitempty"` // "" for the result, which has none
	CopyLabel string `json:"copy_label"`
	Text      string `json:"text"`
	// Formatted: the result, which shows its Markdown, code and math
	// (#4105); Streaming: a retry's answer as the model writes it.
	Formatted bool `json:"formatted,omitempty"`
	Streaming bool `json:"streaming,omitempty"`
}

// historyFactViewState is a line under Times and settings.
type historyFactViewState struct {
	Label string `json:"label"`
	Value string `json:"value"`
}

type historyDetailViewState struct {
	ID   string `json:"id"`
	Meta string `json:"meta"`
	// Failed is an entry's line without a result, and Reason why it has none.
	Failed     string                      `json:"failed,omitempty"`
	Reason     string                      `json:"reason,omitempty"`
	TextBlocks []historyTextBlockViewState `json:"text_blocks"`
	// Note says which models made the result, and what kept it from being typed or polished.
	Note        string                `json:"note,omitempty"`
	CopyText    string                `json:"copy_text,omitempty"`
	CanReveal   bool                  `json:"can_reveal"`
	Retry       historyRetryViewState `json:"retry"`
	RetryButton string                `json:"retry_button,omitempty"` // Retry, or Polish again; "" for no button
	Kept        string                `json:"kept,omitempty"`         // until when a retry is possible
	// Transcript: the entry is a transcription, its texts on the transcript face.
	Transcript  bool                   `json:"transcript,omitempty"`
	ReadingFont string                 `json:"reading_font,omitempty"`
	Facts       []historyFactViewState `json:"facts"`
}

type historyEmptyViewState struct {
	Search      bool   `json:"search"`
	Filter      bool   `json:"filter,omitempty"`
	Kind        string `json:"kind"`
	Title       string `json:"title"`
	Body        string `json:"body"`
	ActionLabel string `json:"action_label"`
}

type historyViewState struct {
	Read              bool                    `json:"read"`
	Error             string                  `json:"error"`
	Kind              string                  `json:"kind"`
	Query             string                  `json:"query"`
	HideFailed        bool                    `json:"hide_failed,omitempty"`
	OnlyRecordings    bool                    `json:"only_recordings,omitempty"`
	Tabs              []string                `json:"tabs"`
	KeepHistory       bool                    `json:"keep_history"`
	SettingsAvailable bool                    `json:"settings_available"`
	FolderNotice      string                  `json:"folder_notice"`
	Rows              []historyRowViewState   `json:"rows"`
	Empty             *historyEmptyViewState  `json:"empty,omitempty"`
	Detail            *historyDetailViewState `json:"detail,omitempty"`
	// DetailWidth is the saved detail width in DIPs at 100 %, 0 for the default.
	DetailWidth float64 `json:"detail_width,omitempty"`
}

type historyDetailStateInput struct {
	Entry       store.Entry
	Retry       entryRetry
	ASRModel    string
	LLMModel    string
	ReadingFont string
}

type historyViewStateInput struct {
	Entries           []store.Entry
	Kind              store.Kind
	Read              bool
	Error             string
	Query             string
	HideFailed        bool
	OnlyRecordings    bool
	SelectedID        string
	Retry             entryRetry
	KeepHistory       bool
	SettingsAvailable bool
	AudioMissing      string
	DefaultAudioDir   string
	HomeDir           string
	Now               time.Time
	Detail            *historyDetailStateInput
	DetailWidth       float64
}

func historyTabsFor(translator *i18n.Translator) []string {
	return []string{translator.T("All"), translator.T("Transcribe"), translator.T("Translate"), translator.X("voice feature", "Ask")}
}

func historyKindName(translator *i18n.Translator, kind store.Kind) string {
	for index, candidate := range store.Kinds {
		if candidate == kind {
			return historyTabsFor(translator)[index+1]
		}
	}
	return string(kind)
}

func buildHistoryViewState(translator *i18n.Translator, input historyViewStateInput) historyViewState {
	state := historyViewState{
		Read: input.Read, Error: input.Error, Kind: string(input.Kind), Query: input.Query,
		Tabs: historyTabsFor(translator), KeepHistory: input.KeepHistory, SettingsAvailable: input.SettingsAvailable,
		DetailWidth: input.DetailWidth, HideFailed: input.HideFailed, OnlyRecordings: input.OnlyRecordings,
	}
	if input.AudioMissing != "" {
		state.FolderNotice = translator.T("%s is not available, so new recordings go to %s until it is back.",
			uitext.ShortPathAt(input.AudioMissing, input.HomeDir), uitext.ShortPathAt(input.DefaultAudioDir, input.HomeDir))
	}
	query := strings.TrimSpace(input.Query)
	state.Rows = make([]historyRowViewState, len(input.Entries))
	for index, entry := range input.Entries {
		state.Rows[index] = buildHistoryRowViewState(translator, entry, query, input.SelectedID, input.Retry, input.Now)
	}
	if input.Read && len(input.Entries) == 0 {
		state.Empty = buildHistoryEmptyViewState(translator, input.Kind, query)
		if input.HideFailed || input.OnlyRecordings {
			state.Empty = &historyEmptyViewState{Filter: true, Title: translator.T("Nothing matches the filter"), ActionLabel: translator.T("Show all")}
		}
	}
	if input.Detail != nil {
		state.Detail = buildHistoryDetailViewState(translator, *input.Detail, input.Now)
	}
	return state
}

func buildHistoryRowViewState(translator *i18n.Translator, entry store.Entry, query, selectedID string, retry entryRetry, now time.Time) historyRowViewState {
	title, failed := historyLineFor(translator, entry, query)
	state := historyRowViewState{
		ID: entry.ID, Title: title, FailedTitle: failed, Meta: historyMeta(translator, entry, now),
		Selected: selectedID == entry.ID, CopyText: historyEntryCopyText(entry), RawCopyText: historyEntryRawCopy(entry),
		CanReveal: entry.Audio != "", Retry: buildHistoryRetryViewState(translator, entry, retry),
	}
	mark := historyMark(translator, entry)
	switch {
	case state.Retry.Active:
		mark = state.Retry.StageText
	case state.Retry.Available && state.Retry.Wanted:
		mark = translator.T("Can retry")
	}
	if mark != "" {
		state.Meta = translator.T("%s · %s", state.Meta, mark)
	}
	return state
}

// historyMeta is the line under an entry: "Translate in Slack, 2 min ago".
func historyMeta(translator *i18n.Translator, entry store.Entry, now time.Time) string {
	what := historyKindName(translator, entry.Kind)
	if entry.AppName != "" {
		what = translator.T("%s in %s", what, entry.AppName)
	}
	return translator.T("%s, %s", what, historyWhen(translator, entry.CreatedAt, now))
}

// historyWhen is a time in a list: "2 min ago", today's "11:40", or the day too.
func historyWhen(translator *i18n.Translator, at, now time.Time) string {
	at = at.In(now.Location())
	age := now.Sub(at)
	switch {
	case age < time.Minute:
		return translator.T("just now")
	case age < time.Hour:
		return translator.T("%d min ago", int(age.Minutes()))
	case at.YearDay() == now.YearDay() && at.Year() == now.Year():
		return at.Format("15:04")
	}
	return translator.DateTimeAt(at, now)
}

// historyMark is what was out of the ordinary about an entry, "" for nothing.
func historyMark(translator *i18n.Translator, entry store.Entry) string {
	switch {
	case entry.Status == store.StatusCancelled:
		return translator.T("Cancelled")
	case historyAsHeard(entry):
		return translator.T("Typed as heard")
	case entry.Kind == store.KindRewrite || entry.Status != store.StatusDone:
		return "" // an answer is on its card
	case entry.Delivery == "copy":
		return translator.T("Copied, not typed")
	case entry.Delivery == "card":
		return translator.T("Not typed")
	}
	return ""
}

// historyAsHeard: a transcription whose polishing failed was typed without it.
func historyAsHeard(entry store.Entry) bool {
	return entry.Kind == store.KindTranscribe && entry.Error != "" && entry.Status == store.StatusDone
}

// historyModels says which models made an entry and how long the language model took.
func historyModels(translator *i18n.Translator, entry store.Entry, asr, llm string) string {
	heard, wrote := "", ""
	if asr != "" {
		heard = translator.T("Heard by %s", asr)
	}
	if llm != "" {
		switch entry.Kind {
		case store.KindTranslate:
			wrote = translator.T("translated by %s", llm)
		case store.KindRewrite:
			wrote = translator.T("answered by %s", llm)
		default:
			wrote = translator.T("polished by %s", llm)
		}
		if took := uitext.StageTime(entry.LLMMS); took != "" {
			wrote = translator.X("how long it took", "%s in %s", wrote, took)
		}
	}
	if heard != "" && wrote != "" {
		return translator.T("%s, %s", heard, wrote)
	}
	return heard + wrote
}

func historyLineFor(translator *i18n.Translator, entry store.Entry, query string) (line string, failed bool) {
	title, failed := uitext.EntryTitleFor(translator, entry)
	if query == "" || len(findFolded(title, query)) > 0 {
		return title, failed
	}
	for _, text := range []string{entry.Result, entry.RawText, entry.SourceText} {
		for line := range strings.SplitSeq(text, "\n") {
			if line = strings.TrimSpace(line); len(findFolded(line, query)) > 0 {
				return line, false
			}
		}
	}
	return title, failed
}

func historyEntryCopyText(entry store.Entry) string {
	if text := strings.TrimSpace(entry.Result); text != "" {
		return text
	}
	if entry.Kind == store.KindRewrite && entry.PromptText != "" {
		return strings.TrimSpace(entry.PromptText)
	}
	return strings.TrimSpace(entry.RawText)
}

func historyEntryRawCopy(entry store.Entry) string {
	raw := strings.TrimSpace(entry.RawText)
	if entry.Kind == store.KindRewrite && entry.PromptText != "" {
		raw = strings.TrimSpace(entry.PromptText)
	}
	if raw != historyEntryCopyText(entry) {
		return raw
	}
	return ""
}

func historyRetryWanted(translator *i18n.Translator, entry store.Entry) bool {
	_, failed := uitext.EntryTitleFor(translator, entry)
	return failed
}

func buildHistoryRetryViewState(translator *i18n.Translator, entry store.Entry, retry entryRetry) historyRetryViewState {
	wanted := historyRetryWanted(translator, entry)
	label := translator.T("Transcribe again")
	if wanted {
		label = translator.T("Retry")
	}
	state := historyRetryViewState{
		Available: entry.Audio != "", Wanted: wanted, Active: retry.id == entry.ID, Label: label, Disabled: retry.id != "",
	}
	if state.Active {
		state.Stage = string(retry.stage)
		state.StageText = translator.T("Recognising…")
		if retry.stage == "composing" {
			state.StageText = translator.T("Cleaning up…")
		}
	}
	return state
}

func buildHistoryEmptyViewState(translator *i18n.Translator, kind store.Kind, query string) *historyEmptyViewState {
	if query != "" {
		if runes := []rune(query); len(runes) > 40 {
			query = string(runes[:40]) + "…"
		}
		return &historyEmptyViewState{Search: true, Title: translator.T("Nothing matches “%s”", query), ActionLabel: translator.T("Clear search")}
	}
	state := &historyEmptyViewState{Kind: string(kind)}
	switch kind {
	case "":
		state.Title = translator.T("No history yet")
		state.Body = translator.T("Transcriptions, translations and answers show up here")
		state.ActionLabel = translator.T("Set up Transcribe")
	case store.KindTranslate:
		state.Title = translator.T("No translations yet")
		state.Body = translator.T("Translations show up here with their source")
		state.ActionLabel = translator.T("Set up Translate")
	case store.KindRewrite:
		state.Title = translator.T("No answers yet")
		state.Body = translator.T("Answers show up here with your instruction")
		state.ActionLabel = translator.T("Set up Ask")
	default:
		state.Title = translator.T("No transcriptions yet")
		state.Body = translator.T("Each result shows up here")
		state.ActionLabel = translator.T("Set up Transcribe")
	}
	return state
}

func buildHistoryDetailViewState(translator *i18n.Translator, input historyDetailStateInput, now time.Time) *historyDetailViewState {
	entry := input.Entry
	state := &historyDetailViewState{
		ID: entry.ID, Meta: historyMeta(translator, entry, now), CopyText: historyEntryCopyText(entry),
		CanReveal: entry.Audio != "", Transcript: entry.Kind == store.KindTranscribe,
		ReadingFont: input.ReadingFont,
		Retry:       buildHistoryRetryViewState(translator, entry, input.Retry),
	}
	addTextBlock := func(key, title, copyLabel, text string) {
		if text = strings.TrimSpace(text); text != "" {
			state.TextBlocks = append(state.TextBlocks, historyTextBlockViewState{Key: key, Title: title, CopyLabel: copyLabel, Text: text})
		}
	}
	result := entry.Result
	streaming := input.Retry.id == entry.ID && strings.TrimSpace(input.Retry.draft) != ""
	if streaming {
		result = input.Retry.draft // a retry's answer as the model writes it
	}
	title, failed := uitext.EntryTitleFor(translator, entry)
	failed = failed && !streaming
	if failed {
		state.Failed, state.Reason = title, historyReason(translator, entry)
		if state.Retry.Available {
			state.RetryButton = state.Retry.Label
			if !entry.AudioUntil.IsZero() {
				state.Kept = translator.T("The recording is kept until %s, so you can retry.", translator.DayAt(entry.AudioUntil, now))
			}
		}
	}
	addTextBlock("hist-result", "", translator.T("Copy result"), result)
	if len(state.TextBlocks) > 0 {
		state.TextBlocks[0].Formatted, state.TextBlocks[0].Streaming = true, streaming
	}
	said, saidCopy := entry.RawText, translator.T("Copy recognised text")
	if entry.PromptText != "" {
		said, saidCopy = entry.PromptText, translator.T("Copy instruction")
	}
	if strings.TrimSpace(said) != strings.TrimSpace(result) {
		addTextBlock("hist-said", translator.T("You said"), saidCopy, said)
	}
	addTextBlock("hist-source", translator.T("Selected text"), translator.T("Copy selected text"), entry.SourceText)
	addTextBlock("hist-typed", translator.T("Typed text"), translator.T("Copy typed text"), entry.TypedText)
	if !failed {
		state.Note = historyNote(translator, entry, input.ASRModel, input.LLMModel)
		if historyAsHeard(entry) && state.Retry.Available {
			state.RetryButton = translator.T("Polish again")
		}
	}
	state.Facts = historyFacts(translator, input, failed, now)
	return state
}

// historyReason is why an entry has no result.
func historyReason(translator *i18n.Translator, entry store.Entry) string {
	switch {
	case entry.Status == store.StatusCancelled:
		return translator.T("You cancelled it before it was finished.")
	case entry.Error != "":
		return uitext.FirstLine(entry.Error)
	}
	return translator.T("The speech model heard no words. The microphone may have been muted.")
}

// historyNote is the line under a result: its models, and what went another
// way than usual.
func historyNote(translator *i18n.Translator, entry store.Entry, asr, llm string) string {
	problem := uitext.FirstLine(entry.Error)
	if historyAsHeard(entry) {
		llm = ""
	}
	var parts []string
	if models := historyModels(translator, entry, asr, llm); models != "" {
		parts = append(parts, models)
	}
	switch {
	case historyAsHeard(entry):
		parts = append(parts, translator.T("Not polished: %s", problem))
	case problem != "":
		parts = append(parts, translator.T("Done, but with a problem: %s", problem))
	}
	if entry.Delivery == "copy" && entry.Kind != store.KindRewrite {
		parts = append(parts, translator.T("No text box had the cursor, so it was copied instead"))
	}
	if len(parts) == 0 {
		return ""
	}
	return uitext.JoinSentences(translator, parts...)
}

// historyFacts are the times and settings an entry has, without what the
// details say already.
func historyFacts(translator *i18n.Translator, input historyDetailStateInput, failed bool, now time.Time) []historyFactViewState {
	entry := input.Entry
	var facts []historyFactViewState
	add := func(label, value string) {
		if value != "" {
			facts = append(facts, historyFactViewState{Label: label, Value: value})
		}
	}
	add(translator.T("Time"), translator.DateTimeAt(entry.CreatedAt, now))
	add(translator.T("Website"), entry.URLHost)
	if entry.InsertedName != "" {
		add(translator.T("Typed in"), entry.InsertedName)
	}
	if entry.Kind == store.KindTranslate {
		add(translator.T("Target language"), uitext.TargetLangFor(translator, entry))
	}
	add(translator.T("App rule"), uitext.RuleTextFor(translator, entry))
	if failed {
		add(translator.T("Speech model"), input.ASRModel)
		add(translator.T("Language model"), input.LLMModel)
	}
	add(translator.T("Sound"), uitext.SoundTextFor(translator, entry))
	add(translator.T("Recording"), uitext.RecordingTimeFor(translator, entry))
	add(translator.T("Hearing"), uitext.StageTime(entry.ASRMS))
	wrote := translator.T("Polishing")
	switch entry.Kind {
	case store.KindTranslate:
		wrote = translator.T("Translating")
	case store.KindRewrite:
		wrote = translator.T("Answering")
	}
	add(wrote, uitext.StageTime(entry.LLMMS))
	add(translator.T("Total"), uitext.StageTime(entry.TotalMS))
	return facts
}
