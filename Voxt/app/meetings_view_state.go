package main

import (
	"encoding/json"
	"slices"
	"sort"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

type meetingRowViewState struct {
	ID           string `json:"id"`
	Title        string `json:"title"`
	Snippet      string `json:"snippet"`
	StatusCode   string `json:"status_code"`
	StatusLabel  string `json:"status_label"`
	Recording    bool   `json:"recording"`
	ModeCode     string `json:"mode_code"`
	ClockText    string `json:"clock_text"`
	DurationText string `json:"duration_text"`
	StoppedText  string `json:"stopped_text,omitempty"`  // when an interrupted meeting stopped
	SpeakersText string `json:"speakers_text,omitempty"` // "3 speakers", once they are told apart
	Selected     bool   `json:"selected"`
}

type meetingItemViewState struct {
	Key     string               `json:"key"`
	Heading string               `json:"heading"`
	Meeting *meetingRowViewState `json:"meeting,omitempty"`
}

type meetingSummaryViewState struct {
	Present   bool     `json:"present"`
	Title     string   `json:"title"`
	Body      string   `json:"body"`
	Takeaways []string `json:"takeaways,omitempty"`
	Todos     []string `json:"todos"`
	// BodyParts, TakeawayParts and TodoParts split the text where a named
	// speaker is mentioned, so the name shows in that speaker's colour; nil
	// when no name appears.
	BodyParts     []meetingTextPart   `json:"body_parts,omitempty"`
	TakeawayParts [][]meetingTextPart `json:"takeaway_parts,omitempty"`
	TodoParts     [][]meetingTextPart `json:"todo_parts,omitempty"`
	// Pending: the meeting just ended and its summary is being written.
	Pending bool `json:"pending,omitempty"`
	// Draft is the summary as the model writes it (meetings_summary_typing.go),
	// kept until the written one is read back.
	Draft *meetingSummaryDraft `json:"draft,omitempty"`
}

type meetingSummaryDraft struct {
	Title string `json:"title"`
	Body  string `json:"body"`
}

// meetingWork is what the app is still doing with a meeting that ended: the
// detail shows a spinner and the time since the meeting ended.
type meetingWork struct {
	Doing string    `json:"doing"` // "finishing" the recording or writing its "summary"
	Since time.Time `json:"since,omitzero"`
	// Percent: how far the final pass is, shown from 1.
	Percent int `json:"percent,omitempty"`
}

// meetingTextPart is a run of summary text; Speaker is set on a name.
type meetingTextPart struct {
	Text    string `json:"text"`
	Speaker string `json:"speaker,omitempty"`
}

type meetingChatViewState struct {
	User bool   `json:"user"`
	Text string `json:"text"`
}

type meetingSegmentViewState struct {
	Key         string `json:"key"`
	Index       int    `json:"index"`
	StartMS     int64  `json:"start_ms"`
	TimeText    string `json:"time_text"`
	Speaker     string `json:"speaker"`
	SpeakerID   string `json:"speaker_id"`
	Me          bool   `json:"me"`
	Text        string `json:"text"`
	Translation string `json:"translation"`
	Source      string `json:"source"`
}

type meetingPlaybackViewState struct {
	Available    bool   `json:"available"`
	Playing      bool   `json:"playing"`
	PositionText string `json:"position_text"`
	PositionMS   int64  `json:"position_ms,omitempty"`
	LengthMS     int64  `json:"length_ms,omitempty"`
	LengthText   string `json:"length_text,omitempty"`
	Highlight    int    `json:"highlight"`
}

const meetingLiveSegmentCap = 200

type meetingDetailViewState struct {
	ID                 string                    `json:"id"`
	Title              string                    `json:"title"`
	Meta               string                    `json:"meta"`
	Live               bool                      `json:"live,omitempty"`         // being recorded
	Stopped            bool                      `json:"stopped,omitempty"`      // live, and saved: it can still go on
	Untranslated       bool                      `json:"untranslated,omitempty"` // being recorded without translation
	Loading            bool                      `json:"loading"`
	Error              string                    `json:"error"`
	Correcting         bool                      `json:"correcting"`
	Working            *meetingWork              `json:"working,omitempty"`
	DraftAnswer        string                    `json:"draft_answer,omitempty"`
	Answering          bool                      `json:"answering"`
	CanUseLLM          bool                      `json:"can_use_llm"`
	ShowMore           bool                      `json:"show_more"`
	CanReprocess       bool                      `json:"can_reprocess"`
	CanReprocessSpeech bool                      `json:"can_reprocess_speech,omitempty"`
	CanCorrect         bool                      `json:"can_correct"`
	CanRevealAudio     bool                      `json:"can_reveal_audio"`
	CanContinue        bool                      `json:"can_continue"`
	DeleteDisabled     bool                      `json:"delete_disabled"`
	HasTranscript      bool                      `json:"has_transcript"`
	SpeakerHelp        bool                      `json:"speaker_help,omitempty"`
	ReadingFont        string                    `json:"reading_font,omitempty"`
	Summary            meetingSummaryViewState   `json:"summary"`
	Chat               []meetingChatViewState    `json:"chat"`
	Segments           []meetingSegmentViewState `json:"segments"`
	Playback           meetingPlaybackViewState  `json:"playback"`

	CanFillSpeakers bool `json:"can_fill_speakers,omitempty"`
	Filling         bool `json:"filling,omitempty"`
	// Voices are the numbered voices of the other side, for naming them.
	Voices []meetingVoiceViewState `json:"voices,omitempty"`
	// NoSpeakers: only the microphone was heard, so lines name nobody.
	NoSpeakers bool `json:"no_speakers,omitempty"`
	// Context is what the user wrote for this meeting (store.Meeting.Context).
	Context string `json:"context,omitempty"`
}

// meetingVoiceViewState is one voice in the naming panel.
type meetingVoiceViewState struct {
	ID     string `json:"id"`
	Label  string `json:"label"`
	Name   string `json:"name"`
	Sample string `json:"sample"`
}

type meetingsViewState struct {
	Read              bool                    `json:"read"`
	Loading           bool                    `json:"loading"`
	Error             string                  `json:"error"`
	Query             string                  `json:"query"`
	Page              int                     `json:"page"`
	HasMore           bool                    `json:"has_more"`
	Active            bool                    `json:"active"`
	Stopped           bool                    `json:"stopped,omitempty"` // the active one, as in its detail
	SettingsAvailable bool                    `json:"settings_available"`
	MeetingCount      int                     `json:"meeting_count"`
	Items             []meetingItemViewState  `json:"items"`
	Detail            *meetingDetailViewState `json:"detail,omitempty"`
	// NextContext is the context written for the next meeting (settings).
	NextContext string `json:"next_context,omitempty"`
}

type meetingPlaybackStateInput struct {
	Position  time.Duration
	Playing   bool
	Highlight int
}

type meetingDetailStateInput struct {
	VoiceMatching, Filling bool

	Meeting       store.Meeting
	Segments      []store.MeetingSegment
	Chat          []meeting.ChatMessage
	Loading       bool
	Answering     bool
	Correcting    bool
	Error         string
	CanUseLLM     bool
	MeetingActive bool
	// FinishingSince: when this meeting began finishing, while it does.
	FinishingSince time.Time
	// FinishingPercent: how far its final pass is, 0 to 100.
	FinishingPercent int
	AudioReady       bool
	MTDInstalled     bool // MOSS labels remote speakers after the meeting.
	ReadingFont      string
	// OnNeuralEngine: meetings use the Neural Engine. Reprocess uses it too,
	// and Reprocess with the speech model is offered (meeting_ane.go).
	OnNeuralEngine bool
	Playback       meetingPlaybackStateInput
	Now            time.Time
}

type meetingsViewStateInput struct {
	List       []store.Meeting
	Speakers   map[int64]int // store.Meetings.SpeakerCounts
	Lines      map[string]string
	Read       bool
	Loading    bool
	Error      string
	Query      string
	Page       int
	HasMore    bool
	Active     bool
	SelectedID string
	Live       meeting.Snapshot
	Now        time.Time
	Detail     *meetingDetailStateInput
	// NextContext is settings' context for the next meeting.
	NextContext string
}

func buildMeetingsViewState(translator *i18n.Translator, input meetingsViewStateInput) meetingsViewState {
	state := meetingsViewState{
		Read: input.Read, Loading: input.Loading, Error: input.Error, Query: input.Query,
		Page: input.Page, HasMore: input.HasMore, Active: input.Active, SettingsAvailable: true, MeetingCount: len(input.List),
		NextContext: input.NextContext,
	}
	lastGroup := ""
	for index := range input.List {
		stored := input.List[index]
		if stored.ID == input.Live.ID && input.Live.State.Active() && input.Live.Mode != "" {
			// The row keeps the mode the meeting started in until it ends: show the one recording now.
			stored.Mode = meeting.StoreMode(input.Live.Mode)
		}
		group := meetingGroup(translator, stored.CreatedAt, input.Now)
		if group != lastGroup {
			state.Items = append(state.Items, meetingItemViewState{Key: "head/" + group, Heading: group})
			lastGroup = group
		}
		snippet := input.Lines[stored.ID]
		if snippet == "" {
			snippet = meetingSnippet(translator, stored)
		}
		milliseconds := stored.DurationMS
		if stored.ID == input.Live.ID && input.Live.State.Active() {
			milliseconds = input.Live.Elapsed.Milliseconds()
		}
		duration := ""
		if milliseconds > 0 {
			duration = meetingDuration(translator, milliseconds)
		}
		live := meeting.Mode("")
		if stored.ID == input.Live.ID && input.Live.State.Active() {
			live = input.Live.Mode
		}
		modeCode := string(stored.Mode)
		if live == meeting.ModeCaptions { // stored as a meeting
			modeCode = string(live)
		}
		row := &meetingRowViewState{
			ID: stored.ID, Title: meetingDisplayTitle(translator, stored, live), Snippet: snippet,
			StatusCode: string(stored.Status), StatusLabel: meetingStatusLabel(translator, stored.Status),
			Recording: stored.Status == store.MeetingRecording,
			ModeCode:  modeCode, ClockText: stored.CreatedAt.Format("15:04"),
			DurationText: duration, Selected: input.SelectedID == stored.ID,
		}
		if stored.Status == store.MeetingInterrupted && duration != "" {
			row.StoppedText = translator.T("Stopped at %s", duration)
		}
		if n := input.Speakers[stored.Seq]; n > 1 {
			row.SpeakersText = translator.N(n, "%d speaker", "%d speakers", n)
		}
		state.Items = append(state.Items, meetingItemViewState{Key: stored.ID, Meeting: row})
	}
	if input.Detail != nil {
		state.Detail = buildMeetingDetailViewState(translator, *input.Detail)
	}
	return state
}

func buildMeetingDetailViewState(translator *i18n.Translator, input meetingDetailStateInput) *meetingDetailViewState {
	stored := input.Meeting
	state := &meetingDetailViewState{
		ID: stored.ID, Title: meetingDisplayTitle(translator, stored, ""), Meta: meetingMeta(translator, stored, input.Now),
		Loading: input.Loading, Error: input.Error, Correcting: input.Correcting,
		Answering: input.Answering, CanUseLLM: input.CanUseLLM,
		Filling:         input.Filling,
		CanFillSpeakers: input.VoiceMatching && !input.Filling && !input.Correcting && meeting.CanFillSpeakers(stored, input.Segments),

		// Transcribing again needs the recording, which a finished meeting
		// keeps only in Recording mode or with Save each recording on.
		CanReprocess:   !input.Filling && stored.Status == store.MeetingDone && stored.Audio != "",
		CanCorrect:     !input.Filling && stored.Status == store.MeetingDone && input.CanUseLLM && !input.Correcting,
		CanRevealAudio: stored.Audio != "",
		// Not while the pass runs: the row above the button says so.
		CanContinue:    (stored.Status == store.MeetingInterrupted || stored.Status == store.MeetingFinishing) && input.FinishingSince.IsZero(),
		DeleteDisabled: input.MeetingActive && stored.Status == store.MeetingRecording,
		HasTranscript:  len(input.Segments) > 0,
		ReadingFont:    input.ReadingFont,
		Live:           input.MeetingActive && stored.Status == store.MeetingRecording,
		Context:        stored.Context,
		Playback: meetingPlaybackViewState{
			Available: input.AudioReady, Playing: input.Playback.Playing, Highlight: input.Playback.Highlight,
			PositionMS: input.Playback.Position.Milliseconds(), LengthMS: stored.DurationMS, LengthText: meeting.FormatPlaybackTime(time.Duration(stored.DurationMS) * time.Millisecond),
		},
	}
	state.CanReprocessSpeech = state.CanReprocess && input.OnNeuralEngine
	state.ShowMore = true // Dictionary… is always in the menu
	if !input.FinishingSince.IsZero() {
		state.Working = &meetingWork{Doing: "finishing", Since: input.FinishingSince, Percent: input.FinishingPercent}
	}
	if input.Playback.Position > 0 || input.Playback.Playing {
		state.Playback.PositionText = meeting.FormatPlaybackTime(input.Playback.Position)
	}
	if summary, ok := meeting.ParseStoredSummary(stored.Summary); ok {
		state.Summary = meetingSummaryViewState{Present: true, Title: summary.Title, Body: summary.Body, Takeaways: summary.Takeaways, Todos: summary.Todos}
	}
	for _, message := range input.Chat {
		state.Chat = append(state.Chat, meetingChatViewState{User: message.Role == "user", Text: message.Content})
	}
	names := meetingViewSpeakerNameMap(stored.Speakers)
	if state.Summary.Present {
		state.Summary.BodyParts = meetingNameParts(state.Summary.Body, names)
		state.Summary.TakeawayParts = meetingListParts(state.Summary.Takeaways, names)
		state.Summary.TodoParts = meetingListParts(state.Summary.Todos, names)
	}
	state.Segments = make([]meetingSegmentViewState, 0, len(input.Segments)+meetingLiveSegmentCap)
	for _, segment := range input.Segments {
		state.Segments = append(state.Segments, meetingSegmentViewStateFromStore(translator, segment, names))
	}
	if state.NoSpeakers = !meetingOthersSpoke(input.Segments); !state.NoSpeakers {
		state.Voices = meetingVoices(translator, input.Segments, names)
	}
	state.SpeakerHelp = stored.Status == store.MeetingDone && (stored.Mode == store.MeetingModeMeeting || stored.Mode == store.MeetingModeImport) &&
		!input.MTDInstalled && len(state.Voices) == 0 && !(state.NoSpeakers && len(input.Segments) > 0)
	return state
}

func meetingOthersSpoke(segments []store.MeetingSegment) bool {
	return slices.ContainsFunc(segments, func(s store.MeetingSegment) bool {
		return meeting.Others(meeting.Source(s.Source), s.Speaker, s.Text)
	})
}

// meetingVoices lists the numbered voices (s1, s2…) in order, each with the
// first thing it said, so the user can tell who is who.
func meetingVoices(translator *i18n.Translator, segments []store.MeetingSegment, names map[string]string) []meetingVoiceViewState {
	var voices []meetingVoiceViewState
	seen := map[string]bool{}
	for _, segment := range segments {
		id := segment.Speaker
		if seen[id] || !meeting.IsNumberedSpeaker(id) {
			continue
		}
		seen[id] = true
		sample := []rune(strings.TrimSpace(segment.Text))
		if len(sample) > 60 {
			sample = append(sample[:60], '…')
		}
		voices = append(voices, meetingVoiceViewState{ID: id, Label: translator.T("Speaker %s", id[1:]), Name: names[id], Sample: string(sample)})
	}
	sort.SliceStable(voices, func(i, j int) bool {
		a, _ := strconv.Atoi(voices[i].ID[1:])
		b, _ := strconv.Atoi(voices[j].ID[1:])
		return a < b
	})
	return voices
}

func meetingSegmentViewStateFromStore(translator *i18n.Translator, segment store.MeetingSegment, names map[string]string) meetingSegmentViewState {
	start := time.Duration(segment.StartMS) * time.Millisecond
	return meetingSegmentViewState{
		Key: "seg/" + itoa(segment.Idx), Index: segment.Idx, StartMS: segment.StartMS,
		TimeText: meeting.FormatPlaybackTime(start), Speaker: meetingViewSpeakerText(translator, segment.Speaker, names), SpeakerID: segment.Speaker,
		Me: segment.Speaker == "me", Text: segment.Text, Translation: segment.Translation, Source: string(segment.Source),
	}
}

func meetingTitle(stored store.Meeting) string {
	if stored.Title != "" {
		return stored.Title
	}
	return stored.CreatedAt.Format("2006-01-02 15:04")
}

// meetingDisplayTitle names a meeting by what it is and its start until the
// summary names it: never "Untitled". live is the mode it records in now ("":
// it ended).
func meetingDisplayTitle(translator *i18n.Translator, stored store.Meeting, live meeting.Mode) string {
	clock := stored.CreatedAt.Format("15:04")
	switch {
	case stored.Title != "":
		return stored.Title
	case live == meeting.ModeCaptions || stored.Mode == store.MeetingModeSubtitles:
		return translator.T("Subtitles at %s", clock)
	case live == meeting.ModeRecording || live == "" && stored.Mode == store.MeetingModeRecording:
		return translator.T("Voice memo at %s", clock)
	}
	return translator.T("Meeting at %s", clock)
}

// meetingLiveMeta says what the meeting s records, and how long it has. app is the call's.
func meetingLiveMeta(translator *i18n.Translator, s meeting.Snapshot, app string) string {
	elapsed := formatMeetingOverlayElapsed(s.Elapsed)
	switch {
	case s.State == meeting.StateStarting || len(s.Segments)+len(s.Live) == 0 && s.Elapsed < time.Minute:
		return translator.T("Recording, just started")
	case s.State == meeting.StatePaused:
		return translator.T("Paused, %s", elapsed)
	case s.Mode == meeting.ModeRecording:
		return translator.T("Recording your microphone, %s", elapsed)
	case app == "":
		return translator.T("Recording you and the other apps, %s", elapsed)
	}
	return translator.T("Recording you and %s, %s", app, elapsed)
}

func meetingStatusLabel(translator *i18n.Translator, status store.MeetingStatus) string {
	switch status {
	case store.MeetingRecording:
		return translator.T("Recording")
	case store.MeetingAsking:
		return translator.T("In progress")
	case store.MeetingInterrupted:
		return translator.T("Interrupted")
	case store.MeetingFinishing:
		return translator.T("Finishing")
	case store.MeetingFailed:
		return translator.T("Failed")
	default:
		return ""
	}
}

// meetingMeta is when a meeting was and how long: "Yesterday 10:00, 32 min".
func meetingMeta(translator *i18n.Translator, stored store.Meeting, now time.Time) string {
	day := stored.CreatedAt.Format("2006-01-02")
	if group := meetingGroup(translator, stored.CreatedAt, now); group == translator.T("Today") || group == translator.T("Yesterday") {
		day = group
	}
	parts := []string{day + " " + stored.CreatedAt.Format("15:04")}
	if stored.DurationMS > 0 {
		parts = append(parts, meetingDuration(translator, stored.DurationMS))
	}
	return uitext.JoinFor(translator, parts...)
}

func meetingDuration(translator *i18n.Translator, milliseconds int64) string {
	minutes := int((time.Duration(milliseconds)*time.Millisecond + 30*time.Second) / time.Minute)
	switch {
	case minutes < 1:
		return translator.T("Under a minute")
	case minutes < 60:
		return translator.T("%d min", minutes)
	default:
		return translator.T("%d h %d min", minutes/60, minutes%60)
	}
}

func meetingGroup(translator *i18n.Translator, at, now time.Time) string {
	year, month, day := now.Date()
	today := time.Date(year, month, day, 0, 0, 0, 0, now.Location())
	switch {
	case !at.Before(today):
		return translator.T("Today")
	case !at.Before(today.AddDate(0, 0, -1)):
		return translator.T("Yesterday")
	case !at.Before(today.AddDate(0, 0, -7)):
		return translator.T("Previous 7 days")
	default:
		return at.Format("2006-01")
	}
}

func meetingSnippet(translator *i18n.Translator, stored store.Meeting) string {
	if summary, ok := meeting.ParseStoredSummary(stored.Summary); ok {
		if line, _, _ := strings.Cut(strings.TrimSpace(summary.Body), "\n"); line != "" {
			return strings.TrimLeft(line, "-*# ")
		}
	}
	switch stored.Mode {
	case store.MeetingModeSubtitles:
		return translator.T("System audio only")
	case store.MeetingModeRecording:
		return translator.T("Microphone only")
	case store.MeetingModeImport:
		return translator.T("Imported recording")
	default:
		return translator.T("Microphone and system audio")
	}
}

func meetingViewSpeakerNameMap(raw string) map[string]string {
	names := map[string]string{}
	_ = json.Unmarshal([]byte(raw), &names)
	return names
}

func meetingViewSpeakerText(translator *i18n.Translator, speaker string, names map[string]string) string {
	label := meeting.SpeakerLabel(speaker, names)
	switch label {
	case "Me":
		return translator.T("You")
	case "Them":
		return translator.T("Others")
	case "Speaker " + speaker[1:]:
		return translator.T("Speaker %s", speaker[1:])
	default:
		return label
	}
}

// meetingListParts is meetingNameParts for each item of a list; nil when no
// name appears in any.
func meetingListParts(items []string, names map[string]string) [][]meetingTextPart {
	var parts [][]meetingTextPart
	for _, item := range items {
		parts = append(parts, meetingNameParts(item, names))
	}
	if !slices.ContainsFunc(parts, func(p []meetingTextPart) bool { return p != nil }) {
		return nil
	}
	return parts
}

// meetingNameParts splits text at the names of numbered voices (two runes
// or more, longest first); nil when none appears.
func meetingNameParts(text string, names map[string]string) []meetingTextPart {
	type known struct{ name, id string }
	var list []known
	for id, name := range names {
		if id != "me" && utf8.RuneCountInString(strings.TrimSpace(name)) >= 2 {
			list = append(list, known{strings.TrimSpace(name), id})
		}
	}
	sort.Slice(list, func(i, j int) bool {
		if len(list[i].name) != len(list[j].name) {
			return len(list[i].name) > len(list[j].name)
		}
		return list[i].id < list[j].id
	})
	var parts []meetingTextPart
	found := false
	for rest := text; rest != ""; {
		at, hit := -1, known{}
		for _, k := range list {
			if i := strings.Index(rest, k.name); i >= 0 && (at < 0 || i < at) {
				at, hit = i, k
			}
		}
		if at < 0 {
			parts = append(parts, meetingTextPart{Text: rest})
			break
		}
		found = true
		if at > 0 {
			parts = append(parts, meetingTextPart{Text: rest[:at]})
		}
		parts = append(parts, meetingTextPart{Text: hit.name, Speaker: hit.id})
		rest = rest[at+len(hit.name):]
	}
	if !found {
		return nil
	}
	return parts
}
