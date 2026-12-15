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
)

type meetingRowViewState struct {
	ID           string `json:"id"`
	Title        string `json:"title"`
	Snippet      string `json:"snippet"`
	StatusCode   string `json:"status_code"`
	StatusLabel  string `json:"status_label"`
	ModeCode     string `json:"mode_code"`
	ClockText    string `json:"clock_text"`
	DurationText string `json:"duration_text"`
	Selected     bool   `json:"selected"`
}

type meetingItemViewState struct {
	Key     string               `json:"key"`
	Heading string               `json:"heading"`
	Meeting *meetingRowViewState `json:"meeting,omitempty"`
}

type meetingSummaryViewState struct {
	Present bool     `json:"present"`
	Title   string   `json:"title"`
	Body    string   `json:"body"`
	Todos   []string `json:"todos"`
	// BodyParts and TodoParts split the text where a named speaker is
	// mentioned, so the name shows in that speaker's colour; nil when no
	// name appears.
	BodyParts []meetingTextPart   `json:"body_parts,omitempty"`
	TodoParts [][]meetingTextPart `json:"todo_parts,omitempty"`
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
	// Zone is the video zone the line is in (1-based; 0: none), Ad that the
	// video's line was taken for an advertisement.
	Zone int  `json:"zone,omitempty"`
	Ad   bool `json:"ad,omitempty"`
	// Block is the zone whose time the line falls in, whoever spoke: a
	// remark made during the video stays inside the zone's block.
	Block int `json:"block,omitempty"`
}

// meetingZoneViewState is a video zone: its lines show as one block.
type meetingZoneViewState struct {
	Confirmed bool   `json:"confirmed"`
	Number    int    `json:"number"`
	Title     string `json:"title"` // "Video 05:12–12:40"
	Lines     int    `json:"lines"`
	StartMS   int64  `json:"start_ms"`
}

type meetingPlaybackViewState struct {
	Available    bool   `json:"available"`
	Playing      bool   `json:"playing"`
	PositionText string `json:"position_text"`
	Highlight    int    `json:"highlight"`
}

const meetingLiveSegmentCap = 200

type meetingDetailViewState struct {
	ID             string                    `json:"id"`
	Title          string                    `json:"title"`
	Meta           string                    `json:"meta"`
	Loading        bool                      `json:"loading"`
	Error          string                    `json:"error"`
	Correcting     bool                      `json:"correcting"`
	Working        *meetingWork              `json:"working,omitempty"`
	Answering      bool                      `json:"answering"`
	CanUseLLM      bool                      `json:"can_use_llm"`
	ShowMore       bool                      `json:"show_more"`
	CanReprocess   bool                      `json:"can_reprocess"`
	CanCorrect     bool                      `json:"can_correct"`
	CanRevealAudio bool                      `json:"can_reveal_audio"`
	CanContinue    bool                      `json:"can_continue"`
	DeleteDisabled bool                      `json:"delete_disabled"`
	HasTranscript  bool                      `json:"has_transcript"`
	SpeakerHelp    bool                      `json:"speaker_help,omitempty"`
	ReadingFont    string                    `json:"reading_font,omitempty"`
	Summary        meetingSummaryViewState   `json:"summary"`
	Chat           []meetingChatViewState    `json:"chat"`
	Segments       []meetingSegmentViewState `json:"segments"`
	Zones          []meetingZoneViewState    `json:"zones,omitempty"`
	Playback       meetingPlaybackViewState  `json:"playback"`
	// Voices are the numbered voices of the other side, for naming them.
	Voices []meetingVoiceViewState `json:"voices,omitempty"`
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
	SettingsAvailable bool                    `json:"settings_available"`
	MeetingCount      int                     `json:"meeting_count"`
	Items             []meetingItemViewState  `json:"items"`
	Detail            *meetingDetailViewState `json:"detail,omitempty"`
}

type meetingPlaybackStateInput struct {
	Position  time.Duration
	Playing   bool
	Highlight int
}

type meetingDetailStateInput struct {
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
	AudioReady     bool
	MTDInstalled   bool // MOSS labels remote speakers after the meeting.
	ReadingFont    string
	Playback       meetingPlaybackStateInput
}

type meetingsViewStateInput struct {
	List       []store.Meeting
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
}

func buildMeetingsViewState(translator *i18n.Translator, input meetingsViewStateInput) meetingsViewState {
	state := meetingsViewState{
		Read: input.Read, Loading: input.Loading, Error: input.Error, Query: input.Query,
		Page: input.Page, HasMore: input.HasMore, Active: input.Active, SettingsAvailable: true, MeetingCount: len(input.List),
	}
	lastGroup := ""
	for index := range input.List {
		stored := input.List[index]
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
		row := &meetingRowViewState{
			ID: stored.ID, Title: meetingDisplayTitle(translator, stored), Snippet: snippet,
			StatusCode: string(stored.Status), StatusLabel: meetingStatusLabel(translator, stored.Status),
			ModeCode: string(stored.Mode), ClockText: stored.CreatedAt.Format("15:04"),
			DurationText: duration, Selected: input.SelectedID == stored.ID,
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
		ID: stored.ID, Title: meetingDisplayTitle(translator, stored), Meta: meetingMeta(translator, stored),
		Loading: input.Loading, Error: input.Error, Correcting: input.Correcting,
		Answering: input.Answering, CanUseLLM: input.CanUseLLM,
		// Transcribing again needs the recording, which a finished meeting
		// keeps only in Recording mode or with Save each recording on.
		CanReprocess:   stored.Status == store.MeetingDone && stored.Audio != "",
		CanCorrect:     stored.Status == store.MeetingDone && input.CanUseLLM && !input.Correcting,
		CanRevealAudio: stored.Audio != "",
		CanContinue:    stored.Status == store.MeetingInterrupted || stored.Status == store.MeetingFinishing,
		DeleteDisabled: input.MeetingActive && stored.Status == store.MeetingRecording,
		HasTranscript:  len(input.Segments) > 0,
		ReadingFont:    input.ReadingFont,
		Playback: meetingPlaybackViewState{
			Available: input.AudioReady, Playing: input.Playback.Playing, Highlight: input.Playback.Highlight,
		},
	}
	// The menu shows only with something in it.
	state.ShowMore = state.CanReprocess || state.CanCorrect || state.CanRevealAudio
	if !input.FinishingSince.IsZero() {
		state.Working = &meetingWork{Doing: "finishing", Since: input.FinishingSince}
	}
	if input.Playback.Position > 0 || input.Playback.Playing {
		state.Playback.PositionText = meeting.FormatPlaybackTime(input.Playback.Position)
	}
	if summary, ok := meeting.ParseStoredSummary(stored.Summary); ok {
		state.Summary = meetingSummaryViewState{Present: true, Title: summary.Title, Body: summary.Body, Todos: summary.Todos}
	}
	for _, message := range input.Chat {
		state.Chat = append(state.Chat, meetingChatViewState{User: message.Role == "user", Text: message.Content})
	}
	names := meetingViewSpeakerNameMap(stored.Speakers)
	if state.Summary.Present {
		state.Summary.BodyParts = meetingNameParts(state.Summary.Body, names)
		for _, todo := range state.Summary.Todos {
			state.Summary.TodoParts = append(state.Summary.TodoParts, meetingNameParts(todo, names))
		}
		if !slices.ContainsFunc(state.Summary.TodoParts, func(parts []meetingTextPart) bool { return parts != nil }) {
			state.Summary.TodoParts = nil
		}
	}
	state.Segments = make([]meetingSegmentViewState, 0, len(input.Segments)+meetingLiveSegmentCap)
	media := meeting.ParseMedia(stored.Media)
	for _, z := range media.Zones {
		state.Zones = append(state.Zones, meetingZoneViewState{Confirmed: true, Number: len(state.Zones) + 1, StartMS: z.StartMS,
			Title: translator.T("Video %s–%s", meeting.FormatPlaybackTime(time.Duration(z.StartMS)*time.Millisecond),
				meeting.FormatPlaybackTime(time.Duration(z.EndMS)*time.Millisecond))})
	}
	for _, z := range media.Candidates {
		state.Zones = append(state.Zones, meetingZoneViewState{Number: len(state.Zones) + 1, StartMS: z.StartMS,
			Title: translator.T("Possible video %s–%s", meeting.FormatPlaybackTime(time.Duration(z.StartMS)*time.Millisecond), meeting.FormatPlaybackTime(time.Duration(z.EndMS)*time.Millisecond))})
	}
	candidates := meeting.Media{Zones: media.Candidates}

	for _, segment := range input.Segments {
		row := meetingSegmentViewStateFromStore(translator, segment, names)
		row.Block = media.Zone(store.SegmentSystem, segment.StartMS, segment.EndMS)
		if row.Block == 0 {
			if candidate := candidates.Zone(store.SegmentSystem, segment.StartMS, segment.EndMS); candidate > 0 {
				row.Block = len(media.Zones) + candidate
			}
		}
		if row.Block > 0 && segment.Source == store.SegmentSystem {
			state.Zones[row.Block-1].Lines++
		}
		if row.Zone = media.Zone(segment.Source, segment.StartMS, segment.EndMS); row.Zone > 0 {
			row.Speaker, row.Me = translator.T("Video"), false
			if row.Ad = media.Ad(segment.Source, segment.StartMS, segment.EndMS); row.Ad {
				row.Speaker = translator.T("Ad")
			}
		}
		state.Segments = append(state.Segments, row)
	}
	state.Voices = meetingVoices(translator, input.Segments, names)
	state.SpeakerHelp = stored.Status == store.MeetingDone && stored.Mode == store.MeetingModeMeeting &&
		!input.MTDInstalled && len(state.Voices) == 0
	return state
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

func meetingDisplayTitle(translator *i18n.Translator, stored store.Meeting) string {
	if stored.Title != "" {
		return stored.Title
	}
	// Named by its start until the summary names it: never "Untitled".
	return translator.T("Meeting at %s", stored.CreatedAt.Format("15:04"))
}

func meetingStatusLabel(translator *i18n.Translator, status store.MeetingStatus) string {
	switch status {
	case store.MeetingRecording, store.MeetingAsking:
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

func meetingMeta(translator *i18n.Translator, stored store.Meeting) string {
	parts := []string{stored.CreatedAt.Format("2006-01-02 15:04")}
	if stored.DurationMS > 0 {
		parts = append(parts, meetingDuration(translator, stored.DurationMS))
	}
	switch stored.Mode {
	case store.MeetingModeSubtitles:
		parts = append(parts, translator.T("System audio only"))
	case store.MeetingModeRecording:
		parts = append(parts, translator.T("Microphone only"))
	default:
		parts = append(parts, translator.T("Microphone and system audio"))
	}
	return strings.Join(parts, " · ")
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
