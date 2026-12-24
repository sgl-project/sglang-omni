package main

import (
	"fmt"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

type meetingModeOptionState struct {
	ID       string `json:"id"`
	Title    string `json:"title"`
	Hint     string `json:"hint"`
	Selected bool   `json:"selected"`
}

type meetingMoreOptionState struct {
	ID       string `json:"id"`
	Label    string `json:"label"`
	Selected bool   `json:"selected"`
	Danger   bool   `json:"danger"`
}

type meetingOverlayViewState struct {
	Visible          bool                          `json:"visible"`
	ID               string                        `json:"id"`
	State            string                        `json:"state"`
	Stage            string                        `json:"stage"`
	Mode             string                        `json:"mode"`
	Progress         float64                       `json:"progress"`
	Collapsed        bool                          `json:"collapsed"`
	ShowBar          bool                          `json:"show_bar"`
	ShowExpanded     bool                          `json:"show_expanded"`
	ShowAsking       bool                          `json:"show_asking"`
	AskingText       string                        `json:"asking_text"`
	AskingHint       string                        `json:"asking_hint"`
	KeepLabel        string                        `json:"keep_label"`
	DiscardLabel     string                        `json:"discard_label"`
	ShowFinishing    bool                          `json:"show_finishing"`
	Live             bool                          `json:"live"`
	Paused           bool                          `json:"paused"`
	Starting         bool                          `json:"starting"`
	StatusText       string                        `json:"status_text"`
	ElapsedText      string                        `json:"elapsed_text"`
	ModeTitle        string                        `json:"mode_title"`
	ModeHint         string                        `json:"mode_hint"`
	FinishingText    string                        `json:"finishing_text"`
	ProblemKey       string                        `json:"problem_key"`
	ProblemText      string                        `json:"problem_text"`
	ShowMicrophone   bool                          `json:"show_microphone"`
	ShowSystem       bool                          `json:"show_system"`
	MicrophoneLevels []float64                     `json:"microphone_levels"`
	SystemLevels     []float64                     `json:"system_levels"`
	Rows             []meetingOverlayTranscriptRow `json:"rows"`
	Modes            []meetingModeOptionState      `json:"modes"`
	Presenting       bool                          `json:"presenting,omitempty"`
	CaptionHover     bool                          `json:"caption_hover,omitempty"`
	CaptionFont      string                        `json:"-"` // the reading font the band measures its lines in
	// TargetTitle opens the language list. Selecting the checked language turns translation off.
	TranslationOn bool                     `json:"translation_on,omitempty"`
	TargetTitle   string                   `json:"target_title,omitempty"`
	Targets       []meetingModeOptionState `json:"targets,omitempty"`
	MoreItems     []meetingMoreOptionState `json:"more_items"`
	CardSize      int                      `json:"card_size"`
	Frame         settings.CardFrame       `json:"-"` // the size the user dragged the card to
}

func buildMeetingOverlayViewState(translator *i18n.Translator, snapshot meeting.Snapshot, collapsed bool, cardSize int) meetingOverlayViewState {
	asking := snapshot.State == meeting.StateAsking
	finishing := snapshot.State == meeting.StateFinishing
	live := snapshot.State == meeting.StateRecording || snapshot.State == meeting.StatePaused
	paused := snapshot.State == meeting.StatePaused
	state := meetingOverlayViewState{
		Visible:          snapshot.State.Active(),
		ID:               snapshot.ID,
		State:            string(snapshot.State),
		Stage:            string(snapshot.Stage),
		Mode:             string(snapshot.Mode),
		Progress:         snapshot.Progress,
		Collapsed:        collapsed,
		ShowBar:          live || snapshot.State == meeting.StateStarting || finishing,
		ShowExpanded:     !collapsed && !asking && !finishing && snapshot.State.Active(),
		ShowAsking:       asking,
		ShowFinishing:    finishing,
		Live:             live,
		Paused:           paused,
		Starting:         snapshot.State == meeting.StateStarting,
		StatusText:       translator.T("Meeting in progress"),
		ElapsedText:      formatMeetingOverlayElapsed(snapshot.Elapsed),
		ModeTitle:        meetingOverlayModeTitle(translator, meetingModeOf(snapshot)),
		Presenting:       snapshot.Presenting,
		ModeHint:         meetingOverlayModeHint(translator, meetingModeOf(snapshot)),
		FinishingText:    meetingOverlayFinishingText(translator, snapshot),
		ShowMicrophone:   snapshot.Mode != meeting.ModeSubtitles,
		ShowSystem:       snapshot.Mode != meeting.ModeRecording,
		MicrophoneLevels: snapshot.Levels[meeting.SourceMic],
		SystemLevels:     snapshot.Levels[meeting.SourceSystem],
		Rows:             meetingOverlayTranscriptRows(translator, snapshot),
		CardSize:         cardSize,
	}
	if paused {
		state.StatusText = translator.T("Meeting paused")
	}
	if asking {
		state.AskingText, state.KeepLabel, state.DiscardLabel = translator.T("Save this meeting?"), translator.T("Save"), translator.T("Discard")
		if snapshot.Mistake {
			// It ended with hardly anything heard (meeting.MistakeWords).
			state.AskingText, state.KeepLabel = translator.T("Started by mistake?"), translator.T("Keep")
			state.AskingHint = translator.T("Only a few words were captured.")
		}
	}
	if snapshot.Problem != nil {
		state.ProblemKey = snapshot.Problem.Key
		state.ProblemText = meetingOverlayStateProblemText(translator, snapshot.Problem.Key)
	} else if snapshot.CaptionMissed {
		state.ProblemKey = "caption_missed"
		state.ProblemText = translator.T("A caption was skipped. Check the meeting language model and connection.")
	}
	for _, mode := range []meeting.Mode{meeting.ModeMeeting, meeting.ModeCaptions, meeting.ModeRecording} {
		option := meetingModeOptionState{
			ID: string(mode), Title: meetingOverlayModeTitle(translator, mode), Hint: meetingOverlayModeHint(translator, mode), Selected: meetingModeOf(snapshot) == mode,
		}
		state.Modes = append(state.Modes, option)
	}
	if live && (snapshot.Presenting || snapshot.Mode == meeting.ModeMeeting || snapshot.Translate != "") {
		state.TargetTitle = translator.T("Translate")
		selected := meetingSelectedTarget(snapshot)
		state.TranslationOn = selected != ""
		auto := translator.T("Automatic")
		if selected == "auto" {
			state.TargetTitle = "→ " + auto
		} else if selected != "" {
			state.TargetTitle = "→ " + compose.LanguageName(selected, translator.Locale())
		}
		state.Targets = append(state.Targets, meetingModeOptionState{ID: "auto", Title: auto, Selected: selected == "auto"})
		for _, code := range compose.TargetLanguages {
			state.Targets = append(state.Targets, meetingModeOptionState{ID: code, Title: compose.LanguageName(code, translator.Locale()), Selected: code == selected})
		}
		state.pinLanguage("en")
		state.pinLanguage(translator.Locale())
		state.pinLanguage("auto")
		state.pinLanguage(selected)
	}
	if paused {
		state.MoreItems = append(state.MoreItems, meetingMoreOptionState{ID: "copy", Label: translator.T("Copy transcript")})
	}
	state.MoreItems = append(state.MoreItems, meetingMoreOptionState{ID: "dictionary", Label: translator.T("Dictionary…")})
	state.MoreItems = append(state.MoreItems, meetingMoreOptionState{ID: "cancel", Label: translator.T("Cancel meeting"), Danger: true})
	return state
}

func meetingSelectedTarget(s meeting.Snapshot) string {
	if s.Translate != "" && s.AutomaticTarget {
		return "auto"
	}
	return s.Translate
}

// pinLanguage preserves the relative order of all other languages.
func (s *meetingOverlayViewState) pinLanguage(code string) {
	if code == "" {
		return
	}
	for i, item := range s.Targets {
		if item.ID == code {
			copy(s.Targets[1:i+1], s.Targets[:i])
			s.Targets[0] = item
			return
		}
	}
}

func meetingOverlayModeTitle(translator *i18n.Translator, mode meeting.Mode) string {
	switch mode {
	case meeting.ModeCaptions:
		return translator.T("Subtitles")
	case meeting.ModeSubtitles:
		return translator.T("System audio only")
	case meeting.ModeRecording:
		return translator.T("Recording")
	default:
		return translator.T("Meeting")
	}
}

func meetingOverlayModeHint(translator *i18n.Translator, mode meeting.Mode) string {
	switch mode {
	case meeting.ModeCaptions:
		return translator.T("Show the latest phrase in a subtitle band")
	case meeting.ModeSubtitles:
		return translator.T("System audio only")
	case meeting.ModeRecording:
		return translator.T("Microphone only")
	default:
		return translator.T("Microphone and system audio")
	}
}

func meetingOverlayFinishingText(translator *i18n.Translator, snapshot meeting.Snapshot) string {
	message := translator.T("Finishing the meeting…")
	switch snapshot.Stage {
	case meeting.StageTranscribing:
		message = translator.T("Finalising")
		if snapshot.Progress > 0 {
			message += fmt.Sprintf(" %.0f%%", snapshot.Progress*100)
		}
	case meeting.StageSummary:
		message = translator.T("Summarising…")
	}
	return message
}

func formatMeetingOverlayElapsed(duration time.Duration) string {
	duration = duration.Round(time.Second)
	if duration < time.Hour {
		return fmt.Sprintf("%d:%02d", int(duration.Minutes()), int(duration.Seconds())%60)
	}
	return fmt.Sprintf("%d:%02d:%02d", int(duration.Hours()), int(duration.Minutes())%60, int(duration.Seconds())%60)
}

// meetingOverlayTranscriptRow is one display row. Key is stable across snapshots.
type meetingOverlayTranscriptRow struct {
	Key       string `json:"key"`
	Who       string `json:"who"`
	SpeakerID string `json:"speaker_id"`
	Text      string `json:"text"`
	// Translation is live translation's line under Text ("" while it is
	// off or the line has none yet).
	Translation string `json:"translation,omitempty"`
	Me          bool   `json:"me"`
	Live        bool   `json:"live"`
	First       bool   `json:"first"`
	Source      string `json:"source"`
}

const meetingOverlayJoinGap = 2 * time.Second

func meetingOverlayTranscriptRows(translator *i18n.Translator, snapshot meeting.Snapshot) []meetingOverlayTranscriptRow {
	var rows []meetingOverlayTranscriptRow
	if snapshot.Presenting {
		// Subtitles: the audience reads the newest pair only, as on a screen.
		if n := len(snapshot.Captions); n > 0 {
			pair := snapshot.Captions[n-1]
			rows = append(rows, meetingOverlayTranscriptRow{
				Key: pair.ID, Text: pair.Text, Translation: pair.Translation,
			})
		}
		return rows
	}
	var lastEnd, systemEnd time.Duration
	add := func(row meetingOverlayTranscriptRow, start time.Duration, joinable bool) {
		if count := len(rows); count > 0 {
			previous := &rows[count-1]
			if previous.SpeakerID == row.SpeakerID {
				if joinable && !previous.Live && !meetingOverlayEndsSentence(previous.Text) && start-lastEnd <= meetingOverlayJoinGap {
					previous.Text = joinMeetingOverlayText(previous.Text, row.Text)
					previous.Translation = joinMeetingOverlayText(previous.Translation, row.Translation)
					return
				}
				row.First = false
				rows = append(rows, row)
				return
			}
		}
		row.First = true
		rows = append(rows, row)
	}
	for _, segment := range snapshot.Segments {
		if strings.TrimSpace(segment.Text) == "" {
			continue
		}
		me := segment.Speaker == "me" || segment.Speaker == "" && segment.Source == meeting.SourceMic
		translation := ""
		if snapshot.Translate != "" {
			translation = strings.TrimSpace(segment.Translation)
		}
		add(meetingOverlayTranscriptRow{
			Key: segment.ID, Who: meetingOverlayNamedSpeaker(translator, segment.Speaker, segment.Source, snapshot.Speakers), Text: segment.Text,
			SpeakerID: meetingSpeakerID(segment.Speaker, me), Translation: translation,
			Me: me, Source: string(segment.Source),
		}, segment.Start, true)
		lastEnd = segment.End
		if segment.Source == meeting.SourceSystem {
			systemEnd = max(systemEnd, segment.End)
		}
	}
	for _, source := range []meeting.Source{meeting.SourceMic, meeting.SourceSystem} {
		if text := snapshot.Live[source]; text != "" {
			speaker := snapshot.LiveSpeakers[source]
			if source == meeting.SourceSystem && !snapshot.StreamSpeakers {
				// The classifier can lag behind a reply or run ahead of a blocked recognizer.
				at := snapshot.SpeakerAt
				if at <= max(systemEnd, snapshot.LiveSystemStart) || at > snapshot.LiveSystemEnd || snapshot.Elapsed-at > 3*time.Second {
					speaker = ""
				}
			}
			add(meetingOverlayTranscriptRow{
				Key: "live/" + string(source), Who: meetingOverlayNamedSpeaker(translator, speaker, source, snapshot.Speakers), Text: text,
				SpeakerID: meetingSpeakerID(speaker, source == meeting.SourceMic),
				Me:        source == meeting.SourceMic, Live: true, Source: string(source),
			}, 0, false)
		}
	}
	return rows
}

func meetingOverlayEndsSentence(text string) bool {
	runes := []rune(strings.TrimRight(text, " \"'”’)）"))
	return len(runes) > 0 && strings.ContainsRune(".?!。？！…", runes[len(runes)-1])
}

func joinMeetingOverlayText(first, second string) string {
	first, second = strings.TrimSpace(first), strings.TrimSpace(second)
	firstRunes, secondRunes := []rune(first), []rune(second)
	if len(firstRunes) == 0 || len(secondRunes) == 0 {
		return first + second
	}
	if firstRunes[len(firstRunes)-1] < 0x2E80 && secondRunes[0] < 0x2E80 {
		return first + " " + second
	}
	return first + second
}

func meetingOverlayStateProblemText(translator *i18n.Translator, key string) string {
	if key == "" {
		return ""
	}
	switch key {
	case meeting.ProblemKeySystemSilent:
		return translator.T("If you see no text when others speak, allow Voxt in System Settings → Privacy & Security → Screen & System Audio Recording.")
	case meeting.ProblemKeyLiveBacklog:
		return translator.T("Live captions are falling behind. The final transcript will catch up after you end the meeting.")
	case meeting.ProblemKeySpeakerStopped:
		return translator.T("Live speaker labels are unavailable. Recording continues. Check the speaker model in Meeting settings before your next meeting.")
	case meeting.ProblemKeyDiskLow:
		return i18n.PlatformFor(translator, "Disk space is running low. End the meeting soon or free space on this Mac.", "Disk space is running low. End the meeting soon or free space on this PC.")
	case meeting.ProblemKeyHelperOld:
		return translator.T("Recording system audio needs a newer Voxt helper. Update Voxt, or record the microphone only.")
	default:
		if strings.HasPrefix(key, meeting.ProblemKeyTrackDegraded) {
			return translator.T("One audio track stopped. Voxt switched to a simpler capture mode.")
		}
		return ""
	}
}

func meetingOverlayNamedSpeaker(translator *i18n.Translator, speaker string, source meeting.Source, names map[string]string) string {
	if speaker == "" && source == meeting.SourceMic {
		speaker = "me"
	}
	return meetingViewSpeakerText(translator, speaker, names)
}

func meetingSpeakerID(speaker string, me bool) string {
	if me {
		return "me"
	}
	return speaker
}
