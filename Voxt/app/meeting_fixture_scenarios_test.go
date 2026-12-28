package main

import (
	"errors"
	"fmt"
	"slices"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meetdetect"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

type meetingFixtureScenario struct {
	name                       string
	kind                       string
	snapshot                   meeting.Snapshot
	page                       meetingsViewStateInput
	err                        error
	ask                        string
	askMenu                    bool
	askCaptions                string // why captions are offered
	card                       meetingCardInput
	history                    historyViewStateInput
	historySettings            historySettingsStateInput
	historyAccess              historyAccessStateInput
	historyProblem             string
	session                    *sessionFixtureScenario
	updates                    updatesViewStateInput
	release                    releaseViewStateInput
	home                       homeViewStateInput
	homeReadiness              homeReadinessInput
	onboarding                 onboardingViewStateInput
	onboardingBlocker          string
	onboardingConflict         bool
	onboardingHint             bool
	appEnhancement             appEnhancementViewStateInput
	appEnhancementURLCheck     bool
	appEnhancementAutoKeyCheck bool
	appEnhancementLibrary      bool
	dictionary                 dictionaryViewStateInput
	notes                      notesViewStateInput
	snippets                   snippetsFixtureInput
	sglivePage                 sgliveFixture
	remote                     remotePageStateInput
	remoteCards                remoteCardsStateInput
	remoteDialog               *remoteDialogStateInput
	remoteDebug                llmDebugStateInput
	models                     modelsViewStateInput
	modelsProblem              string
	feature                    featureFixtureScenarioInput
	settings                   settingsFixtureInput
	meetingSettings            settingsMeetingStateInput
	shortcutPrompt             shortcutPromptFixtureInput
	keyRecorder                keyButtonViewState
	shell                      shellFixtureScenario
}

var meetingFixtureNow = time.Date(2026, time.January, 2, 15, 4, 0, 0, time.UTC)

func meetingFixtureScenarios() []meetingFixtureScenario {
	var scenarios []meetingFixtureScenario
	addOverlay := func(name string, snapshot meeting.Snapshot) {
		scenarios = append(scenarios, meetingFixtureScenario{name: name, kind: "overlay", snapshot: snapshot})
	}
	addOverlay("empty-initial", meeting.Snapshot{})
	for _, state := range []meeting.State{
		meeting.StateIdle, meeting.StateStarting, meeting.StatePaused, meeting.StateAsking,
		meeting.StateDone, meeting.StateDiscarded, meeting.StateFailed, meeting.StateInterrupted,
	} {
		snapshot := meetingFixtureSnapshot()
		snapshot.State = state
		addOverlay("state-"+string(state), snapshot)
	}
	mistake := meetingFixtureSnapshot()
	mistake.State, mistake.Mistake = meeting.StateAsking, true
	addOverlay("meeting-card-keep", mistake)
	for _, mode := range []meeting.Mode{meeting.ModeMeeting, meeting.ModeSubtitles, meeting.ModeCaptions, meeting.ModeRecording} {
		snapshot := meetingFixtureSnapshot()
		snapshot.Mode = mode
		if mode == meeting.ModeCaptions {
			snapshot.Presenting, snapshot.Translate = true, "zh-Hans"
		}
		addOverlay("state-recording-"+string(mode), snapshot)
	}
	finishing := meetingFixtureSnapshot()
	finishing.State, finishing.Stage, finishing.Progress = meeting.StateFinishing, meeting.StageTranscribing, 0.4
	addOverlay("state-finishing", finishing)
	for _, problem := range []struct {
		name string
		key  string
		mode meeting.Mode
	}{
		{"system-silent", meeting.ProblemKeySystemSilent, meeting.ModeMeeting},
		{"live-backlog", meeting.ProblemKeyLiveBacklog, meeting.ModeMeeting},
		{"speaker-stopped", meeting.ProblemKeySpeakerStopped, meeting.ModeMeeting},
		{"disk-low", meeting.ProblemKeyDiskLow, meeting.ModeMeeting},
		{"helper-old", meeting.ProblemKeyHelperOld, meeting.ModeMeeting},
		{"track-degraded-mic", meeting.ProblemKeyTrackDegraded + string(meeting.SourceMic), meeting.ModeSubtitles},
		{"track-degraded-system", meeting.ProblemKeyTrackDegraded + string(meeting.SourceSystem), meeting.ModeRecording},
	} {
		snapshot := meetingFixtureSnapshot()
		snapshot.Mode = problem.mode
		snapshot.Problem = &meeting.Problem{Key: problem.key}
		addOverlay("problem-"+problem.name, snapshot)
	}
	addCard := func(name string, snapshot meeting.Snapshot, input meetingCardInput) {
		scenarios = append(scenarios, meetingFixtureScenario{name: name, kind: "overlay", snapshot: snapshot, card: input})
	}
	for _, speaker := range []struct {
		name   string
		status models.Status
	}{
		{"downloading", models.Status{Downloading: true, Done: 42, Total: 100}},
		{"download-failed", models.Status{Err: errors.New("fixture speaker download failed")}},
		{"start-failed", models.Status{Installed: true}},
	} {
		snapshot := meetingFixtureSnapshot()
		snapshot.SpeakerFailed = true
		snapshot.Problem = &meeting.Problem{Key: meeting.ProblemKeySpeakerStopped}
		addCard("speaker-model-"+speaker.name, snapshot, meetingCardInput{SpeakerModel: speaker.status})
	}
	captions := meetingFixtureSnapshot()
	captions.Mode, captions.Presenting, captions.Translate = meeting.ModeCaptions, true, "zh-Hans"
	addCard("captions-top", captions, meetingCardInput{CaptionsTop: true})
	addCard("captions-collapsed", captions, meetingCardInput{Collapsed: true})
	captions.Captions = []meeting.Caption{{ID: "c1", Text: "Thank you all for coming today.", Translation: "感谢各位今天到场。"}}
	addCard("captions-pair", captions, meetingCardInput{})
	addCard("captions-translation", captions, meetingCardInput{OnlyTranslation: true})
	memo := meetingFixtureSnapshot()
	memo.Mode, memo.Levels = meeting.ModeRecording, map[meeting.Source][]float64{meeting.SourceMic: {.1, .3, .6, .9, .5, .2, .4, .8, .7, .3, .2, .5}}
	addCard("memo-sound", memo, meetingCardInput{})
	memo.State = meeting.StatePaused
	addCard("memo-paused", memo, meetingCardInput{})
	addCard("state-collapsed", meetingFixtureSnapshot(), meetingCardInput{Collapsed: true})
	silent := meetingFixtureSnapshot()
	silent.Problem = &meeting.Problem{Key: meeting.ProblemKeySystemSilent}
	addCard("meeting-card-silent-app", silent, meetingCardInput{App: "Zoom"})
	addCard("meeting-card-silent-collapsed", silent, meetingCardInput{App: "Zoom", Collapsed: true})
	for _, question := range []string{meetingAskQuiet, meetingAskDiscard} {
		addCard("meeting-card-ask-"+question, meetingFixtureSnapshot(), meetingCardInput{Question: question})
	}
	translated := meetingFixtureSnapshot()
	translated.Translate = "zh-Hans"
	addCard("meeting-card-translated", translated, meetingCardInput{})
	addCard("meeting-card-stopped", meetingFixtureSnapshot(), meetingCardInput{Stopped: true})
	addCard("meeting-card-saved", meeting.Snapshot{ID: "meeting", State: meeting.StateDone}, meetingCardInput{After: true, Saved: true})

	scenarios = append(scenarios,
		meetingFixtureScenario{name: "ask-normal", kind: "meeting-ask", ask: meetdetect.Zoom},
		meetingFixtureScenario{name: "ask-menu", kind: "meeting-ask", ask: meetdetect.Meet, askMenu: true},
		meetingFixtureScenario{name: "ask-captions", kind: "meeting-ask", askCaptions: "You’re presenting in %s"},
		meetingFixtureScenario{name: "ask-captions-menu", kind: "meeting-ask", askCaptions: "A video is playing in %s", askMenu: true},
		meetingFixtureScenario{name: "ask-chat-menu", kind: "meeting-ask", ask: meetdetect.Slack, askMenu: true},
	)

	for _, scenario := range []struct {
		name  string
		error error
	}{
		{"model-not-downloaded", local.ErrNotInstalled},
		{"busy", meeting.ErrBusy},
		{"model-unavailable", &meeting.StartError{Source: meeting.SourceMic, Err: errors.New("load failed"), Guidance: meeting.GuidanceModel}},
		{"mic-unavailable", &meeting.StartError{Source: meeting.SourceMic, Err: errors.New("microphone failed"), Guidance: meeting.GuidanceMic}},
		{"system-unavailable", &meeting.StartError{Source: meeting.SourceSystem, Err: errors.New("system failed"), Guidance: meeting.GuidanceSystem}},
		{"mic-denied", &meeting.StartError{Source: meeting.SourceMic, Err: &proto.Error{Code: proto.CodePermissionDenied}, Guidance: meeting.GuidanceMic}},
		{"system-denied", &meeting.StartError{Source: meeting.SourceSystem, Err: &proto.Error{Code: proto.CodePermissionDenied}, Guidance: meeting.GuidanceSystem}},
		{"generic", errors.New("disk full")},
	} {
		scenarios = append(scenarios, meetingFixtureScenario{name: "start-" + scenario.name, kind: "start", err: scenario.error})
	}
	// The voice surfaces' building blocks (voice_primitives_demo.go).
	scenarios = append(scenarios, meetingFixtureScenario{name: "voice-primitives", kind: "voice-primitives"})

	for _, scenario := range []struct {
		name   string
		mutate func(*meetingsViewStateInput)
	}{
		{"page-loading", func(input *meetingsViewStateInput) { input.Read, input.Loading = false, true }},
		{"page-empty", func(input *meetingsViewStateInput) {
			input.List, input.Active = nil, false
			input.NextContext = "Roadmap review with Priya. Terms: SGLang, Voxt." // the field shows between meetings
		}},
		{"page-normal", func(input *meetingsViewStateInput) {}},
		{"page-error", func(input *meetingsViewStateInput) { input.Error = "fixture read failed" }},
		{"page-search-empty", func(input *meetingsViewStateInput) { input.Query, input.List = "missing", nil }},
		{"page-search-match", func(input *meetingsViewStateInput) {
			input.Query = "needle"
			input.Lines = map[string]string{"meeting-done": "a needle in the transcript"}
		}},
		{"detail-loading", func(input *meetingsViewStateInput) {
			input.Detail = &meetingDetailStateInput{Meeting: meetingFixtureDetailMeeting(), Loading: true}
		}},
		{"detail-error", func(input *meetingsViewStateInput) {
			input.Detail = &meetingDetailStateInput{Meeting: meetingFixtureDetailMeeting(), Error: "fixture detail failed"}
		}},
		{"detail-interrupted", func(input *meetingsViewStateInput) {
			input.Detail = meetingFixtureDetailInput()
			input.Detail.Meeting.Status = store.MeetingInterrupted
		}},
		{"detail-finishing", func(input *meetingsViewStateInput) {
			input.Detail = meetingFixtureDetailInput()
			input.Detail.Meeting.Status = store.MeetingFinishing
			input.Detail.MeetingActive, input.Detail.FinishingSince = true, meetingFixtureNow // the spinner and the time since finishing began
		}},
		{"detail-empty-no-llm", func(input *meetingsViewStateInput) {
			stored := meetingFixtureDetailMeeting()
			stored.Summary, stored.Chat = "", ""
			input.Detail = &meetingDetailStateInput{Meeting: stored}
		}},
		{"detail-normal", func(input *meetingsViewStateInput) { input.Detail = meetingFixtureDetailInput() }},
		{"detail-speakers-installed", func(input *meetingsViewStateInput) {
			input.Detail = meetingFixtureDetailInput()
			input.Detail.MTDInstalled = true // no "Download MOSS-Transcribe-Diarize" hint
		}},
		{"detail-correcting", func(input *meetingsViewStateInput) {
			input.Detail = meetingFixtureDetailInput()
			input.Detail.Correcting = true
			input.Detail.Meeting.Context = "Roadmap review with Priya. Terms: SGLang, Voxt." // its own context, unfolded in the demo
		}},
		{"detail-answering", func(input *meetingsViewStateInput) {
			input.Detail = meetingFixtureDetailInput()
			input.Detail.Answering = true
		}},
		{"detail-playing", func(input *meetingsViewStateInput) {
			input.Detail = meetingFixtureDetailInput()
			input.Detail.Playback = meetingPlaybackStateInput{Position: 65 * time.Second, Playing: true, Highlight: 1}
		}},
	} {
		input := meetingFixturePageInput()
		scenario.mutate(&input)
		if len(input.List) == 0 {
			input.HasMore = false
		}
		input.HasMore = input.HasMore && scenario.name == "page-normal"
		if input.HasMore {
			for len(input.List) < meetingsPageSize {
				index := len(input.List)
				input.List = append(input.List, store.Meeting{ID: fmt.Sprintf("meeting-page-%d", index), CreatedAt: meetingFixtureNow.Add(-time.Duration(index) * 24 * time.Hour), Status: store.MeetingDone, Mode: store.MeetingModeMeeting})
			}
		}
		if input.Detail != nil {
			input.SelectedID = input.Detail.Meeting.ID
			if !slices.ContainsFunc(input.List, func(stored store.Meeting) bool { return stored.ID == input.Detail.Meeting.ID }) {
				index := slices.IndexFunc(input.List, func(stored store.Meeting) bool {
					return stored.CreatedAt.Before(input.Detail.Meeting.CreatedAt) || stored.CreatedAt.Equal(input.Detail.Meeting.CreatedAt) && stored.ID < input.Detail.Meeting.ID
				})
				if index < 0 {
					index = len(input.List)
				}
				input.List = slices.Insert(input.List, index, input.Detail.Meeting)
			}
		}
		scenarios = append(scenarios, meetingFixtureScenario{name: scenario.name, kind: "page", page: input})
	}
	scenarios = append(scenarios, historyFixtureScenarios()...)
	scenarios = appendSessionFixtureScenarios(scenarios)
	scenarios = append(scenarios, updatesFixtureScenarios()...)
	scenarios = append(scenarios, homeFixtureScenarios()...)
	scenarios = append(scenarios, onboardingFixtureScenarios()...)
	scenarios = append(scenarios, appEnhancementFixtureScenarios()...)

	scenarios = append(scenarios, dictionaryFixtureScenarios()...)
	scenarios = append(scenarios, snippetsFixtureScenarios()...)
	scenarios = append(scenarios, sglivePageFixtureScenarios()...)
	scenarios = append(scenarios, remoteFixtureScenarios()...)
	scenarios = append(scenarios, modelsFixtureScenarios()...)
	scenarios = append(scenarios, featureFixtureScenarios()...)
	scenarios = append(scenarios, settingsFixtureScenarios()...)
	scenarios = append(scenarios, shellFixtureScenarios()...)
	return scenarios
}

func meetingFixtureSnapshot() meeting.Snapshot {
	return meeting.Snapshot{
		ID: "fixture-live", Mode: meeting.ModeMeeting, State: meeting.StateRecording,
		Started: meetingFixtureNow.Add(-time.Hour), Elapsed: 65*time.Minute + 2*time.Second,
		Levels: map[meeting.Source][]float64{
			meeting.SourceMic: {0.1, 0.4, 0.8}, meeting.SourceSystem: {0.2, 0.5, 0.7},
		},
		Live: map[meeting.Source]string{meeting.SourceMic: "still listening", meeting.SourceSystem: "system live"},
		Segments: []meeting.Segment{
			{ID: "segment-mic", Source: meeting.SourceMic, Speaker: "me", Start: time.Second, End: 2 * time.Second, Text: "First part", Final: true, StoreIdx: 0},
			{ID: "segment-system", Source: meeting.SourceSystem, Speaker: "s1", Start: 3 * time.Second, End: 4 * time.Second, Text: "A complete answer.", Final: true, StoreIdx: 1},
		},
	}
}

func meetingFixturePageInput() meetingsViewStateInput {
	return meetingsViewStateInput{
		List: meetingFixtureStoredMeetings(), Read: true, Query: "", Page: 0, HasMore: true,
		Active: true, SelectedID: "meeting-done", Live: meetingFixtureSnapshot(), Now: meetingFixtureNow,
	}
}

func meetingFixtureStoredMeetings() []store.Meeting {
	statuses := []store.MeetingStatus{
		store.MeetingRecording, store.MeetingInterrupted, store.MeetingAsking,
		store.MeetingFinishing, store.MeetingDone, store.MeetingFailed,
	}
	modes := []store.MeetingMode{store.MeetingModeMeeting, store.MeetingModeSubtitles, store.MeetingModeRecording}
	var meetings []store.Meeting
	for index, status := range statuses {
		id := "meeting-" + string(status)
		title := ""
		if index%2 == 0 {
			title = "Fixture " + string(status)
		}
		meetings = append(meetings, store.Meeting{
			ID: id, CreatedAt: meetingFixtureNow.Add(-time.Duration(index) * 24 * time.Hour),
			Status: status, Mode: modes[index%len(modes)], Title: title, DurationMS: int64(index+1) * 60_000,
		})
	}
	return meetings
}

func meetingFixtureDetailMeeting() store.Meeting {
	summary, _ := (meeting.Summary{
		Title: "Fixture summary", Body: "A generated summary.\nSecond line.", Todos: []string{"Follow up"},
		GeneratedAt: meetingFixtureNow,
	}).EncodeJSON()
	chat, _ := meeting.EncodeChatMessages([]meeting.ChatMessage{{Role: "user", Content: "What happened?"}, {Role: "assistant", Content: "A generated answer."}})
	return store.Meeting{
		ID: "detail-1", CreatedAt: meetingFixtureNow.Add(-time.Hour), Status: store.MeetingDone,
		Mode: store.MeetingModeMeeting, Title: "Detailed meeting", DurationMS: 3_900_000,
		Speakers: `{"s1":"Alice"}`, Summary: summary, Chat: chat, Audio: "detail-audio",
	}
}

func meetingFixtureDetailInput() *meetingDetailStateInput {
	chat, _ := meeting.ParseChatMessages(meetingFixtureDetailMeeting().Chat)
	return &meetingDetailStateInput{
		Meeting: meetingFixtureDetailMeeting(), Chat: chat, CanUseLLM: true, AudioReady: true,
		Segments: []store.MeetingSegment{
			{Idx: 0, Source: store.SegmentMic, Speaker: "me", StartMS: 1000, EndMS: 2000, Text: "Microphone text", Translation: "麦克风文本", Final: true},
			{Idx: 1, Source: store.SegmentSystem, Speaker: "s1", StartMS: 3000, EndMS: 4000, Text: "System text", Final: true},
		},
		Playback: meetingPlaybackStateInput{Highlight: -1},
	}
}
