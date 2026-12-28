package main

import (
	"slices"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

type meetingDemoStep struct {
	label  string
	menu   bool
	click  bool // the text, not a control of that name
	text   string
	export bool // in •••'s Export
}

func TestMeetingDemoActionControls(t *testing.T) {
	for _, test := range []struct {
		name    string
		fixture string
		prepare func(*meetingDemoHost)
		steps   []meetingDemoStep
		want    []string
	}{
		{name: "start", fixture: "en/page-empty", steps: steps("Start meeting"), want: []string{"startMeeting"}},
		{name: "finish", fixture: "en/page-normal", steps: steps("Stop and save"), want: []string{"requestMeetingFinish"}},
		{name: "retry", fixture: "en/page-error", steps: steps("Try again"), want: []string{"loadMeetings"}},
		{name: "search", fixture: "en/page-normal", steps: []meetingDemoStep{{label: "Search meetings", text: "needle"}}, want: []string{`searchMeetings "needle"`}},
		{name: "clear search", fixture: "en/page-search-empty", steps: steps("Clear search"), want: []string{`searchMeetings ""`}},
		{name: "next page", fixture: "en/page-normal", steps: steps("Next page"), want: []string{"showMeetingsPage 1"}},
		{name: "previous page", fixture: "en/page-normal", prepare: func(host *meetingDemoHost) { host.pageUI.page = 1 }, steps: steps("Previous page"), want: []string{"showMeetingsPage 0"}},
		{name: "open detail", fixture: "en/page-normal", steps: []meetingDemoStep{{label: "Fixture recording", click: true}}, want: []string{"openMeetingDetail meeting-recording"}},
		{name: "delete", fixture: "en/detail-normal", steps: moreSteps("Delete meeting…", "Delete meeting"), want: []string{"deleteMeeting detail-1"}},
		{name: "delete cancel", fixture: "en/detail-normal", steps: moreSteps("Delete meeting…", "Cancel")},
		{name: "continue", fixture: "en/detail-interrupted", steps: steps("Continue processing"), want: []string{"continueMeeting detail-1"}},
		{name: "reprocess", fixture: "en/detail-normal", steps: []meetingDemoStep{{label: "More"}, {label: "Reprocess with the speech model", menu: true}}, want: []string{"meetingReprocess detail-1"}},
		{name: "fill missing speaker labels", fixture: "en/detail-normal", prepare: func(host *meetingDemoHost) {
			host.current().state.Page.Detail.CanFillSpeakers = true
		}, steps: moreSteps("Fill missing speaker labels…"), want: []string{"meetingFillSpeakers detail-1"}},
		{name: "correct", fixture: "en/detail-normal", steps: []meetingDemoStep{{label: "More"}, {label: "Correct with the language model", menu: true}}, want: []string{"meetingCorrect detail-1"}},
		{name: "finder", fixture: "en/detail-normal", steps: []meetingDemoStep{{label: "More"}, {label: i18n.Platform("Show in Finder", "Show in File Explorer"), menu: true}}, want: []string{"showMeetingInFinder detail-1"}},
		{name: "regenerate", fixture: "en/detail-normal", steps: moreSteps("Regenerate summary"), want: []string{"regenerateMeetingSummary detail-1"}},
		{name: "follow up", fixture: "en/detail-normal", prepare: func(host *meetingDemoHost) { host.pageUI.detail = &meetingDetailLocalUI{question: "What happened?"} }, steps: steps("Send question"), want: []string{`askMeetingFollowUp detail-1 "What happened?"`}},
		{name: "language models", fixture: "en/detail-empty-no-llm", steps: steps("Set up…"), want: []string{"openMeetingLanguageModels"}},
		{name: "copy", fixture: "en/detail-normal", steps: steps("Transcript", "Copy transcript"), want: []string{"copyMeetingTranscript detail-1"}},
		{name: "export text", fixture: "en/detail-normal", steps: []meetingDemoStep{{label: "More"}, {label: "Export .txt…", export: true}}, want: []string{"saveMeetingExport detail-1 txt"}},
		{name: "export markdown", fixture: "en/detail-normal", steps: []meetingDemoStep{{label: "More"}, {label: "Export Markdown…", export: true}}, want: []string{"saveMeetingExport detail-1 md"}},
		{name: "play", fixture: "en/detail-normal", steps: steps("Play"), want: []string{"toggleMeetingPlayback detail-1"}},
		{name: "name speakers", fixture: "en/detail-speakers-installed", prepare: func(host *meetingDemoHost) {
			host.pageUI.detail = &meetingDetailLocalUI{names: map[string]string{"s1": "  王芳 "}}
		}, steps: steps("Transcript", "Save names"), want: []string{"renameMeetingSpeakers detail-1 map[s1:王芳]"}},
		{name: "name speakers late arrival", fixture: "en/detail-speakers-installed", prepare: func(host *meetingDemoHost) {
			host.pageUI.detail = &meetingDetailLocalUI{names: map[string]string{}}
		}, steps: steps("Transcript", "Save names"), want: nil},
		{name: "name speakers clear", fixture: "en/detail-speakers-installed", prepare: func(host *meetingDemoHost) {
			host.pageUI.detail = &meetingDetailLocalUI{names: map[string]string{"s1": ""}}
		}, steps: steps("Transcript", "Save names"), want: []string{"renameMeetingSpeakers detail-1 map[s1:]"}},
		{name: "name speakers unchanged", fixture: "en/detail-speakers-installed", steps: steps("Transcript", "Name speakers", "Save names"), want: nil},
		{name: "name speakers cancel", fixture: "en/detail-speakers-installed", steps: steps("Transcript", "Name speakers", "Cancel"), want: nil},
		{name: "pause playback", fixture: "en/detail-playing", steps: steps("Pause"), want: []string{"toggleMeetingPlayback detail-1"}},
		{name: "seek first", fixture: "en/detail-normal", steps: steps("Transcript", "00:01 You"), want: []string{"seekMeetingPlayback detail-1 1000"}},
		{name: "seek second", fixture: "en/detail-normal", steps: steps("Transcript", "00:03 Alice"), want: []string{"seekMeetingPlayback detail-1 3000"}},
		{name: "pause", fixture: "en/state-recording-meeting", steps: steps("Pause"), want: []string{"meetingPauseResume"}},
		{name: "resume", fixture: "en/state-paused", steps: steps("Resume"), want: []string{"meetingPauseResume"}},
		{name: "end quiet", fixture: "en/meeting-card-ask-quiet", steps: steps("Stop and save"), want: []string{"answerMeetingCard quiet true"}},
		{name: "keep", fixture: "en/meeting-card-keep", steps: steps("Keep"), want: []string{"answerMeetingCard keep true"}},
		{name: "drop", fixture: "en/state-asking", steps: steps("Discard"), want: []string{"answerMeetingCard keep false"}},
		{name: "mode meeting", fixture: "en/state-recording-captions", steps: steps("Mode: Subtitles", "Meeting"), want: []string{"toggleMeetingMenu 1", "meetingSetModeID meeting"}},
		{name: "mode subtitles", fixture: "en/state-recording-meeting", steps: steps("Mode: Meeting", "Subtitles"), want: []string{"toggleMeetingMenu 1", "meetingSetModeID captions"}},
		{name: "mode voice memo", fixture: "en/state-recording-meeting", steps: steps("Mode: Meeting", "Voice memo"), want: []string{"toggleMeetingMenu 1", "meetingSetModeID recording"}},
		{name: "mode close", fixture: "en/state-recording-meeting", steps: steps("Mode: Meeting", "Mode: Meeting"), want: []string{"toggleMeetingMenu 1", "toggleMeetingMenu 0"}},
		{name: "translate", fixture: "en/state-recording-meeting", steps: steps("Translate each line", "Japanese"), want: []string{"toggleMeetingMenu 3", "meetingSetTargetID ja"}},
		{name: "translate no more", fixture: "en/meeting-card-translated", steps: steps("Translate each line", "Don’t translate"), want: []string{"toggleMeetingMenu 3", "meetingSetTargetID "}},
		{name: "copy live", fixture: "en/state-paused", steps: steps("More", "Copy transcript"), want: []string{"toggleMeetingMenu 2", "chooseMeetingMore copy"}},
		{name: "discard live", fixture: "en/state-recording-meeting", steps: steps("More", "Discard meeting…", "Discard"), want: []string{"toggleMeetingMenu 2", "chooseMeetingMore discard", "answerMeetingCard discard true"}},
		{name: "collapse", fixture: "en/state-recording-meeting", steps: steps("More", "Fold into a pill"), want: []string{"toggleMeetingMenu 2", "chooseMeetingMore fold"}},
		{name: "captions to the top", fixture: "en/state-recording-captions", steps: steps("More", "Move to the top"), want: []string{"toggleMeetingMenu 2", "chooseMeetingMore move"}},
		{name: "no sound", fixture: "en/meeting-card-silent-app", steps: steps("Allow…"), want: []string{"allowMeetingSystemAudio"}},
		{name: "speaker model missing", fixture: "en/problem-speaker-stopped", steps: steps("Download speaker model"), want: []string{"downloadMeetingSpeakerModel"}},
		{name: "speaker model downloading", fixture: "en/speaker-model-downloading", steps: steps("Download speaker model"), want: []string{"downloadMeetingSpeakerModel"}},
		{name: "speaker model download failed", fixture: "en/speaker-model-download-failed", steps: steps("Download speaker model"), want: []string{"downloadMeetingSpeakerModel"}},
		{name: "speaker model start failed", fixture: "en/speaker-model-start-failed", steps: steps("Open Meeting settings"), want: []string{"openMeetingSpeechModels"}},
		{name: "no sound, hidden", fixture: "en/meeting-card-silent-collapsed", steps: steps("No sound from Zoom. Show why"), want: []string{"setMeetingOverlayCollapsed false"}},
		{name: "go on", fixture: "en/meeting-card-stopped", steps: steps("Continue recording"), want: []string{"keepMeetingRecording"}},
		{name: "saved", fixture: "en/meeting-card-saved", steps: steps("Open"), want: []string{"openSavedMeeting"}},
	} {
		t.Run(test.name, func(t *testing.T) {
			host, err := loadMeetingDemoHost("testdata/meeting")
			if err != nil {
				t.Fatal(err)
			}
			selectMeetingDemoFixture(t, host, test.fixture)
			if test.prepare != nil {
				test.prepare(host)
			}
			tester := newMeetingDemoTester(t, host)
			if strings.HasPrefix(test.fixture, "en/page-") {
				tester.SetSize(1000, 1600) // the pager, under the list
				frames(tester)
			}
			for _, step := range test.steps {
				step.label = platformText(step.label)
				if step.click {
					if err := tester.Click(step.label); err != nil {
						t.Fatalf("%s: %v (texts %q)", step.label, err, tester.Texts())
					}
				} else if step.export {
					if err := tester.ChooseMenuItem("Export…", step.label); err != nil {
						t.Fatal(err)
					}
				} else if step.menu {
					if err := tester.ChooseMenuItem(step.label); err != nil {
						t.Fatalf("%s: %v (texts %q)", step.label, err, tester.Texts())
					}
				} else if step.text != "" {
					if err := tester.Click(step.label); err != nil {
						t.Fatalf("%s: %v (texts %q)", step.label, err, tester.Texts())
					}
					tester.Type(step.text)
				} else if err := tester.ClickControl(step.label); err != nil {
					t.Fatalf("%s: %v (controls %q)", step.label, err, tester.AccessLabels())
				}
				frames(tester)
			}
			if !slices.Equal(host.calls, test.want) {
				t.Fatalf("calls %q, want %q", host.calls, test.want)
			}
			switch test.name {
			case "delete cancel":
				if host.pageUI.delID != "" {
					t.Fatal("cancel did not close the delete dialog")
				}
			case "name speakers cancel":
				if host.pageUI.detail.names != nil || tester.HasText("Save names") {
					t.Fatal("cancel did not close the naming panel")
				}
			case "collapse":
				if !host.overlayCollapsed {
					t.Fatal("not folded")
				}
			case "keep recording":
				if tester.HasText("End this meeting?") {
					t.Fatal("still asks")
				}
			}
		})
	}
}

// moreSteps chooses an item of a meeting's •••, then clicks the buttons after it.
func moreSteps(item string, after ...string) []meetingDemoStep {
	return append([]meetingDemoStep{{label: "More"}, {label: item, menu: true}}, steps(after...)...)
}

func steps(labels ...string) []meetingDemoStep {
	steps := make([]meetingDemoStep, len(labels))
	for index, label := range labels {
		steps[index].label = label
	}
	return steps
}
