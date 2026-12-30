package main

import (
	"cmp"
	"context"
	"encoding/json"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/transfer"
	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

type meetingDetail struct {
	id           string
	meeting      store.Meeting
	segments     []store.MeetingSegment
	segmentIndex map[int]int
	chat         []meeting.ChatMessage
	loading      bool
	loadPending  bool
	correcting   bool
	filling      bool
	err          string
	playback     meetingDetailPlayback
	audioReady   bool
	audioProbing bool
	audioProbe   int
	audioDone    chan struct{}
}

// openMeetingDetail goes to a meeting's page.
func (a *app) openMeetingDetail(id string) {
	if id == "" {
		return
	}
	a.showMeetingDetail(id)
	a.navigate(meetingPath(id))
}

// showMeetingDetail reads a meeting, anew if it is the one shown.
func (a *app) showMeetingDetail(id string) {
	a.stopMeetingPlayback()
	a.stopMeetingAudioWatch(a.mv.detail)
	a.mv.detail = &meetingDetail{id: id, loading: true, audioProbe: 1}
	a.mv.detail.playback.highlight = -1
	a.mv.detailView = nil
	a.mvUI.detail = &meetingDetailLocalUI{}
	a.loadMeetingDetail(id)
}

// loadMeetingDetail preserves the open detail's scroll, question and playback.
func (a *app) loadMeetingDetail(id string) {
	repo := a.lib.store.Meetings()
	version := 0
	if detail := a.mv.detail; detail != nil && detail.id == id {
		a.stopMeetingAudioWatch(detail)
		detail.audioProbe++
		detail.loadPending = true
		version = detail.audioProbe
	}
	a.async(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
		defer cancel()
		stored, segments, err := repo.Meeting(ctx, id)
		audioReady := false
		if err == nil {
			// A turn recovered after recording has a new index even in the middle of the meeting.
			if stored.Status == store.MeetingDone {
				slices.SortStableFunc(segments, func(a, b store.MeetingSegment) int { return cmp.Compare(a.StartMS, b.StartMS) })
			}
			audioReady = meeting.AudioFolderReady(filepath.Join(a.dataDir(), "meetings"), stored.Audio)
		}
		a.post(func() {
			detail := a.mv.detail
			if detail == nil || detail.id != id || detail.audioProbe != version {
				return
			}
			detail.loading = false
			detail.loadPending = false
			if err != nil {
				detail.err = err.Error()
				a.rebuildMeetingDetail()
				return
			}
			detail.meeting = stored
			detail.segments = segments
			detail.chat, _ = meeting.ParseChatMessages(stored.Chat)
			detail.segmentIndex = make(map[int]int, len(segments))
			for index, segment := range segments {
				detail.segmentIndex[segment.Idx] = index
			}
			detail.audioReady = audioReady
			a.rebuildMeetingDetail()
			// A live confirmation can arrive while the store read is in flight.
			if stored.Status == store.MeetingRecording && a.meetSnap.ID == id && a.meetSnap.State.Active() {
				a.followMeetingSegments(a.meetSnap.Segments)
			}
		})
	})
}

func (a *app) followMeeting(snapshot, previous meeting.Snapshot) {
	detail := a.mv.detail
	if detail == nil {
		return
	}
	if detail.id == previous.ID && snapshot.ID != previous.ID {
		a.loadMeetingDetail(detail.id)
		return
	}
	if detail.id != snapshot.ID || detail.loading {
		return
	}
	if snapshot.State != previous.State {
		a.loadMeetingDetail(snapshot.ID)
		return
	}
	if !maps.Equal(snapshot.Speakers, previous.Speakers) {
		detail.meeting.Speakers = meetingSpeakerNames(snapshot.Speakers)
		a.rebuildMeetingDetail()
	}
	if !slices.Equal(snapshot.Segments, previous.Segments) {
		a.followMeetingSegments(snapshot.Segments)
	}
}

func (a *app) followMeetingSegments(segments []meeting.Segment) {
	detail := a.mv.detail
	if a.mv.detailView == nil {
		a.rebuildMeetingDetail()
	}
	view := a.mv.detailView
	if detail.segmentIndex == nil {
		detail.segmentIndex = make(map[int]int, len(detail.segments))
	}
	names := meetingViewSpeakerNameMap(detail.meeting.Speakers)
	newVoice := false
	if view.NoSpeakers && meeting.OthersSpoke(segments) {
		view.NoSpeakers, newVoice = false, true // the lines so far are the user's now
	}
	for _, segment := range segments {
		if index, ok := detail.segmentIndex[segment.StoreIdx]; ok {
			row := &detail.segments[index]
			if segment.Translation != "" && row.Translation != segment.Translation {
				row.Translation = segment.Translation
				view.Segments[index].Translation = segment.Translation
			}
			if row.Speaker != "" || !meeting.IsNumberedSpeaker(segment.Speaker) {
				continue
			}
			row.Speaker = segment.Speaker
			view.Segments[index] = meetingSegmentViewStateFromStore(a.mv.translator, *row, names)
		} else {
			stored := segment.Row()
			stored.Translation = segment.Translation
			detail.segments = append(detail.segments, stored)
			detail.segmentIndex[stored.Idx] = len(detail.segments) - 1
			view.Segments = append(view.Segments, meetingSegmentViewStateFromStore(a.mv.translator, stored, names))
			view.HasTranscript = true
		}
		if meeting.IsNumberedSpeaker(segment.Speaker) && !slices.ContainsFunc(view.Voices, func(v meetingVoiceViewState) bool {
			return v.ID == segment.Speaker
		}) {
			newVoice = true
		}
	}
	if newVoice {
		view.Voices = meetingVoices(a.mv.translator, detail.segments, names)
	}
}

func (a *app) meetingUpdated(id string) {
	a.followAfterMeeting(id)
	if a.mv.read {
		a.loadMeetings()
	}
	if detail := a.mv.detail; detail != nil && detail.id == id {
		a.loadMeetingDetail(id)
	}
}

func (a *app) rebuildMeetingDetail() {
	detail := a.mv.detail
	if detail == nil {
		a.mv.detailView = nil
		return
	}
	if a.mv.translator == nil || a.mv.locale != i18n.Locale() {
		a.mv.translator = i18n.NewTranslator(i18n.Locale())
	}
	a.mv.detailVoice = a.voiceModel.Load() != nil
	a.mv.detailMTD, a.mv.detailActive, a.mv.detailFinishing = a.meetingMTDInstalled(), a.meetingActive(), a.meetingFinishingSince(detail.id)
	a.mv.detailPercent = a.meetingFinishingPercent(detail.id)
	a.mv.detailView = buildMeetingDetailViewState(a.mv.translator, meetingDetailStateInput{
		VoiceMatching: a.mv.detailVoice, Filling: detail.filling,
		Meeting: detail.meeting, Segments: detail.segments, Chat: detail.chat, Now: time.Now(),
		Loading: detail.loading, Answering: a.mv.followUps[detail.id] != nil, Correcting: detail.correcting,
		Error: detail.err, CanUseLLM: len(a.installed(local.LLM)) > 0,
		MeetingActive: a.mv.detailActive, FinishingSince: a.mv.detailFinishing, FinishingPercent: a.mv.detailPercent, AudioReady: detail.audioReady, MTDInstalled: a.mv.detailMTD,
		ReadingFont:    settings.ResolveFont(a.prefs.Appearance.Font),
		OnNeuralEngine: a.meetingANEOn(),
		Playback: meetingPlaybackStateInput{
			Position: detail.playback.pos, Playing: detail.playback.playing, Highlight: detail.playback.highlight,
		},
	})
	if draft := a.mv.followUps[detail.id]; draft != nil {
		a.mv.detailView.DraftAnswer = draft.String()
	}
	a.applySummaryTyping(a.mv.detailView, detail.meeting)
	a.mv.locale = i18n.Locale()
}

func (a *app) refreshMeetingPlaybackState() {
	detail, view := a.mv.detail, a.mv.detailView
	if detail == nil || view == nil {
		return
	}
	view.Playback.Available = detail.audioReady
	view.Playback.Playing = detail.playback.playing
	view.Playback.Highlight = detail.playback.highlight
	view.Playback.PositionMS = detail.playback.pos.Milliseconds()
	view.Playback.PositionText = ""
	if detail.playback.pos > 0 || detail.playback.playing {
		view.Playback.PositionText = meeting.FormatPlaybackTime(detail.playback.pos)
	}
}

func (a *app) askMeetingFollowUp(id, question string) {
	if a.meetMgr == nil || id == "" || question == "" || a.mv.detail == nil || a.mv.detail.id != id {
		return
	}
	if a.mv.followUps[id] != nil {
		return
	}
	if a.mv.followUps == nil {
		a.mv.followUps = make(map[string]*strings.Builder)
	}
	draft := new(strings.Builder)
	a.mv.followUps[id] = draft
	a.rebuildMeetingDetail()
	a.async(func() {
		err := a.meetMgr.AnswerMeetingFollowUp(context.Background(), id, question, func(delta string) {
			a.post(func() {
				if a.mv.followUps[id] != draft {
					return
				}
				draft.WriteString(delta)
				// Update only the answer, keeping long transcripts out of the token path.
				if view := a.mv.detailView; view != nil && view.ID == id {
					view.DraftAnswer = draft.String()
				}
			})
		})
		a.post(func() {
			delete(a.mv.followUps, id)
			if err != nil {
				a.logs.Append(core.LogEntry{Time: time.Now(), Source: meetingLogSource, Level: core.SeverityWarning, Message: "follow-up: " + err.Error()})
			}
			if a.mv.detail == nil || a.mv.detail.id != id {
				return
			}
			if err != nil {
				a.rebuildMeetingDetail()
				return
			}
			if ui := a.mvUI.detail; ui != nil && strings.TrimSpace(ui.question) == question {
				ui.question = ""
			}
			a.loadMeetingDetail(id)
		})
	})
}

func (a *app) regenerateMeetingSummary(id string) {
	if a.meetMgr == nil {
		return
	}
	a.async(func() {
		if err := a.meetMgr.GenerateMeetingSummary(context.Background(), id); err != nil {
			a.post(func() {
				a.logs.Append(core.LogEntry{Time: time.Now(), Source: meetingLogSource, Level: core.SeverityWarning, Message: "summary: " + err.Error()})
				a.meetingUpdated(id) // no longer being written
			})
			return
		}
		a.post(func() {
			if a.mv.detail != nil && a.mv.detail.id == id {
				a.showMeetingDetail(id)
			}
			a.loadMeetings()
		})
	})
}

func (a *app) openMeetingSpeechModels() {
	a.showMainWindow()
	a.navigate(modelsPath)
}

// openMeetingDictionary opens the Dictionary page from the meeting card's
// More menu (the main window may be hidden) or from a meeting's page.
func (a *app) openMeetingDictionary() {
	a.meetOvUI.menu = meetingMenuNone
	a.syncMeetingOverlay()
	a.showMainWindow()
	a.navigate("/dictionary")
}

func (a *app) openMeetingLanguageModels() {
	a.navigate(remotePath)
}

func (a *app) showMeetingInFinder(id string) {
	if detail := a.mv.detail; detail != nil && detail.id == id && detail.meeting.Audio != "" {
		revealInFinder(filepath.Join(a.dataDir(), "meetings", detail.meeting.Audio))
	}
}

func (a *app) copyMeetingTranscript(id string) {
	detail := a.mv.detail
	if detail == nil || detail.id != id {
		return
	}
	segments := storeSegmentsToExport(detail.segments)
	_ = mygo.Clipboard.Write(transfer.TextData(meeting.ExportTxt(segments, meetingViewSpeakerNameMap(detail.meeting.Speakers))))
	a.toast(i18n.T("Copied"))
}

// meetingSummaryMarkdown is meeting detail's summary as Markdown; "" with none.
func meetingSummaryMarkdown(detail *meetingDetail) string {
	s, ok := meeting.ParseStoredSummary(detail.meeting.Summary)
	if !ok {
		return ""
	}
	return meeting.SummaryMarkdown(s, i18n.T("Key takeaways"), i18n.T("To-dos"))
}

func (a *app) copyMeetingSummary(id string) {
	detail := a.mv.detail
	if detail == nil || detail.id != id {
		return
	}
	text := meetingSummaryMarkdown(detail)
	if text == "" {
		return
	}
	var err error
	if a.copyText != nil {
		err = a.copyText(text)
	} else {
		err = mygo.Clipboard.Write(transfer.TextData(text))
	}
	if err != nil {
		a.toast(i18n.T("Could not copy: %v", err))
		return
	}
	a.toast(i18n.T("Copied"))
}

func (a *app) saveMeetingExport(id string, format meetingExportFormat) {
	detail := a.mv.detail
	if detail == nil || detail.id != id {
		return
	}
	segments := storeSegmentsToExport(detail.segments)
	names := meetingViewSpeakerNameMap(detail.meeting.Speakers)
	title := meetingTitle(detail.meeting)
	filename := strings.NewReplacer("/", "-", ":", "-").Replace(title)
	var name, text string
	heading := i18n.T("Export transcript")
	switch format {
	case meetingExportText:
		name, text = filename+".txt", meeting.ExportTxt(segments, names)
	case meetingExportMarkdown:
		name, text = filename+".md", meeting.ExportMarkdown(title, segments, names)
		if summary := meetingSummaryMarkdown(detail); summary != "" {
			// The summary and its to-dos first, the transcript under them.
			text = summary + "\n\n## " + i18n.T("Transcript") + "\n\n" + meeting.ExportMarkdown("", segments, names)
		}
	case meetingExportSummary:
		name, text, heading = filename+".md", meetingSummaryMarkdown(detail), i18n.T("Export summary")
	default:
		return
	}
	if text == "" {
		return
	}
	chooseExportFile(a, heading, name, func(destination string) {
		a.async(func() {
			err := os.WriteFile(destination, []byte(text), 0o644)
			a.post(func() {
				if err != nil {
					a.toast(i18n.T("Could not export: %v", err))
					return
				}
				a.toast(i18n.T("Exported to %s", filepath.Base(destination)))
			})
		})
	})
}

func storeSegmentsToExport(rows []store.MeetingSegment) []meeting.ExportSegment {
	segments := make([]meeting.ExportSegment, 0, len(rows))
	for _, row := range rows {
		segments = append(segments, meeting.ExportSegment{
			Start: time.Duration(row.StartMS) * time.Millisecond, Source: meeting.Source(row.Source), Speaker: row.Speaker,
			Text: row.Text, Translation: row.Translation,
		})
	}
	return segments
}

// meetingFinishingSince: when the meeting id began finishing, while the
// live meeting is that one and finishing, or while its final pass runs
// again from its page; zero otherwise (a meeting a crash left finishing).
func (a *app) meetingFinishingSince(id string) time.Time {
	if a.meetSnap.ID == id && a.meetSnap.State == meeting.StateFinishing {
		return a.meetSnap.Since
	}
	if a.meetFinishing != nil {
		if since, _, ok := a.meetFinishing(id); ok {
			return since
		}
	}
	return time.Time{}
}

// meetingFinishingPercent: how far meeting id's final pass is, 0 to 100.
func (a *app) meetingFinishingPercent(id string) int {
	if a.meetFinishing == nil {
		return 0
	}
	_, progress, _ := a.meetFinishing(id)
	return int(progress * 100)
}

func meetingSpeakerNames(names map[string]string) string {
	b, _ := json.Marshal(names) // a string-to-string map is always encodable
	return string(b)
}

// renameMeetingSpeakers saves names the user typed for numbered voices, during
// the meeting (the overlay follows at once) or on a finished meeting.
func (a *app) renameMeetingSpeakers(id string, names map[string]string) {
	if a.meetMgr == nil || len(names) == 0 {
		return
	}
	a.async(func() {
		if err := a.meetMgr.RenameSpeakers(context.Background(), id, names); err != nil {
			a.post(func() {
				a.logs.Append(core.LogEntry{Time: time.Now(), Source: meetingLogSource, Level: core.SeverityWarning, Message: "speaker names: " + err.Error()})
			})
			return
		}
		a.post(func() { a.meetingUpdated(id) })
	})
}
