package main

// The settings that have no control in the window: numbers and switches most
// people cannot judge. docs/settings.md lists them; Lab shows the ones that
// are not Voxt's, so each can be put back.

import (
	"fmt"
	"reflect"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// fileOnlySetting is one of them: value points at its field.
type fileOnlySetting struct {
	path, title, unit string
	value             any
}

const fileOnlyPrefix = "file."

func fileOnlySettings(translator *i18n.Translator, s *settings.Settings) []fileOnlySetting {
	sec, ms, words, chars, mins := translator.T("s"), translator.T("ms"), translator.T("words"), translator.T("characters"), translator.T("min")
	asr, clean, meeting := &s.Tuning.ASR, &s.Tuning.Clean, &s.Tuning.Meeting
	return []fileOnlySetting{
		{"features.hidden", translator.T("Left out of the sidebar"), "", &s.Features.Hidden},
		{"general.copyResult", translator.T("Also copy the result to the clipboard"), "", &s.General.CopyResult},
		{"general.closeToTray", translator.T("Keep running when the window closes"), "", &s.General.CloseToTray},
		{"privacy.sendClipboardImageWithSelection", translator.T("Send selected text and a copied picture together"), "", &s.Privacy.SendClipboardImageWithSelection},
		{"privacy.historySelection", translator.T("Programs that read the history also get the text you selected"), "", &s.Privacy.HistorySelection},
		{"history.keepCount", translator.T("Most entries kept for each feature"), "", &s.History.KeepCount},
		{"models.llmWait", translator.T("Longest wait for the AI service"), "", &s.Models.LLMWait},
		{"models.hidden", translator.T("Speech models left out of the menus"), "", &s.Models.Hidden},
		{"models.faster", translator.T("Speed-up models switched by hand"), "", &s.Models.Faster},
		{"audio.vad", translator.T("Skip silence"), "", &s.Audio.VAD},
		{"audio.clean", translator.T("Optimise sound"), "", &s.Audio.Clean},
		{"audio.liveResult", translator.T("Use the live text as the result"), "", &s.Audio.LiveResult},
		{"audio.uploadMB", translator.T("Upload size limit"), translator.T("MB"), &s.Audio.UploadMB},
		{"overlay.face", translator.T("Recording bar colours"), "", &s.Overlay.Face},
		{"overlay.radius", translator.T("Corner radius"), "", &s.Overlay.Radius},
		{"appearance.opening", translator.T("Play the opening at start"), "", &s.Appearance.Opening},
		{"appearance.openingMillis", translator.T("Opening speed"), ms, &s.Appearance.OpeningMillis},
		{"overlay.liveLines", translator.T("Live text on several lines"), "", &s.Overlay.LiveLines},
		{"features.returnFinishes", translator.T("Return finishes recording"), "", &s.Features.ReturnFinishes},
		{"features.transcribe.showCard", translator.T("Transcribe shows a card"), "", &s.Features.Transcribe.ShowCard},
		{"features.translate.showCard", translator.T("Translate shows a card"), "", &s.Features.Translate.ShowCard},
		{"features.rewrite.showCard", translator.T("Ask shows a card"), "", &s.Features.Rewrite.ShowCard},
		{"features.strictShortcuts", translator.T("Strict shortcuts"), "", &s.Features.StrictShortcuts},
		{"features.transcribe.cleanup", translator.T("Basic clean-up for Transcribe"), "", &s.Features.Transcribe.Cleanup},
		{"features.translate.cleanup", translator.T("Basic clean-up for Translate"), "", &s.Features.Translate.Cleanup},
		{"features.rewrite.cleanup", translator.T("Clean up what you say to Ask"), "", &s.Features.Rewrite.Cleanup},
		{"features.rewrite.polishInstruction", translator.T("Polish what you say to Ask"), "", &s.Features.Rewrite.PolishInstruction},
		{"features.meeting.presentationSeconds", translator.T("Longest caption in Subtitles"), sec, &s.Features.Meeting.PresentationSeconds},
		{"features.translate.fallback", translator.T("Translate asks first"), "", &s.Features.Translate.Fallback},
		{"features.tasksOn", translator.T("Show Tasks"), "", &s.Features.TasksOn},
		{"features.cardSizes", translator.T("Size a card opens at"), "", &s.Features.CardSizes},
		{"features.sessions", translator.T("Shortcuts of sessions 1 to 3"), "", (*[3]settings.Hotkey)(s.Features.Sessions[:3])},
		{"features.meeting.powerSavingModel", translator.T("Model of power-saving meetings"), "", &s.Features.Meeting.PowerSavingModel},
		{"features.meeting.powerSavingLiveOnly", translator.T("Power-saving meetings keep the live transcript"), "", &s.Features.Meeting.PowerSavingLiveOnly},
		{"appearance.windowTransparency", translator.T("Window transparency"), "%", &s.Appearance.WindowTransparency},

		{"tuning.asr.piecesAfterSec", translator.T("Split recordings longer than"), sec, &asr.PiecesAfterSec},
		{"tuning.asr.pieceMinSec", translator.T("Shortest piece"), sec, &asr.PieceMinSec},
		{"tuning.asr.pieceMaxSec", translator.T("Longest piece"), sec, &asr.PieceMaxSec},
		{"tuning.asr.pauseMinMS", translator.T("Shortest pause to cut at"), ms, &asr.PauseMinMS},
		{"tuning.asr.earlyPiecesAfterSec", translator.T("Split recordings longer than (Fastest)"), sec, &asr.EarlyPiecesAfterSec},
		{"tuning.asr.earlyPieceMinSec", translator.T("Shortest piece (Fastest)"), sec, &asr.EarlyPieceMinSec},
		{"tuning.asr.earlyPieceMaxSec", translator.T("Longest piece (Fastest)"), sec, &asr.EarlyPieceMaxSec},

		{"tuning.clean.partWords", translator.T("Part size for a long text"), words, &clean.PartWords},
		{"tuning.clean.partsTogether", translator.T("Parts sent at once"), "", &clean.PartsTogether},
		{"tuning.clean.earlyCleanAfterSec", translator.T("Clean up piece by piece past (Fastest)"), sec, &clean.EarlyCleanAfterSec},
		{"tuning.clean.separateParts", translator.T("Clean up each piece on its own"), "", &clean.SeparateParts},
		{"tuning.clean.carrySentence", translator.T("Move a cut sentence to the next piece"), "", &clean.CarrySentence},
		{"tuning.clean.liveBlockChars", translator.T("Block size (Balanced)"), chars, &clean.LiveBlockChars},
		{"tuning.clean.liveContextChars", translator.T("Earlier text sent with a block (Balanced)"), chars, &clean.LiveContextChars},
		{"tuning.clean.headPauseMS", translator.T("Pause before sending (Fastest)"), ms, &clean.HeadPauseMS},
		{"tuning.clean.headAsks", translator.T("Most sends per recording (Fastest)"), "", &clean.HeadAsks},
		{"tuning.clean.headKeep", translator.T("Requests kept running (Fastest)"), "", &clean.HeadKeep},
		{"tuning.clean.liveMaxTerms", translator.T("Largest dictionary for cleaning up while you speak"), "", &clean.LiveMaxTerms},
		{"tuning.clean.liveOnLocalLLM", translator.T("Clean up while you speak with a model on this Mac"), "", &clean.LiveOnLocalLLM},

		{"tuning.meeting.correctThinking", translator.T("Thinking for the correction"), "", &meeting.CorrectThinking},
		{"features.meeting.noAutoSummary", translator.T("Leave the meeting summary to you"), "", &s.Features.Meeting.NoAutoSummary},
		{"tuning.meeting.summaryChars", translator.T("Summary length"), chars, &meeting.SummaryChars},
		{"tuning.meeting.summaryWindowWords", translator.T("Summary chunk size"), words, &meeting.SummaryWindowWords},
		{"tuning.meeting.summaryInWindows", translator.T("Summarise in chunks"), "", &meeting.SummaryInWindows},
		{"tuning.meeting.summaryLive", translator.T("Summary while recording"), "", &meeting.SummaryLive},
		{"tuning.meeting.summaryLiveMinutes", translator.T("Minutes per part while recording"), mins, &meeting.SummaryLiveMinutes},
		{"tuning.meeting.afterStop", translator.T("Work only after the meeting ends"), "", &meeting.AfterStop},
		{"tuning.meeting.overlapOnLocalLLM", translator.T("Correct during the final pass with a model on this Mac"), "", &meeting.OverlapOnLocalLLM},
	}
}

// fileOnlyChanges are the ones that are not the default, as Lab's list shows them.
func fileOnlyChanges(translator *i18n.Translator, prefs settings.Settings) []labChangeViewState {
	defaults := settings.Defaults()
	was := fileOnlySettings(translator, &defaults)
	var changes []labChangeViewState
	for i, now := range fileOnlySettings(translator, &prefs) {
		if reflect.DeepEqual(now.value, was[i].value) {
			continue
		}
		text := now.title
		if value := fileOnlyValue(translator, now); value != "" {
			text = translator.T("%s: %s", text, value)
		}
		changes = append(changes, labChangeViewState{ID: fileOnlyPrefix + now.path, Where: translator.T("In the settings file"), Text: text})
	}
	return changes
}

func fileOnlyValue(translator *i18n.Translator, s fileOnlySetting) string {
	switch v := s.value.(type) {
	case *[3]settings.Hotkey:
		return ""
	case *bool:
		if *v {
			return translator.T("On")
		}
		return translator.T("Off")
	case *settings.VAD:
		if v.Off {
			return translator.T("Off")
		}
		return ""
	case *settings.Clean:
		if v.Off {
			return translator.T("Off")
		}
		return ""
	}
	return strings.TrimSpace(fmt.Sprint(reflect.ValueOf(s.value).Elem().Interface(), " ", s.unit))
}

// resetFileOnly puts the setting at path back to its default.
func resetFileOnly(s *settings.Settings, path string) {
	defaults := settings.Defaults()
	was := fileOnlySettings(i18n.CurrentTranslator(), &defaults)
	for i, now := range fileOnlySettings(i18n.CurrentTranslator(), s) {
		if now.path == path {
			reflect.ValueOf(now.value).Elem().Set(reflect.ValueOf(was[i].value).Elem())
		}
	}
}
