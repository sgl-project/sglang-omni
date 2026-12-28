package main

import (
	"fmt"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
)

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
		return meetingCaptionRows(snapshot.Captions, false)
	}
	committed := map[meeting.Source]string{}
	for _, segment := range snapshot.Segments {
		if strings.TrimSpace(segment.Text) != "" {
			committed[segment.Source] = joinMeetingOverlayText(committed[segment.Source], segment.Text)
		}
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
			text = meeting.LiveAfterCommit(committed[source], text)
			if text == "" {
				continue // the committed row above already shows this sentence
			}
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

// meetingCaptionRows is Subtitles' one row, as on a screen: the newest line
// said. Until its translation is there the one before keeps its place, for
// two lines at most. onlyTranslation: the newest translation alone.
func meetingCaptionRows(captions []meeting.Caption, onlyTranslation bool) []meetingOverlayTranscriptRow {
	n := len(captions)
	if n == 0 {
		return nil
	}
	newest := captions[n-1]
	row := meetingOverlayTranscriptRow{Key: newest.ID, Text: newest.Text, Translation: newest.Translation}
	for i := n - 1; i >= 0 && (onlyTranslation || i >= n-3); i-- {
		c := captions[i]
		if c.Translation == "" {
			continue
		}
		if onlyTranslation {
			return []meetingOverlayTranscriptRow{{Key: c.ID, Text: c.Translation}}
		}
		if i == n-1 || c.Translation != c.Text { // said in the language already: no second line
			row.Translation = c.Translation
		}
		break
	}
	if onlyTranslation {
		return nil
	}
	return []meetingOverlayTranscriptRow{row}
}

// meetingOverlayOthersSpoke reports whether the other apps' sound had words so far.
func meetingOverlayOthersSpoke(snapshot meeting.Snapshot) bool {
	return meeting.OthersSpoke(snapshot.Segments) || strings.TrimSpace(snapshot.Live[meeting.SourceSystem]) != ""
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
		return "" // meetingCardProblem names the app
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

// meetingOverlayNamedSpeaker is a speaker's name on the card, "" while they
// have none: its colour tells them apart there.
func meetingOverlayNamedSpeaker(translator *i18n.Translator, speaker string, source meeting.Source, names map[string]string) string {
	if speaker == "me" || speaker == "" && source == meeting.SourceMic {
		return translator.T("You")
	}
	return strings.TrimSpace(names[speaker])
}

func meetingSpeakerID(speaker string, me bool) string {
	if me {
		return "me"
	}
	return speaker
}
