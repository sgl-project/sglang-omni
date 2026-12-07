package main

// The pictures above Settings → Experimental's tuning groups: an example
// recording, text or meeting split the way the rows' current values split
// it, so a change shows at once (settings_tuning_picture_view.go draws it).

import (
	"math"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// tuningBarViewState is one bar of a picture: blocks along it as shares
// of its width, a dashed mark (0: none), and a note under it.
type tuningBarViewState struct {
	Label  string                 `json:"label"`
	Blocks []tuningBlockViewState `json:"blocks"`
	Lanes  int                    `json:"lanes,omitempty"` // rows of blocks; 0 is 1
	Mark   float64                `json:"mark,omitempty"`
	Note   string                 `json:"note"`
}

// tuningBlockViewState is a block: dark is what you wait for after you
// stop (or the step that joins), height the share of the bar it fills
// (what a request reads), 0 all of it.
type tuningBlockViewState struct {
	From   float64 `json:"from"`
	Size   float64 `json:"size"`
	Lane   int     `json:"lane,omitempty"`
	Height float64 `json:"height,omitempty"`
	Dark   bool    `json:"dark,omitempty"`
}

// The examples: a 3-minute recording, a 1000-word text, a one-hour
// meeting of 1000 lines at 60 characters a line, the pieces cleaned up
// while you speak.
const (
	pictureRecordingSec = 180
	pictureTextWords    = 1000
	pictureMeetingLines = 1000
	pictureLineChars    = 60
	picturePieces       = 5
)

func tuningPicture(translator *i18n.Translator, group int, rows []tuningRowViewState) []tuningBarViewState {
	num, on := map[string]float64{}, map[string]bool{}
	for _, r := range rows {
		num[r.Key], on[r.Key] = r.Value, r.On
	}
	switch group {
	case 0:
		return []tuningBarViewState{
			piecesBar(translator, translator.T("Usual"), num["asr.after"], num["asr.min"], num["asr.max"]),
			piecesBar(translator, translator.T("Fastest"), num["asr.earlyAfter"], num["asr.earlyMin"], num["asr.earlyMax"]),
		}
	case 1:
		return []tuningBarViewState{partsBar(translator, num["clean.partWords"], num["clean.together"]), turnsBar(translator, on["clean.separate"])}
	case 2:
		return meetingBars(translator, num["meeting.lines"], num["meeting.chars"], on["meeting.separate"], num["meeting.window"], on["meeting.summarySeparate"])
	}
	return nil
}

// piecesBar is the 3-minute recording: past after, pieces of about the
// middle of min and max are recognised while you speak; the rest is
// recognised after you stop.
func piecesBar(translator *i18n.Translator, label string, after, lo, hi float64) tuningBarViewState {
	bar := tuningBarViewState{Label: label}
	total, done, pieces := float64(pictureRecordingSec), 0.0, 0
	if after < total {
		bar.Mark = after / total
		for size := max((lo+hi)/2, 1); total-done > hi; done += size {
			bar.Blocks = append(bar.Blocks, tuningBlockViewState{From: done / total, Size: size / total})
			pieces++
		}
	}
	bar.Blocks = append(bar.Blocks, tuningBlockViewState{From: done / total, Size: 1 - done/total, Dark: true})
	bar.Note = translator.T("A 3-minute recording: %d pieces while you speak, %d s left after you stop.", pieces, int(math.Round(total-done)))
	return bar
}

// partsBar is the 1000-word text in parts, together of them at a time:
// one lane each, one column a round.
func partsBar(translator *i18n.Translator, words, together float64) tuningBarViewState {
	parts := int(math.Ceil(pictureTextWords / max(words, 1)))
	lanes := min(max(int(together), 1), parts)
	rounds := (parts + lanes - 1) / lanes
	bar := tuningBarViewState{Label: translator.T("Clean-up of a long text"), Lanes: lanes}
	for i := range parts {
		bar.Blocks = append(bar.Blocks, tuningBlockViewState{From: float64(i/lanes) / float64(rounds), Size: 1 / float64(rounds), Lane: i % lanes, Dark: true})
	}
	bar.Note = translator.T("1000 words: %d parts, %d at a time. Rounds: %d.", parts, lanes, rounds)
	return bar
}

// turnsBar is the pieces cleaned up while you speak, each block as tall
// as what its request reads: alone, or every piece before it too.
func turnsBar(translator *i18n.Translator, separate bool) tuningBarViewState {
	bar := tuningBarViewState{Label: translator.T("Pieces while you speak"), Note: translator.T("Each request reads every piece before its own.")}
	if separate {
		bar.Note = translator.T("Each request reads its own piece only.")
	}
	for i := range picturePieces {
		h := float64(i+1) / picturePieces
		if separate {
			h = 1.0 / picturePieces
		}
		bar.Blocks = append(bar.Blocks, tuningBlockViewState{From: float64(i) / picturePieces, Size: 1.0 / picturePieces, Height: h})
	}
	return bar
}

// meetingBars is the one-hour meeting: its correction requests, each as
// tall as what it reads (with turns, every request before it), and its
// summary windows, joined by a last step.
func meetingBars(translator *i18n.Translator, lines, chars float64, separate bool, window float64, summarySeparate bool) []tuningBarViewState {
	per := max(min(lines, math.Floor(chars/pictureLineChars)), 1)
	batches := int(math.Ceil(pictureMeetingLines / per))
	correct := tuningBarViewState{Label: translator.T("Correction")}
	for i := range batches {
		h := float64(i+1) / float64(batches)
		if separate {
			h = 1 / float64(batches)
		}
		correct.Blocks = append(correct.Blocks, tuningBlockViewState{From: float64(i) / float64(batches), Size: 1 / float64(batches), Height: h})
	}
	correct.Note = translator.T("A one-hour meeting of 1000 lines: %d correction requests, each reading every one before it too.", batches)
	if separate {
		correct.Note = translator.T("A one-hour meeting of 1000 lines: %d correction requests.", batches)
	}
	windows := int(math.Ceil(pictureMeetingLines * pictureLineChars / max(window, 1)))
	summary := tuningBarViewState{Label: translator.T("Summary"), Note: translator.T("The summary is written in one request.")}
	if windows == 1 {
		summary.Blocks = []tuningBlockViewState{{Size: 1, Dark: true}}
		return []tuningBarViewState{correct, summary}
	}
	if !summarySeparate {
		// As turns: each window reads the ones before it, and its answer is the summary so far.
		for i := range windows {
			summary.Blocks = append(summary.Blocks, tuningBlockViewState{From: float64(i) / float64(windows), Size: 1 / float64(windows), Height: float64(i+1) / float64(windows), Dark: i == windows-1})
		}
		summary.Note = translator.T("The summary is written in %d windows, each reading the ones before it.", windows)
		return []tuningBarViewState{correct, summary}
	}
	share := 0.8 / float64(windows)
	for i := range windows {
		summary.Blocks = append(summary.Blocks, tuningBlockViewState{From: float64(i) * share, Size: share})
	}
	summary.Blocks = append(summary.Blocks, tuningBlockViewState{From: 0.8, Size: 0.2, Dark: true})
	summary.Note = translator.T("The summary is written in %d windows, then joined.", windows)
	return []tuningBarViewState{correct, summary}
}
