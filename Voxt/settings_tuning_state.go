package main

// Settings → Experimental's tuning rows (settings.Tuning): every
// threshold of the speech pieces, the dictation clean-up and the meeting
// correction, each with Voxt's value as its default and what changing it
// does. A value equal to the default is stored as zero, the default.

import (
	"strconv"

	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

type tuningRowViewState struct {
	Key   string `json:"key"`
	Title string `json:"title"`
	Help  string `json:"help"`
	// Kind is "number", "switch" or "select".
	Kind    string   `json:"kind"`
	Value   float64  `json:"value,omitempty"`
	Lo      float64  `json:"lo,omitempty"`
	Hi      float64  `json:"hi,omitempty"`
	Step    float64  `json:"step,omitempty"`
	Unit    string   `json:"unit,omitempty"`
	On      bool     `json:"on,omitempty"`
	Choice  string   `json:"choice,omitempty"`
	Options []string `json:"options,omitempty"`
	Default string   `json:"default"` // "Default: 60 s"
	Changed bool     `json:"changed,omitempty"`
}

type tuningGroupViewState struct {
	Title string               `json:"title"`
	Note  string               `json:"note"`
	Rows  []tuningRowViewState `json:"rows"`
}

// tuningField is one row: a number (num), a switch (flag) or a choice
// (text, among values shown as labels).
type tuningField struct {
	key, title, help, unit string
	def, lo, hi, step      float64
	num                    func(*settings.Tuning) *int
	flag                   func(*settings.Tuning) *bool
	text                   func(*settings.Tuning) *string
	values, labels         []string
}

type tuningGroup struct {
	title, note string
	fields      []tuningField
}

// tuningGroups lists the rows (the defaults are the code's constants).
func tuningGroups(translator *i18n.Translator) []tuningGroup {
	sec, ms, words, chars, lines := translator.T("s"), translator.T("ms"), translator.T("words"), translator.T("characters"), translator.T("lines")
	return []tuningGroup{
		{title: translator.T("Speech pieces"), note: translator.T("A long recording is recognised in pieces while you speak, so that less is left after you stop. Applies to the speech models on this Mac."), fields: []tuningField{
			{key: "asr.after", title: translator.T("Pieces from"), unit: sec, def: 60, lo: 10, hi: 600, step: 5, num: func(t *settings.Tuning) *int { return &t.ASR.PiecesAfterSec },
				help: translator.T("A recording shorter than this is recognised whole after you stop. Lower: less to wait for after a long recording; a piece knows less of what comes after it.")},
			{key: "asr.min", title: translator.T("Shortest piece"), unit: sec, def: 20, lo: 5, hi: 300, step: 5, num: func(t *settings.Tuning) *int { return &t.ASR.PieceMinSec },
				help: translator.T("Where a pause is looked for starts here. Short pieces recognise with less context.")},
			{key: "asr.max", title: translator.T("Longest piece"), unit: sec, def: 45, lo: 10, hi: 600, step: 5, num: func(t *settings.Tuning) *int { return &t.ASR.PieceMaxSec },
				help: translator.T("With no pause before this, the piece is cut at its quietest moment. Must be longer than the shortest piece.")},
			{key: "asr.pause", title: translator.T("Shortest pause to cut at"), unit: ms, def: 300, lo: 100, hi: 3000, step: 50, num: func(t *settings.Tuning) *int { return &t.ASR.PauseMinMS },
				help: translator.T("Longer: cuts fall between sentences more often, and more pieces are cut at the longest length.")},
			{key: "asr.earlyAfter", title: translator.T("Pieces from, with clean-up as you speak"), unit: sec, def: 20, lo: 5, hi: 600, step: 5, num: func(t *settings.Tuning) *int { return &t.ASR.EarlyPiecesAfterSec },
				help: translator.T("The same, when the language model cleans up the pieces while you speak (As you speak, ahead of time).")},
			{key: "asr.earlyMin", title: translator.T("Shortest piece, with clean-up as you speak"), unit: sec, def: 10, lo: 5, hi: 300, step: 5, num: func(t *settings.Tuning) *int { return &t.ASR.EarlyPieceMinSec },
				help: translator.T("In the evaluation, 6 s pieces lost more than 10 points of clean-up quality; 30 s pieces lost about 2.")},
			{key: "asr.earlyMax", title: translator.T("Longest piece, with clean-up as you speak"), unit: sec, def: 25, lo: 10, hi: 600, step: 5, num: func(t *settings.Tuning) *int { return &t.ASR.EarlyPieceMaxSec },
				help: translator.T("Must be longer than the shortest piece.")},
		}},
		{title: translator.T("Dictation clean-up"), note: translator.T("How Transcribe's clean-up splits the text and when it asks the language model. When to clean up is on the Transcribe page."), fields: []tuningField{
			{key: "clean.partWords", title: translator.T("Part size"), unit: words, def: compose.PieceWords, lo: 50, hi: 5000, step: 50, num: func(t *settings.Tuning) *int { return &t.Clean.PartWords },
				help: translator.T("A longer text is cleaned up in parts of at most this size. Larger: fewer seams between parts; a slower model takes longer for each.")},
			{key: "clean.together", title: translator.T("Parts asked at once"), def: 4, lo: 1, hi: 16, step: 1, num: func(t *settings.Tuning) *int { return &t.Clean.PartsTogether },
				help: translator.T("For a remote language model. More: a long text is done sooner; a service with a rate limit refuses more requests.")},
			{key: "clean.earlyAfter", title: translator.T("Clean up in turns from"), unit: sec, def: 45, lo: 10, hi: 600, step: 5, num: func(t *settings.Tuning) *int { return &t.Clean.EarlyCleanAfterSec },
				help: translator.T("With As you speak, ahead of time: a recording longer than this is cleaned up piece by piece while you speak.")},
			{key: "clean.separate", title: translator.T("Clean up each piece on its own"), flag: func(t *settings.Tuning) *bool { return &t.Clean.SeparateParts },
				help: translator.T("Off: the pieces go as turns of one conversation, and the model reads the pieces before each one; the input is about 12 times as long. On: fewer tokens; a correction that refers to an earlier piece is missed.")},
			{key: "clean.block", title: translator.T("Block size while you speak"), unit: chars, def: compose.PieceChars, lo: 50, hi: 3000, step: 50, num: func(t *settings.Tuning) *int { return &t.Clean.LiveBlockChars },
				help: translator.T("With As you speak, by sentence: finished sentences go in blocks of at most this size. Smaller: less left after you stop; in the evaluation, very small pieces lost quality and some models wrote nonsense.")},
			{key: "clean.context", title: translator.T("Text before a block"), unit: chars, def: compose.PieceChars, lo: 0, hi: 3000, step: 50, num: func(t *settings.Tuning) *int { return &t.Clean.LiveContextChars },
				help: translator.T("The cleaned text before a block that goes with it, so that sentences join up. Longer: more input for each request.")},
			{key: "clean.headPause", title: translator.T("Pause before asking ahead"), unit: ms, def: 500, lo: 100, hi: 5000, step: 100, num: func(t *settings.Tuning) *int { return &t.Clean.HeadPauseMS },
				help: translator.T("With As you speak, ahead of time: after this much silence, the whole text so far is sent. Shorter: more requests.")},
			{key: "clean.headAsks", title: translator.T("Asks ahead per recording"), def: 20, lo: 1, hi: 200, step: 1, num: func(t *settings.Tuning) *int { return &t.Clean.HeadAsks },
				help: translator.T("The most whole-text requests one recording sends before you stop.")},
			{key: "clean.headKeep", title: translator.T("Answers kept ahead"), def: 3, lo: 1, hi: 10, step: 1, num: func(t *settings.Tuning) *int { return &t.Clean.HeadKeep },
				help: translator.T("How many texts asked ahead keep their requests running. More: more requests at the same time.")},
			{key: "clean.terms", title: translator.T("Dictionary terms for clean-up as you speak"), def: compose.GlossaryAllUpTo, lo: 0, hi: 1000, step: 10, num: func(t *settings.Tuning) *int { return &t.Clean.LiveMaxTerms },
				help: translator.T("With more terms than this in the dictionary, the clean-up waits until you stop: each block would carry the whole dictionary.")},
			{key: "clean.local", title: translator.T("Clean up as you speak with a model on this Mac"), flag: func(t *settings.Tuning) *bool { return &t.Clean.LiveOnLocalLLM },
				help: translator.T("On: the language model shares the GPU with the speech model while you speak, which can slow both down.")},
		}},
		{title: translator.T("Meetings"), note: translator.T("The correction of a meeting's transcript and its summary."), fields: []tuningField{
			{key: "meeting.lines", title: translator.T("Lines per correction request"), unit: lines, def: 250, lo: 10, hi: 2000, step: 10, num: func(t *settings.Tuning) *int { return &t.Meeting.CorrectBatchLines },
				help: translator.T("Fewer: more requests, each answered sooner; a line sees less of the meeting around it.")},
			{key: "meeting.chars", title: translator.T("Characters per correction request"), unit: chars, def: 20000, lo: 1000, hi: 200000, step: 1000, num: func(t *settings.Tuning) *int { return &t.Meeting.CorrectBatchRunes },
				help: translator.T("A request ends at whichever comes first, the lines or the characters.")},
			{key: "meeting.thinking", title: translator.T("Thinking for the correction"), text: func(t *settings.Tuning) *string { return &t.Meeting.CorrectThinking },
				values: []string{"", "none", "medium", "high"}, labels: []string{translator.T("Low"), translator.T("None"), translator.T("Medium"), translator.T("High")},
				help: translator.T("More thinking: slower and costlier corrections. Where the model has no thinking, nothing changes.")},
			{key: "meeting.turns", title: translator.T("Correct with the earlier requests"), flag: func(t *settings.Tuning) *bool { return &t.Meeting.CorrectTurns },
				help: translator.T("On: each request carries the requests before it and their answers, so names stay the same throughout; the input grows with the meeting.")},
			{key: "meeting.window", title: translator.T("Summary window"), unit: chars, def: 12000, lo: 2000, hi: 200000, step: 1000, num: func(t *settings.Tuning) *int { return &t.Meeting.SummaryWindowRunes },
				help: translator.T("A longer transcript is summarised in windows of this size, then the summaries together.")},
			{key: "meeting.local", title: translator.T("Correct during the last pass with a model on this Mac"), flag: func(t *settings.Tuning) *bool { return &t.Meeting.OverlapOnLocalLLM },
				help: translator.T("On: the correction starts before recognition ends, sharing the GPU with it.")},
		}},
	}
}

// buildTuningViewState is the rows with t's values.
func buildTuningViewState(translator *i18n.Translator, t settings.Tuning) []tuningGroupViewState {
	var out []tuningGroupViewState
	for _, g := range tuningGroups(translator) {
		group := tuningGroupViewState{Title: g.title, Note: g.note}
		for _, f := range g.fields {
			row := tuningRowViewState{Key: f.key, Title: f.title, Help: f.help}
			switch {
			case f.num != nil:
				v := *f.num(&t)
				row.Kind, row.Lo, row.Hi, row.Step, row.Unit, row.Changed = "number", f.lo, f.hi, f.step, f.unit, v > 0
				row.Value = f.def
				if v > 0 {
					row.Value = float64(v)
				}
				row.Default = translator.T("Default: %s", strconv.FormatFloat(f.def, 'f', -1, 64)+" "+f.unit)
			case f.flag != nil:
				row.Kind, row.On, row.Changed, row.Default = "switch", *f.flag(&t), *f.flag(&t), translator.T("Default: off")
			default:
				v := *f.text(&t)
				row.Kind, row.Options, row.Changed = "select", f.labels, v != ""
				for i, value := range f.values {
					if value == v {
						row.Choice = f.labels[i]
					}
				}
				row.Default = translator.T("Default: %s", f.labels[0])
			}
			group.Rows = append(group.Rows, row)
		}
		out = append(out, group)
	}
	return out
}

// setTuningField stores a row's value in t: v for a number (its default
// stores zero), on for a switch, the label's value for a choice.
func setTuningField(t *settings.Tuning, key string, v float64, on bool, label string) {
	for _, g := range tuningGroups(i18n.CurrentTranslator()) {
		for _, f := range g.fields {
			if f.key != key {
				continue
			}
			switch {
			case f.num != nil:
				n := int(v)
				if v == f.def || v < f.lo || v > f.hi {
					n = 0
				}
				*f.num(t) = n
			case f.flag != nil:
				*f.flag(t) = on
			default:
				for i, l := range f.labels {
					if l == label {
						*f.text(t) = f.values[i]
					}
				}
			}
			return
		}
	}
}
