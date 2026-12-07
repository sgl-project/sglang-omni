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
	// Effects are what raising and lowering it do (a switch: on, off).
	Effects []tuningEffectViewState `json:"effects,omitempty"`
	Stage   string                  `json:"stage,omitempty"` // "Affects writing the answer (decode)"
}

type tuningEffectViewState struct {
	Label string `json:"label"` // "Higher", "Turned on"
	Text  string `json:"text"`
}

type tuningGroupViewState struct {
	Title string               `json:"title"`
	Note  string               `json:"note"`
	Rows  []tuningRowViewState `json:"rows"`
	// Picture draws an example with the rows' values (settings_tuning_picture.go).
	Picture []tuningBarViewState `json:"picture,omitempty"`
}

// tuningField is one row: a number (num), a switch (flag) or a choice
// (text, among values shown as labels).
type tuningField struct {
	key, title, help, unit string
	up, down               string
	stage                  string // the language model work it changes: "prefill", "decode", "both"; "" none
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

// tuningGroups lists the rows (the defaults are the code's constants):
// help says what a row is, up and down what raising or lowering it (for
// a switch: turning it on or off) does.
func tuningGroups(translator *i18n.Translator) []tuningGroup {
	sec, ms, words, chars, lines := translator.T("s"), translator.T("ms"), translator.T("words"), translator.T("characters"), translator.T("lines")
	return []tuningGroup{
		{title: translator.T("Speech pieces"), note: translator.T("While you speak, a long recording is recognised piece by piece, so less is left after you stop. A meeting's last pass is cut into the same pieces. Speech models on this Mac only."), fields: []tuningField{
			{key: "asr.after", title: translator.T("Split recordings longer than"), unit: sec, def: 60, lo: 10, hi: 600, step: 5, num: func(t *settings.Tuning) *int { return &t.ASR.PiecesAfterSec },
				help: translator.T("Shorter recordings are recognised in one go after you stop."),
				up:   translator.T("More recordings are recognised whole, with full context; after a long one you wait longer."),
				down: translator.T("Less wait after a long recording; each piece sees less of what follows.")},
			{key: "asr.min", title: translator.T("Shortest piece"), unit: sec, def: 20, lo: 5, hi: 300, step: 5, num: func(t *settings.Tuning) *int { return &t.ASR.PieceMinSec },
				help: translator.T("Voxt looks for a pause to cut at only after this."),
				up:   translator.T("Longer pieces, with more context."),
				down: translator.T("Shorter pieces, with less context.")},
			{key: "asr.max", title: translator.T("Longest piece"), unit: sec, def: 45, lo: 10, hi: 600, step: 5, num: func(t *settings.Tuning) *int { return &t.ASR.PieceMaxSec },
				help: translator.T("With no pause by then, the piece is cut at its quietest moment. Must be longer than the shortest piece."),
				up:   translator.T("Longer pieces; up to this much is left to recognise after you stop."),
				down: translator.T("Less left after you stop; more cuts land mid-sentence.")},
			{key: "asr.pause", title: translator.T("Shortest pause to cut at"), unit: ms, def: 300, lo: 100, hi: 3000, step: 50, num: func(t *settings.Tuning) *int { return &t.ASR.PauseMinMS },
				help: translator.T("A piece ends only at a silence at least this long."),
				up:   translator.T("Cuts land between sentences more often; more pieces run to the longest length."),
				down: translator.T("A short breath can end a piece, so a cut may land mid-sentence.")},
			{key: "asr.earlyAfter", stage: "decode", title: translator.T("Split recordings longer than (Fastest)"), unit: sec, def: 20, lo: 5, hi: 600, step: 5, num: func(t *settings.Tuning) *int { return &t.ASR.EarlyPiecesAfterSec },
				help: translator.T("The same, when Transcribe uses Fastest and cleans up pieces while you speak."),
				up:   translator.T("Fewer recordings are cleaned up while you speak; more is left after you stop."),
				down: translator.T("Shorter recordings are cleaned up while you speak too.")},
			{key: "asr.earlyMin", stage: "decode", title: translator.T("Shortest piece (Fastest)"), unit: sec, def: 10, lo: 5, hi: 300, step: 5, num: func(t *settings.Tuning) *int { return &t.ASR.EarlyPieceMinSec },
				help: translator.T("The shortest piece when pieces are cleaned up while you speak."),
				up:   translator.T("Better clean-up: in the evaluation, 30 s pieces lost about 2 points."),
				down: translator.T("Pieces reach the language model sooner; in the evaluation, 6 s pieces lost over 10 points.")},
			{key: "asr.earlyMax", stage: "decode", title: translator.T("Longest piece (Fastest)"), unit: sec, def: 25, lo: 10, hi: 600, step: 5, num: func(t *settings.Tuning) *int { return &t.ASR.EarlyPieceMaxSec },
				help: translator.T("Must be longer than the shortest piece."),
				up:   translator.T("Longer pieces; more is left after you stop."),
				down: translator.T("Less left after you stop; more cuts land mid-sentence.")},
		}},
		{title: translator.T("Dictation clean-up"), note: translator.T("How Transcribe splits a text for the language model, and when it asks. Pick when to clean up on the Transcribe page. After you stop, you mostly wait for the model to write its answer (decode); reading the input (prefill) takes a few percent of that."), fields: []tuningField{
			{key: "clean.partWords", stage: "decode", title: translator.T("Part size for a long text"), unit: words, def: compose.PieceWords, lo: 50, hi: 5000, step: 50, num: func(t *settings.Tuning) *int { return &t.Clean.PartWords },
				help: translator.T("A long text is cleaned up in parts of at most this size."),
				up:   translator.T("Fewer seams between parts; each part takes longer on a slow model."),
				down: translator.T("More parts, each done sooner; sentences may not join up at the seams.")},
			{key: "clean.together", stage: "decode", title: translator.T("Parts sent at once"), def: 4, lo: 1, hi: 16, step: 1, num: func(t *settings.Tuning) *int { return &t.Clean.PartsTogether },
				help: translator.T("For a remote language model: how many parts of a long text, or of a meeting's correction and summary, go out together."),
				up:   translator.T("A long text and a meeting's summary finish sooner; a service with a rate limit refuses more requests."),
				down: translator.T("Fewer refused requests; a long text and a meeting's summary take longer.")},
			{key: "clean.earlyAfter", stage: "decode", title: translator.T("Clean up piece by piece past (Fastest)"), unit: sec, def: 45, lo: 10, hi: 600, step: 5, num: func(t *settings.Tuning) *int { return &t.Clean.EarlyCleanAfterSec },
				help: translator.T("With Fastest, a recording longer than this is cleaned up piece by piece while you speak."),
				up:   translator.T("Fewer recordings are cleaned up piece by piece; more is left after you stop."),
				down: translator.T("Shorter recordings are cleaned up piece by piece too: less wait, more requests.")},
			{key: "clean.separate", stage: "prefill", title: translator.T("Clean up each piece on its own"), flag: func(t *settings.Tuning) *bool { return &t.Clean.SeparateParts },
				help: translator.T("How the pieces cleaned up while you speak go to the language model."),
				up:   translator.T("Each request carries its own piece only: fewer tokens, but a correction that refers to an earlier piece is missed."),
				down: translator.T("The pieces go as turns of one conversation, so the model reads every earlier piece: about 12 times the input.")},
			{key: "clean.carry", title: translator.T("Move a cut sentence to the next piece"), flag: func(t *settings.Tuning) *bool { return &t.Clean.CarrySentence },
				help: translator.T("When a piece ends mid-sentence, that sentence waits and is cleaned up with the next piece."),
				up:   translator.T("In the evaluation, 5-minute recordings scored about 5 points higher; the last sentence waits for the next piece."),
				down: translator.T("A sentence cut between two pieces is cleaned up in two halves.")},
			{key: "clean.block", stage: "decode", title: translator.T("Block size (Balanced)"), unit: chars, def: compose.PieceChars, lo: 50, hi: 3000, step: 50, num: func(t *settings.Tuning) *int { return &t.Clean.LiveBlockChars },
				help: translator.T("With Balanced, finished sentences go out in blocks of at most this size."),
				up:   translator.T("Fewer requests with more context; more is left after you stop."),
				down: translator.T("Less left after you stop; in the evaluation, very small blocks lost quality and some models wrote nonsense.")},
			{key: "clean.context", stage: "prefill", title: translator.T("Earlier text sent with a block (Balanced)"), unit: chars, def: compose.PieceChars, lo: 50, hi: 3000, step: 50, num: func(t *settings.Tuning) *int { return &t.Clean.LiveContextChars },
				help: translator.T("The cleaned text just before a block goes with it, so that sentences join up."),
				up:   translator.T("Sentences join up better; each request reads more."),
				down: translator.T("Less to read; a block may not join up with the text before it.")},
			{key: "clean.headPause", stage: "decode", title: translator.T("Pause before sending (Fastest)"), unit: ms, def: 500, lo: 100, hi: 5000, step: 100, num: func(t *settings.Tuning) *int { return &t.Clean.HeadPauseMS },
				help: translator.T("With Fastest, after this much silence the whole text so far is sent."),
				up:   translator.T("Fewer requests; the result is less often ready the moment you stop."),
				down: translator.T("More requests; the result is more often ready the moment you stop.")},
			{key: "clean.headAsks", stage: "decode", title: translator.T("Most sends per recording (Fastest)"), def: 20, lo: 1, hi: 200, step: 1, num: func(t *settings.Tuning) *int { return &t.Clean.HeadAsks },
				help: translator.T("The most whole-text requests one recording sends before you stop."),
				up:   translator.T("A long recording keeps sending: more requests and tokens."),
				down: translator.T("Fewer requests; late in a long recording, nothing is sent ahead.")},
			{key: "clean.headKeep", stage: "decode", title: translator.T("Requests kept running (Fastest)"), def: 3, lo: 1, hi: 10, step: 1, num: func(t *settings.Tuning) *int { return &t.Clean.HeadKeep },
				help: translator.T("How many of the latest whole-text requests keep running; older ones are stopped."),
				up:   translator.T("More requests run at the same time."),
				down: translator.T("Fewer requests at the same time; an older request is stopped sooner.")},
			{key: "clean.terms", stage: "prefill", title: translator.T("Largest dictionary for cleaning up while you speak"), def: compose.GlossaryAllUpTo, lo: 0, hi: 1000, step: 10, num: func(t *settings.Tuning) *int { return &t.Clean.LiveMaxTerms },
				help: translator.T("With more terms than this in the dictionary, the clean-up waits until you stop."),
				up:   translator.T("A larger dictionary still cleans up while you speak; each request carries the whole dictionary."),
				down: translator.T("With a large dictionary, the clean-up waits until you stop, so you wait longer.")},
			{key: "clean.local", stage: "both", title: translator.T("Clean up while you speak with a model on this Mac"), flag: func(t *settings.Tuning) *bool { return &t.Clean.LiveOnLocalLLM },
				help: translator.T("Whether a language model on this Mac cleans up while you speak."),
				up:   translator.T("Less left after you stop; the language model shares the GPU with the speech model, which can slow both down."),
				down: translator.T("With a model on this Mac, the clean-up waits until you stop.")},
		}},
		{title: translator.T("Meetings"), note: translator.T("How a meeting is recognised, corrected and summarised. A meeting runs as a long dictation: while it records, its pieces are recognised, corrected and summarised."), fields: []tuningField{
			{key: "meeting.lines", stage: "both", title: translator.T("Lines per correction request"), unit: lines, def: 250, lo: 10, hi: 2000, step: 10, num: func(t *settings.Tuning) *int { return &t.Meeting.CorrectBatchLines },
				help: translator.T("A correction request carries at most this many lines."),
				up:   translator.T("Fewer requests; each line sees more of the meeting, and each answer takes longer."),
				down: translator.T("More requests, each answered sooner; each line sees less of the meeting.")},
			{key: "meeting.chars", stage: "both", title: translator.T("Characters per correction request"), unit: chars, def: 20000, lo: 1000, hi: 200000, step: 1000, num: func(t *settings.Tuning) *int { return &t.Meeting.CorrectBatchRunes },
				help: translator.T("A request ends at whichever comes first: the lines or the characters."),
				up:   translator.T("Fewer, longer requests; the model needs a larger context."),
				down: translator.T("More, shorter requests, which fit a model with a smaller context.")},
			{key: "meeting.thinking", stage: "decode", title: translator.T("Thinking for the correction"), text: func(t *settings.Tuning) *string { return &t.Meeting.CorrectThinking },
				values: []string{"", "none", "medium", "high"}, labels: []string{translator.T("Low"), translator.T("None"), translator.T("Medium"), translator.T("High")},
				help: translator.T("How much the model thinks before it corrects. A model without thinking ignores this."),
				up:   translator.T("More careful corrections, slower and costlier."),
				down: translator.T("Faster and cheaper corrections.")},
			{key: "meeting.separate", stage: "prefill", title: translator.T("Correct each piece on its own"), flag: func(t *settings.Tuning) *bool { return &t.Meeting.CorrectSeparate },
				help: translator.T("How the pieces corrected while the meeting records go to the language model, as a dictation's pieces do."),
				up:   translator.T("Each request carries its own lines only: fewer tokens, but a name may be spelled differently in different parts."),
				down: translator.T("The pieces go as turns of one conversation, so the model reads every earlier piece and keeps names the same.")},
			{key: "meeting.window", stage: "prefill", title: translator.T("Summary chunk size"), unit: chars, def: 12000, lo: 2000, hi: 200000, step: 1000, num: func(t *settings.Tuning) *int { return &t.Meeting.SummaryWindowRunes },
				help: translator.T("A longer transcript is summarised in chunks of this size, then the summaries are joined."),
				up:   translator.T("Fewer chunks: the summary sees more at once, which needs a model with a larger context."),
				down: translator.T("More chunks and requests; points far apart meet only in the last step.")},
			{key: "meeting.summarySeparate", stage: "prefill", title: translator.T("Summarise each chunk on its own"), flag: func(t *settings.Tuning) *bool { return &t.Meeting.SummarySeparate },
				help: translator.T("How the chunks of a long meeting go to the language model for its summary."),
				up:   translator.T("Each chunk is summarised alone, several at once, and the summaries are joined in a last step."),
				down: translator.T("The chunks go as turns of one conversation: each answer is the summary so far, and the last one is the summary, with no joining step.")},
			{key: "meeting.together", stage: "decode", title: translator.T("Requests at once"), def: 4, lo: 1, hi: 16, step: 1, num: func(t *settings.Tuning) *int { return &t.Meeting.Together },
				help: translator.T("How many correction requests or summary chunks go to a model on another computer at once. A model on this Mac gets one at a time."),
				up:   translator.T("The meeting is done sooner; a slow or rate-limited service may refuse some requests."),
				down: translator.T("Fewer requests at once; the meeting takes longer to finish.")},
			{key: "meeting.afterStop", stage: "both", title: translator.T("Work only after the meeting ends"), flag: func(t *settings.Tuning) *bool { return &t.Meeting.AfterStop },
				help: translator.T("Off: a meeting is recognised, corrected and summarised in pieces while it records, as a long dictation is. On: all of it waits until the meeting ends."),
				up:   translator.T("Nothing is sent while you record; the meeting takes longer to finish after it ends."),
				down: translator.T("Less is left when the meeting ends; requests run while you record.")},
			{key: "meeting.local", stage: "both", title: translator.T("Correct during the final pass with a model on this Mac"), flag: func(t *settings.Tuning) *bool { return &t.Meeting.OverlapOnLocalLLM },
				help: translator.T("Whether a language model on this Mac corrects while recognition finishes."),
				up:   translator.T("The meeting is done sooner; the correction shares the GPU with recognition."),
				down: translator.T("The correction waits until recognition ends.")},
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
			up, down := translator.T("Higher"), translator.T("Lower")
			if f.flag != nil {
				up, down = translator.T("Turned on"), translator.T("Turned off")
			}
			row.Effects = []tuningEffectViewState{{up, f.up}, {down, f.down}}
			row.Stage = map[string]string{"prefill": translator.T("Affects reading the input (prefill)"), "decode": translator.T("Affects writing the answer (decode)"),
				"both": translator.T("Affects reading and writing (prefill and decode)")}[f.stage]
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
		group.Picture = tuningPicture(translator, len(out), group.Rows)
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
