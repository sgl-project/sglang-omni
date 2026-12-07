package meeting

// A meeting is summarised while it records, as its pieces are cleaned up
// (behavior.md 5.31c): once both tracks have passed a window's worth of
// corrected lines, that window is summarised in the background, as the
// next turn of one conversation whose answers are the summary so far.
// After the meeting, only the lines after the last such window are
// summarised, as the turns after them. settings.MeetingTuning.
// SummarySeparate summarises each window on its own and joins them.

import (
	"context"
	"fmt"
	"slices"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// lineKey names a line across the recording and the final pass: its
// track and where it starts, to the millisecond the store keeps.
type lineKey struct {
	src   Source
	start int64
}

func keyOf(s Segment) lineKey { return lineKey{s.Source, s.Start.Milliseconds()} }

// summaryWindow is a window summarised while the meeting recorded.
type summaryWindow struct {
	keys   map[lineKey]bool
	ask    llm.Message // its request's user message
	output string
}

// windowTurns is the windows as the turns of the summary's conversation.
func windowTurns(windows []summaryWindow) []llm.Message {
	var turns []llm.Message
	for _, w := range windows {
		turns = append(turns, w.ask, llm.Message{Role: llm.Assistant, Content: w.output})
	}
	return turns
}

// windowOutputs is the windows' summaries, in order.
func windowOutputs(windows []summaryWindow) []string {
	var out []string
	for _, w := range windows {
		out = append(out, w.output)
	}
	return out
}

// settled is the lines no window holds yet that every track has passed,
// in order, with their corrected text, leaving out the mic's echoes of
// the system track; it stops at the first line whose correction has not
// landed (it waits for the next look). A line asked whose answer never
// came (a failed request, a line the answer left out) settles as
// recognised, or every line after it would wait for the meeting's end.
func (l *livePieces) settled(o *correctionOverlap) []Segment {
	l.mu.Lock()
	water := time.Duration(-1)
	var all []Segment
	for _, tr := range l.tracks {
		if d := time.Duration(tr.done) * time.Second / asr.SampleRate; water < 0 || d < water {
			water = d
		}
		all = append(all, tr.segs...)
	}
	l.mu.Unlock()
	slices.SortStableFunc(all, func(a, b Segment) int { return int(a.Start - b.Start) })
	echoes := echoKeys(all)
	used := l.summarised()
	var out []Segment
	for _, s := range all {
		if used[keyOf(s)] || echoes[keyOf(s)] {
			continue
		}
		if s.End+echoSlack > water { // the other track's lines that could echo it are in
			break
		}
		o.mu.Lock()
		t, ok := o.fixed[s.Text]
		if !ok && o.missed[s.Text] {
			t, ok = s.Text, true // asked, no answer: the correction after the meeting asks it again
		}
		o.mu.Unlock()
		if !ok {
			break
		}
		s.Text = t
		out = append(out, s)
	}
	return out
}

// echoKeys is the mic lines the meeting drops at its end as echoes of the
// system track (dropEchoes), so that no window holds one and the windows
// stay valid once they are gone.
func echoKeys(all []Segment) map[lineKey]bool {
	var mic, sys []Segment
	for _, s := range all {
		switch s.Source {
		case SourceMic:
			mic = append(mic, s)
		case SourceSystem:
			sys = append(sys, s)
		}
	}
	echoes := map[lineKey]bool{}
	if len(mic) == 0 || len(sys) == 0 {
		return echoes
	}
	kept := map[lineKey]bool{}
	for _, s := range dropEchoes(mic, sys) {
		kept[keyOf(s)] = true
	}
	for _, s := range mic {
		if !kept[keyOf(s)] {
			echoes[keyOf(s)] = true
		}
	}
	return echoes
}

// summarised is the lines the windows hold.
func (l *livePieces) summarised() map[lineKey]bool {
	l.sumMu.Lock()
	defer l.sumMu.Unlock()
	used := map[lineKey]bool{}
	for _, w := range l.windows {
		for k := range w.keys {
			used[k] = true
		}
	}
	return used
}

// summariseSettled summarises the next window once the settled lines
// fill more than one, one window at a time; a failed window is asked
// again at the next look.
func (m *Manager) summariseSettled(ctx context.Context, l *livePieces) {
	m.mu.Lock()
	cfg := m.cfg
	m.mu.Unlock()
	o := m.overlapFor(l.meeting)
	if !l.all || o == nil {
		return
	}
	l.sumMu.Lock()
	if l.summarising {
		l.sumMu.Unlock()
		return
	}
	l.summarising = true
	l.sumMu.Unlock()
	done := func() {
		l.sumMu.Lock()
		l.summarising = false
		l.sumMu.Unlock()
	}
	window := settings.Or(cfg.tuning().SummaryWindowWords, summaryWindowWords)
	lines := l.settled(o)
	// shortcut: the labels are Me and Them; a speaker renamed while the meeting records is named only in the tail.
	if compose.Words(TranscriptRecord(lines, nil)) <= window {
		done() // the rest is summarised after the meeting
		return
	}
	n := 1
	for n < len(lines) && compose.Words(TranscriptRecord(lines[:n+1], nil)) <= window {
		n++
	}
	lines = lines[:n]
	l.wg.Go(func() {
		landed := false
		defer func() {
			done()
			if landed {
				m.summariseSettled(ctx, l) // the lines after it may fill the next window
			}
		}()
		chat, err := cfg.LLM(ctx, cfg.Settings().LLM)
		if err != nil || chat == nil {
			return
		}
		var turns []llm.Message // summarising runs one window at a time: l.windows stays put
		if !cfg.tuning().SummarySeparate {
			l.sumMu.Lock()
			turns = windowTurns(l.windows)
			l.sumMu.Unlock()
		}
		ask, out, u, err := summaryTurn(ctx, chat, cfg.Settings().Prompt, m.mainLanguage(), turns, TranscriptRecord(lines, nil))
		if err != nil {
			return
		}
		w := summaryWindow{keys: map[lineKey]bool{}, ask: ask, output: out}
		for _, s := range lines {
			w.keys[keyOf(s)] = true
		}
		l.sumMu.Lock()
		l.windows = append(l.windows, w)
		l.sumMu.Unlock()
		landed = true
		if cfg.Log != nil {
			cfg.Log(fmt.Sprintf("meeting summary window of %d lines while recording (%d prompt, %d cached, %d output tokens)", len(lines), u.PromptTokens, u.CachedTokens, u.CompletionTokens))
		}
	})
}

// liveWindows is the windows of meeting id summarised while it recorded
// that its final lines still match, in order, and the lines they hold: a
// window is kept while every final line in its span is one it summarised
// and every line it summarised is still there (an echo of the other track
// it held may have gone: its summary would put their words in your mouth).
func (m *Manager) liveWindows(id string, final []Segment) ([]summaryWindow, map[lineKey]bool) {
	l := m.piecesFor(id)
	if l == nil {
		return nil, nil
	}
	have := map[lineKey]bool{}
	for _, s := range final {
		have[keyOf(s)] = true
	}
	l.sumMu.Lock()
	windows := slices.Clone(l.windows)
	l.sumMu.Unlock()
	var kept []summaryWindow
	used := map[lineKey]bool{}
	i := 0
	for _, w := range windows {
		var last time.Duration
		for k := range w.keys {
			last = max(last, time.Duration(k.start)*time.Millisecond)
		}
		ok := true
		for k := range w.keys {
			ok = ok && have[k]
		}
		for ; ok && i < len(final) && final[i].Start <= last; i++ {
			if !w.keys[keyOf(final[i])] {
				ok = false
				break
			}
		}
		if !ok {
			break
		}
		kept = append(kept, w)
		for k := range w.keys {
			used[k] = true
		}
	}
	return kept, used
}
