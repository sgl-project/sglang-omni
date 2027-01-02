package meeting

// The summary asked while the meeting records (settings.MeetingTuning.SummaryLive,
// behavior.md 5.31c). Every SummaryLiveMinutes of the meeting, once a line
// past them is corrected, that part goes to the language model:
//
//	warm    a 1-token request with the meeting so far, as the summary's
//	        prompt starts, so the service's prompt cache holds it at the end;
//	notes   a turn of one conversation that summarises only the new part;
//	        at the end one more turn writes the whole summary from them and
//	        the rest of the meeting;
//	append  the same turns; at the end the last turn summarises only the
//	        rest and titles the whole meeting, and the summary is the parts'
//	        texts joined, so only the last part is written after the end.
//
// The turns go one after another, as the correction's do. A turn that
// fails, or a meeting shorter than one part, leaves the summary to the
// whole meeting in one request.

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

const (
	summaryLiveWarm    = "warm"
	summaryLiveNotes   = "notes"
	summaryLiveAppend  = "append"
	summaryLiveMinutes = 10

	liveSummaryPart  = "The meeting below is still going on. This is its part %d, from %s. The turns above summarised the parts before it: summarise only this part, without repeating them, following these instructions.\n\n"
	liveSummaryLast  = "The meeting has ended. Below is its last part, from %s. The turns above summarised the parts before it: summarise only this last part, without repeating them, following these instructions, but give as the title the title of the whole meeting.\n\n"
	liveSummaryWhole = "The meeting has ended. Below is its last part, from %s. Write the summary of the whole meeting, from the parts summarised in the turns above and this last part, giving each its due, following these instructions.\n\n"
)

// liveSummary is a meeting's summary asked while it records. feed and
// advance are the correction overlap's; finish is the summary's after
// the end.
type liveSummary struct {
	mode     string
	every    time.Duration
	template string
	name     func([]Segment) string // names the summary's language from the lines so far (Manager.mainLanguage)
	language string                 // keep the first concrete language for later turns
	chars    int                    // settings.MeetingTuning.SummaryChars, which the warm-up's prompt carries as the summary's
	ctx      context.Context
	cancel   context.CancelFunc

	mu     sync.Mutex
	lines  []Segment     // the lines recognised while it records
	sent   []summaryLine // the corrected lines actually included in earlier turns
	from   time.Duration // where the part not asked yet starts
	asked  int           // parts asked
	parts  []Summary     // append: each part's summary, in order
	failed bool          // a part's turn failed
	// unnamed: a part was asked without speakers, as nobody but the user had spoken.
	unnamed bool
	tail    chan struct{} // closed when the last part asked is done
	conv    conversation
}

type summaryLine struct {
	source  Source
	startMS int64
	speaker string
	text    string
}

func summaryInput(l Segment) summaryLine {
	return summaryLine{l.Source, l.Start.Milliseconds(), l.Speaker, strings.TrimSpace(l.Text)}
}

// newLiveSummary is the summary asked while it records, nil when t asks
// for none.
func newLiveSummary(t settings.MeetingTuning, template string, name func([]Segment) string) *liveSummary {
	if t.SummaryLive != summaryLiveWarm && t.SummaryLive != summaryLiveNotes && t.SummaryLive != summaryLiveAppend {
		return nil
	}
	ctx, cancel := context.WithCancel(local.Background(context.Background()))
	return &liveSummary{mode: t.SummaryLive, every: time.Duration(settings.Or(t.SummaryLiveMinutes, summaryLiveMinutes)) * time.Minute,
		template: template, name: name, chars: t.SummaryChars, ctx: ctx, cancel: cancel}
}

func (s *liveSummary) feed(segs []Segment) {
	if s == nil {
		return
	}
	s.mu.Lock()
	s.lines = append(s.lines, segs...)
	s.mu.Unlock()
}

// advance asks the parts a line past them completes, with the corrected
// text by recognised text (fixed), one after another.
func (s *liveSummary) advance(chat SummaryChat, fixed map[string]string) {
	if s == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	var latest time.Duration
	for _, l := range s.lines {
		latest = max(latest, l.Start)
	}
	for s.from+s.every <= latest {
		from, to := s.from, s.from+s.every
		s.from = to
		s.asked++
		n := s.asked
		var sofar, part []Segment
		for _, l := range s.lines {
			if t, ok := fixed[l.Text]; ok {
				l.Text = t
			}
			if l.Start < to {
				sofar = append(sofar, l)
				if l.Start >= from {
					part = append(part, l)
				}
			}
		}
		byStart := func(a, b Segment) int { return int(a.Start - b.Start) }
		slices.SortStableFunc(sofar, byStart)
		slices.SortStableFunc(part, byStart)
		if s.mode != summaryLiveWarm {
			for _, l := range part {
				s.sent = append(s.sent, summaryInput(l))
			}
		}
		language := s.language
		if language == "" {
			language = s.name(sofar)
			if language != transcriptLanguage {
				s.language = language
			}
		}
		named := OthersSpoke(sofar)
		s.unnamed = s.unnamed || !named
		before, done := s.tail, make(chan struct{})
		s.tail = done
		go func() {
			defer close(done)
			if before != nil {
				select {
				case <-before:
				case <-s.ctx.Done():
					return
				}
			}
			if s.mode == summaryLiveWarm {
				_, _ = chat.Chat(s.ctx, llm.Request{MaxTokens: 1, Messages: []llm.Message{{Role: llm.User,
					Content: RenderSummaryPrompt(s.template, language, TranscriptRecord(sofar, nil), settings.Or(s.chars, SummaryChars(to)))}}})
				return
			}
			answer, err := s.turn(s.ctx, chat, fmt.Sprintf(liveSummaryPart, n, partClock(from))+RenderSummaryPrompt(s.template, language, transcriptRecord(part, nil, named), 0), nil)
			sum, perr := ParseSummary(answer)
			s.mu.Lock()
			defer s.mu.Unlock()
			if err != nil || perr != nil {
				s.failed = true
				return
			}
			s.parts = append(s.parts, sum)
		}()
	}
}

// turn asks content as the next turn of the summary's conversation.
func (s *liveSummary) turn(ctx context.Context, chat SummaryChat, content string, draft func(string)) (string, error) {
	asked := llm.Message{Role: llm.User, Content: content}
	base := s.conv.get()
	for attempt := 0; ; attempt++ {
		var soFar strings.Builder
		req := llm.Request{Messages: append(base, asked)}
		if draft != nil {
			req.OnDelta = func(d string) {
				soFar.WriteString(d)
				draft(soFar.String())
			}
		}
		resp, err := chat.Chat(ctx, req)
		if err == nil {
			s.conv.add(asked, resp.Text)
			return strings.TrimSpace(resp.Text), nil
		}
		if !errors.Is(err, local.ErrPreempted) || attempt >= 1 || ctx.Err() != nil {
			return "", err
		}
	}
}

// finish writes the summary from the parts asked while it recorded and
// the meeting's lines from the last part on (segs, in spoken order);
// false when it has none to go on from (warm, no part, a failed part) or
// its last turn fails, and the summary is the whole meeting's.
func (s *liveSummary) finish(ctx context.Context, chat SummaryChat, segs []Segment, names map[string]string, chars int, draft func(string)) (Summary, bool) {
	if s == nil {
		return Summary{}, false
	}
	s.mu.Lock()
	tail := s.tail
	s.mu.Unlock()
	if tail != nil {
		select {
		case <-tail:
		case <-ctx.Done():
			return Summary{}, false
		}
	}
	s.mu.Lock()
	from, asked, failed, parts, language := s.from, s.asked, s.failed, slices.Clone(s.parts), s.language
	sent, unnamed := s.sent, s.unnamed
	s.mu.Unlock()
	if s.mode == summaryLiveWarm || asked == 0 || failed { // warm: the cache is the service's, once the last warm-up is in
		return Summary{}, false
	}
	named := OthersSpoke(segs)
	if named && unnamed { // the turns so far do not say whose words they had
		return Summary{}, false
	}
	// Live turns use anonymous labels. A new name or a changed attribution
	// needs a fresh summary, even when the audio timestamps are identical.
	n := 0
	for _, l := range segs {
		if l.Start >= from {
			break
		}
		if n >= len(sent) || sent[n] != summaryInput(l) || strings.TrimSpace(names[l.Speaker]) != "" {
			return Summary{}, false
		}
		n++
	}
	if n != len(sent) {
		return Summary{}, false
	}
	if language == "" {
		language = s.name(segs)
	}
	record := transcriptRecord(segs[n:], names, named)
	if s.mode == summaryLiveNotes {
		answer, err := s.turn(ctx, chat, fmt.Sprintf(liveSummaryWhole, partClock(from))+RenderSummaryPrompt(s.template, language, record, chars), draft)
		if err != nil {
			return Summary{}, false
		}
		sum, err := ParseSummary(answer)
		return sum, err == nil
	}
	answer, err := s.turn(ctx, chat, fmt.Sprintf(liveSummaryLast, partClock(from))+RenderSummaryPrompt(s.template, language, record, 0), nil)
	if err != nil {
		return Summary{}, false
	}
	last, err := ParseSummary(answer)
	if err != nil {
		return Summary{}, false
	}
	var bodies, takeaways, todos []string
	for _, p := range append(parts, last) {
		bodies = append(bodies, p.Body)
		takeaways = append(takeaways, p.Takeaways...)
		todos = append(todos, p.Todos...)
	}
	return Summary{Title: last.Title, Body: strings.Join(bodies, "\n\n"), Takeaways: cleanTodos(takeaways), Todos: cleanTodos(todos)}, true
}

// partClock is a part's start in the meeting as mm:ss.
func partClock(d time.Duration) string {
	return fmt.Sprintf("%02d:%02d", int(d.Minutes()), int(d.Seconds())%60)
}
