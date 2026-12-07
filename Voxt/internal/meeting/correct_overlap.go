package meeting

// The correction hides under the recording and the final pass
// (behavior.md: the transcript's correction). While the meeting records,
// each piece's lines are corrected as it comes, as the next turn of one
// conversation, the way a dictation's pieces are cleaned up; once the first
// track's final segments exist, their correction batches start while the
// next track still transcribes; as many requests are in flight as the
// correction itself asks at once (corrector.at), and the
// correction that follows reuses the results by line text. Echo dropping
// only removes whole mic lines, never rewrites them, so a surviving
// line's speculative correction stays valid and a dropped line's one is
// discarded with it.

import (
	"context"
	"slices"
	"sync"

	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// A correctionOverlap is the meeting's correction asked ahead of the one
// after the final pass: while it records, of the lines each live piece
// brings (feed), and during the final pass, of the first track's final
// segments (speculate). Start arms it when the meeting works while it
// records, runFinalize otherwise.
type correctionOverlap struct {
	meeting string
	ctx     context.Context
	cancel  context.CancelFunc
	slots   chan struct{} // the correction requests in flight; nil: no limit
	wg      sync.WaitGroup
	mu      sync.Mutex
	fixed   map[string]string // recognised line text -> corrected text
	asked   map[string]bool   // line texts already asked, or being asked
	turns   []llm.Message     // the pieces corrected while it records, and their answers
	live    sync.Mutex        // held by the pieces' correction: one turn after another
	landed  func()            // after each round of batches: the summary looks at what settled
}

// startCorrectOverlap arms the overlap for a meeting, or returns nil when
// the correction cannot overlap: no language model, or one served on this
// Mac (it would share the GPU and memory with recognition, as live polish
// already avoids, behavior.md 5.31b).
func (m *Manager) startCorrectOverlap(id string) *correctionOverlap {
	if m.cfg.LLM == nil {
		return nil
	}
	if m.cfg.LLMIsLocal != nil && m.cfg.LLMIsLocal(m.cfg.Settings().LLM) && !m.cfg.tuning().OverlapOnLocalLLM {
		return nil
	}
	c := corrector{tuning: m.cfg.tuning(), together: m.cfg.together()}
	ctx, cancel := context.WithCancel(context.Background())
	return &correctionOverlap{meeting: id, ctx: ctx, cancel: cancel, fixed: map[string]string{}, slots: make(chan struct{}, c.at())}
}

// speculate corrects the first track's final segments in the background,
// but for the lines already asked while the meeting recorded; a failed
// batch is left out and asked again by the correction after the final
// pass.
func (o *correctionOverlap) speculate(cfg Config, segs []Segment) {
	o.mu.Lock()
	rows := make([]store.MeetingSegment, 0, len(segs))
	for _, s := range segs {
		if !o.asked[s.Text] {
			rows = append(rows, store.MeetingSegment{Idx: len(rows), Text: s.Text})
		}
	}
	batches := (&corrector{clean: cfg.clean()}).batches(rows)
	o.markAsked(batches)
	o.mu.Unlock()
	o.ask(cfg, batches, false)
}

// feedCorrection corrects the lines of a piece recognised while the
// meeting records, as the next turn of the conversation of the pieces
// before it (a meeting is a long dictation, behavior.md 5.31c).
func (m *Manager) feedCorrection(id string, segs []Segment) {
	m.mu.Lock()
	o, cfg := m.cfg.correctOverlap, m.cfg
	m.mu.Unlock()
	if o == nil || o.meeting != id || len(segs) == 0 {
		return
	}
	rows := make([]store.MeetingSegment, 0, len(segs))
	o.mu.Lock()
	for _, s := range segs {
		if !o.asked[s.Text] {
			rows = append(rows, store.MeetingSegment{Idx: len(rows), Text: s.Text})
		}
	}
	batches := (&corrector{clean: cfg.clean()}).batches(rows)
	o.markAsked(batches)
	o.mu.Unlock()
	o.ask(cfg, batches, !cfg.clean().SeparateParts)
}

// liveTurns is the conversation of the pieces corrected so far.
func (o *correctionOverlap) liveTurns() []llm.Message {
	o.mu.Lock()
	defer o.mu.Unlock()
	return slices.Clone(o.turns)
}

// markAsked notes the batches' texts as asked; o.mu is held.
func (o *correctionOverlap) markAsked(batches [][]store.MeetingSegment) {
	if o.asked == nil {
		o.asked = map[string]bool{}
	}
	for _, b := range batches {
		for _, s := range b {
			o.asked[s.Text] = true
		}
	}
}

// ask corrects the batches in the background, as many at once as the
// correction itself asks (corrector.at). With live, they are the turns
// of the pieces' conversation, one after another; else each joins it.
func (o *correctionOverlap) ask(cfg Config, batches [][]store.MeetingSegment, live bool) {
	if len(batches) == 0 {
		return
	}
	ctx := o.ctx
	if ctx == nil {
		ctx = context.Background()
	}
	o.wg.Add(1)
	go func() {
		defer o.wg.Done()
		chat, err := cfg.LLM(ctx, cfg.Settings().LLM)
		if err != nil || chat == nil {
			return
		}
		var tc TranscriptContext
		if cfg.Context != nil {
			tc = cfg.Context(ctx)
		}
		c := &corrector{chat: chat, tc: tc, style: cfg.Settings().CorrectionStyle, tuning: cfg.tuning(), clean: cfg.clean(), together: cfg.together(), log: cfg.Log, now: cfg.clock()}
		if !c.clean.SeparateParts {
			c.turns = o.liveTurns
		}
		if live {
			// shortcut: two pieces close together may take their turns out of
			// order; each turn still answers its own lines.
			o.live.Lock()
			defer o.live.Unlock()
			c.keep = func(ask, answer llm.Message) {
				o.mu.Lock()
				o.turns = append(o.turns, ask, answer)
				o.mu.Unlock()
			}
		}
		llm.Together(len(batches), c.at(), func(i int) {
			got, err := o.correctBatch(ctx, c, batches[i])
			if err != nil {
				return
			}
			o.mu.Lock()
			defer o.mu.Unlock()
			for _, s := range batches[i] {
				if t, ok := got[s.Idx]; ok {
					o.fixed[s.Text] = t
				}
			}
		})
		if o.landed != nil {
			o.landed()
		}
	}()
}

// take waits for the speculative correction and returns its results by
// recognised line text.
func (o *correctionOverlap) take() map[string]string {
	o.wg.Wait()
	o.mu.Lock()
	defer o.mu.Unlock()
	return o.fixed
}

// correctBatch runs one batch in one of the overlap's slots; a nil
// overlap means no other correction can be running.
func (o *correctionOverlap) correctBatch(ctx context.Context, c *corrector, batch []store.MeetingSegment) (map[int]string, error) {
	if o == nil || o.slots == nil {
		return c.batch(ctx, batch)
	}
	o.slots <- struct{}{}
	defer func() { <-o.slots }()
	return c.batch(ctx, batch)
}
