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
	"maps"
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
	wg      sync.WaitGroup
	mu      sync.Mutex
	fixed   map[string]string // recognised line text -> corrected text
	asked   map[string]bool   // line texts already asked, or being asked
	tail    chan struct{}     // closed when the last round asked is done: rounds go in the order asked
	sum     *liveSummary      // the summary asked while it records (summary_live.go), nil for none
	changed func()            // a batch landed: put its text back on the meeting card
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
	ctx, cancel := context.WithCancel(context.Background())
	o := &correctionOverlap{meeting: id, ctx: ctx, fixed: map[string]string{},
		sum: newLiveSummary(m.cfg.tuning(), m.cfg.Settings().Prompt, m.mainLanguage)}
	o.changed = func() { m.publishCorrections(id) }
	o.cancel = func() {
		cancel()
		if s := o.takeSummary(); s != nil {
			s.cancel()
		}
	}
	return o
}

// takeSummary hands the summary asked while it records to the summary
// after the end: dropping the overlap no longer cancels it.
func (o *correctionOverlap) takeSummary() *liveSummary {
	if o == nil {
		return nil
	}
	o.mu.Lock()
	defer o.mu.Unlock()
	s := o.sum
	o.sum = nil
	return s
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
	o.ask(cfg, batches)
}

// feedCorrection corrects the lines of a piece recognised while the
// meeting records (behavior.md 5.31c).
func (m *Manager) feedCorrection(id string, segs []Segment) {
	m.mu.Lock()
	cfg := m.cfg
	m.mu.Unlock()
	o := m.overlapFor(id)
	if o == nil || len(segs) == 0 {
		return
	}
	rows := make([]store.MeetingSegment, 0, len(segs))
	o.mu.Lock()
	o.sum.feed(segs)
	for _, s := range segs {
		if !o.asked[s.Text] {
			rows = append(rows, store.MeetingSegment{Idx: len(rows), Text: s.Text})
		}
	}
	batches := (&corrector{clean: cfg.clean()}).batches(rows)
	o.markAsked(batches)
	o.mu.Unlock()
	o.ask(cfg, batches)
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

// ask corrects the batches in the background, one round after another in
// the order asked, each as many at once as the correction itself asks
// (corrector.at).
func (o *correctionOverlap) ask(cfg Config, batches [][]store.MeetingSegment) {
	if len(batches) == 0 {
		return
	}
	ctx := o.ctx
	if ctx == nil {
		ctx = context.Background()
	}
	o.mu.Lock()
	before, done := o.tail, make(chan struct{})
	o.tail = done
	o.mu.Unlock()
	o.wg.Add(1)
	go func() {
		defer o.wg.Done()
		defer close(done)
		if before != nil {
			select {
			case <-before:
			case <-ctx.Done():
				return
			}
		}
		chat, err := cfg.LLM(ctx, cfg.Settings().LLM)
		if err != nil || chat == nil {
			return
		}
		var tc TranscriptContext
		if cfg.Context != nil {
			tc = cfg.Context(ctx)
		}
		tc = tc.withContext(cfg.ownContext(ctx, o.meeting))
		c := &corrector{chat: chat, tc: tc, style: cfg.Settings().CorrectionStyle, tuning: cfg.tuning(), clean: cfg.clean(), together: cfg.together(), log: cfg.Log, now: cfg.clock()}
		llm.Together(len(batches), c.at(), func(i int) {
			got, err := c.batch(ctx, batches[i])
			o.mu.Lock()
			landed := false
			for _, s := range batches[i] {
				if t, ok := got[s.Idx]; ok && err == nil {
					o.fixed[s.Text] = t
					landed = true
				}
			}
			changed := o.changed
			o.mu.Unlock()
			if landed && changed != nil {
				changed()
			}
		})
		o.mu.Lock()
		sum, fixed := o.sum, maps.Clone(o.fixed)
		o.mu.Unlock()
		sum.advance(chat, fixed) // the parts this round's lines complete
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

// publishCorrections puts landed corrections on the recording meeting's own
// rows. It changes no storage: the final pass still reuses fixed and writes
// the same text to history, the summary and exports. Other rows, and rows
// already corrected, stay as they are.
func (m *Manager) publishCorrections(id string) {
	o := m.overlapFor(id)
	if o == nil {
		return
	}
	o.mu.Lock()
	fixed := maps.Clone(o.fixed)
	o.mu.Unlock()

	m.mu.Lock()
	if m.id != id {
		m.mu.Unlock()
		return
	}
	liveTails := map[Source]string{}
	for _, seg := range m.snap.Segments {
		corrected, correcting := fixed[seg.Text]
		if !correcting || corrected == seg.Text || seg.polished {
			continue
		}
		if live := m.snap.Live[seg.Source]; live != "" {
			liveTails[seg.Source] = LiveAfterCommit(seg.Text, live)
		}
	}
	m.snap.Segments = slices.Clone(m.snap.Segments)
	changed := false
	for i := range m.snap.Segments {
		seg := &m.snap.Segments[i]
		if seg.polished {
			continue
		}
		if text, ok := fixed[seg.Text]; ok && text != seg.Text {
			seg.Text, seg.polished = text, true
			changed = true
		}
	}
	if changed && len(liveTails) > 0 {
		live := make(map[Source]string, len(m.snap.Live))
		maps.Copy(live, m.snap.Live)
		for src, tail := range liveTails {
			if tail == "" {
				delete(live, src)
			} else {
				live[src] = tail
			}
		}
		m.snap.Live = live
	}
	s := m.snap
	m.mu.Unlock()
	if changed {
		m.notify(s)
	}
}
