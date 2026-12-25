package session

import (
	"context"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// Manager runs one session at a time, plus at most one backgrounded one
// (Background): an answer still composing keeps streaming into its card
// while a new session records. Goroutine-safe.
type publication struct {
	snapshot Snapshot
	kept     func(Snapshot)
}

type publisher struct {
	mu       sync.Mutex
	queue    []publication
	wake     *sync.Cond
	done     chan struct{}
	closed   bool
	onChange func(Snapshot)
}

func newPublisher(onChange func(Snapshot)) *publisher {
	p := &publisher{done: make(chan struct{}), onChange: onChange}
	p.wake = sync.NewCond(&p.mu)
	go p.loop()
	return p
}

func (p *publisher) enqueue(publication publication) bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed {
		return false
	}
	p.queue = append(p.queue, publication)
	p.wake.Signal()
	return true
}

func (p *publisher) close() {
	p.mu.Lock()
	p.closed = true
	p.wake.Signal()
	p.mu.Unlock()
	<-p.done
}

func (p *publisher) loop() {
	defer close(p.done)
	for {
		p.mu.Lock()
		for len(p.queue) == 0 && !p.closed {
			p.wake.Wait()
		}
		if len(p.queue) == 0 && p.closed {
			p.mu.Unlock()
			return
		}
		publication := p.queue[0]
		p.queue = p.queue[1:]
		p.mu.Unlock()
		if publication.kept != nil {
			publication.kept(publication.snapshot)
		}
		if p.onChange != nil {
			p.onChange(publication.snapshot)
		}
	}
}

type Manager struct {
	cfg Config

	mu sync.Mutex
	// Each lane publishes in revision order, allocated and queued under mu.
	// A background lane's history write never holds up the foreground lane.
	foregroundPub *publisher
	backgroundPub *publisher
	cur           *run
	// bg is the backgrounded run; its snapshots are its own (run.own),
	// published like the current session's (their IDs differ).
	bg   *run
	snap Snapshot // the current (or last) session's
	rev  uint64
	last string // the last result delivered or shown, for "paste the last result"
	// restUntil is when the services that limited the rate (429) are asked
	// several things at once again (resting).
	restUntil map[string]time.Time
}

// New returns a Manager; nothing runs until Start.
func New(cfg Config) *Manager {
	if cfg.Now == nil {
		cfg.Now = time.Now
	}
	if cfg.AfterFunc == nil {
		cfg.AfterFunc = func(delay time.Duration, callback func()) func() bool {
			timer := time.AfterFunc(delay, callback)
			return timer.Stop
		}
	}
	if cfg.Settings == nil {
		cfg.Settings = settings.Defaults
	}
	if cfg.Locale == nil {
		cfg.Locale = func() string { return "en" }
	}
	if cfg.Log == nil {
		cfg.Log = func(string, string) {}
	}
	if cfg.NewID == nil {
		var n int
		var mu sync.Mutex
		cfg.NewID = func() string { mu.Lock(); defer mu.Unlock(); n++; return "s" + itoa(n) }
	}
	def := func(d *time.Duration, v time.Duration) {
		if *d <= 0 {
			*d = v
		}
	}
	def(&cfg.MinRecording, DefaultMinRecording)
	def(&cfg.ASRTimeout, DefaultASRTimeout)
	def(&cfg.ASRPerSecond, DefaultASRPerSecond)
	def(&cfg.AudioRetention, DefaultAudioRetention)
	def(&cfg.LLMBase, DefaultLLMBase)
	def(&cfg.LLMStall, DefaultLLMStall)
	def(&cfg.LLMPerChar, DefaultLLMPerChar)
	def(&cfg.LLMTimeout, DefaultLLMTimeout)
	def(&cfg.WriteTimeout, DefaultWriteTimeout)
	def(&cfg.ReadTimeout, DefaultReadTimeout)
	def(&cfg.RewriteReadTimeout, DefaultRewriteReadTimeout)
	def(&cfg.DeliverTime, DefaultDeliverTimeout)
	def(&cfg.StopGrace, DefaultStopGrace)
	def(&cfg.EndWordPause, DefaultEndWordPause)
	def(&cfg.WaitNote, DefaultWaitNote)
	m := &Manager{cfg: cfg, snap: Snapshot{State: Idle}}
	m.foregroundPub = newPublisher(cfg.OnChange)
	m.backgroundPub = newPublisher(cfg.OnChange)
	return m
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	var b []byte
	for ; n > 0; n /= 10 {
		b = append([]byte{byte('0' + n%10)}, b...)
	}
	return string(b)
}

// Current is the current session's snapshot (or the last one's, ended;
// Idle before the first).
func (m *Manager) Current() Snapshot {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.snap.clone()
}

// snapshot is run r's own snapshot: the backgrounded run's is not the
// current session's.
func (m *Manager) snapshot(r *run) Snapshot {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.bg == r {
		return r.own.clone()
	}
	return m.snap.clone()
}

// Last is the last result a session delivered or showed ("" for none):
// what "paste the last result" pastes.
func (m *Manager) Last() string {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.last
}

// SetLast remembers a result as the last one (the app reads the newest
// history entry at launch).
func (m *Manager) SetLast(text string) {
	m.mu.Lock()
	if m.last == "" {
		m.last = text
	}
	m.mu.Unlock()
}

// Start begins a session: it records at once, and resolves the services
// meanwhile. It fails with ErrBusy while the current session is live, or
// while a background answer is live and the new one has a card of its
// own: only Transcribe, or Translate with its card off, runs beside it.
func (m *Manager) Start(req StartRequest) (string, error) {
	m.mu.Lock()
	cardless := req.Kind == store.KindTranscribe || req.Kind == store.KindTranslate && !m.cfg.Settings().Features.Translate.ShowCard
	if m.bg != nil && m.bg.own.State.Live() && (!cardless || req.Try) {
		m.mu.Unlock()
		return "", ErrBusy
	}
	if m.cur != nil && m.snap.State.Live() {
		m.mu.Unlock()
		return "", ErrBusy
	}
	at := req.At
	if at.IsZero() {
		at = m.cfg.Now()
	}
	ctx, cancel := context.WithCancel(context.Background())
	r := &run{
		m: m, id: m.cfg.NewID(), req: req, settings: m.cfg.Settings(), ctx: ctx, cancel: cancel,
		stop: make(chan struct{}), recorded: make(chan struct{}), pcm: newPCMBuffer(),
		svcResolved: make(chan struct{}), cleanupWake: make(chan struct{}, 1), cleanupGeneration: 1,
	}
	if req.Text == nil && req.Kind == store.KindTranscribe && !req.Note && m.cfg.VoiceFilter != nil {
		r.voiceFilter = m.cfg.VoiceFilter()
	}
	r.llmCtx, r.llmStop = context.WithCancel(ctx)
	r.think = req.Thinking
	m.cur = r
	m.rev++
	m.snap = Snapshot{
		Rev: m.rev, ID: r.id, Kind: req.Kind, State: r.firstState(), Try: req.Try, Note: req.Note, Task: req.Task, HoldBinding: req.HoldBinding,
		Target: req.Target, StartedAt: at, MaxLen: time.Duration(r.settings.Audio.MaxSeconds) * time.Second,
	}
	if req.Kind == store.KindTranslate {
		r.target = TranslateTarget(r.settings, m.cfg.Locale(), req.TargetLanguage)
		m.snap.TargetLanguage = r.target
	}
	if t := req.Text; t != nil {
		m.snap.Raw, m.snap.Selection, m.snap.Typed = strings.TrimSpace(t.Raw), t.Selection, t.Typed
	}
	// Set before the id is returned: the caller's card waits for it.
	m.snap.ReadingSelection = req.Text == nil && r.canSelect()
	s := m.snap.clone()
	m.foregroundPub.enqueue(publication{snapshot: s})
	m.mu.Unlock()
	r.startScene()
	go r.main()
	return r.id, nil
}

// Background lets a Rewrite or Translate answer finish composing beside
// a new session. Transcribe cannot background: its cleanup and delivery
// still own the foreground session slot. The run keeps publishing to its
// own snapshot and no longer blocks Start.
func (m *Manager) Background(id string) bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	r := m.cur
	if r == nil || r.id != id || m.snap.State != Composing || m.bg != nil ||
		!slices.Contains([]store.Kind{store.KindRewrite, store.KindTranslate}, r.req.Kind) {
		return false
	}
	r.own = m.snap.clone()
	m.bg, m.cur = r, nil
	return true
}

// find is the run session id names and its snapshot: the current
// session's, or the backgrounded one's.
func (m *Manager) find(id string) (*run, *Snapshot) {
	if r := m.cur; r != nil && r.id == id {
		return r, &m.snap
	}
	if r := m.bg; r != nil && r.id == id {
		return r, &r.own
	}
	return nil, nil
}

// Stop ends the recording of session id; it goes on to recognition. A
// session that is not recording, or not running, is left alone.
func (m *Manager) Stop(id string) {
	m.mu.Lock()
	r, snap := m.find(id)
	ok := r != nil && snap.State == Recording
	m.mu.Unlock()
	if ok {
		r.stopRecording()
	}
}

// Cancel ends session id where it is: nothing more is delivered or kept.
func (m *Manager) Cancel(id string) {
	m.mu.Lock()
	r, snap := m.find(id)
	ok := r != nil && snap.State.Live()
	alreadyCancelled := r != nil && r.cancelled.Load()
	logCleanupCancellation := ok && !alreadyCancelled && r.req.Kind == store.KindTranscribe && snap.State == Composing && r.cleanupChoice == cleanupUndecided
	if ok {
		r.cancelled.Store(true)
		if logCleanupCancellation {
			r.cleanupOutcome = cleanupOutcomeCancelled
		}
		if r.cleanupChoice == cleanupUndecided {
			wakeCleanupLocked(r)
		}
	}
	m.mu.Unlock()
	if ok {
		if logCleanupCancellation {
			r.logf("info", "cleanup outcome=%s", cleanupOutcomeCancelled)
		}
		r.cancel()
		r.finalizeEarlyCleanup()
	}
}

// SkipLLM ends session id's language model step where it is, when its
// snapshot says it can (Snapshot.CanSkip): the recognised text goes on
// in place of the answer (#3821). Otherwise it does nothing.
func (m *Manager) SkipLLM(id string) {
	m.mu.Lock()
	r, snap := m.find(id)
	if r != nil && snap.State == Composing && snap.CanSkip && r.cleanupChoice == cleanupUndecided {
		r.skipped.Store(true)
		r.llmStop()
		wakeCleanupLocked(r)
	}
	m.mu.Unlock()
}

// StopLLM ends session id's answer where it is, when its snapshot says it
// can (Snapshot.CanStop): the request to the model ends and the card keeps
// the answer so far, to copy, insert or follow up (#3886).
func (m *Manager) StopLLM(id string) {
	m.mu.Lock()
	r, snap := m.find(id)
	if r != nil && snap.CanStop() {
		r.stopped.Store(true)
		r.llmStop()
	}
	m.mu.Unlock()
}

// Rethink asks the language model again at thinking level t (nil: the
// service's setting) while it works on session id's Transcribe text or
// Translate's or Rewrite's answer (#3940, #3957: the preview's thinking
// menu): the request ends where it is and the model starts again from
// the start; only the new answer goes in. The service's setting stays.
// Otherwise it does nothing.
func (m *Manager) Rethink(id string, t *llm.Thinking) {
	m.mu.Lock()
	r, _ := m.find(id)
	m.mu.Unlock()
	if r == nil {
		return
	}
	m.update(r, func(s *Snapshot) {
		if !slices.Contains([]store.Kind{store.KindTranscribe, store.KindTranslate, store.KindRewrite}, s.Kind) || s.State != Composing || r.skipped.Load() || r.stopped.Load() || r.cleanupChoice != cleanupUndecided || !r.cleanupDecisionOpenLocked() {
			return
		}
		s.Thinking, r.think = t, t
		s.Draft, s.Title = "", ""
		r.rethink.Store(true)
		r.cleanupGeneration++
		r.cleanupCandidate = nil
		r.llmStop()
		wakeCleanupLocked(r)
	})
}

// update changes the snapshot of run r, if r is still a live session —
// the current one (its snapshot is the Manager's) or the backgrounded
// one (its own) — and publishes it. It reports whether it did.
func (m *Manager) update(r *run, fn func(*Snapshot)) bool {
	return m.updateIf(r, func(s *Snapshot) bool {
		fn(s)
		return true
	})
}

// updateIf routes snapshot changes for the current session or the one
// background answer. History retries own a private snapshot instead and
// may report Draft changes to History without publishing a session.
func (m *Manager) updateIf(r *run, snapshotUpdate func(*Snapshot) bool) bool {
	m.mu.Lock()
	var snap *Snapshot
	var pub *publisher
	switch {
	case m.cur == r && !r.ended:
		snap, pub = &m.snap, m.foregroundPub
	case m.bg == r && !r.ended:
		snap, pub = &r.own, m.backgroundPub
	case r.historyRetry && !r.ended:
		was := r.own.Draft
		if !snapshotUpdate(&r.own) {
			m.mu.Unlock()
			return false
		}
		draft, onDraft := r.own.Draft, r.onDraft
		m.mu.Unlock()
		if onDraft != nil && draft != was {
			onDraft(draft)
		}
		return true
	default:
		m.mu.Unlock()
		return false
	}
	if !snapshotUpdate(snap) {
		m.mu.Unlock()
		return false
	}
	m.rev++
	snap.Rev = m.rev
	pub.enqueue(publication{snapshot: snap.clone()})
	m.mu.Unlock()
	return true
}

// end makes r's session end in state st (once). Before the end is
// published, kept (when not nil) gets the final snapshot: the history
// entry exists by the time the UI sees the end.
func (m *Manager) end(r *run, st State, fn func(*Snapshot), kept func(Snapshot)) bool {
	m.mu.Lock()
	if m.cur != r || r.ended {
		if m.bg != r || r.ended {
			m.mu.Unlock()
			return false
		}
		r.pcm.close()
		if fn != nil {
			fn(&r.own)
		}
		r.own.State = st
		r.ended = true
		if st == Done && r.own.Result != "" && !r.own.Try && !r.own.Note && !r.own.Task {
			m.last = r.own.Result
		}
		m.rev++
		r.own.Rev = m.rev
		s := r.own.clone()
		m.bg = nil
		queued := r.publishEnd(m.backgroundPub, s, kept)
		m.mu.Unlock()
		if !queued {
			r.discardPCM()
		}
		return true
	}
	r.pcm.close()
	if fn != nil {
		fn(&m.snap)
	}
	m.snap.State = st
	r.ended = true
	if st == Done && m.snap.Result != "" && !m.snap.Try && !m.snap.Note && !m.snap.Task {
		m.last = m.snap.Result
	}
	m.rev++
	m.snap.Rev = m.rev
	s := m.snap.clone()
	queued := r.publishEnd(m.foregroundPub, s, kept)
	m.mu.Unlock()
	if !queued {
		r.discardPCM()
	}
	return true
}

// publishEnd queues r's final snapshot. The recording is released once kept
// has run; it reports false when the publisher is closed and the caller must
// release it.
func (r *run) publishEnd(pub *publisher, s Snapshot, kept func(Snapshot)) bool {
	return pub.enqueue(publication{snapshot: s, kept: func(s Snapshot) {
		defer r.discardPCM()
		if kept != nil {
			kept(s)
		}
	}})
}

// Close drains both publication queues and stops their publishers. Late
// session events are ignored after shutdown.
func (m *Manager) Close() {
	m.foregroundPub.close()
	m.backgroundPub.close()
}
