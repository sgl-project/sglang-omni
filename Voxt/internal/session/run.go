package session

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/deliver"
	"github.com/sgl-project/sglang-omni/Voxt/internal/dict"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/snippet"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// run is one session. Its fields are the session goroutine's, but for
// ended (Manager.mu) and what is atomic or a channel.
type run struct {
	m        *Manager
	id       string
	req      StartRequest
	settings settings.Settings

	ctx       context.Context // the session's: cancelled by Cancel and at the end
	cancel    context.CancelFunc
	cancelled atomic.Bool
	// llmCtx is the language model's requests': SkipLLM, StopLLM and
	// Rethink cancel it (llmStop, under m.mu: the run replaces both to ask
	// again), and skipped, stopped or rethink says which; the session goes
	// on.
	llmCtx      context.Context
	llmStop     context.CancelFunc
	skipped     atomic.Bool
	stopped     atomic.Bool
	rethink     atomic.Bool
	cleanupWake chan struct{}
	// Cleanup arbitration is guarded by m.mu. Workers publish candidates
	// here before waking the session owner; only the owner delivers one.
	cleanupChoice           cleanupChoice
	cleanupOutcome          cleanupOutcome
	cleanupDeadline         time.Time
	cleanupDeadlineNotified bool
	cleanupGeneration       uint64
	cleanupAttempt          uint64
	cleanupWorkerRunning    bool
	cleanupCandidate        *cleanupOutput
	cleanupOutput           cleanupOutput
	// think is the level the requests ask with: StartRequest.Thinking,
	// then Rethink's (guarded by m.mu).
	think    *llm.Thinking
	stop     chan struct{}
	stopAt   time.Time // captured by Stop before recognition or clean-up can begin
	stopAtMu sync.Mutex
	// recorded is closed once listen's recording loop has the capture's
	// end: the stream's Finish waits for it, so that the Final's answer
	// never comes while that loop still runs.
	recorded chan struct{}
	stopOnce sync.Once
	pcm      *pcmBuffer
	ended    bool // guarded by m.mu
	// historyRetry owns a private snapshot instead of a Manager session.
	// onDraft optionally receives its streaming answer.
	historyRetry bool
	onDraft      func(string)
	own          Snapshot

	svc         Services
	terms       []store.Term
	snippets    []snippet.Snippet
	speechHints []string
	init        runInitialization
	// svcDone gets the compatibility resolver result. On split Transcribe
	// sessions, resolved means the speech lane is ready; cleanup state is
	// published separately by the session owner.
	svcDone  chan svcResult
	resolved bool
	sc       sceneState // app enhancement (scene.go)
	// target is Translate's target language (a code).
	target string
	// asrLimit is recognition's limit after Stop (Config.asrLimit).
	asrLimit time.Duration
	// recognitionFailed: the Final failed or found no text; the history
	// entry keeps the recording for a while (keep), for Retry.
	recognitionFailed bool
	// asrDegraded: the Final failed and the session goes on with the
	// text the stream had (listen); its notice wins over a clean-up's.
	asrDegraded *Problem
	// opening: the speech model is still starting (wait.go); waitDue:
	// Config.WaitNote has passed since the start.
	opening, waitDue atomic.Bool
	// dsp and gainDB are what the sound processing did (noteDSP), for a
	// retry's entry.
	dsp    string
	gainDB float64
	// shot is the picture of the target's window for the language model
	// (window.go); nil: none.
	shot func() []byte
	// clip is the picture on the clipboard for Rewrite's language model
	// (window.go), read before the selection; nil: none.
	clip []byte
	// typed is Rewrite's typed text: StartRequest.Text's, or the input
	// box's (Config.BoxInput) when the answer is asked for.
	typed string
	// heard carries whole-text updates and advisory candidates to the session owner.
	heard chan heardText
	// svcResolved is closed when the session's services are resolved
	// (useServices): the early clean-up's worker waits for it (and r.ctx).
	svcResolved      chan struct{}
	streamReaderDone chan struct{}
	streamReaderStop context.CancelFunc
	streamReaderOff  atomic.Bool
	stream           asr.Stream // the session owner's current stream
	// early cleans finalized speech stretches before Stop (earlyclean.go).
	earlyMu sync.Mutex
	early   *earlyClean
	// note (luojiaxuan): live cleans the stream's live text up while the user
	// speaks, so Stop leaves only what was said last (livepolish.go); the
	// Once makes it on the first live text or at Stop. liveOff: the stream's
	// own stretches took over (hearPiece). Both are the stream's reader
	// goroutine's until it returns.
	liveOnce sync.Once
	live     *livePolish
	liveOff  bool
	// head asks the language model about the live text ahead of the Final
	// (headstart.go); silent tells the recording loop of the user's pauses.
	head       headStart
	silent     chan bool
	pauseWatch *pauseWatch // written before feed workers start; read by the owner
}

type capResult struct {
	res proto.CaptureResult
	err error
}

type svcResult struct {
	svc      Services
	terms    []store.Term
	snippets []snippet.Snippet
	err      error
}

type openResult struct {
	st  asr.Stream
	err error
}

// streamEnd is a stream's last event: its final result or its error;
// silent when the recording ended with no speech, so nothing was sent
// (the gate held it all) and no result will come.
type streamEnd struct {
	res    asr.Result
	err    error
	silent bool
}

func (r *run) logf(level, format string, args ...any) {
	r.m.cfg.Log(level, "session "+r.id+": "+fmt.Sprintf(format, args...))
}

// logText is a text for the log: itself when the settings allow it, else
// its length.
func (r *run) logText(s string) string {
	if r.settings.Privacy.LogText {
		return fmt.Sprintf("%q", s)
	}
	return fmt.Sprintf("%d chars", len([]rune(s)))
}

func (r *run) now() time.Time { return r.m.cfg.Now() }

func (r *run) recordStopAt(at time.Time) time.Time {
	r.stopAtMu.Lock()
	defer r.stopAtMu.Unlock()
	if r.stopAt.IsZero() {
		r.stopAt = at
	}
	return r.stopAt
}

func (r *run) stoppedAt() time.Time {
	r.stopAtMu.Lock()
	defer r.stopAtMu.Unlock()
	return r.stopAt
}

func (r *run) stopRecording() {
	r.stopOnce.Do(func() {
		r.recordStopAt(r.now())
		close(r.stop)
	})
}

// firstState is where a session starts: composing with its text,
// reading the selection (Translate), else recording.
func (r *run) firstState() State {
	switch {
	case r.req.Text != nil:
		return Composing
	case r.req.Kind == store.KindTranslate && r.canSelect():
		return Reading
	}
	return Recording
}

// canSelect says whether the session reads the selection: Translate and
// Rewrite with a selector (a Rewrite follow-up too: the user may have
// selected more text since, #3816), not a try, in an app that is not
// VoxtNew.
func (r *run) canSelect() bool {
	cfg := r.m.cfg
	t := r.req.Target
	return cfg.Select != nil && !r.req.Try && t.PID != 0 && (cfg.Self == 0 || t.PID != cfg.Self) &&
		(r.req.Kind == store.KindTranslate || r.req.Kind == store.KindRewrite)
}

// main is the session's goroutine: the selection, recording,
// recognition, composition, delivery, history.
func (r *run) main() {
	defer r.cancel()
	kind := r.req.Kind
	switch kind {
	case store.KindTranscribe, store.KindTranslate, store.KindRewrite:
	default:
		r.fail(&Problem{Code: ProblemUnsupported, Err: fmt.Errorf("unknown feature %q", kind)})
		return
	}
	r.logf("info", "start %s in %s", kind, r.req.Target.BundleID)
	// Rewrite's window picture waits for the clipboard's: the copied
	// picture wins, and a picture that will not be sent is never taken.
	if kind != store.KindRewrite {
		r.shootWindow()
	}

	// The services and the dictionary, meanwhile. A typed text or a
	// selection to translate is not heard: no speech model (#3838).
	selTranslate := kind == store.KindTranslate && r.canSelect()
	r.resolve(r.req.Text == nil && !selTranslate)

	if t := r.req.Text; t != nil {
		r.typed = t.Typed
		if r.awaitServices() {
			r.write(r.spoken(strings.TrimSpace(t.Raw)), t.Selection)
		}
		return
	}
	var selDone chan string
	var listened chan struct{}
	switch {
	case selTranslate:
		sel := r.readSelection(nil)
		if r.ctx.Err() != nil {
			r.endCancelled(nil)
			return
		}
		if sel != "" {
			if r.awaitServices() {
				r.write("", sel)
			}
			return
		}
		// No selection: Translate hears the text, with a speech model.
		r.resolve(true)
		r.m.update(r, func(s *Snapshot) { s.State = Recording })
	case kind == store.KindRewrite && r.canSelect():
		selDone, listened = make(chan string, 1), make(chan struct{})
		go func() {
			r.readClipboardImage() // first: reading the selection may ⌘C over the clipboard
			if !r.req.Box {
				// The box's session shoots when the answer is asked for:
				// pictures pasted into it while it records win, and a
				// picture that will not be sent is never taken.
				r.shootWindow()
			}
			sel := r.readSelection(listened)
			r.previewClip()
			selDone <- sel
		}()
	}

	raw, ok := r.listen()
	if listened != nil {
		close(listened)
	}
	if !ok {
		return
	}
	if r.init.split && !r.awaitTranscribeData() {
		return
	}
	text := r.spoken(raw)
	switch kind {
	case store.KindTranscribe:
		if !r.insertSnippet(text) {
			if r.init.split && !r.awaitCleanupReadiness() {
				if r.ctx.Err() != nil || r.cancelled.Load() {
					return
				}
				r.finish(Done, nil, r.expandSnippets(text, text), r.transcribeOpts())
				return
			}
			r.transcribe(text)
		}
	case store.KindTranslate:
		r.write(text, "")
	case store.KindRewrite:
		sel := ""
		if selDone != nil {
			select {
			case sel = <-selDone:
			case <-r.ctx.Done():
				r.endCancelled(nil)
				return
			}
		}
		r.write(r.polishInstruction(text), sel)
	}
}

// polishInstruction runs a spoken Rewrite instruction through
// Transcribe's clean-up first when the user turned that on (wall 148):
// its prompt, dictionary and glossary fix the terms before the
// instruction is followed. A failure keeps the instruction as heard.
func (r *run) polishInstruction(text string) string {
	if !r.settings.Features.Rewrite.PolishInstruction || r.svc.LLM == nil || strings.TrimSpace(text) == "" {
		return text
	}
	cleaned, _, err := r.cleanUp(text, nil)
	if err != nil || strings.TrimSpace(cleaned) == "" {
		r.logf("warn", "the instruction stays as heard: %v", err)
		return text
	}
	return strings.TrimSpace(cleaned)
}

// finishOpts say how a result is delivered: card, when set, sends it to
// the answer card without trying to insert it (the reason it shows
// there); replace replaces the selection, only in the app it was made in
// (deliver.Request.Replace).
type finishOpts struct {
	card    deliver.Reason
	replace bool
}

// finish delivers result (unless it is a try or empty; a note's is
// saved), keeps the history entry and ends the session.
func (r *run) finish(st State, problem *Problem, result string, o finishOpts) {
	cfg := r.m.cfg
	var dres deliver.Result
	noted := false
	switch {
	case result == "" || r.req.Try:
	case r.req.Note:
		if err := r.saveNote(result); err != nil {
			r.logf("error", "note not saved, the card shows it: %v", err)
			problem = &Problem{Code: ProblemInternal, Err: err, Degraded: true}
			break
		}
		noted = true
	case o.card != "":
		dres.Reason = o.card
		r.m.update(r, func(s *Snapshot) { s.Result, s.Card = result, true })
	default:
		if r.req.Kind == store.KindTranscribe {
			if !r.m.beginTranscribeDelivery(r, result) {
				// Cancellation or loss of the current session slot must not
				// insert this result into another session's target.
				r.endCancelled(nil)
				return
			}
		} else {
			r.m.update(r, func(s *Snapshot) { s.State, s.Result = Delivering, result })
		}
		press := r.press(o.replace) // app enhancement's auto key
		ctx, cancel := context.WithTimeout(context.Background(), cfg.DeliverTime)
		dres = deliver.Insert(ctx, cfg.Text, deliver.Request{Text: result, Target: r.req.Target, Press: press, Self: cfg.Self, Activate: cfg.Activate,
			Replace: o.replace, VerifyMS: deliver.DefaultVerifyMS, Stop: r.ctx, KeepClipboard: r.settings.General.CopyResult})
		cancel()
		if r.cancelled.Load() && errors.Is(dres.Err, context.Canceled) {
			// Cancelled before the paste was sent: nothing went in.
			r.endCancelled(nil)
			return
		}
		if dres.Err != nil {
			r.logf("warning", "insert: %v", dres.Err)
		}
		if stopAt := r.stoppedAt(); !stopAt.IsZero() {
			r.logf("info", "stop_to_delivery=%v", r.now().Sub(stopAt).Round(time.Millisecond))
		}
		r.logf("info", "delivery: %s", dres.Diag())
		switch {
		case dres.Reason == deliver.ReasonUnconfirmed || dres.Reason == deliver.ReasonSecureInput:
			r.logf("warning", "pasted into %s, but the text did not show there (%s): the card shows it, the clipboard holds it", dres.To.BundleID, dres.Reason)
		case dres.Inserted && dres.Moved(r.req.Target):
			r.logf("info", "inserted into %s, not %s (the user switched apps; no auto key) in %v", dres.To.BundleID, r.req.Target.BundleID, dres.Elapsed.Round(time.Millisecond))
		case dres.Inserted:
			r.logf("info", "inserted in %v", dres.Elapsed.Round(time.Millisecond))
		default:
			r.logf("info", "not inserted (%s; %s in front) in %v", dres.Reason, dres.Front.BundleID, dres.Elapsed.Round(time.Millisecond))
		}
	}
	if r.asrDegraded != nil && (problem == nil || problem.Degraded) {
		problem = r.asrDegraded
	}
	snap := r.m.snapshot(r)
	total := r.now().Sub(snap.StartedAt)
	var highlights []dict.Span
	if r.req.Kind == store.KindTranscribe && r.settings.Dictionary.Enabled {
		highlights = dict.HighlightSpans(result, r.terms)
	}
	r.m.end(r, st, func(s *Snapshot) {
		s.Result, s.Problem = result, problem
		s.Highlights = highlights
		s.Recording = r.keepsRecording(store.StatusDone)
		s.Inserted = dres.Inserted
		if l, ok := dres.Landing(); ok {
			s.Landing = &l
		}
		// A text that did not go in shows in the card only when it must (a
		// forced card, an unsaved note, Rewrite's follow-ups) or the
		// feature's card is on; else the app copies it and says so.
		s.Card = result != "" && !r.req.Try && !dres.Inserted && !noted &&
			(o.card != "" || r.req.Note || r.req.Kind == store.KindRewrite || r.settings.Features.ShowsCard(string(r.req.Kind)))
		s.Delivery = dres.Reason
		s.Timings.Deliver, s.Timings.Total = dres.Elapsed, total
	}, func(s Snapshot) { r.keep(s, store.StatusDone) })
}

// fail ends the session failed before it recorded anything worth keeping.
func (r *run) fail(p *Problem) {
	r.cancel()
	r.logf("warning", "failed: %s: %v", p.Code, p.Err)
	r.m.end(r, Failed, func(s *Snapshot) { s.Problem = p }, nil)
}

// endFailed ends the session failed after it recorded: the entry keeps
// the recording when the settings say so.
func (r *run) endFailed(p *Problem, stream asr.Stream, more ...func(*Snapshot)) {
	if !r.stopStreamReader(stream) {
		p = &Problem{Code: ProblemInternal, Err: errors.New("the speech stream reader did not stop")}
	}
	r.cancel()
	r.logf("warning", "failed: %s: %v", p.Code, p.Err)
	total := r.now().Sub(r.m.snapshot(r).StartedAt)
	audio := asr.Duration(r.pcm.bytes(), asr.SampleRate)
	r.m.end(r, Failed, func(s *Snapshot) {
		s.Problem = p
		s.Timings.Total = total
		s.Timings.Audio = audio
		s.Recording = audio >= r.m.cfg.MinRecording && r.keepsRecording(store.StatusFailed)
		for _, fn := range more {
			fn(s)
		}
	}, func(s Snapshot) {
		if audio >= r.m.cfg.MinRecording {
			r.keep(s, store.StatusFailed)
		}
	})
}

func (r *run) endCancelled(stream asr.Stream) {
	readerStopped := r.stopStreamReader(stream)
	r.cancel()
	if !readerStopped {
		r.logf("warning", "the speech stream reader did not stop after cancellation")
	}
	r.logf("info", "cancelled")
	total := r.now().Sub(r.m.snapshot(r).StartedAt)
	audio := asr.Duration(r.pcm.bytes(), asr.SampleRate)
	r.m.end(r, Cancelled, func(s *Snapshot) {
		s.Timings.Total = total
		s.Timings.Audio = audio
		s.Recording = audio >= r.m.cfg.MinRecording && r.keepsRecording(store.StatusCancelled)
	}, func(s Snapshot) {
		if audio >= r.m.cfg.MinRecording {
			r.keep(s, store.StatusCancelled)
		}
	})
}

// asrProblem classifies a speech model's error.
func (r *run) asrProblem(err error) *Problem {
	if r.cancelled.Load() {
		return &Problem{Code: ProblemInternal, Err: context.Canceled}
	}
	return &Problem{Code: ProblemASR, Err: err}
}

func (r *run) ctxErr(ctx context.Context) error {
	if errors.Is(ctx.Err(), context.DeadlineExceeded) {
		return &asr.Error{Kind: asr.KindTimeout, Detail: fmt.Sprintf("no result within %v (%v of audio)", r.asrLimit, asr.Duration(r.pcm.bytes(), asr.SampleRate).Round(time.Second)), Retryable: true}
	}
	return &asr.Error{Kind: asr.KindCancelled, Detail: "cancelled"}
}

func (r *run) timeoutProblem(ctx context.Context) *Problem {
	return &Problem{Code: ProblemASR, Err: r.ctxErr(ctx)}
}

// saveNote saves a note session's result (Config.Notes).
func (r *run) saveNote(text string) error {
	if r.m.cfg.Notes == nil {
		return errors.New("no notes store")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	return r.m.cfg.Notes.Put(ctx, store.Note{ID: r.id, Text: text, CreatedAt: r.m.snapshot(r).StartedAt, AppName: r.req.Target.Name})
}

// keep writes the history entry of an ended session (and its recording),
// when inHistory says so.
func (r *run) keep(s Snapshot, status store.Status) {
	cfg := r.m.cfg
	if !r.inHistory(status) {
		return
	}
	e := store.Entry{
		ID: r.id, Kind: r.req.Kind, CreatedAt: s.StartedAt, Status: status, Conversation: cmp.Or(r.req.Conversation, r.id), Replaces: r.req.Replaces,
		AppBundle: s.Target.BundleID, AppName: s.Target.Name,
		RawText: s.Raw, Result: s.Result, Title: s.Title, SourceText: s.Selection, TypedText: s.Typed, TargetLang: s.TargetLanguage,
		ASRProvider: s.ASR.ID, ASRModel: s.ASR.Model, LLMProvider: s.LLM.ID, LLMModel: s.LLM.Model,
		AudioMS: s.Timings.Audio.Milliseconds(), SentMS: s.Timings.Sent.Milliseconds(), ASRMS: s.Timings.ASR.Milliseconds(), LLMMS: s.Timings.LLM.Milliseconds(),
		TotalMS: s.Timings.Total.Milliseconds(), DSP: s.DSP, GainDB: s.GainDB,
	}
	if r.req.Kind == store.KindRewrite {
		e.PromptText, e.RawText = s.Raw, "" // the spoken instruction
	}
	if s.Timings.LLM == 0 {
		e.LLMProvider, e.LLMModel = "", ""
	}
	if r.req.Text != nil || s.Timings.Audio == 0 {
		e.ASRProvider, e.ASRModel = "", "" // nothing was recognised
	}
	if m, ok := r.knownScene(); ok {
		e.URLHost = m.Host
		if m.Matched() {
			e.RuleID, e.RuleName, e.RuleSource = m.Group.ID, m.Group.Name, string(m.Source)
		}
	}
	switch {
	case s.Inserted:
		e.Delivery = "insert"
		if to := s.Landing.App; to.PID != 0 && to.PID != s.Target.PID {
			e.InsertedBundle, e.InsertedName = to.BundleID, to.Name // where it went; the app and the rule stay the start app's
		}
	case s.Card:
		e.Delivery = "card"
	}
	if s.Problem != nil && s.Problem.Err != nil {
		e.Error = s.Problem.Err.Error()
	}
	if s.Recording {
		name := r.id + ".wav"
		dir := cfg.History.AudioDir()
		if err := os.MkdirAll(dir, 0o755); err == nil {
			if err := os.WriteFile(filepath.Join(dir, name), asr.WAV(r.pcm.bytes(), asr.SampleRate), 0o644); err == nil {
				e.Audio = name
				if !r.settings.Privacy.KeepAudio {
					e.AudioUntil = r.now().Add(cfg.AudioRetention)
					r.logf("info", "the recording is kept until %s, for Retry", e.AudioUntil.Format(time.DateTime))
				}
			} else {
				r.logf("warning", "keeping the recording: %v", err)
			}
		}
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if err := cfg.History.Put(ctx, e); err != nil {
		r.logf("error", "history: %v", err)
	}
}

// inHistory reports whether the session's history entry is written: not
// for a try, nor for a note saved from its recognition (the Notes page
// keeps it). A note whose recognition failed, or that was cancelled,
// keeps its entry and recording, as a dictation does.
func (r *run) inHistory(status store.Status) bool {
	if r.req.Try || r.m.cfg.History == nil || !r.settings.Privacy.KeepHistory {
		return false
	}
	return !(r.req.Note && status == store.StatusDone && !r.recognitionFailed)
}

// keepsRecording reports whether the session's history entry keeps the
// recording: the settings keep recordings, recognition failed, or the
// user cancelled (for a while: Config.AudioRetention), so Retry can
// recover it.
func (r *run) keepsRecording(status store.Status) bool {
	if !r.inHistory(status) || r.req.Text != nil || len(r.pcm.bytes()) == 0 {
		return false
	}
	return r.settings.Privacy.KeepAudio || r.recognitionFailed || r.cancelled.Load()
}

func isHelperErr(err error) bool { return errors.Is(err, core.ErrHelper) }
