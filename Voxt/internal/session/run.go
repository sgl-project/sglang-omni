package session

import (
	"cmp"
	"context"
	"errors"
	"fmt"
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
	// kind is the current feature (a Kind): req.Kind until a Switch
	// changes it (switch.go). kindFixed: recognition ended, the feature
	// stays (guarded by m.mu); box: the session's Rewrite is the input
	// box's, req.Box at Start, then whether a Switch went to Rewrite
	// (guarded by m.mu).
	kind      atomic.Value
	kindFixed bool
	box       bool
	// selDone and listened are the selection read beside the recording
	// (Rewrite's, a task's, or one a Switch to Rewrite began) and the
	// channel that tells it the recording ended; nil: none (guarded by m.mu).
	selDone  chan string
	listened chan struct{}
	// quoted is the text selected while an Ask recorded (Quote);
	// selectAgain the app to read once more after it (StopIn). Both
	// guarded by m.mu.
	quoted      string
	selectAgain proto.App
	// startFocus is the focused element read as the session started, done
	// once it was read (target.go); nil: not read.
	startFocus *proto.FocusResult
	focusDone  chan struct{}
	// over is the selected text the result goes over (Snapshot.Over);
	// overSelection: Translate's speech goes over the selection a Switch
	// found (write). Both guarded by m.mu.
	over          string
	overSelection bool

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
	cleanupFallback         *cleanupOutput // delivered at the deadline when no candidate came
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
	// stoppedByEndWord is set by the winning stopOnce callback before stop
	// closes. endWordConfirmed is set by the session goroutine after final ASR.
	stoppedByEndWord bool
	endWordConfirmed bool
	pcm              *pcmBuffer
	ended            bool // guarded by m.mu
	// historyRetry owns a private snapshot instead of a Manager session.
	// onDraft optionally receives its streaming answer.
	historyRetry    bool
	requireAllParts bool // SGLive cannot use a request with missing or truncated words.
	// hideErrors keeps the text, and what a model said of its failure, out of the log: that can quote the text.
	hideErrors bool
	onDraft    func(string)
	own        Snapshot

	svc         Services
	usedLLM     atomic.Bool // a language model was asked (set by the chat paths)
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
	// picked is the target chosen while it recorded (Manager.Retarget).
	picked string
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
	// mic: the microphone's start in the recording's audio (wait.go).
	mic silentStart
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
	if r.settings.Privacy.LogText && !r.hideErrors {
		return fmt.Sprintf("%q", s)
	}
	return fmt.Sprintf("%d chars", len([]rune(s)))
}

// logError is a model's failure for the log, or with hideErrors only its code.
func (r *run) logError(err error) string {
	if r.hideErrors {
		return cmp.Or(llm.Code(err), "failed")
	}
	return err.Error()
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
	r.stopRecordingWithEndWord(false)
}

func (r *run) stopRecordingWithEndWord(spoken bool) {
	r.stopOnce.Do(func() {
		r.stoppedByEndWord = spoken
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

// Continue keeps the card's answer target but reads where the user continued.
func (r *run) selectionSource() proto.App {
	if r.req.SelectionSource.PID != 0 {
		return r.req.SelectionSource
	}
	return r.req.Target
}

// canSelect says whether the session reads the selection: Translate and
// Rewrite with a selector (a Rewrite follow-up too: the user may have
// selected more text since, #3816), and a task, which takes it along as
// its context; not a try, in an app that is not VoxtNew.
func (r *run) canSelect() bool { return r.canSelectFor(r.req.Kind) }

// canSelectFor is canSelect for a session of feature kind.
func (r *run) canSelectFor(kind Kind) bool {
	cfg := r.m.cfg
	t := r.selectionSource()
	return cfg.Select != nil && !r.req.Try && t.PID != 0 && (cfg.Self == 0 || t.PID != cfg.Self) &&
		(kind == store.KindTranslate || kind == store.KindRewrite || r.req.Task)
}

// main is the session's goroutine: the selection, recording,
// recognition, composition, delivery, history.
func (r *run) main() {
	defer func() {
		r.cancel()
		r.m.mu.Lock()
		ended := r.ended
		r.m.mu.Unlock()
		if !ended {
			r.discardPCM()
		}
	}()
	kind := r.req.Kind
	switch kind {
	case store.KindTranscribe, store.KindTranslate, store.KindRewrite:
	default:
		r.fail(&Problem{Code: ProblemUnsupported, Err: fmt.Errorf("unknown feature %q", kind)})
		return
	}
	r.logf("info", "start %s in %s", kind, r.req.Target.BundleID)
	r.readStartFocus()
	// Automatic window capture is disabled for every feature.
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
		// No selection: Translate hears the text, with a speech model. A
		// Switch to Rewrite takes this reading as its own (none).
		none := make(chan string, 1)
		none <- ""
		r.m.mu.Lock()
		r.selDone = none
		r.m.mu.Unlock()
		r.resolve(true)
		r.m.update(r, func(s *Snapshot) { s.State = Recording })
	case kind == store.KindRewrite && r.canSelect():
		selDone, listened := make(chan string, 1), make(chan struct{})
		r.m.mu.Lock()
		r.selDone, r.listened = selDone, listened
		r.m.mu.Unlock()
		go func() {
			// Both calls return immediately for every feature. Only the
			// composer's paste or drop path attaches pictures.
			r.readClipboardImage()
			if !r.req.Box {
				r.shootWindow()
			}
			sel := r.readSelection(listened)
			r.previewClip()
			selDone <- sel
		}()
	case r.req.Task && r.canSelect():
		selDone, listened := r.taskSelection() // run_selection.go
		r.m.mu.Lock()
		r.selDone, r.listened = selDone, listened
		r.m.mu.Unlock()
	}

	raw, ok := r.listen()
	kind, selDone, listened := r.fixKind() // switch.go: a Switch may have changed the feature
	if listened != nil {
		close(listened)
	}
	if !ok {
		return
	}
	if r.init.split && !r.awaitTranscribeData() {
		return
	}
	var sel string
	if kind != store.KindTranslate || kind != r.req.Kind {
		// A task's selection is in the snapshot before it ends; a Switch
		// waits for the read its first feature began before it drops it.
		if sel, ok = r.awaitSelection(selDone); !ok {
			return
		}
	}
	if kind != r.req.Kind && !r.adoptKind(kind) {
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
		switch {
		case kind == r.req.Kind || sel == "" && strings.TrimSpace(text) != "":
			r.write(text, "")
		case sel == "":
			// Switched to Translate, nothing said, nothing selected.
			r.endWordless()
		case strings.TrimSpace(text) == "":
			r.write("", sel) // nothing said: the selection, as Translate's shortcut
		default:
			// The words said are translated, to go over the selection.
			r.m.mu.Lock()
			r.over, r.overSelection = sel, true
			r.m.mu.Unlock()
			r.write(text, "")
		}
	case store.KindRewrite:
		r.write(text, r.latestSelection(sel))
	}
}

// finishOpts say how a result is delivered: card, when set, sends it to
// the answer card without trying to insert it (the reason it shows
// there); replace replaces the selection, only in the app it was made in
// (deliver.Request.Replace).
type finishOpts struct {
	card    deliver.Reason
	replace bool
	over    string // the text replace goes over, for the card's quote ("": unknown)
	// overAt is where that selection was (nil: unknown); readOnly: the
	// selection takes no text, the card's main action is Copy.
	overAt   *proto.TextRange
	readOnly bool
}

// finish delivers result (unless it is a try, a task or empty; a note's is
// saved), keeps the history entry and ends the session.
func (r *run) finish(st State, problem *Problem, result string, o finishOpts) {
	cfg := r.m.cfg
	var dres deliver.Result
	noted := false
	switch {
	case result == "" || r.req.Try || r.req.Task || r.req.Composer:
	case r.req.Note:
		if err := r.saveNote(result); err != nil {
			r.logf("error", "note not saved, the card shows it: %v", err)
			problem = &Problem{Code: ProblemInternal, Err: err, Degraded: true}
			break
		}
		noted = true
	case o.card != "":
		dres.Reason = o.card
		r.m.update(r, func(s *Snapshot) {
			s.Result, s.Card, s.Replace, s.Over, s.OverAt, s.ReadOnly = result, true, o.replace, o.over, o.overAt, o.readOnly
		})
	default:
		if r.kindNow() == store.KindTranscribe {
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
			Replace: o.replace, Over: o.overAt, VerifyMS: deliver.DefaultVerifyMS, Stop: r.ctx, KeepClipboard: r.settings.General.CopyResult,
			Pasting: func() { r.m.update(r, func(s *Snapshot) { s.Pasting = true }) }})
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
	if r.kindNow() == store.KindTranscribe && r.settings.Dictionary.Enabled {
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
		// A text that did not go in shows in the card, whatever the
		// feature's setting: it has nowhere else to be read.
		s.Card = result != "" && !r.req.Try && !r.req.Task && !r.req.Composer && !dres.Inserted && !noted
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
	audio := pcmDuration(r.pcm.size())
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
	audio := pcmDuration(r.pcm.size())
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
		return &asr.Error{Kind: asr.KindTimeout, Detail: fmt.Sprintf("no result within %v (%v of audio)", r.asrLimit, pcmDuration(r.pcm.size()).Round(time.Second)), Retryable: true}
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

func isHelperErr(err error) bool { return errors.Is(err, core.ErrHelper) }
