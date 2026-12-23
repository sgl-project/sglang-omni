package main

// Sessions as the UI sees them: the session manager
// (internal/session) wired to the helper, the local models and the store;
// the shortcuts (internal/hotkey) sent to the helper's event tap, with
// MyGo's Carbon shortcuts as the fallback without Accessibility; the
// snapshot the overlay, the Transcribe page and the menu bar read; and
// what their buttons do (stop, cancel, insert, copy, try again, another
// target language, paste the last result). The answer card also takes a
// Rewrite follow-up: the Rewrite shortcut while it shows a Rewrite
// answer records the next instruction for it.
//
// The manager runs sessions on goroutines; its snapshots come back
// through a.post (sessionChanged), newest revision wins. Starting a
// session checks on the main thread what can be checked without I/O (the
// helper, a speech model), so that a missing model shows a notice
// instead of switching the microphone on.

import (
	"context"
	"encoding/json"
	"os"
	"slices"
	"sync"
	"sync/atomic"
	"time"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/dict"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// sessionSource is the logs' source of session lines.
const sessionSource = "session"

// liveFeatures are the features whose shortcuts are bound.
var liveFeatures = []string{hotkey.Transcribe, hotkey.Translate, hotkey.Rewrite}

// sessionState is the sessions' view state.
type sessionState struct {
	mgr *session.Manager
	// sess is the current (or last) session, as its newest snapshot said.
	sess session.Snapshot
	// pendingSession is the foreground start awaiting its first snapshot.
	pendingSession string
	// wave plays sess's levels out for the waveform (overlayWave).
	wave layout.WavePlay
	// bgID is the backgrounded answer's session ("" for none) and bgSess
	// its newest snapshot: an answer that kept streaming into its card
	// while a new session started (session_background.go, wall 116).
	// bgSlot is the id of the session it belongs to (#4005).
	bgID   string
	bgSess session.Snapshot
	bgSlot int
	// answer is the answer card: open while a result waits there.
	answer answerCard
	// box is Rewrite's card with the input box (rewrite_box.go): the
	// Rewrite shortcut opens it with the microphone. boxShare is its
	// content as the sending session reads it (Config.BoxInput).
	box      rewriteBox
	boxShare boxShare
	// boxGen numbers the box's lives: a picture conversion posted for an
	// older life is dropped. boxPending counts the conversions not yet
	// landed in order, including held ones; boxSendQueued: Enter came
	// while one converted.
	boxGen, boxPending int
	boxSendQueued      bool
	// boxSeq numbers the picture conversions in drop (or paste) order;
	// one lands only after every earlier number (boxNext is the next
	// due), boxHeld keeping one whose earlier numbers still convert.
	boxSeq, boxNext int
	boxHeld         map[int]boxLanding
	// under is the card a new session took the place of: it comes back
	// when that session leaves no card (resurface, #4013).
	under answerCard
	// slots are the sessions, in the order the card lists them, and slot
	// the current one's id: switching parks its cards in slots and
	// restores the chosen one's (session_slots.go, #4005). slotSeq is the
	// last id given. emptyCard: the current session has no card and
	// shows the empty one, until it is closed.
	slot, slotSeq    int
	clearingSessions bool
	slots            []parkedSlot
	emptyCard        bool
	// slotPin: where a switch found the card window, kept for the next one.
	slotPin *mygo.Rectangle
	// renaming: session renameID's title is being typed on the session
	// row; the card's keys go to the text meanwhile.
	renaming bool
	renameID int
	// The saved sessions (session_keep.go): read at start, the document
	// last written, and the order of its writes.
	sessionsLoaded bool
	sessionsSaved  string
	sessionsSeq    atomic.Int64
	sessionsWrite  sync.Mutex
	// reopen is the history's continuable conversations, newest first.
	reopen     []reopenConversation
	restoreSeq int
	// notice is the overlay's one-line message, when it shows one;
	// noticeSeq numbers them, so that a notice's timer hides only itself.
	notice    *sessionNotice
	noticeSeq int
	// hotkeysSent is the newest hotkey.configure requested, so the same
	// one is not sent again. Sequence numbers let a newer close supersede
	// an older open even after a timeout. carbon is the accelerators
	// registered with MyGo while the event tap is missing.
	hotkeysSent             string
	hotkeyConfigureSequence uint64
	hotkeyStatusSequence    uint64
	hotkeyCardIdentity      string
	hotkeyCardGeneration    uint64
	carbon                  []string
	// hotkeyGen numbers the hotkey.configure requests sent (1 on the
	// first). The helper applies only a newer one and reports it on the
	// events it decides under it. A hold can span a reconfiguration.
	hotkeyGen int64
	holdGen   int64 // generation of the press that started the hold
	// keysListening: a shortcut field takes pressed keys (key_recorder.go),
	// and the shortcuts are off meanwhile; keysHeard is this frame's.
	keysListening, keysHeard bool
	recorderActive           bool // helper hotkey.record is in flight (key_recorder_helper.go)
	// lastLoaded: the last result was read from the history at start.
	lastLoaded bool
	// followUp is the answer card's session a running Rewrite follows up
	// on ("" for none): its answer joins the card's conversation.
	followUp string
	// startFeatureSession and startFeature record the shortcut feature that
	// started a session when it differs from the session's own kind (e.g.
	// Transcribe routing selected text to Rewrite), so Strict shortcuts
	// stops the recording with the shortcut that started it.
	startFeatureSession string
	startFeature        string
}

// answerCard is the answer card's state (overlay_card.go draws it).
type answerCard struct {
	// A fallback result shown instead of pasting stays outside the session,
	// even if the user changes the card preference while it is open.
	temporary  bool
	open       bool
	id         string // the session whose result it shows
	conv       string // the first session of its conversation (store.Entry.Conversation)
	kind       store.Kind
	text       string
	highlights []dict.Span
	title      string // Rewrite's answer title ("" for none)
	target     proto.App
	taskField  string
	inserting  bool   // Insert pastes: the card is hidden meanwhile (Voxt's)
	msg        string // a line under the text: why Insert, or another language, did not work
	// why says why the result is in the card and not in place (Insert's
	// tip: Voxt says nothing; one line of orange was too loud, 10-15).
	why string
	// problem: the session failed (the card shows why, and Try again);
	// input is what it worked on, for Try again and another language.
	problem *session.Problem
	input   session.TextInput
	lang    string // Translate's target
	// turns are a Rewrite conversation so far, the shown answer last
	// (a follow-up adds to them); conversation: a follow-up began, and
	// the card shows them as one (Voxt's conversation mode), from then on.
	turns        []compose.Turn
	conversation bool
	// attach says which picture went to the language model
	// (Snapshot.ImageHint); images are the input box's pictures.
	attach   string
	images   [][]byte
	previews []answerInputPreview
	// redo is the session translating the text into redoLang, another
	// language chosen in the card, while it runs: the card keeps the text
	// it shows, with a spinner, until the new one replaces it (Voxt's).
	redo, redoLang string
	// llmID is the language model service that answered (its settings'
	// Provider.ID); think the thinking level the answer was asked with,
	// nil the service's; redoThink the redo's.
	llmID            string
	think, redoThink *llm.Thinking
	ui               answerCardUI
	// copied: Copy's mark shows (2 s, Voxt's); copySeq numbers the
	// copies, so that a copy's timer clears only its own mark.
	copied  bool
	copySeq int
}

// openSessions makes the session manager; connectHelper calls it once the
// supervisor exists.
func (a *app) openSessions() {
	sup := a.host.sup
	lm := a.local
	lib := a.lib
	logs := a.logs
	st := a.settings
	cleanupLatency, cleanupDiagnostic := session.CleanupLatencyFromEnv()
	if cleanupDiagnostic != "" {
		logs.Append(core.LogEntry{Time: time.Now(), Level: core.SeverityWarning, Source: sessionSource, Message: cleanupDiagnostic})
	} else if cleanupLatency.AutoFallbackAfter > 0 {
		logs.Append(core.LogEntry{Time: time.Now(), Level: core.SeverityInfo, Source: sessionSource, Message: "experimental cleanup fallback enabled: " + cleanupLatency.AutoFallbackAfter.String() + " after Stop"})
	}
	resolve, resolveASR, resolveLLM := sessionResolvers(lm)
	a.mgr = session.New(session.Config{
		Audio:  a.mic().Listener(), // a dictation during a meeting hears the meeting's microphone
		Text:   a.textIO(),         // family_runtime.go: the family's paste rule
		Select: session.HelperText{H: sup},
		Window: func(ctx context.Context, pid int) ([]byte, error) {
			var r proto.ScreenWindowResult
			raw, err := sup.Call(ctx, "", proto.MethodScreenWindow, proto.ScreenWindowParams{PID: pid}, nil)
			if err == nil {
				err = json.Unmarshal(raw, &r)
			}
			return r.JPEG, err
		},
		ClipboardImage: func(ctx context.Context) ([]byte, error) {
			var r proto.ClipboardImageResult
			raw, err := sup.Call(ctx, "", proto.MethodClipboardImage, proto.ClipboardImageParams{}, nil)
			if err == nil {
				err = json.Unmarshal(raw, &r)
			}
			return r.JPEG, err
		},
		BoxInput:          a.boxShare.load,
		BoxAutoSuppressed: func() (bool, bool) { return a.boxShare.automaticSuppressed() },
		BoxReview:         a.boxShare.waitForReview,
		Resolve:           resolve,
		ResolveASR:        resolveASR,
		ResolveLLM:        resolveLLM,
		History:           lib.store.History(),
		Languages:         readingLanguages, // settings_locale.go
		Glossary: func(ctx context.Context) ([]store.Term, error) {
			return lib.store.Dictionary().List(ctx, "")
		},
		Snippets:       snippetsReader(lib.store.Documents()),
		Notes:          lib.store.Notes(),
		Settings:       st.Get,
		Locale:         i18n.Locale,
		Scene:          a.sceneConfig(), // appenhance.go
		CleanupLatency: cleanupLatency,
		Self:           os.Getpid(),
		Activate:       func(pid int) bool { ok, _ := activateTarget(pid); return ok },
		OnChange:       func(s session.Snapshot) { a.post(func() { a.sessionChanged(s) }) },
		Log: func(level, msg string) {
			logs.Append(core.LogEntry{Time: time.Now(), Level: core.Severity(level), Source: sessionSource, Message: msg})
		},
		NewID: func() string { return core.NewID(time.Now()) },
	})
	a.sess = a.mgr.Current()
}

// fallbackCandidates are the models a session may fall back to, in order:
// Translate's fallback model, then, with Models.LLMSwitch, every other
// ready model: those in Models.LLMOrder in its order, then the rest in
// the Language models page's order.
func fallbackCandidates(kind session.Kind, s settings.Settings, ready []local.Model, chosen string) []string {
	var ids []string
	if fb := s.Features.Translate.Fallback; kind == store.KindTranslate && fb != "" && fb != chosen && slices.ContainsFunc(ready, func(x local.Model) bool { return x.ID == fb }) {
		ids = append(ids, fb)
	}
	if !s.Models.LLMSwitch {
		return ids
	}
	for _, x := range orderedModels(ready, s.Models.LLMOrder) {
		if x.ID != chosen && !slices.Contains(ids, x.ID) {
			ids = append(ids, x.ID)
		}
	}
	return ids
}

// orderedModels puts the models named in order first, in its order, and
// keeps the others after them in their own order.
func orderedModels(models []local.Model, order []string) []local.Model {
	out := slices.Clone(models)
	rank := func(m local.Model) int {
		if i := slices.Index(order, m.ID); i >= 0 {
			return i
		}
		return len(order)
	}
	slices.SortStableFunc(out, func(a, b local.Model) int { return rank(a) - rank(b) })
	return out
}

func (a *app) startManager(req session.StartRequest) (string, error) {
	id, err := a.mgr.Start(req)
	if err == nil {
		a.pendingSession = id
	}
	return id, err
}

// currentSession uses the published snapshot unless a new live foreground
// session has started and its first snapshot has not reached sessionChanged.
func (a *app) currentSession() session.Snapshot {
	s := a.sess
	if a.mgr != nil && a.pendingSession != "" {
		if c := a.mgr.Current(); c.ID == a.pendingSession && c.State.Live() && c.Rev > s.Rev {
			return c
		}
	}
	return s
}

// sessionChanged takes a session's snapshot (the newest wins) and
// updates the overlay, the shortcuts and the menu bar. The backgrounded
// answer's snapshots go to its card (backgroundChanged).
func (a *app) sessionChanged(s session.Snapshot) {
	if a.bgID != "" && s.ID == a.bgID {
		a.backgroundChanged(s)
		return
	}
	if s.Rev <= a.sess.Rev {
		return
	}
	was := a.sess
	a.sess = s
	if s.ID == a.pendingSession {
		a.pendingSession = ""
	}
	a.wave.Feed(s.ID, s.Levels, s.LevelCount, time.Now())
	if a.box.open {
		if s.ID == a.box.session {
			if s.Selection != "" {
				a.box.selection = s.Selection
			}
			if s.Spoken != "" {
				a.box.instruction = s.Spoken
			}
		}
		if s.ID == a.box.sending && s.ImagePreviewKind == "window" && len(s.ImagePreview) > 0 &&
			(was.ID != s.ID || was.ImagePreviewKind != "window" || len(was.ImagePreview) == 0) {
			a.box.shown = true
		}
		a.boxSync() // the box's lines follow its session
	}
	for _, fn := range a.onSession { // events.go: the setup guide, the sounds
		fn(was, s)
	}
	if s.ID != was.ID {
		a.notice = nil
	}
	if s.State.Ended() && !was.State.Ended() {
		a.sessionEnded(s)
	}
	if s.State.Live() != was.State.Live() || (s.State == session.Recording) != (was.State == session.Recording) {
		a.syncHotkeys()
	}
	for _, fn := range a.afterSession { // events.go: the menu bar, the overlay
		fn(was, s)
	}
}

// sessionEnded opens the answer card or shows a notice, and refreshes the
// history.
func (a *app) sessionEnded(s session.Snapshot) {
	if a.selPress == nil && !a.currentSession().State.Live() {
		a.holdGen = 0
	}
	if s.ID != "" && s.ID == a.startFeatureSession {
		a.startFeatureSession, a.startFeature = "", ""
	}
	for _, fn := range a.onSessionEnd { // events.go: Home
		fn(s)
	}
	if s.Try {
		a.historyChanged() // a try keeps nothing, but the pages may show it
		return
	}
	if !s.Task {
		a.titleSession(s)
	}
	if a.prefs.General.CopyResult && s.Card && s.Result != "" && s.State != session.Failed {
		a.copyRecent(s.Result, false) // tray.go: the clipboard keeps each result
	}
	switch {
	case a.answer.open && a.answer.redo != "" && a.answer.redo == s.ID:
		a.endRedo(s)
	case s.Card && (s.Result != "" || s.State == session.Failed):
		// The box's send failed: the box shows the error and keeps its
		// text and pictures, no failed card.
		if s.State != session.Failed || s.ID != a.box.sending && s.ID != a.box.session {
			switch {
			case s.ID == a.bgID:
				// The backgrounded answer's own end: its card opens (and its
				// conversation merges) as the foreground path's would — in
				// its own session when the user switched away meanwhile
				// (#4005). A card that is not its own waits under it: setAside
				// holds only Rewrite and Translate cards, so a Transcribe
				// card is held directly.
				if !a.bgVisible() {
					a.parkAnswer(s)
					break
				}
				if a.answer.open && a.followUp == "" {
					if c := a.answer; c.kind == store.KindTranscribe && c.problem == nil && !c.inserting {
						a.under, a.answer = c, answerCard{}
					} else {
						a.setAside(false)
					}
				}
				a.openAnswer(s)
			case a.answer.open && a.answer.id != s.ID && a.bgID != "" &&
				(a.followUp != "" && a.followUp == a.answer.id || a.answer.redo == a.bgID):
				// The open card's own answer still streams in the background:
				// this card waits under it, conversation and redo untouched.
				saved, followUp := a.answer, a.followUp
				a.followUp = ""
				a.openAnswer(s)
				a.under, a.answer = a.answer, saved
				a.followUp = followUp
			case a.answer.open && a.answer.id != s.ID && !(a.followUp != "" && a.followUp == a.answer.id):
				// A card that is not this session's own waits under the new
				// one and comes back when it closes, as setAside would have
				// held it. A follow-up is the card's own: it merges instead.
				a.setAside(false)
				a.openAnswer(s)
			default:
				a.openAnswer(s)
			}
			a.syncHotkeys() // the cancel shortcut closes the card
		}
	}
	a.boxEnded(s)
	back := a.resurface()
	var copied *sessionNotice
	if !s.Card && !s.Inserted && s.Delivery != "" && s.Result != "" && s.State == session.Done {
		// Not inserted and the card is off: the clipboard has it (Voxt 1.x).
		a.copyRecent(s.Result, false)
		// One short line: a notice is one line, cut past NoticeW2.
		copied = &sessionNotice{text: i18n.T("Not inserted. Copied: press ⌘V to paste."), warn: true, over: back}
	}
	if s.ID != "" && a.followUp != "" && !s.Card && !s.Task {
		a.followUp = "" // a follow-up that ended without an answer: the card keeps the last one
	}
	if s.Note && s.State == session.Done && s.Result != "" {
		a.loadNotes() // notes_page.go: the page shows it
	}
	if s.Task && s.State == session.Done && s.Result != "" {
		home := s.Target
		if s.ID != "" && s.ID == a.panel.micSession {
			home = a.panel.micHome
			if a.tasks.to == "" && a.tasks.spoken {
				s.Target, s.TaskField = a.tasks.target, a.tasks.field
			} else if item := a.task(a.tasks.heardFor); item != nil {
				s.Target, s.TaskField = item.target, item.field
				if a.tasks.to == item.id && a.tasks.spoken {
					s.Target, s.TaskField = a.tasks.target, a.tasks.field
				}
			}
		}
		a.taskHeard(taskSpeech{s.Result, s.Selection, s.Target, s.TaskField, home}, a.tasks.heardFor) // tasks_controller.go: the user checks it first
	}
	if p := s.Problem; p != nil && s.State != session.Cancelled && !(s.Card && s.State == session.Failed) {
		text, more, action := sessionProblemText(p)
		switch {
		case s.Note && s.Card:
			text = i18n.T("Could not save the note, so the card shows it.")
		case s.Note && p.Code == session.ProblemLLM && p.Degraded:
			text = degradedLLMText(p, true) // the recognised text went to Notes
		}
		if text != "" {
			// Nothing heard is not a failure: a warning.
			n := sessionNotice{text: text, more: more, action: action, warn: p.Degraded || p.Code == session.ProblemNoSpeech, over: back}
			if p.Code == session.ProblemNoSpeech {
				n.hold = noSpeechTime
			}
			if p.Code == session.ProblemASR && s.Recording {
				n.action, n.entry = actionRetry, s.ID // the entry kept the recording: Retry
			}
			if copied != nil {
				n.then = func() { a.showNotice(*copied) }
			}
			a.showNotice(n)
		} else if copied != nil {
			a.showNotice(*copied)
		}
	} else if s.Note && s.State == session.Done && s.Result != "" {
		a.showNotice(sessionNotice{text: i18n.T("Saved to Notes"), ok: true})
	} else if copied != nil {
		a.showNotice(*copied)
	}
	a.historyChanged()
}

// closeSessions cancels the running sessions and removes the Carbon
// shortcuts; it runs on quit.
func (a *app) closeSessions() {
	a.cancelSession()
	if a.mgr != nil && a.bgID != "" {
		a.mgr.Cancel(a.bgID)
	}
	if a.mgr != nil {
		a.mgr.Close()
	}
	if a.hasMenu {
		for _, acc := range a.carbon {
			mygo.GlobalShortcut.Unregister(acc)
		}
	}
	a.carbon = nil
}
