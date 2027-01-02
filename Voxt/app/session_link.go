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
	"strings"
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
	personalVoiceState

	mgr *session.Manager
	// sess is the current (or last) session, as its newest snapshot said.
	sess session.Snapshot
	// wave plays sess's levels out for the waveform (overlayWave).
	wave layout.WavePlay
	// bgID is the backgrounded answer's session ("" for none) and bgSess
	// its newest snapshot: an answer that kept streaming into its card
	// while a new session started (session_background.go, wall 116).
	// bgSlot is the id of the session it belongs to (#4005).
	bgID   string
	bgSess session.Snapshot
	bgSlot int
	// Detached answers finish into history without taking over the voice panel.
	detachedAnswers map[string]bool
	boxDictationID  string
	boxDictationAsk bool // the dictation into the box is the next instruction (boxAskNext)
	boxAskSend      bool // and the user has sent it: it goes when all of it is heard
	// answer is the answer card: open while a result waits there.
	answer answerCard
	// box is Rewrite's card with the input box (rewrite_box.go): the
	// Rewrite shortcut opens it with the microphone. boxShare is its
	// content as the sending session reads it (Config.BoxInput).
	box           rewriteBox
	boxShare      boxShare
	askDraft      askDraft
	askDraftSeq   atomic.Int64
	askDraftWrite sync.Mutex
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
	boxReads        map[int]*boxRead // the inputs being read, by their boxSeq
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
	// hold is the voice panel being dragged; screens names the screens by
	// work area (voice_place.go).
	hold    voiceHold
	screens map[mygo.Rectangle]string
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
	// hotkeyModeIdentity and hotkeyModeGeneration number the sessions Tab
	// switches (session_switch.go).
	hotkeyModeIdentity   string
	hotkeyModeGeneration uint64
	carbon               []hotkey.Carbon
	// hotkeyGen numbers the hotkey.configure requests sent (1 on the
	// first). The helper applies only a newer one and reports it on the
	// events it decides under it; hotkeyFired drops the rest.
	hotkeyGen int64
	keyRec    keyRecorderState // the shortcut being recorded (key_recorder_controller.go)
	// lastLoaded: the last result was read from the history at start.
	lastLoaded bool
	// followUp is the answer card's session a running Rewrite follows up
	// on ("" for none): its answer joins the card's conversation.
	followUp string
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
	replace    bool // Insert goes over the selection made in target: its label says Replace (Snapshot.Replace)
	overAt     *proto.TextRange
	readOnly   bool   // the selection takes no text: the card's r copies (Snapshot.ReadOnly)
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
		VoiceFilter: a.personalVoiceFilter,
		Audio:       heldAudio{a.mic().Listener(), &a.sgliveHolds}, // a dictation during a meeting hears the meeting's microphone
		Text:        a.textIO(),                                    // family_runtime.go: the family's paste rule
		Select:      session.HelperText{H: sup},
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
		BoxSent:           a.boxShare.takeSend,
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
// the Language models page's order, without those in Models.LLMSkip.
func fallbackCandidates(kind session.Kind, s settings.Settings, ready []local.Model, chosen string) []string {
	var ids []string
	if fb := s.Features.Translate.Fallback; kind == store.KindTranslate && fb != "" && fb != chosen && slices.ContainsFunc(ready, func(x local.Model) bool { return x.ID == fb }) {
		ids = append(ids, fb)
	}
	if !s.Models.LLMSwitch {
		return ids
	}
	for _, x := range orderedModels(ready, s.Models.LLMOrder) {
		if x.ID != chosen && !slices.Contains(ids, x.ID) && !slices.Contains(s.Models.LLMSkip, x.ID) {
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

// sessionChanged takes a session's snapshot (the newest wins) and
// updates the overlay, the shortcuts and the menu bar. The backgrounded
// answer's snapshots go to its card (backgroundChanged).
func (a *app) sessionChanged(s session.Snapshot) {
	if a.detachedAnswers[s.ID] {
		if s.State.Ended() {
			delete(a.detachedAnswers, s.ID)
			a.historyChanged()
		}
		return
	}
	if a.bgID != "" && s.ID == a.bgID {
		a.backgroundChanged(s)
		return
	}
	if s.Rev <= a.sess.Rev {
		return
	}
	was := a.sess
	a.sess = s
	if a.meetMgr != nil && a.meetSnap.State.Active() {
		if was.State == session.Recording && (s.ID != was.ID || s.State != session.Recording) {
			a.meetMgr.VoiceInput(a.meetSnap.ID, was.ID, false, s.StoppedAt)
		}
		if s.State == session.Recording && !s.HeardAt.IsZero() && (was.ID != s.ID || was.HeardAt.IsZero() || was.State != session.Recording) &&
			(s.Task || !s.Note && !s.Try && (s.Kind == store.KindTranscribe || s.Kind == store.KindRewrite || s.Kind == store.KindTranslate)) {
			a.meetMgr.VoiceInput(a.meetSnap.ID, s.ID, true, s.HeardAt)
		}
	}
	a.wave.Feed(s.ID, s.Levels, s.LevelCount, time.Now())
	if a.box.open {
		if s.ID == a.box.session {
			if s.Selection != "" {
				a.box.selection = s.Selection
			}
			if s.Spoken != "" {
				if a.box.instruction == "" {
					a.box.held = "" // it is on its way
				}
				a.box.instruction = s.Spoken
			}
		}
		if s.ID == a.box.sending && s.ImagePreviewKind == "window" && len(s.ImagePreview) > 0 &&
			(was.ID != s.ID || was.ImagePreviewKind != "window" || len(was.ImagePreview) == 0) {
			a.box.shown = true
		}
		if a.box.sent == nil && a.boxSent() {
			a.boxTakeTurn() // what comes into the composer from now on is the next turn's
		}
		a.boxSync() // the box's lines follow its session
	}
	for _, fn := range a.onSession { // events.go: the setup guide, the sounds
		fn(was, s)
	}
	if s.ID != was.ID {
		a.notice = nil
		if a.ov.shown && a.overlayNative() {
			a.ov.area = a.overlayArea()
		}
	}
	if s.State.Ended() && !was.State.Ended() {
		a.sessionEnded(s)
	}
	if s.State.Live() != was.State.Live() || (s.State == session.Recording) != (was.State == session.Recording) ||
		(s.State == session.Recognizing) != (was.State == session.Recognizing) || s.Kind != was.Kind {
		a.syncHotkeys()
	}
	for _, fn := range a.afterSession { // events.go: the menu bar, the overlay
		fn(was, s)
	}
}

// sessionEnded opens the answer card or shows a notice, and refreshes the
// history.
func (a *app) sessionEnded(s session.Snapshot) {
	for _, fn := range a.onSessionEnd { // events.go: Home
		fn(s)
	}
	if s.Try {
		a.historyChanged() // a try keeps nothing, but the pages may show it
		return
	}
	if s.ID != "" && s.ID == a.boxDictationID {
		ask, send := a.boxDictationAsk, a.boxAskSend
		a.boxDictationID, a.boxDictationAsk, a.boxAskSend = "", false, false
		switch {
		case s.State != session.Done || !a.box.open: // lost or cancelled speech sends nothing: what is typed waits
		case ask:
			a.boxAskHeard(s.Result, send)
		case s.Result != "":
			a.insertBoxDictation(s.Result)
		}
	}
	if !s.Task {
		a.titleSession(s)
	}
	if s.ID != a.bgID && a.prefs.General.CopyResult && s.Card && s.Result != "" && s.State != session.Failed {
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
			case s.ID == a.bgID && a.guestOverRewrite():
				// The answer belongs to the card under a dictation's card:
				// merge it there once, leaving the dictation's card on top.
				top, under := a.answer, a.under
				a.answer, a.under = under, answerCard{}
				if a.answer.open && a.followUp == "" {
					a.setAside(false)
				}
				a.openAnswer(s)
				a.under, a.answer = a.answer, top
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
			case s.Kind == store.KindTranscribe && (a.answer.open && a.answer.kind == store.KindRewrite || a.box.open || a.bgVisible()) ||
				s.Kind == store.KindTranslate && a.box.open && a.prefs.Features.Translate.ShowCard:
				// A dictation or ShowCard translation whose words did not go in keeps its own result
				// card (and copy or Replace confirmation) over the Rewrite
				// card or box, which waits underneath untouched.
				followUp := a.followUp
				if a.answer.open {
					a.setAside(false)
				}
				a.openAnswer(s)
				a.answer.temporary = true // not the slot's card: slots and disk keep Rewrite's conversation
				a.followUp = followUp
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
	quiet := a.boxEnded(s)
	back := a.resurface()
	if s.ID != "" && a.followUp != "" && !s.Card && !s.Task &&
		(!a.bgVisible() || s.ID == a.bgID) && a.box.instruction == "" && a.box.held == "" {
		a.followUp = "" // a follow-up that ended with nothing to ask again: the card keeps the last answer
	}
	if s.Note && s.State == session.Done && s.Result != "" {
		a.loadNotes() // notes_page.go: the page shows it
	}
	if s.Task && s.State == session.Done && s.Result != "" {
		home := s.Target
		if s.ID != "" && s.ID == a.panel.micSession {
			home = a.panel.micHome
			if a.tasks.to == a.tasks.heardFor && a.tasks.spoken {
				s.Target, s.TaskField = a.tasks.target, a.tasks.field
			} else if item := a.task(a.tasks.heardFor); item != nil {
				s.Target, s.TaskField = item.target, item.field
				if draft := item.waitingDraft; draft != nil && draft.spoken {
					s.Target, s.TaskField = draft.target, draft.field
				}
			}
		}
		a.taskHeard(taskSpeech{s.Result, s.Selection, s.Target, s.TaskField, home}, a.tasks.heardFor) // tasks_controller.go: the user checks it first
		if s.ID == a.tasks.sendHeard && s.Result != "" && strings.Contains(a.tasksUI.draft, strings.TrimSpace(s.Result)) {
			a.sendTask() // Return already asked for it
		}
	}
	if p := s.Problem; p != nil && s.State != session.Cancelled && !(s.Card && s.State == session.Failed) && !quiet {
		text, more, action := sessionProblemText(p)
		switch {
		case s.Note && s.Card:
			text = i18n.T("Could not save the note, so the card shows it.")
		case s.Note && p.Code == session.ProblemLLM && p.Degraded:
			text = degradedLLMText(p, true) // the recognised text went to Notes
		}
		if text != "" {
			n := sessionNotice{text: text, more: more, action: action, warn: p.Degraded, over: back}
			switch {
			case action == actionSound:
				n.mic, n.hold = true, micTime
			case p.HeardNothing(): // no failure
				n.quiet, n.hold = true, noSpeechTime
			}
			if p.Code == session.ProblemASR && s.Recording {
				n.action, n.entry = actionRetry, s.ID // the entry kept the recording: Retry
			}
			a.showNotice(n)
		}
	} else if s.Note && s.State == session.Done && s.Result != "" {
		a.showNotice(sessionNotice{text: i18n.T("Saved to Notes"), ok: true})
	} else if s.Inserted && s.Landing != nil {
		a.noticeMoved(s.Landing.App, s.Target, back)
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
		for id := range a.detachedAnswers {
			a.mgr.Cancel(id)
		}
		a.mgr.Close()
	}
	if a.hasMenu {
		for _, c := range a.carbon {
			mygo.GlobalShortcut.Unregister(c.Accelerator)
		}
	}
	a.carbon = nil
}
