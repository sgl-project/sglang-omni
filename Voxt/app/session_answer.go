package main

// What the answer card's buttons do (session_link.go; the card is
// overlay_card.go): opening it on a session's result, trying again (in
// another language), a Rewrite follow-up, copying, inserting, closing.

import (
	"context"
	"os"
	"slices"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/deliver"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

// openAnswer opens the answer card on an ended session: its result (or
// why it failed), what it worked on, a Rewrite conversation's turns.
func (a *app) openAnswer(s session.Snapshot) {
	card := answerCard{
		temporary: !a.inSession(s.Kind),
		open:      true, id: s.ID, conv: s.ID, kind: s.Kind, text: s.Result, title: s.Title, target: s.Target, taskField: s.TaskField, replace: s.Replace, overAt: s.OverAt, readOnly: s.ReadOnly,
		highlights: s.Highlights, input: session.TextInput{Raw: s.Raw, Selection: s.Selection, Typed: s.Typed}, lang: s.TargetLanguage, llmID: s.LLM.ID,
		why: uitext.WhyInCard(s.Delivery, s.Selection != "" || s.Over != "", s.Target.Name), attach: s.ImageHint,
	}
	if s.ImageHint == "box" && (s.ID == a.box.session || s.ID == a.box.sending) {
		card.images, card.ui.thumbs = a.box.images, a.box.thumbs
	}
	card.previews = answerInputPreviews(s, &a.box)
	fresh := len(card.previews) // this turn's: the earlier turns' follow below
	if s.State == session.Failed {
		card.problem = s.Problem
	}
	switch s.Delivery {
	case deliver.ReasonNoAccess:
		card.msg = i18n.T("Allow Accessibility to insert results where you type.")
	case deliver.ReasonSecureInput:
		// Pasted, but it did not show: say so where the user looks.
		card.msg = uitext.DeliveryText(deliver.Result{Reason: s.Delivery}, s.Target)
	}
	if s.PolishFailed && card.msg == "" {
		card.msg = i18n.T("The instruction could not be polished, so it was sent as heard.")
	}
	if p := s.Problem; p != nil && p.Code == session.ProblemTruncated {
		card.msg, _, _ = sessionProblemText(p) // read it before inserting it
	}
	if s.Kind == store.KindRewrite {
		// A follow-up continues the card's conversation (a translation's
		// too: its card turns into Rewrite's).
		if a.followUp != "" && a.answer.id == a.followUp {
			card.turns, card.conv = append(card.turns, a.answer.turns...), a.answer.conv
			card.conversation, card.ui.quotesOpen = a.answer.conversation, a.answer.ui.quotesOpen
			if card.attach == "box" {
				card.images, card.ui.thumbs = a.answer.images, a.answer.ui.thumbs
				for _, preview := range a.answer.previews {
					if preview.Image != nil {
						card.previews = append(card.previews, preview)
					}
				}
			}
			if card.why == "" {
				card.why = a.answer.why
			}
		}
		if card.problem == nil {
			// Any answer takes follow-ups, a rewritten selection's too
			// (Voxt's). Typed text alone was the first turn's source.
			selection, typed := s.Selection, s.Typed
			if selection == "" {
				selection, typed = typed, ""
			}
			card.turns = append(card.turns, compose.Turn{Instruction: s.Raw, Selection: selection, Typed: typed, Answer: compose.Answer{Title: s.Title, Content: s.Result}})
		} else if card.problem != nil && len(card.turns) > 0 {
			card.input.Raw, card.input.Typed = s.Raw, s.Typed // Try again asks the same follow-up
		}
	}
	for index := range fresh {
		card.previews[index].Turn = max(len(card.turns)-1, 0)
	}
	if s.State == session.Done && s.Result != "" && !s.ReadOnly && notInserted(s.Delivery) {
		// It went nowhere: the clipboard has it, and the card says so.
		a.copyRecent(s.Result, false)
		card.copied = true
		if noCursor(s.Delivery) {
			card.readOnly, card.replace, card.why = true, false, ""
		}
	}
	a.followUp = ""
	if card.target.PID == 0 && a.answer.open {
		card.target = a.answer.target
	}
	a.answer = card
}

// notInserted says a result was to be inserted and was not. (A read-only
// selection's result was for the card from the start: Copy waits there.)
func notInserted(why deliver.Reason) bool {
	switch why {
	case deliver.ReasonNone, deliver.ReasonEmpty, deliver.ReasonCard, deliver.ReasonLong, deliver.ReasonReplace:
		return false
	}
	return true
}

// noCursor says it was not because nothing there takes text: the card has
// Copy alone, as Insert would find nothing either.
func noCursor(why deliver.Reason) bool {
	return why == deliver.ReasonNotEditable || why == deliver.ReasonUnconfirmed
}

// endRedo ends the card's answer again, in another language or with
// another thinking level: its text replaces the card's; a failure (or
// nothing) leaves the card as it was, and says so under it (Voxt goes
// back to the language without a word); a cancel just goes back.
func (a *app) endRedo(s session.Snapshot) {
	lang, think := a.answer.redoLang, a.answer.redoThink
	a.answer.redo, a.answer.redoLang, a.answer.redoThink = "", "", nil
	switch {
	case s.State == session.Done && s.Result != "":
		// A redo replaces the session, not the card: keep its size latch.
		if a.ov.long.id == a.answer.id {
			a.ov.long.id = s.ID
		}
		a.answer.id, a.answer.text, a.answer.lang, a.answer.think = s.ID, s.Result, s.TargetLanguage, think
		a.answer.highlights = s.Highlights
		a.answer.title, a.answer.msg, a.answer.copied = s.Title, "", false
		a.answer.llmID = s.LLM.ID
		a.answer.attach = s.ImageHint
		if a.answer.attach != "box" {
			a.answer.previews = answerInputPreviews(s, nil)
			a.answer.images, a.answer.ui.thumbs = nil, nil
		}
		if a.answer.kind == store.KindRewrite && len(a.answer.turns) == 1 {
			a.answer.turns[0].Answer = compose.Answer{Title: s.Title, Content: s.Result}
		}
	case s.State == session.Cancelled:
	default:
		why := i18n.T("the language model returned an empty answer")
		if s.Problem != nil && s.Problem.Code != session.ProblemEmpty && s.Problem.Code != session.ProblemNoWords {
			why, _, _ = sessionProblemText(s.Problem)
		}
		if lang != a.answer.lang {
			a.answer.msg = i18n.T("Not translated into %s: %s", uitext.TargetLanguageLabel(lang), why)
		} else {
			a.answer.msg = i18n.T("Not answered again (%s): %s", thinkText(think, a.llmGeneration(a.answer.llmID)), why)
		}
	}
}

// retryAnswer starts the card's session again with the text it worked on
// (Try again after a failure), or into the language lang (Translate's
// target select). The card stays until the new session's own result.
func (a *app) retryAnswer(lang string) {
	a.closeLangMenu()
	card := a.answer
	if !card.open || a.sess.State.Live() {
		return
	}
	in := card.input
	req := session.StartRequest{Kind: card.kind, Target: card.target, Text: &in, TargetLanguage: lang, Thinking: card.think}
	if card.kind == store.KindRewrite && card.attach == "box" {
		// The box's pictures go with its answer again (another thinking
		// level), not the contents of a box opened since.
		req.Images = card.images
	}
	if req.TargetLanguage == "" {
		req.TargetLanguage = card.lang
	}
	if lang != "" && card.problem == nil {
		a.redoAnswer(req)
		return
	}
	if card.kind == store.KindRewrite && len(card.turns) > 0 {
		req.Previous, req.Conversation = card.turns, card.conv
		if card.problem == nil {
			return // nothing to ask again
		}
		a.followUp = card.id
	}
	a.notice = nil
	if n := a.sessionBlocker(card.kind); n != nil {
		a.answer.msg = n.text
		return
	}
	if _, err := a.mgr.Start(req); err == nil && len(req.Previous) == 0 {
		a.answer = answerCard{}
	}
	a.syncHotkeys()
	a.overlaySync()
}

// redoAnswer asks for the card's answer again, into req's language or
// with its thinking level: it stays in the card, which shows its text
// until the new one comes (Voxt's).
func (a *app) redoAnswer(req session.StartRequest) {
	req.Card, req.Conversation, req.Replaces = true, a.answer.conv, a.answer.id
	a.answer.msg = ""
	if n := a.sessionBlocker(req.Kind); n != nil {
		a.answer.msg = n.text
		return
	}
	if id, err := a.mgr.Start(req); err == nil {
		a.answer.redo, a.answer.redoLang, a.answer.redoThink = id, req.TargetLanguage, req.Thinking
	}
	a.syncHotkeys()
	a.overlaySync()
}

// followUpAnswer records a follow-up to the card's Rewrite answer or
// translation (Continue, or the Rewrite shortcut while the card shows
// one): the next instruction rewrites that answer, in the card. A
// translation is the conversation's first turn, its source as the
// selection (#3897).
func (a *app) followUpAnswer(hold string) bool {
	return a.followUpWith(hold, "", a.front)
}

// followUpTyped asks the follow-up typed into the card: no recording.
func (a *app) followUpTyped(typed string) bool {
	return a.followUpWith("", typed, proto.App{})
}

func (a *app) followUpWith(hold, typed string, selectionSource proto.App) bool {
	a.closeLangMenu()
	if !a.canFollowUp() {
		return false
	}
	if a.answer.kind == store.KindTranslate {
		in := a.answer.input
		a.answer.turns = []compose.Turn{{Instruction: i18n.T("Translate into %s", uitext.TargetLanguageLabel(a.answer.lang)),
			Selection: cmpOr(in.Selection, in.Raw), Answer: compose.Answer{Content: a.answer.text}}}
	}
	card := a.answer
	a.followUp = card.id
	if selectionSource.PID == 0 || isSelf(selectionSource) {
		selectionSource = card.target
	}
	// It is asked in the input card, as the first turn was: spoken or
	// typed, with the answer it changes on top.
	req := session.StartRequest{Kind: store.KindRewrite, Box: true, Target: card.target, SelectionSource: selectionSource, HoldBinding: hold, Previous: card.turns, Conversation: card.conv}
	req.Selection = cmpOr(card.ui.selection, a.boxSelection()) // what is selected in the card, before the app's
	// The box's pictures go with the follow-up too: the same bytes in
	// the same position, so the server's prefix cache reuses them.
	req.Images = card.images
	var text string
	var textSegments []boxTextSegment
	var nextTextID int
	if typed != "" {
		req.Text = &session.TextInput{Raw: typed}
		text, textSegments, nextTextID = a.box.text, a.box.textSegments, a.box.nextTextID
		a.box.text, a.box.textSegments = "", nil // it is the instruction now, not text beside one
		a.box.textSegmentsDirty = true
		a.boxShare.store("", a.box.images)
	}
	if id, n := a.startSessionID(req); n != nil || id == "" {
		a.followUp = ""
		if typed != "" {
			a.box.text, a.box.textSegments, a.box.nextTextID = text, textSegments, nextTextID
			a.box.textSegmentsDirty = true
			a.boxSync()
		}
	} else {
		// The card turns into a conversation, which the follow-up's answer
		// joins (Voxt's).
		a.answer.conversation, a.answer.msg = true, ""
		a.showBox(card.target, id)
		a.box.typedFollowUp = typed != "" || a.box.typedFollowUp
		a.overlaySync()
	}
	return true
}

// editAnswer makes text the card's answer: what Copy and Insert take, and
// what a follow-up changes.
func (a *app) editAnswer(text string, editing bool) {
	if !a.answer.open {
		return
	}
	changed := text != a.answer.text
	if !changed && a.answer.ui.editing == editing {
		return
	}
	a.answer.ui.editing = editing
	if changed {
		a.answer.text, a.answer.highlights = text, nil
		if n := len(a.answer.turns); n > 0 {
			a.answer.turns = slices.Clone(a.answer.turns)
			a.answer.turns[n-1].Answer.Content = text
		}
	}
	a.overlaySync() // the card's size, and its keys: the field takes them while it is open
}

// canFollowUp says whether the card takes a follow-up now: a Rewrite
// answer written from an instruction, or a translation, nothing running
// — the current session's and the backgrounded answer's too (the card's
// own follow-up may still be streaming there).
func (a *app) canFollowUp() bool {
	card := a.answer
	ok := card.kind == store.KindRewrite && len(card.turns) > 0 || card.kind == store.KindTranslate && card.text != ""
	bgLive := a.bgID != "" && a.bgSess.State.Live()
	return card.open && ok && card.problem == nil && !a.sess.State.Live() && !bgLive
}

// guestOverRewrite says the open card is an external Transcribe's or
// Translate's temporary result card over a Rewrite card or Ask box left
// underneath.
func (a *app) guestOverRewrite() bool {
	return a.answer.open && a.answer.temporary && besideGuestKind(a.answer.kind) &&
		(a.under.open || a.box.open || a.bgVisible())
}

// closeAnswer closes the answer card (and cancels a follow-up, another
// language, or the backgrounded answer, on its way).
func (a *app) closeAnswer() {
	over := a.guestOverRewrite()
	if !over && (a.cardSessionLive() || a.writingAnswer() || a.bgVisible() && a.bgSess.State.Live()) {
		a.cancelCardSession()
	}
	if i := a.slotIndex(a.slot); i >= 0 && !a.answer.temporary && a.answer.conv != "" {
		a.slots[i].conv = a.answer.conv
	}
	defer a.giveFrontBack(a.answer.target.PID)() // after the card's window went: VoxtNew in front with no window
	followUp := a.followUp
	a.answer, a.followUp, a.emptyCard = answerCard{}, "", false
	if over {
		// Only the dictation's card on top closes: the conversation, its
		// follow-up link and any streaming background answer stay.
		a.followUp = followUp
		if a.under.open {
			a.answer, a.under = a.under, answerCard{}
		}
	}
	// The window goes before the pointer can leave it.
	a.ov.cardHover, a.ov.resize = false, cardResize{} // nor a resize it cut short
	if a.box.open {
		if !over { // over: the box belongs to the card that comes back
			a.cancelBoxDictation()
			a.dropBox()
		}
		a.boxSync()
	}
	a.resurface()
	a.buildTrayMenu()
	a.syncHotkeys()
	a.overlaySync()
}

// setAside clears the card for a new session that is not its follow-up.
// A card that holds an answer waits under the new session, and comes back
// when that session leaves no card (#4013): a transcription in between, or
// a Rewrite in another app, no longer loses it. One waits: a newer one
// takes its place. A try (a settings page's) clears it, as before.
func (a *app) setAside(try bool) {
	c := a.answer
	// A second fallback translation must not displace the session's
	// original answer with the first temporary result.
	if a.prefs.Features.SessionsOn && c.temporary {
		a.answer = answerCard{}
		return
	}
	if held := c.kind == store.KindRewrite && len(c.turns) > 0 || c.kind == store.KindTranslate && c.text != ""; !try && c.open && held && c.problem == nil && !c.inserting {
		c.msg, c.ui.langOpen, c.ui.thinkMenu, c.ui.pillMenu, c.copied, c.redo, c.redoLang, c.redoThink = "", false, false, false, false, "", "", nil
		a.under = c
	}
	a.answer = answerCard{}
}

// resurface brings the card under back once no card shows and no session
// runs, and says whether it did.
func (a *app) resurface() bool {
	if !a.under.open || a.answer.open || a.sess.State.Live() || a.bgVisible() && a.bgSess.State.Live() {
		return false
	}
	a.answer, a.under = a.under, answerCard{}
	return true
}

// cardSessionLive says whether the session running is the card's own: a
// follow-up, or the text into another language. The backgrounded answer
// is its card's own too.
func (a *app) cardSessionLive() bool {
	s := a.cardSnapshot()
	return a.answer.open && s.State.Live() && !s.Try && (a.followUp != "" && a.followUp == a.answer.id || s.ID == a.answer.redo || s.ID == a.answer.id)
}

// copyMark is how long Copy shows its mark (Voxt's).
const copyMark = 2 * time.Second

// insertAnswer inserts the card's text where the user is typing: the
// app the session started in (the user chose to, so any focused element
// there will do; when VoxtNew is in front, that app comes back first), or
// a text field in the app in front now. The card hides while it pastes
// and comes back if that did not work (Voxt's).
// selectionGone are the reasons a Replace finds the selection it was to
// go over gone: elsewhere, not where it was, or where no text goes.
var selectionGone = []deliver.Reason{deliver.ReasonSelectionChanged, deliver.ReasonNotFront, deliver.ReasonNoTarget, deliver.ReasonNotEditable}

func (a *app) insertAnswer() {
	a.closeLangMenu()
	card := a.answer
	if !card.open || card.inserting || card.text == "" || a.cardSessionLive() {
		return
	}
	a.answer.inserting, a.answer.msg = true, ""
	a.overlaySync()
	a.boxSync()
	text := a.textIO() // family_runtime.go: the family's paste rule
	a.async(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		res := deliver.Insert(ctx, text, deliver.Request{Text: card.text, Target: card.target, AnyEditable: true, Replace: card.replace, Over: card.overAt, Self: os.Getpid(),
			Activate: func(pid int) bool { ok, _ := activateTarget(pid); return ok }, VerifyMS: deliver.DefaultVerifyMS})
		a.post(func() {
			a.logs.Append(core.LogEntry{Time: time.Now(), Level: core.SeverityInfo, Source: sessionSource, Message: "card insert: " + res.Diag()})
			if !a.answer.open || a.answer.id != card.id {
				return
			}
			a.answer.inserting = false
			if res.Inserted {
				var into proto.App
				if res.Moved(card.target) {
					into = res.To // the user clicked into another app
				}
				a.reopen = slices.DeleteFunc(a.reopen, func(recent reopenConversation) bool { return recent.conversation == card.conv })
				a.setDelivery(card.id, "insert", into)
				a.closeAnswer()
				a.noticeMoved(into, card.target, a.answer.open)
				return
			}
			if card.replace && slices.Contains(selectionGone, res.Reason) {
				// The selection changed before Replace: copy instead.
				a.markCopied()
				a.answer.msg = i18n.T("The selection has changed. Copied.")
				a.overlaySync()
				a.boxSync()
				return
			}
			a.answer.msg = uitext.DeliveryText(res, card.target)
			a.overlaySync()
			a.boxSync()
		})
	})
}
