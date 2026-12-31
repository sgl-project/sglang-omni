package main

import (
	"context"
	"encoding/json"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/egoist/mygo"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

type toggleFailASR struct {
	*fakeTranscriptions
	fail atomic.Bool
}

func (f *toggleFailASR) Transcribe(ctx context.Context, req asr.FileRequest) (asr.Result, error) {
	if f.fail.Load() {
		return asr.Result{}, &asr.Error{Kind: asr.KindServer, Detail: "asr down"}
	}
	return f.fakeTranscriptions.Transcribe(ctx, req)
}

type gatedASR struct {
	*fakeTranscriptions
	gate chan struct{}
}

func (f *gatedASR) Transcribe(ctx context.Context, req asr.FileRequest) (asr.Result, error) {
	if f.gate != nil {
		select {
		case <-f.gate:
		case <-ctx.Done():
			return asr.Result{}, ctx.Err()
		}
	}
	return f.fakeTranscriptions.Transcribe(ctx, req)
}

func slotSaved(t *testing.T, saved savedSessions, id int) savedSession {
	t.Helper()
	for _, s := range saved.Sessions {
		if s.ID == id {
			return s
		}
	}
	t.Fatalf("slot %d missing from %+v", id, saved)
	return savedSession{}
}

func readSavedSessions(t *testing.T, a *sessionApp) savedSessions {
	t.Helper()
	doc := savedDoc(t, a)
	var saved savedSessions
	if err := json.Unmarshal([]byte(doc), &saved); err != nil {
		t.Fatalf("saved sessions %q: %v", doc, err)
	}
	return saved
}

func pumpSavedDoc(t *testing.T, a *sessionApp) {
	t.Helper()
	want := a.sessionsSaved
	if want == "" {
		return
	}
	a.pump("the sessions document on disk", func() bool { return savedDoc(t, a) == want })
}

// pumpTitlesSettled waits until every slot's model title request has posted
// back (setSessionTitle clears titled), after which keepSessions no longer
// rewrites a.sessionsSaved.
func pumpTitlesSettled(t *testing.T, a *sessionApp) {
	t.Helper()
	a.pump("slot titles settled", func() bool {
		for _, p := range a.slots {
			if p.titled != "" || p.title == "" {
				return false
			}
		}
		return true
	})
}

// settleQueue runs main-queue callbacks already posted, without waiting
// wall-clock time for new ones.
func settleQueue(a *sessionApp) {
	for {
		select {
		case fn := <-a.queue:
			fn()
		default:
			return
		}
	}
}

// testBesideCardFrame computes the card's frame using only helpers that
// exist without the fix, so tests compile on unmodified main too.
func testBesideCardFrame(a *sessionApp) (mygo.Rectangle, bool) {
	if !(a.box.open && a.box.shown) {
		return mygo.Rectangle{}, false
	}
	if a.box.winShown {
		return a.box.frame, true
	}
	area := a.box.area
	if area.Width == 0 || area.Height == 0 {
		area = a.ov.area
	}
	w, h := a.boxFace()
	return a.voiceFrame(area, w, h), true
}

func assertPillClearOfCard(t *testing.T, a *sessionApp, when string) {
	t.Helper()
	card, ok := testBesideCardFrame(a)
	if !ok {
		t.Fatalf("%s: no card beside the pill (box open=%v shown=%v)", when, a.box.open, a.box.shown)
	}
	if overlapsFrame(a.ov.frame, card) {
		t.Fatalf("%s: recording bar covers the card (录音条遮住内容): pill %v card %v", when, a.ov.frame, card)
	}
}

// TestExternalDictationKeepsCardWithoutBox guards the one pre-state the
// coexist table never builds: a Rewrite answer card open with no Ask box
// (a.box zeroed) surviving an external Transcribe's start and finish
// (card open, same conv/text, ovAnswer mode, card view text unchanged).
// Paste-once delivery and box-open dictation coexistence are asserted by
// TestRewriteBoxFeatureCoexistence (transcribe cells), not repeated here.
func TestExternalDictationKeepsCardWithoutBox(t *testing.T) {
	chat := &fakeChat{text: "one"}
	a, tr := rewriteOnce(t, "switch=com.apple.TextEdit,", chat, "summarize")
	a.updateSettings(func(s *settings.Settings) { s.Features.Transcribe.Enhance = false })
	conv, savedText := a.answer.conv, a.answer.text
	a.box = rewriteBox{} // a Rewrite card showing on its own, no Ask box
	a.overlaySync()
	startSaying(a, tr, "transcribe/0", textEditApp, "words at cursor")
	if !a.answer.open || a.answer.conv != conv || a.answer.text != savedText {
		t.Fatalf("dictation dropped the card without a box: %+v", a.answer)
	}
	tap(a, "transcribe/0", textEditApp)
	a.pump("the dictation's end", func() bool { return a.sess.State.Ended() })
	if !a.answer.open || a.answer.conv != conv || a.answer.text != savedText || a.overlayModeNow() != ovAnswer || cardTextForTest(a.cachedCard()) != savedText {
		t.Fatalf("after dictation: card %+v mode %s", a.answer, a.overlayModeNow())
	}
}

// TestTranscribePillClearOfCardBothAnchors guards pill-vs-card geometry
// that the coexist table never measures: the recording pill and the
// Recognizing working pill (held by gatedASR) never overlap the card at
// top or bottom anchors, the pill opens in the anchor's direction, and
// the card view beside the pill keeps rendering new stream text.
// Paste-once delivery and stream finishing once into the card are left
// to TestRewriteBoxFeatureCoexistence (composing/transcribe).
func TestTranscribePillClearOfCardBothAnchors(t *testing.T) {
	for _, pos := range []string{"top", "bottom"} {
		t.Run(pos, func(t *testing.T) {
			chat := &fakeChat{text: strings.Repeat("answer words ", 16), chunkDelay: 45 * time.Millisecond} // above draftEvery: every piece publishes
			set, models, tr := fileSetup(t, "summarize", chat)
			gated := &gatedASR{fakeTranscriptions: tr}
			models.ASRP = gated
			a := newSessionApp(t, "switch=com.apple.TextEdit,"+boxScript(t), func(s *settings.Settings) {
				set(s)
				s.Features.Rewrite.ShowCard = true
				s.Features.Transcribe.Enhance = false
				s.Overlay.Position = pos
			}, models)
			a.pump("streaming", func() bool { return a.sess.State == session.Composing && a.sess.Draft != "" })
			opensDown := a.voiceOpensDown(a.ov.area)
			if opensDown != (pos == "top") {
				t.Fatalf("position %s: opensDown %v", pos, opensDown)
			}
			gated.gate = make(chan struct{})
			startSaying(a, tr, "transcribe/0", textEditApp, "external words")
			assertPillClearOfCard(t, a, "recording")
			view := a.boxViewState()
			if view.Card == nil {
				t.Fatal("card beside recording has no card view")
			}
			beforeText := cardTextForTest(*view.Card)
			a.pump("card still updating during dictation", func() bool {
				v := a.boxViewState()
				return v.Card != nil && cardTextForTest(*v.Card) != beforeText && cardTextForTest(*v.Card) != ""
			})
			assertPillClearOfCard(t, a, "recording after updates")
			// Working pill (Recognizing) beside the card.
			tap(a, "transcribe/0", textEditApp)
			a.pump("recognizing working pill", func() bool { return a.sess.State == session.Recognizing && a.ov.mode == ovWorking })
			assertPillClearOfCard(t, a, "working pill")
			close(gated.gate)
			a.pump("the dictation ends", func() bool { return a.sess.State.Ended() })
			a.pump("the rewrite finishes", func() bool { return a.bgID == "" && a.answer.open })
		})
	}
}

// TestTranscribeFirstTurnFinishOrders guards completion orders that the
// coexist table cannot produce: (1) dictation ends before the first
// answer token (pre-token card view, boxConversing without boxAnswered,
// a.sess.Inserted), (2) answer finishes mid-dictation with CopyResult=true
// neither copying to the clipboard nor pasting nor stealing the recording
// bar, (3) a follow-up (not first turn) backgrounds before first token
// and merges into its conversation with turn instruction kept. Disk slot
// Card refs and later follow-up prompt contents are also outside the
// table. Paste-once target/text, box open/shown flags, pill-card overlap
// and plain turn/conv merge are covered by the coexist table and omitted.
func TestTranscribeFirstTurnFinishOrders(t *testing.T) {
	checkDiskAndFollowUp := func(t *testing.T, a *sessionApp, tr *fakeTranscriptions, chat *fakeChat, conv, nextAnswer, nextInstruction string) {
		t.Helper()
		pumpSavedDoc(t, a)
		if got := slotSaved(t, readSavedSessions(t, a), a.slot).Card; got != conv {
			t.Fatalf("saved card conv = %q, want %q", got, conv)
		}
		chat.set(nextAnswer, 0)
		a.recordFollowUp(t, tr, nextInstruction)
		a.pump("next follow-up answer", func() bool { return a.answer.text == nextAnswer })
		msgs := chatMessages(chat.requests()[len(chat.requests())-1])
		joined := ""
		for _, m := range msgs {
			joined += m[1] + "\n"
		}
		if a.answer.conv != conv || !strings.Contains(joined, nextInstruction) || len(a.answer.turns) < 2 {
			t.Fatalf("follow-up after dictation lost conversation: conv=%q want %q turns=%d", a.answer.conv, conv, len(a.answer.turns))
		}
	}

	t.Run("dictation finishes first before first token", func(t *testing.T) {
		gate := make(chan struct{})
		chat := &fakeChat{text: "first answer", onRequest: func() { <-gate }}
		a, tr := keptApp(t, t.TempDir(), "switch=com.apple.TextEdit,"+boxScript(t), chat, "summarize", true)
		a.updateSettings(func(s *settings.Settings) { s.Features.Transcribe.Enhance = false })
		a.pump("composing before the first token", func() bool { return a.sess.State == session.Composing && a.sess.Card })
		s1 := a.sess.ID
		startSaying(a, tr, "transcribe/0", textEditApp, "short dictation")
		if a.bgID != s1 || a.sess.Kind != store.KindTranscribe || !a.box.open || !a.box.shown || a.overlayModeNow() != ovRecording {
			t.Fatalf("dictation beside composing: bg=%q sess=%s kind=%s box=%v mode=%s", a.bgID, a.sess.ID, a.sess.Kind, a.box.open, a.overlayModeNow())
		}
		if v := a.boxViewState(); v.Card == nil {
			t.Fatalf("streaming card hidden before first token: %+v", v)
		}
		tap(a, "transcribe/0", textEditApp)
		a.pump("the dictation ends before the answer", func() bool { return a.sess.State.Ended() })
		if !a.sess.Inserted || a.bgID != s1 || a.boxAnswered() || !a.boxConversing() {
			t.Fatalf("dictation end: inserted=%v bg=%q boxAnswered=%v conversing=%v", a.sess.Inserted, a.bgID, a.boxAnswered(), a.boxConversing())
		}
		close(gate)
		a.pump("the answer finishes", func() bool { return a.bgID == "" && a.answer.open })
		card := a.boxCardView()
		if a.answer.conv != s1 || !a.boxAnswered() || card == nil || cardTextForTest(*card) != "first answer" {
			t.Fatalf("merged first turn before token view: %+v answered=%v card=%+v", a.answer, a.boxAnswered(), card)
		}
		checkDiskAndFollowUp(t, a, tr, chat, s1, "second answer", "shorter please")
	})

	t.Run("rewrite finishes first while dictation keeps recording", func(t *testing.T) {
		gate := make(chan struct{})
		chat := &fakeChat{text: "fast answer", onRequest: func() { <-gate }}
		a, tr := keptApp(t, t.TempDir(), "switch=com.apple.TextEdit,"+boxScript(t), chat, "question", true)
		a.updateSettings(func(s *settings.Settings) {
			s.Features.Transcribe.Enhance = false
			s.General.CopyResult = true
		})
		a.pump("composing", func() bool { return a.sess.State == session.Composing && a.sess.Card })
		s1 := a.sess.ID
		var copied []string
		a.copyText = func(text string) error { copied = append(copied, text); return nil }
		tr.setText("later dictation")
		tap(a, "transcribe/0", textEditApp)
		a.pump("dictation recording", func() bool { return a.sess.ID != s1 && a.sess.State == session.Recording && len(a.sess.Levels) >= 5 })
		close(gate)
		a.pump("the answer finishes during dictation", func() bool { return a.bgID == "" && a.answer.open })
		if a.sess.Kind != store.KindTranscribe || a.sess.State != session.Recording || a.ov.mode != ovRecording {
			t.Fatalf("answer stole the dictation's bar: sess %s %s mode %s", a.sess.Kind, a.sess.State, a.ov.mode)
		}
		if len(copied) != 0 || len(a.pasted()) != 0 {
			t.Fatalf("answer overwrote clipboard or pasted early: copied %q pasted %+v", copied, a.pasted())
		}
		if a.answer.text != "fast answer" {
			t.Fatalf("answer text %q", a.answer.text)
		}
		tap(a, "transcribe/0", textEditApp)
		a.pump("dictation stops and inserts", func() bool { return a.sess.State.Ended() })
		if !a.sess.Inserted || a.answer.text != "fast answer" {
			t.Fatalf("after dictation stop: inserted=%v answer %q", a.sess.Inserted, a.answer.text)
		}
		pumpSavedDoc(t, a)
		if got := slotSaved(t, readSavedSessions(t, a), a.slot).Card; got != s1 {
			t.Fatalf("saved card conv = %q, want %q", got, s1)
		}
		chat.set("follow up answer", 0)
		a.recordFollowUp(t, tr, "make it formal")
		a.pump("follow-up after dictation", func() bool { return a.answer.text == "follow up answer" })
		msgs := chatMessages(chat.requests()[len(chat.requests())-1])
		hasPrior, hasNew := false, false
		for _, m := range msgs {
			if strings.Contains(m[1], "fast answer") {
				hasPrior = true
			}
			if strings.Contains(m[1], "make it formal") {
				hasNew = true
			}
		}
		if !hasPrior || !hasNew || len(a.answer.turns) != 2 || a.answer.conv != s1 {
			t.Fatalf("follow-up after T1 lost context: prior=%v new=%v turns=%d conv=%q", hasPrior, hasNew, len(a.answer.turns), a.answer.conv)
		}
	})

	t.Run("follow-up before first token and dictation finishes first", func(t *testing.T) {
		chat := &fakeChat{text: "one"}
		a, tr := keptApp(t, t.TempDir(), "switch=com.apple.TextEdit,"+boxScript(t), chat, "summarize", true)
		a.pump("first answer", func() bool { return a.answer.open && a.answer.text == "one" })
		a.updateSettings(func(s *settings.Settings) { s.Features.Transcribe.Enhance = false })
		conv := a.answer.conv
		gate := make(chan struct{})
		chat.mu.Lock()
		chat.text = "second answer after slow start"
		chat.onRequest = func() { <-gate }
		chat.mu.Unlock()
		tr.setText("expand it")
		if !a.followUpAnswer("") {
			t.Fatal("follow-up did not start")
		}
		a.pump("follow-up recording", func() bool { return a.sess.State == session.Recording && len(a.sess.Levels) >= 5 })
		a.stopSession()
		a.pump("follow-up composing before first token", func() bool { return a.sess.State == session.Composing && a.sess.Card })
		s2 := a.sess.ID
		startSaying(a, tr, "transcribe/0", textEditApp, "follow up dictation")
		if a.bgID != s2 || a.boxViewState().Card == nil {
			t.Fatalf("follow-up not in background with card view: bg=%q card=%v", a.bgID, a.boxViewState().Card != nil)
		}
		tap(a, "transcribe/0", textEditApp)
		a.pump("T1 ended first", func() bool { return a.sess.State.Ended() })
		if a.bgID != s2 {
			t.Fatalf("T1 end cleared background follow-up: bg=%q", a.bgID)
		}
		close(gate)
		a.pump("follow-up finishes and merges", func() bool { return a.bgID == "" && a.answer.text == "second answer after slow start" })
		if a.answer.conv != conv || len(a.answer.turns) != 2 || a.answer.turns[1].Instruction != "expand it" {
			t.Fatalf("merged follow-up: %+v conv=%q want %q", a.answer, a.answer.conv, conv)
		}
		checkDiskAndFollowUp(t, a, tr, chat, conv, "third answer", "one more")
	})
}

// TestTranscribeAnsweredCardFollowUpKeepsContext guards three things
// TestRewriteBoxFeatureCoexistence does not check: (1) the serialized
// sessions document a.sessionsSaved stays byte-identical across the
// dictation, (2) newSession() + switchSession round-trip away from and
// back to the card's slot preserves its conversation, and (3) the next
// follow-up's LLM messages contain the prior user input, prior answer
// and new instruction together. Coexist covers card text/turns/conv
// and paste-once during a plain dictation (done/transcribe).
func TestTranscribeAnsweredCardFollowUpKeepsContext(t *testing.T) {
	chat := &fakeChat{text: "first version"}
	a, tr := keptApp(t, t.TempDir(), "switch=com.apple.TextEdit,"+boxScript(t), chat, "summarize", true)
	a.pump("first answer", func() bool { return a.answer.open && a.answer.text == "first version" })
	a.updateSettings(func(s *settings.Settings) { s.Features.Transcribe.Enhance = false })
	pumpTitlesSettled(t, a)
	conv := a.answer.conv
	rewriteConvSaved := slotSaved(t, readSavedSessions(t, a), a.slot).Card == conv

	pumpSavedDoc(t, a)
	savedBefore := a.sessionsSaved
	startSaying(a, tr, "transcribe/0", textEditApp, "only into textedit")
	tap(a, "transcribe/0", textEditApp)
	a.pump("dictation ends", func() bool { return a.sess.State.Ended() })
	pumpSavedDoc(t, a)
	if !rewriteConvSaved || a.sessionsSaved != savedBefore || a.answer.conv != conv {
		t.Fatalf("saved refs or conv changed by dictation: conv=%q (was %q) savedChanged=%v", a.answer.conv, conv, a.sessionsSaved != savedBefore)
	}
	// Switch away and back, then follow up: the model gets all prior turns.
	a.newSession()
	a.switchSession(a.slots[0].id)
	if !a.answer.open || a.answer.conv != conv || len(a.answer.turns) != 1 {
		t.Fatalf("after slot round-trip: %+v", a.answer)
	}
	chat.set("second version", 0)
	a.recordFollowUp(t, tr, "make it shorter")
	a.pump("second answer on card", func() bool { return a.answer.text == "second version" })
	reqs := chat.requests()
	msgs := chatMessages(reqs[len(reqs)-1])
	var foundInstruction, foundV1, foundUserInput bool
	for _, m := range msgs {
		if strings.Contains(m[1], "make it shorter") {
			foundInstruction = true
		}
		if strings.Contains(m[1], "first version") {
			foundV1 = true
		}
		if strings.Contains(m[1], "summarize") {
			foundUserInput = true
		}
	}
	if !foundV1 || !foundInstruction || !foundUserInput || len(a.answer.turns) != 2 || a.answer.conv != conv {
		t.Fatalf("follow-up lost context: priorAnswer=%v priorInput=%v instruction=%v turns=%d conv=%q (want %q) msgs=%v", foundV1, foundUserInput, foundInstruction, len(a.answer.turns), a.answer.conv, conv, msgs)
	}
}

// TestTranscribeSlotsDoNotCross guards tab state the coexist table's
// two-slots pre-state does not reach: each tab has two turns (not one),
// switching tabs after an external Transcribe keeps each tab's card and
// turns, savedSessions JSON keeps Current/Card/Title per tab, titles stay
// stable, and a follow-up in A sends A1 in its LLM prompt without B1.
// Coexist's two-slots cells already check tab count/order, pre-trigger
// hotkey tab switching, per-tab title/conv/text/turns during and after
// Transcribe, and paste-once; those are not repeated here.
func TestTranscribeSlotsDoNotCross(t *testing.T) {
	chat := &fakeChat{text: "A1"}
	a, tr := keptApp(t, t.TempDir(), "switch=com.apple.TextEdit,"+boxScript(t), chat, "alpha one", true)
	a.pump("A1 shown", func() bool { return a.answer.open && a.answer.text == "A1" })
	chat.set("A2", 0)
	a.recordFollowUp(t, tr, "alpha two")
	a.pump("A2 on card", func() bool { return a.answer.text == "A2" && len(a.answer.turns) == 2 })
	idA, convA := a.slot, a.answer.conv

	a.newSession()
	chat.set("B1", 0)
	rewriteSaid(t, a, tr, textEditApp, "beta one", "B1")
	chat.set("B2", 0)
	a.recordFollowUp(t, tr, "beta two")
	a.pump("B2 on card", func() bool { return a.answer.text == "B2" && len(a.answer.turns) == 2 })
	idB, convB := a.slot, a.answer.conv
	pumpTitlesSettled(t, a)
	pumpSavedDoc(t, a)
	titleA, titleB := a.slots[0].title, a.slots[1].title
	if idA == idB || convA == convB {
		t.Fatalf("slots not distinct: %d/%d %q/%q", idA, idB, convA, convB)
	}
	a.updateSettings(func(s *settings.Settings) { s.Features.Transcribe.Enhance = false })

	checkSlot := func(wantID int, wantConv, wantLast string, wantTurns int, when string) {
		t.Helper()
		if a.slot != wantID || !a.answer.open || a.answer.conv != wantConv || a.answer.text != wantLast || len(a.answer.turns) != wantTurns {
			t.Fatalf("%s: slot=%d answer=%+v", when, a.slot, a.answer)
		}
	}
	startSaying(a, tr, "transcribe/0", textEditApp, "beta dictation")
	tap(a, "transcribe/0", textEditApp)
	a.pump("T1 done", func() bool { return a.sess.State.Ended() })

	// Round-trip after Transcribe: B -> A -> B.
	a.switchSession(idA)
	checkSlot(idA, convA, "A2", 2, "after T1 in A")
	a.switchSession(idB)
	checkSlot(idB, convB, "B2", 2, "after T1 back in B")

	pumpTitlesSettled(t, a)
	if a.slots[0].title != titleA || a.slots[1].title != titleB || a.slot != idB {
		t.Fatalf("titles or slot crossed: %q/%q want %q/%q slot %d", a.slots[0].title, a.slots[1].title, titleA, titleB, a.slot)
	}
	pumpSavedDoc(t, a)
	saved := readSavedSessions(t, a)
	if saved.Current != idB || slotSaved(t, saved, idA).Card != convA || slotSaved(t, saved, idB).Card != convB || slotSaved(t, saved, idA).Title != titleA || slotSaved(t, saved, idB).Title != titleB {
		t.Fatalf("saved sessions crossed: %+v", saved)
	}
	// Follow-up in A after all this still sees A's turns, not B's.
	a.switchSession(idA)
	chat.set("A3", 0)
	a.recordFollowUp(t, tr, "alpha three")
	a.pump("A3 on card", func() bool { return a.answer.text == "A3" })
	msgs := chatMessages(chat.requests()[len(chat.requests())-1])
	hasA1, hasB1 := false, false
	for _, m := range msgs {
		if strings.Contains(m[1], "A1") {
			hasA1 = true
		}
		if strings.Contains(m[1], "B1") {
			hasB1 = true
		}
	}
	if !hasA1 || hasB1 || a.answer.conv != convA || len(a.answer.turns) != 3 {
		t.Fatalf("A follow-up context crossed: hasA1=%v hasB1=%v conv=%q turns=%d", hasA1, hasB1, a.answer.conv, len(a.answer.turns))
	}
}

// TestTranscribeOtherTabBackgroundStream guards a state the coexist
// table never builds: tab A's follow-up streams in the background while
// the current tab is B and an external Transcribe runs in B. Its
// assertions stay: bgSlot stays A during B's dictation, A's stream parks
// into A only on finish, B's card/turns and both titles stay put, and
// disk Current/Card refs follow tab switches. A gate replaces the 4 s
// LLM delay and opens once T1 has ended.
func TestTranscribeOtherTabBackgroundStream(t *testing.T) {
	chat := &fakeChat{text: "A1"}
	a, tr := keptApp(t, t.TempDir(), "switch=com.apple.TextEdit,"+boxScript(t), chat, "alpha one", true)
	a.pump("A1 shown", func() bool { return a.answer.open && a.answer.text == "A1" })
	chat.set("A2", 0)
	a.recordFollowUp(t, tr, "alpha two")
	a.pump("A2 on card", func() bool { return a.answer.text == "A2" })
	idA, convA := a.slot, a.answer.conv

	a.newSession()
	chat.set("B1", 0)
	rewriteSaid(t, a, tr, textEditApp, "beta one", "B1")
	idB, convB := a.slot, a.answer.conv
	a.switchSession(idA)
	checkText := func(want string, turns int, when string) {
		t.Helper()
		if !a.answer.open || a.answer.text != want || len(a.answer.turns) != turns || a.answer.conv != convA {
			t.Fatalf("%s: A card %+v want %q/%d/%q", when, a.answer, want, turns, convA)
		}
	}
	checkText("A2", 2, "back in A")

	// A's slow follow-up starts streaming (Composing before first token),
	// held by a gate instead of a fixed delay. Titles settle first so no
	// title request blocks behind this gate.
	pumpTitlesSettled(t, a)
	titleA, titleB := a.slots[0].title, a.slots[1].title
	gate := make(chan struct{})
	chat.mu.Lock()
	chat.text = "A3 slow answer"
	chat.onRequest = func() { <-gate }
	chat.mu.Unlock()
	tr.setText("alpha three slow")
	if !a.followUpAnswer("") {
		t.Fatal("follow-up did not start")
	}
	a.pump("A follow-up recording", func() bool { return a.sess.State == session.Recording && len(a.sess.Levels) >= 5 })
	a.stopSession()
	a.pump("A follow-up composing", func() bool { return a.sess.State == session.Composing && a.sess.Card })
	sA := a.sess.ID

	// Switch to B: A's stream backgrounds into slot A.
	a.switchSession(idB)
	if a.slot != idB || a.bgID != sA || a.bgSlot != idA {
		t.Fatalf("switch to B: slot=%d bg=%q bgSlot=%d want %q/%d", a.slot, a.bgID, a.bgSlot, sA, idA)
	}
	a.updateSettings(func(s *settings.Settings) { s.Features.Transcribe.Enhance = false })
	startSaying(a, tr, "transcribe/0", textEditApp, "dictated in b")
	if a.bgID != sA || a.bgSlot != idA || a.sess.Kind != store.KindTranscribe {
		t.Fatalf("T1 disturbed A's background slot: bg=%q bgSlot=%d", a.bgID, a.bgSlot)
	}
	if !a.answer.open || a.answer.conv != convB || a.answer.text != "B1" {
		t.Fatalf("B card changed while T1 recording: %+v", a.answer)
	}
	tap(a, "transcribe/0", textEditApp)
	a.pump("T1 ended", func() bool { return a.sess.State.Ended() })
	if p := a.pasted(); len(p) != 1 || p[0].Text != "dictated in b" || p[0].TargetPID != textEditApp.PID {
		t.Fatalf("pasted %+v", p)
	}

	// A's stream finishes while B is still current: parked into A only.
	close(gate)
	a.pump("A's answer parked into slot A", func() bool { return a.bgID == "" })
	if a.slot != idB || !a.answer.open || a.answer.conv != convB || a.answer.text != "B1" || len(a.answer.turns) != 1 {
		t.Fatalf("A finishing leaked into B: slot=%d answer=%+v", a.slot, a.answer)
	}
	n := a.slotIndex(idA)
	if n < 0 || !a.slots[n].answer.open || a.slots[n].answer.conv != convA || len(a.slots[n].answer.turns) != 3 || a.slots[n].answer.text != "A3 slow answer" {
		t.Fatalf("A slot not parked with 3 turns: %+v", a.slots[n].answer)
	}
	if a.slots[0].title != titleA || a.slots[1].title != titleB {
		t.Fatalf("titles crossed after A background finish: %q/%q want %q/%q", a.slots[0].title, a.slots[1].title, titleA, titleB)
	}
	pumpSavedDoc(t, a)
	saved := readSavedSessions(t, a)
	if saved.Current != idB || slotSaved(t, saved, idA).Card != convA || slotSaved(t, saved, idB).Card != convB {
		t.Fatalf("saved card refs crossed after A background finish: %+v", saved)
	}
	a.switchSession(idA)
	checkText("A3 slow answer", 3, "returning to A after background finish")
	pumpSavedDoc(t, a)
	if saved = readSavedSessions(t, a); saved.Current != idA {
		t.Fatalf("saved current slot after switching to A = %d, want %d", saved.Current, idA)
	}
}

// TestTranscribeSessionsDiskAndRestart guards persistence and History
// isolation that the in-memory coexist table never inspects: the saved
// Under reference, History().List conversation separation (Rewrite's
// two KindRewrite rows vs T1's own Conversation), a real store reopen
// on the same directory restoring two turns and taking a third, and
// KeepHistory=false leaving no sessions document on disk or in memory
// after a dictation. Paste-once of the dictation itself is left to the
// coexist table.
func TestTranscribeSessionsDiskAndRestart(t *testing.T) {
	dir := t.TempDir()
	var conv string
	t.Run("before restart", func(t *testing.T) {
		chat := &fakeChat{text: "first version"}
		a, tr := keptApp(t, dir, "switch=com.apple.TextEdit,"+boxScript(t), chat, "summarize", true)
		a.pump("first answer", func() bool { return a.answer.open && a.answer.text == "first version" })
		a.updateSettings(func(s *settings.Settings) { s.Features.Transcribe.Enhance = false })
		a.recordFollowUp(t, tr, "make it formal")
		a.pump("two turns", func() bool { return len(a.answer.turns) == 2 })
		conv = a.answer.conv

		startSaying(a, tr, "transcribe/0", textEditApp, "dictated externally")
		tap(a, "transcribe/0", textEditApp)
		a.pump("T1 ended", func() bool { return a.sess.State.Ended() })
		pumpSavedDoc(t, a)
		saved := readSavedSessions(t, a)
		ss := slotSaved(t, saved, a.slot)
		if saved.Current != a.slot || ss.Card != conv || ss.Under != a.under.conv || ss.Under == a.sess.ID {
			t.Fatalf("disk card ref wrong: %+v", saved)
		}
		// History: Rewrite conversation holds only Rewrite turns; T1's own row has another Conversation.
		rw, err := a.lib.store.History().List(context.Background(), store.HistoryQuery{Conversation: conv})
		if err != nil {
			t.Fatal(err)
		}
		if len(rw) != 2 {
			t.Fatalf("Rewrite conversation entries = %d (%+v), want 2", len(rw), rw)
		}
		for _, e := range rw {
			if e.Kind != store.KindRewrite || strings.Contains(e.Result, "dictated externally") {
				t.Fatalf("Transcribe text leaked into Rewrite history: %+v", e)
			}
		}
		a.pump("T1 history entry", func() bool {
			es, _ := a.lib.store.History().List(context.Background(), store.HistoryQuery{Kind: store.KindTranscribe})
			return len(es) >= 1
		})
		ts, _ := a.lib.store.History().List(context.Background(), store.HistoryQuery{Kind: store.KindTranscribe})
		foundT1 := false
		for _, e := range ts {
			if e.Result == "dictated externally" {
				foundT1 = true
				if e.Conversation == conv {
					t.Fatalf("Transcribe history shared Rewrite conversation: %+v", e)
				}
			}
		}
		if !foundT1 {
			t.Fatalf("T1 history entry missing: %+v", ts)
		}
	})
	t.Run("after restart", func(t *testing.T) {
		chat := &fakeChat{text: "after reopen"}
		b, btr := keptApp(t, dir, "", chat, "unused", true)
		if len(b.slots) != 1 {
			t.Fatalf("restored slots: %+v", b.slots)
		}
		b.showSession(b.slots[0].id)
		if !b.answer.open || b.answer.conv != conv || len(b.answer.turns) != 2 {
			t.Fatalf("restored card: %+v", b.answer)
		}
		b.updateSettings(func(s *settings.Settings) { s.Features.Transcribe.Enhance = false })
		b.recordFollowUp(t, btr, "one more time")
		b.pump("third turn", func() bool { return len(b.answer.turns) == 3 && b.answer.conv == conv })
	})
	t.Run("keep history off deletes saved sessions", func(t *testing.T) {
		chat := &fakeChat{text: "volatile"}
		a, tr := keptApp(t, t.TempDir(), "switch=com.apple.TextEdit,"+boxScript(t), chat, "summarize", false)
		a.pump("answer", func() bool { return a.answer.open })
		a.updateSettings(func(s *settings.Settings) { s.Features.Transcribe.Enhance = false })
		startSaying(a, tr, "transcribe/0", textEditApp, "volatile dictation")
		tap(a, "transcribe/0", textEditApp)
		a.pump("T1 ended", func() bool { return a.sess.State.Ended() })
		a.pump("sessions document absent", func() bool { return a.sessionsSaved == "" && savedDoc(t, a) == "" })
		if doc := savedDoc(t, a); doc != "" || a.sessionsSaved != "" {
			t.Fatalf("saved sessions kept with history off: %q / %q", doc, a.sessionsSaved)
		}
		if !a.answer.open || len(a.answer.turns) != 1 {
			t.Fatalf("in-memory card lost: %+v", a.answer)
		}
	})
}
