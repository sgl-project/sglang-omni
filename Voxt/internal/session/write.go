package session

import (
	"cmp"
	"context"
	"errors"
	"slices"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/deliver"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// draftEvery is how often a streaming answer is published at most.
const draftEvery = 40 * time.Millisecond

// answerSchema is Rewrite's JSON answer.
var answerSchema = func() *llm.Schema {
	s := llm.Object(map[string]*llm.Schema{"title": llm.String(), "content": llm.String()}, "title", "content")
	s.Name = "answer"
	return s
}()

// writeInput is Translate's or Rewrite's request to compose: raw and
// selection as write's.
func (r *run) writeInput(raw, selection string) compose.Input {
	task := compose.Rewrite
	if r.kindNow() == store.KindTranslate {
		task = compose.Translate
	}
	in := SpeechInput(r.settings, r.m.cfg.Locale(), task, r.glossary())
	in.Scene = r.composeScene()
	switch r.kindNow() {
	case store.KindTranslate:
		in.TargetLanguage = r.target
		if r.chosenTarget() == "" { // a language picked for this text stays
			in.BackLanguage = in.MainLanguage
		}
		if selection != "" {
			in.Text, in.Selected, in.Cleanup = selection, true, false
		} else {
			in.Text = raw
		}
	case store.KindRewrite:
		f := r.settings.Features.Rewrite
		// The source is the selection; typed text alone takes its place
		// (its order stays: the source, the typed text, the instruction).
		source, typed := selection, r.typed
		if source == "" {
			source, typed = typed, ""
		}
		in.Task, in.TaskPrompt, in.Cleanup, in.Instruction, in.Text = compose.Rewrite, f.Prompt, f.Cleanup, raw, source
		in.Typed, in.Pictures = typed, len(r.req.Images) > 0
		in.Previous = r.req.Previous
		// Written from an instruction: an answer with a title; a follow-up
		// answers in plain text, as a conversation does (Voxt's).
		in.Answer = source == "" && len(in.Previous) == 0
	}
	return in
}

// rewriteSaid polishes the words said to Rewrite. In the Rewrite card they
// then wait for the user's send (Config.BoxSent); else they are written now.
func (r *run) rewriteSaid(text, sel string) {
	if sent := r.m.cfg.BoxSent; sent != nil && r.boxed() {
		text = strings.TrimSpace(r.req.Said + "\n" + r.polishInstruction(text))
		r.polished = true
		switch {
		case r.cancelled.Load() || r.ctx.Err() != nil:
			r.endCancelled(nil)
			return
		case !sent():
			r.m.end(r, Cancelled, func(s *Snapshot) { s.Held, s.Raw, s.Selection = true, text, sel }, nil)
			return
		}
		r.m.update(r, func(s *Snapshot) { s.Raw = text })
	}
	r.write(text, sel)
}

// write is Translate's and Rewrite's language-model step: raw is what
// was said (Translate's speech, Rewrite's instruction; "" when Translate
// translates a selection), selection the selected text. The answer
// streams into the snapshot's Draft (and into the answer card when it
// will end there); a failure ends the session failed, in the card, to
// try again.
func (r *run) write(raw, selection string) {
	cfg := r.m.cfg
	kind := r.kindNow()
	boxed := r.boxed()
	if kind == store.KindRewrite {
		// The box's own text and pictures are the only inputs a Rewrite
		// sends. The automatic clipboard and window paths return without
		// reading or capturing anything for Rewrite.
		earlier := r.req.Images
		readBox := func(reviewed bool) bool {
			if !boxed || cfg.BoxInput == nil {
				return true
			}
			typed, images, err := cfg.BoxInput(r.ctx)
			if err != nil {
				if r.ctx.Err() != nil {
					r.endCancelled(nil)
					return false
				}
				// The box keeps this error and the recognised instruction
				// for the user's confirmation before another send.
				r.m.update(r, func(s *Snapshot) { s.Spoken, s.Selection = raw, selection })
				r.endWriteFailed(ProblemOf(err), false)
				return false
			}
			// A live box can be cleared; a retry from the card keeps its
			// typed text when the closed box returns nothing. After the
			// review the box was shown, so what it holds is the answer.
			if typed != "" || r.req.Text == nil || reviewed {
				r.typed = typed
			}
			if len(images) > 0 { // after those of the turns before
				r.req.Images = slices.Concat(earlier, images)
			}
			return true
		}
		if !readBox(false) {
			return
		}
		automaticImageSuppressed := false
		if boxed && cfg.BoxAutoSuppressed != nil {
			selectionSuppressed, imageSuppressed := cfg.BoxAutoSuppressed()
			if selectionSuppressed {
				selection = ""
			}
			automaticImageSuppressed = imageSuppressed
			if imageSuppressed {
				r.clip, r.shot = nil, nil
			}
		}
		if boxed && r.req.Text != nil && len(r.req.Images) == 0 && r.clip == nil && !automaticImageSuppressed {
			// A send again keeps the legacy hooks, which return without
			// reading the clipboard or capturing the window for Rewrite.
			r.readClipboardImage()
			r.previewClip()
		}
		if !automaticImageSuppressed {
			r.shootWindow()
			if boxed && r.shot != nil && r.svc.LLM != nil && cfg.BoxReview != nil {
				if jpeg := r.shot(); jpeg != nil {
					r.previewImage("window", jpeg)
					if err := cfg.BoxReview(r.ctx); err != nil {
						r.endCancelled(nil)
						return
					}
					// The user may have typed or pasted while reviewing; the
					// box's pictures then win over the window's.
					if !readBox(true) {
						return
					}
					if len(r.req.Images) > 0 {
						r.previewImage("", nil)
					}
					if cfg.BoxAutoSuppressed != nil {
						selectionSuppressed, imageSuppressed := cfg.BoxAutoSuppressed()
						if selectionSuppressed {
							selection = ""
						}
						if imageSuppressed {
							r.clip, r.shot = nil, nil
						}
					}
				}
			}
		}
	}
	if kind == store.KindRewrite && r.req.Text == nil && !r.polished {
		// A spoken instruction, after the window's review: a user who
		// cancels there has sent nothing. A send again carries the
		// instruction the first run polished.
		raw = r.polishInstruction(raw)
	}
	if kind == store.KindRewrite && raw == "" && r.typed != "" {
		// Nothing said: the typed text is the instruction, in the request,
		// the card's conversation and the history.
		raw, r.typed = r.typed, ""
		r.m.update(r, func(s *Snapshot) { s.Raw = raw })
	}
	if r.svc.LLM == nil {
		r.endWriteFailed(&Problem{Code: ProblemNoLLM, Err: errors.New("no language model is ready")}, false)
		return
	}
	if kind == store.KindTranslate && r.chosenTarget() == "" {
		r.target = compose.TranslateInto(r.target, MainLanguage(r.settings, cfg.Locale()), cmp.Or(selection, raw), TranslateOthers(r.settings)...)
	}
	in := r.writeInput(raw, selection)
	// The feature's card switch: on, the answer waits in the answer card,
	// which inserts it (or replaces the selection) when asked and, for
	// Rewrite, takes follow-ups; off, it goes in at once. A follow-up stays
	// in the card, where its conversation is.
	r.m.mu.Lock()
	o := finishOpts{replace: selection != "" || r.overSelection, over: cmp.Or(selection, r.over)}
	// A terminal's editable prompt is separate from the selected output.
	// Keep the card copy-only even after a Switch or a retry.
	if kind == store.KindTranslate && (r.terminalOutput || r.req.Text != nil && r.req.Text.ReadOnly) {
		o.replace, o.readOnly, o.card = false, true, deliver.ReasonCard
	}
	r.m.mu.Unlock()
	if o.replace {
		o.overAt = r.startRange()
	}
	if r.settings.Features.ShowsCard(string(kind)) {
		o.card = deliver.ReasonCard
	}
	if r.req.Card {
		o.card = deliver.ReasonCard
	}
	if len(r.req.Previous) > 0 {
		o.card = deliver.ReasonCard
	}
	// Translate's speech can go in as said, when the model is skipped or
	// too slow (#3821); Rewrite's is an instruction, a selection is
	// already there.
	keepSpeech := kind == store.KindTranslate && selection == "" && raw != ""
	r.m.update(r, func(s *Snapshot) {
		s.State, s.Selection, s.Card, s.CanSkip, s.Spoken = Composing, selection, o.card != "" && !r.req.Try, keepSpeech, raw
		s.Typed = r.typed
		if kind == store.KindTranslate {
			s.TargetLanguage = r.target
			s.ReadOnly = o.readOnly
		}
	})

	// Can it replace the selection? If not, the answer streams into the
	// card at once, as one to insert. A translation that can replace it
	// waits in the card for Replace (confirmReplace). Other answers go
	// where the user is typing when they are ready (finish): the user may
	// still switch apps meanwhile. The card's Replace checks again when
	// it is pressed.
	// A voice session checks with the card on too: a selection that takes
	// no text makes Copy the card's main action. A run again from the card
	// keeps what its first run found (VoxtNew is in front then).
	if o.replace && !r.req.Try && (o.card == "" || r.req.Text == nil) {
		ctx, cancel := context.WithTimeout(r.ctx, cfg.DeliverTime)
		res := deliver.Check(ctx, cfg.Text, deliver.Request{Text: "-", Target: r.req.Target, Self: cfg.Self, Replace: true})
		cancel()
		switch {
		case res.Reason == deliver.ReasonNone || r.ctx.Err() != nil:
		case res.Reason == deliver.ReasonNotEditable:
			o.replace, o.readOnly = false, true
			if o.card == "" {
				o.card = res.Reason
				r.m.update(r, func(s *Snapshot) { s.Card, s.Delivery = true, res.Reason })
			}
		case o.card == "":
			r.logf("info", "the answer goes to the card: %s", res.Reason)
			o.card, o.replace = res.Reason, false
			r.m.update(r, func(s *Snapshot) { s.Card, s.Delivery = true, res.Reason })
		}
		r.confirmReplace(&o)
		if o.card == deliver.ReasonReplace {
			r.m.update(r, func(s *Snapshot) { s.Card, s.Delivery = true, deliver.ReasonReplace })
		}
	}

	source := in.Text
	if kind == store.KindRewrite {
		source = selection
	}
	llmStart := r.now()
	var res compose.Answer
	var profile string
	var truncated bool
	var err error
	for first := true; first || r.askAgain(); first = false {
		in.Strict = false
		res, profile, truncated, err = r.askOrFallback(in)
		if err == nil && kind == store.KindTranslate && compose.Untranslated(source, res.Content, in.TargetLanguage) && r.ctx.Err() == nil && !r.stopped.Load() {
			r.logf("warning", "the translation looks untranslated: asking again, strictly")
			r.m.update(r, func(s *Snapshot) { s.Retried, s.Draft = true, "" })
			in.Strict = true
			if again, p, cut, err2 := r.ask(in); err2 == nil {
				res, profile, truncated = again, p, cut
			} else if r.ctx.Err() == nil && !r.rethink.Load() {
				r.logf("warning", "the strict retry failed, keeping the first answer: %v", err2)
			}
		}
	}
	llmTime := r.now().Sub(llmStart)
	if r.cancelled.Load() {
		r.endCancelled(nil)
		return
	}
	r.m.update(r, func(s *Snapshot) { s.Profile, s.Timings.LLM = profile, llmTime })
	switch {
	case r.skipped.Load():
		r.logf("info", "the language model was skipped after %v: the speech goes on as recognised", llmTime.Round(time.Millisecond))
		r.finish(Done, nil, raw, o)
		return
	case err != nil && r.stopped.Load():
		// The user stopped it: the card keeps the answer so far, nothing
		// goes over the selection or in unseen.
		s := r.m.snapshot(r)
		r.logf("info", "the answer was stopped after %v: the card keeps %s", llmTime.Round(time.Millisecond), r.logText(s.Draft))
		o.card = deliver.ReasonCard
		r.finish(Done, nil, s.Draft, o)
		return
	case err != nil && keepSpeech && TimedOut(err):
		r.logf("warning", "language model %s (model %s) did not answer in %v, the speech goes on as recognised: %v", r.svc.LLMInfo.ID, r.svc.LLMInfo.Model, llmTime.Round(time.Millisecond), err)
		r.finish(Done, &Problem{Code: ProblemLLM, Err: err, Degraded: true}, raw, o)
		return
	}
	if err != nil {
		r.logf("warning", "language model %s (model %s) failed after %v: %v", r.svc.LLMInfo.ID, r.svc.LLMInfo.Model, llmTime.Round(time.Millisecond), err)
		r.endWriteFailed(&Problem{Code: ProblemLLM, Err: err}, true)
		return
	}
	if kind == store.KindTranslate && compose.Untranslated(source, res.Content, in.TargetLanguage) && compose.LanguageMismatch(source, in.TargetLanguage) {
		r.logf("warning", "the translation still looks untranslated after the strict retry")
		r.endWriteFailed(&Problem{Code: ProblemLLM, Err: ErrNotTranslated}, true)
		return
	}
	r.logf("info", "wrote %s in %v", r.logText(res.Content), llmTime.Round(time.Millisecond))
	if res.Content == "" {
		if kind == store.KindTranslate && selection == "" {
			r.finish(Done, &Problem{Code: ProblemNoWords}, "", finishOpts{})
			return
		}
		r.endWriteFailed(&Problem{Code: ProblemEmpty, Err: errors.New("the language model returned an empty answer")}, true)
		return
	}
	r.m.update(r, func(s *Snapshot) { s.Title, s.Draft = res.Title, res.Content })
	var problem *Problem
	if truncated {
		// Part of an answer must not go over the selection, nor in
		// unseen: the card shows it, and says so.
		r.logf("warning", "the answer stopped at the language model's length limit: it goes to the card")
		problem = &Problem{Code: ProblemTruncated, Err: errors.New("the answer stopped at the language model's length limit"), Degraded: true}
		o.card = deliver.ReasonCard
		r.m.update(r, func(s *Snapshot) { s.Card = !r.req.Try })
	}
	r.finish(Done, problem, res.Content, o)
}

// askOrFallback asks the language model and, when it fails, each
// fallback model in turn; the one asked last is the session's model:
// later requests, the snapshot and the history entry use it.
func (r *run) askOrFallback(in compose.Input) (compose.Answer, string, bool, error) {
	res, profile, truncated, err := r.ask(in)
	for r.useFallback(err) && r.swapFallback(err) {
		res, profile, truncated, err = r.ask(in)
	}
	return res, profile, truncated, err
}

// useFallback says a failed request may go to the fallback model: there
// is one, the session goes on (not cancelled, skipped, stopped or
// asked to rethink), and the failure is not the user's to manage — a
// used-up plan is, so moving to another paid service without asking
// would spend it unseen.
func (r *run) useFallback(err error) bool {
	if err == nil || r.ctx.Err() != nil || r.skipped.Load() || r.stopped.Load() || r.rethink.Load() || llm.Code(err) == llm.CodeUsageLimit {
		return false
	}
	r.openNextFallback()
	r.m.mu.Lock()
	canFallback := r.cleanupDecisionOpenLocked() && r.svc.Fallback != nil
	r.m.mu.Unlock()
	return canFallback
}

// swapFallback makes the fallback the session's model: later requests,
// the snapshot and the history entry use it. The answer starts over, as
// when asked again: nothing of the failed model's draft or title stays.
func (r *run) swapFallback(err error) bool {
	var failed, fallback Model
	swapped := r.m.updateIf(r, func(s *Snapshot) bool {
		if r.cancelled.Load() || r.ctx.Err() != nil || r.skipped.Load() || r.stopped.Load() || r.rethink.Load() || !r.cleanupDecisionOpenLocked() || r.svc.Fallback == nil {
			return false
		}
		failed, fallback = r.svc.LLMInfo, r.svc.FallbackInfo
		r.svc.LLM, r.svc.LLMInfo, r.svc.Fallback = r.svc.Fallback, fallback, nil
		if r.kindNow() == store.KindTranscribe {
			r.cleanupAttempt++
		}
		s.LLM, s.Draft, s.Title = fallback, "", ""
		return true
	})
	if swapped {
		r.logf("warning", "language model %s (model %s) failed: %s: asking the fallback %s (model %s)", failed.ID, failed.Model, r.logError(err), fallback.ID, fallback.Model)
	}
	return swapped
}

// openNextFallback opens the next model on the list when there is no
// fallback to swap in: only once a model failed, since opening one may
// start a model server. It runs outside the lock.
func (r *run) openNextFallback() {
	r.m.mu.Lock()
	next := r.svc.NextFallback
	if r.svc.Fallback != nil {
		next = nil
	}
	r.m.mu.Unlock()
	if next == nil {
		return
	}
	llm, info := next(r.ctx) // cancelling the session stops the open
	r.m.mu.Lock()
	defer r.m.mu.Unlock()
	if llm == nil {
		r.svc.NextFallback = nil // the list is used up
	} else if r.svc.Fallback == nil {
		r.svc.Fallback, r.svc.FallbackInfo = llm, info
	}
}

// ask sends one request and streams its answer into the snapshot. It
// returns the answer (Content only, but for a JSON answer), the
// composition's profile, and whether the model stopped at its length
// limit (llm.FinishLength).
func (r *run) ask(in compose.Input) (compose.Answer, string, bool, error) {
	cfg := r.m.cfg
	out, err := compose.Build(in)
	if err != nil {
		return compose.Answer{}, "", false, err
	}
	msgs := make([]llm.Message, 0, len(out.History)+2)
	for _, m := range out.Messages() {
		msgs = append(msgs, llm.Message{Role: llm.Role(m.Role), Content: m.Content})
	}
	skill := llm.SkillTranslateText
	if in.Task == compose.Rewrite {
		skill = llm.SkillRewrite
	}
	var buf strings.Builder
	answerInputs := []string{in.Text + "\n" + in.Typed + "\n" + in.Instruction}
	for _, turn := range in.Previous {
		answerInputs = append(answerInputs, turn.Instruction+"\n"+turn.Selection+"\n"+turn.Typed+"\n"+turn.Answer.Title+"\n"+turn.Answer.Content)
	}
	quoteSource := cmp.Or(in.Text, in.Instruction)
	var last time.Time
	publish := func(force bool) {
		now := time.Now()
		if !force && now.Sub(last) < draftEvery {
			return
		}
		last = now
		var a compose.Answer
		if in.Answer {
			a = compose.PartialAnswer(buf.String(), answerInputs...)
		} else if in.Task == compose.Rewrite {
			a.Content = compose.CleanRewrite(buf.String(), answerInputs, true, quoteSource)
		} else {
			a.Content = compose.PartialCleanWithInputs(buf.String(), answerInputs, quoteSource)
		}
		r.m.update(r, func(s *Snapshot) { s.Draft, s.Title = a.Content, a.Title })
	}
	req := llm.Request{
		Messages: msgs, Skill: skill, Thinking: r.thinking(),
		OnDelta: func(d string) {
			buf.WriteString(d)
			publish(false)
		},
	}
	if in.Answer {
		req.Format, req.Schema = llm.FormatJSON, answerSchema
	}
	chars := utf8.RuneCountInString(in.Text + in.Typed + in.Instruction)
	req.InputChars = chars          // this turn's: a follow-up's earlier turns do not make it long
	for _, t := range in.Previous { // note (luojiaxuan): a follow-up sends the earlier turns again, read before the first token
		chars += utf8.RuneCountInString(t.Instruction + t.Selection + t.Typed + t.Answer.Title + t.Answer.Content)
	}
	req = cfg.llmDeadlines(req, chars, r.llmFloor(cfg.WriteTimeout))
	req.Timeout += min(picturesTime(r.req.Images), settings.NoLimit-req.Timeout)
	resp, err := r.llmChat(req)
	if buf.Len() > 0 {
		publish(true) // all of it: a stopped answer keeps the words since the last publish too
	}
	if err != nil {
		return compose.Answer{}, out.Profile(), false, err
	}
	truncated := resp.FinishReason == llm.FinishLength
	if in.Answer {
		if a, ok := compose.ParseAnswer(resp.Text, answerInputs...); ok {
			return a, out.Profile(), truncated, nil
		}
		r.logf("warning", "the answer is not the JSON asked for: taking it as text")
		return compose.Answer{Content: compose.CleanRewrite(strings.TrimSpace(strings.Trim(strings.TrimSpace(resp.Text), "`")), answerInputs, false, quoteSource)}, out.Profile(), truncated, nil
	}
	if in.Task == compose.Rewrite {
		return compose.Answer{Content: compose.CleanRewrite(resp.Text, answerInputs, false, quoteSource)}, out.Profile(), truncated, nil
	}
	return compose.Answer{Content: compose.CleanWithInputs(resp.Text, answerInputs, quoteSource)}, out.Profile(), truncated, nil
}

// endWriteFailed ends a Translate or Rewrite session failed. With card,
// the answer card shows the error and offers to try again (not for a
// try); the entry is kept whatever the recording's length: it holds the
// text.
func (r *run) endWriteFailed(p *Problem, card bool) {
	r.cancel()
	r.logf("warning", "failed: %s: %v", p.Code, p.Err)
	total := r.now().Sub(r.m.snapshot(r).StartedAt)
	r.m.end(r, Failed, func(s *Snapshot) {
		s.Problem, s.Timings.Total = p, total
		s.Card = card && !r.req.Try
		s.Draft = ""
	}, func(s Snapshot) { r.keep(s, store.StatusFailed) })
}
