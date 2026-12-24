package main

// The user's screen, for an SGLive gateway that has none of its own: it asks
// for an action, and Voxt does it. Looks and clicks are in tasks_sglive_press.go.

import (
	"context"
	"errors"
	"os"
	"strings"
	"time"
	"unicode/utf16"

	"github.com/sgl-project/sglang-omni/Voxt/internal/deliver"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive"
)

// sgliveTypeWait bounds one insert with its checks.
const sgliveTypeWait = 5 * time.Second

// sgliveScreen is where the user was when they made a request: a sglive.Screen.
type sgliveScreen struct {
	a      *app
	item   *taskItem
	target proto.App
	field  string

	run     *sgliveRun // the request, for looks and clicks (tasks_sglive_press.go)
	request string
}

// aimSGLive says where item's next words were said.
func (a *app) aimSGLive(item *taskItem, target proto.App, field string) {
	if run, ok := item.run.(*sgliveRun); ok {
		run.screen = sgliveScreen{a: a, item: item, target: target, field: field}
	}
}

// Only an unused local dictation field can accept a retry. Type clears
// the field on both a confirmed paste and an uncertain one.
func (a *app) retryDictation(item *taskItem) bool {
	return item.sglive && item.field != "" && item.snap.State == harness.Failed && a.sgliveTypes != nil && a.sgliveTypes()
}

// sgliveNoRepeat reports whether item's words must not go out again by themselves:
// Voxt can only type them, and has no field for that, or may have typed them.
func (a *app) sgliveNoRepeat(item *taskItem) bool {
	return item.sglive && item.field == "" && a.sgliveTypes != nil && a.sgliveTypes()
}

func (s *sgliveScreen) Type(ctx context.Context, text string) sglive.Result {
	released, used := make(chan struct{}), false
	s.a.post(func() {
		defer close(released)
		// An act that was stopped can have pasted there since the words were sent.
		used = s.item.field != s.field
		if ctx.Err() == nil && !used { // rule 4
			s.a.panel.keyed = false
			s.a.syncTaskPanel()
		}
	})
	select {
	case <-released:
	case <-ctx.Done():
		return sglive.Result{Result: sglive.Refused}
	}
	if used {
		return sglive.Result{Result: sglive.Refused, Message: "Voxt already typed into this field."}
	}
	// A stop ends the insert before the paste. A paste that went out is checked.
	insert, done := context.WithTimeout(context.WithoutCancel(ctx), sgliveTypeWait)
	defer done()
	io := s.a.textIO()
	inserted := deliver.Insert(insert, io, deliver.Request{
		Text: text, Target: s.target, TargetOnly: true, TaskField: s.field, AnyEditable: true,
		Self: os.Getpid(), Activate: func(pid int) bool { ok, _ := activateTarget(pid); return ok },
		VerifyMS: deliver.DefaultVerifyMS, Stop: ctx,
	})
	result := typed(insert, io, text, inserted)
	if result.Result == sglive.Done || result.Result == sglive.Unsure {
		s.a.post(func() {
			if s.item.field == s.field {
				s.item.field = "" // The paste consumed the original selection.
			}
		})
	}
	return result
}

// typed says what an insert came to. After a paste, only text that reads back the
// same counts as done.
func typed(ctx context.Context, io familyText, text string, inserted deliver.Result) sglive.Result {
	switch inserted.Reason {
	case deliver.ReasonNone:
	case deliver.ReasonNotFront:
		return sglive.Result{Result: sglive.ViewChanged, Message: "The user's text field or its selection changed."}
	case deliver.ReasonNoTarget:
		return sglive.Result{Result: sglive.Refused, Message: "The user was not in a text field."}
	case deliver.ReasonNotEditable:
		return sglive.Result{Result: sglive.Refused, Message: "The focused element takes no text."}
	case deliver.ReasonSecure:
		return sglive.Result{Result: sglive.Refused, Message: "Voxt does not type into a password field."}
	case deliver.ReasonNoAccess:
		return sglive.Result{Result: sglive.Refused, Message: "Voxt has no Accessibility permission."}
	case deliver.ReasonFailed:
		if inserted.To.PID == 0 || errors.Is(inserted.Err, context.Canceled) {
			return sglive.Result{Result: sglive.Failed, Message: "Voxt could not reach the text field."}
		}
		return sglive.Result{Result: sglive.Unsure, Message: "Voxt lost track of the paste. The text may be in the field."}
	default:
		return sglive.Result{Result: sglive.Unsure, Message: "The field did not show the text. It may still take it."}
	}
	if inserted.Paste.Check != proto.CheckInserted {
		return sglive.Result{Result: sglive.Unsure, Message: "The app does not tell whether the text went in."}
	}
	unread := sglive.Result{Result: sglive.Unsure, Message: "The field changed, but Voxt could not read the text back."}
	landing, _ := inserted.Landing()
	length := len(utf16.Encode([]rune(text)))
	if landing.At < 0 || length > proto.MaxRead {
		return unread
	}
	read, err := io.Read(ctx, proto.ReadParams{PID: inserted.To.PID, Range: proto.TextRange{Location: landing.At, Length: length}})
	if err != nil || read.Error != "" {
		return unread
	}
	if !strings.Contains(read.Text, text) { // the range can be wider
		return sglive.Result{Result: sglive.Unsure, Message: "The field holds other text than what was typed."}
	}
	return sglive.Result{Result: sglive.Done, Change: "seen", Checked: "value"}
}
