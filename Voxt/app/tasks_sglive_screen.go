package main

// The user's screen, for an SGLive gateway that has none of its own: it asks
// for an action, and Voxt does it. Looks and planned acts are in tasks_sglive_press.go.

import (
	"cmp"
	"context"
	"errors"
	"os"
	"strings"
	"time"
	"unicode/utf16"

	"github.com/sgl-project/sglang-omni/Voxt/internal/deliver"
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
	did    *sgliveDid
	again  int      // the process of did.home, if the app was restarted before Resume; else 0
	said   []string // the user's words that the request is for
	own    bool     // Voxt wrote the words of the request
	looked bool     // a look of the request worked
	app    string   // the app of the newest look; acts on another one are refused

	run     *sgliveRun // the request, for looks and clicks (tasks_sglive_press.go)
	request string
}

// aimSGLive says where item's next words were said.
func (a *app) aimSGLive(item *taskItem, said sgliveScreen) {
	if run, ok := item.run.(*sgliveRun); ok {
		said.a, said.item = a, item
		run.screen = said
	}
}

// home is the app where the request begins: the one that the user spoke in, until
// a look or an act. The task may go on in others. 0: any app.
func (s *sgliveScreen) home() int {
	if s.looked || s.did.acted() {
		return 0
	}
	return cmp.Or(s.again, s.did.home.PID)
}

// spoken is the app where the user said the request, or began the task if they
// wrote it in Voxt.
func (s *sgliveScreen) spoken() proto.App {
	if s.did != nil && s.did.home.PID != 0 {
		return s.did.home
	}
	return s.target
}

// Type types a dictation, at most once for the user's words.
func (s *sgliveScreen) Type(ctx context.Context, text string) sglive.Result {
	if s.own {
		return sglive.Result{Result: sglive.Refused, Message: "These words are not the user's, so Voxt does not type them."}
	}
	s.did.dictates.Store(true)
	result := maybeDone(&s.did.typed, func() sglive.Result { return s.typeOnce(ctx, text) })
	s.a.post(func() {
		if !s.item.snap.State.Busy() {
			s.a.syncTaskPanel() // a stopped card shows Resume by what was typed
		}
	})
	return result
}

func (s *sgliveScreen) typeOnce(ctx context.Context, text string) sglive.Result {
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
		Text: text, Target: s.target, TargetOnly: true, TaskField: s.field, AnyEditable: true, YieldToPrompt: true,
		Self: os.Getpid(), Activate: func(pid int) bool { ok, _ := activateTarget(pid); return ok },
		VerifyMS: deliver.DefaultVerifyMS, Stop: ctx,
	})
	if inserted.Reason == deliver.ReasonSystemPrompt {
		s.run.blocks(reasonSGLivePrompt)
	}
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
	case deliver.ReasonSystemPrompt:
		return sglive.Result{Result: sglive.Failed, Message: "macOS is asking the user something in a system dialog, so Voxt typed nothing."}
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
