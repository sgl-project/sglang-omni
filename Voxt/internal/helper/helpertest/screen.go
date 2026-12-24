package helpertest

import (
	"fmt"
	"strconv"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

// screenLook answers screen.look with the app in front and a window of
// three controls. Each look has a view id of its own.
func (f *fake) screenLook(m proto.Message) {
	f.mu.Lock()
	trusted, allowed := f.trusted, f.screen
	f.looks++
	look, asks := f.looks, f.asks(f.looks-1)
	f.press.target = "" // a new look drops it
	f.mu.Unlock()
	if !trusted {
		f.failData(m.ID, proto.CodePermissionDenied, map[string]string{"permission": proto.PermissionAccessibility}, "Voxt may not use Accessibility")
		return
	}
	if !allowed {
		f.failData(m.ID, proto.CodePermissionDenied, map[string]string{"permission": proto.PermissionScreenRecording}, "Voxt may not record the screen")
		return
	}
	var p proto.ScreenLookParams
	m.DecodeParams(&p)
	app := f.front()
	if asks {
		f.failData(m.ID, proto.CodeInternal, map[string]string{"reason": proto.ScreenSystemPrompt}, systemAsks)
		return
	}
	if p.Front != 0 && p.Front != app.PID {
		f.failData(m.ID, proto.CodeInternal, map[string]string{"reason": proto.ScreenAnotherApp}, "Another app is in front than the one the user spoke in")
		return
	}
	f.result(m.ID, proto.ScreenLookResult{
		View: fmt.Sprintf("view-%d", look), Window: fmt.Sprintf("window-%d", app.PID), App: app.Name, Title: "Form",
		Size: [2]float64{1440, 900}, ImageSize: [2]int{1280, 800},
		Controls: screenControls,
		JPEG:     Shot(app.PID),
	})
}

const systemAsks = "macOS is asking the user something in a system dialog, which only the user may answer"

// asks reports whether macOS shows a dialog of its own after so many looks:
// from the start with system-prompt=0, with system-prompt=target once a target
// was found, and with system-prompt=act once an act was done. With
// system-prompt=during it comes in the middle of an act. It needs mu.
func (f *fake) asks(looks int) bool {
	switch f.opts["system-prompt"] {
	case "target":
		return f.press.targets > 0
	case "act":
		return f.press.done
	}
	after, err := strconv.Atoi(f.opts["system-prompt"])
	return err == nil && looks >= after
}

var screenControls = []proto.ScreenControl{
	{Role: "field", Name: "Note", Rect: [4]float64{100, 100, 500, 130}},
	{Role: "checkbox", Name: "Remember", State: "unchecked", Rect: [4]float64{100, 150, 120, 170}},
	{Role: "button", Name: "Send", Rect: [4]float64{100, 200, 180, 230}},
}

// fakePress is what the fake keeps for a press, under fake.mu.
type fakePress struct {
	watching, input bool
	targets         int
	target          string                   // the one that screen.act may press
	act             proto.ScreenTargetParams // what target is for
	job             string                   // the act that hangs (screen-act=hang)
	done            bool                     // an act was done
}

// screenPress answers screen.watch, screen.target and screen.act. As in the
// helper, only the newest view and target count, a target works once, and
// nothing is pressed without a watch or after the user's input.
func (f *fake) screenPress(m proto.Message) {
	f.mu.Lock()
	defer f.mu.Unlock()
	s := &f.press
	switch m.Method {
	case proto.MethodScreenWatch:
		var p proto.ScreenWatchParams
		m.DecodeParams(&p)
		s.watching, s.input = p.On, false
		f.result(m.ID, nil)
	case proto.MethodScreenTarget:
		var p proto.ScreenTargetParams
		m.DecodeParams(&p)
		s.target = ""
		found, wrong := f.screenTarget(p)
		if wrong != "" {
			f.fail(m.ID, proto.CodeBadRequest, "%s", wrong)
			return
		}
		if found.Result == "" {
			s.targets++
			s.target, s.act = fmt.Sprintf("target-%d", s.targets), p
			found.Target = s.target
		}
		f.result(m.ID, found)
	case proto.MethodScreenAct:
		f.screenAct(m)
	}
}

// screenTarget answers screen.target but for the target. The focus is in the
// field Note, and Send is the window's default button.
func (f *fake) screenTarget(p proto.ScreenTargetParams) (found proto.ScreenTargetResult, wrong string) {
	front := f.moved
	if front == nil {
		app := f.first()
		front = &app
	}
	if p.Action != proto.ScreenOpenApp && f.asks(f.looks) {
		return proto.ScreenTargetResult{Result: proto.ScreenViewChanged, Reason: proto.ScreenSystemPrompt, Message: systemAsks}, ""
	}
	spoken := p.View == "" && (p.Action == proto.ScreenKey || p.Action == proto.ScreenOpenApp)
	if !spoken && p.View != fmt.Sprintf("view-%d", f.looks) {
		return proto.ScreenTargetResult{Result: proto.ScreenViewChanged, Message: "Another window is in front, or the window moved"}, ""
	}
	switch p.Action {
	case proto.ScreenType:
		if p.Text == "" {
			return found, "type needs a text"
		}
	case proto.ScreenKey:
		if p.MS < 0 || p.MS > 3000 {
			return found, "ms must be 1 to 3000"
		}
		if spoken && p.Front == 0 {
			return found, "A key without a view needs front"
		}
		if spoken && p.Front != front.PID {
			return proto.ScreenTargetResult{Result: proto.ScreenViewChanged, Reason: proto.ScreenAnotherApp, Message: "Another app is in front than the one the user spoke in"}, ""
		}
		if found.Editable = true; p.Key == "Enter" || p.Key == "Space" {
			found.Labels = []string{"Note", "Send"}
		}
	case proto.ScreenOpenApp:
		for _, app := range Apps {
			if app.Name == p.Name {
				return found, ""
			}
		}
		return proto.ScreenTargetResult{Result: proto.ScreenFailed, Message: "There is no app of that name"}, ""
	case proto.ScreenClick:
		if p.Control < 1 || p.Control > len(screenControls) {
			return found, "No such control in this view"
		}
		found.Labels = []string{screenControls[p.Control-1].Name}
		if page := f.opts["screen-page"]; page != "" {
			start := proto.ScreenPressed{Control: proto.ScreenButton, Name: "Start", Pages: []string{page}}
			if f.opts["screen-icon"] != "" {
				start.Name = ""
			}
			found.Presses = []proto.ScreenPressed{start}
		}
	default:
		return found, "Unknown action"
	}
	return found, ""
}

// screenDone is what an act that works comes to. change is what the comparison
// shows, empty if nobody could compare: typed text is read back instead, and an
// app that opened is only waited for.
func screenDone(p proto.ScreenTargetParams, change string) proto.ScreenActResult {
	done := proto.ScreenActResult{Result: proto.ScreenDone, Via: "ax", Change: change}
	switch {
	case p.Action == proto.ScreenOpenApp:
		return proto.ScreenActResult{Result: proto.ScreenDone, Via: "app"}
	case p.Action == proto.ScreenType:
		return proto.ScreenActResult{Result: proto.ScreenDone, Via: "key", Change: proto.ScreenSeen, Checked: "value"}
	case p.Action == proto.ScreenKey:
		done.Via = "key"
	}
	if change == proto.ScreenSeen {
		done.Checked = "control"
	}
	return done
}

// screenAct runs under fake.mu.
func (f *fake) screenAct(m proto.Message) {
	var p proto.ScreenActParams
	m.DecodeParams(&p)
	s := &f.press
	if !s.watching {
		f.fail(m.ID, proto.CodeBadRequest, "screen.act needs screen.watch on")
		return
	}
	if s.job != "" {
		f.fail(m.ID, proto.CodeBusy, "Another screen.act runs already")
		return
	}
	known := p.Target != "" && p.Target == s.target
	s.target = ""
	if known && f.opts["screen-act"] == proto.ScreenUserInput && !s.input {
		s.input = true
		f.notify(proto.MethodScreenUserInput, proto.Empty{})
	}
	switch {
	case f.asks(f.looks):
		f.result(m.ID, proto.ScreenActResult{Result: proto.ScreenViewChanged, Reason: proto.ScreenSystemPrompt, Message: systemAsks})
	case s.input:
		f.result(m.ID, proto.ScreenActResult{Result: proto.ScreenRefused, Reason: proto.ScreenUserInput})
	case !known:
		f.result(m.ID, proto.ScreenActResult{Result: proto.ScreenViewChanged, Message: "Another window is in front, or the window moved"})
	case f.opts["system-prompt"] == "during":
		done := screenDone(s.act, "")
		f.result(m.ID, proto.ScreenActResult{Result: proto.ScreenUnsure, Reason: proto.ScreenSystemPrompt, Message: systemAsks, Via: done.Via})
	case f.opts["screen-act"] == "hang":
		s.job = m.ID
	case f.opts["screen-act"] == proto.ScreenSeen, f.opts["screen-act"] == proto.ScreenNone:
		s.done = true
		f.result(m.ID, screenDone(s.act, f.opts["screen-act"]))
	default:
		s.done = true
		f.result(m.ID, screenDone(s.act, ""))
	}
}

// cancelAct ends the act that hangs; false when job is not it.
func (f *fake) cancelAct(job string) bool {
	f.mu.Lock()
	defer f.mu.Unlock()
	if job == "" || job != f.press.job {
		return false
	}
	f.press.job = ""
	f.result(job, proto.ScreenActResult{Result: proto.ScreenRefused, Reason: proto.ScreenCancelled})
	return true
}
