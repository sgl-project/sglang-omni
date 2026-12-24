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
// from the start with system-prompt=0, and with system-prompt=act once an act
// was done. It needs mu.
func (f *fake) asks(looks int) bool {
	if f.opts["system-prompt"] == "act" {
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
	target          string // the one that screen.act may press
	job             string // the act that hangs (screen-act=hang)
	done            bool   // an act was done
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
		switch {
		case p.View != fmt.Sprintf("view-%d", f.looks):
			f.result(m.ID, proto.ScreenTargetResult{Result: proto.ScreenViewChanged, Message: "Another window is in front, or the window moved"})
		case p.Action != proto.ScreenClick:
			f.fail(m.ID, proto.CodeBadRequest, "Unknown action")
		case p.Control < 1 || p.Control > len(screenControls):
			f.fail(m.ID, proto.CodeBadRequest, "No such control in this view")
		default:
			s.targets++
			s.target = fmt.Sprintf("target-%d", s.targets)
			found := proto.ScreenTargetResult{Target: s.target, Labels: []string{screenControls[p.Control-1].Name}}
			if page := f.opts["screen-page"]; page != "" {
				start := proto.ScreenPressed{Control: proto.ScreenButton, Name: "Start", Pages: []string{page}}
				if f.opts["screen-icon"] != "" {
					start.Name = ""
				}
				found.Presses = []proto.ScreenPressed{start}
			}
			f.result(m.ID, found)
		}
	case proto.MethodScreenAct:
		f.screenAct(m)
	}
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
		f.result(m.ID, proto.ScreenActResult{Result: proto.ScreenViewChanged, Message: systemAsks})
	case s.input:
		f.result(m.ID, proto.ScreenActResult{Result: proto.ScreenRefused, Reason: proto.ScreenUserInput})
	case !known:
		f.result(m.ID, proto.ScreenActResult{Result: proto.ScreenViewChanged, Message: "Another window is in front, or the window moved"})
	case f.opts["screen-act"] == "hang":
		s.job = m.ID
	case f.opts["screen-act"] == proto.ScreenSeen:
		s.done = true
		f.result(m.ID, proto.ScreenActResult{Result: proto.ScreenDone, Via: "ax", Change: proto.ScreenSeen, Checked: "control"})
	case f.opts["screen-act"] == proto.ScreenNone:
		s.done = true
		f.result(m.ID, proto.ScreenActResult{Result: proto.ScreenDone, Via: "ax", Change: proto.ScreenNone})
	default:
		s.done = true
		f.result(m.ID, proto.ScreenActResult{Result: proto.ScreenDone, Via: "ax"})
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
