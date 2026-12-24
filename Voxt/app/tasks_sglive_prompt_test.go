package main

import (
	"slices"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/helpertest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive/sglivetest"
)

const systemAsks = "macOS is asking the user something in a system dialog, which only the user may answer"

// While macOS asks for a permission, a password or the keychain, Voxt sends no
// picture and clicks nothing, and the card says why.
func TestSGLiveLeavesSystemDialogsToTheUser(t *testing.T) {
	refused := func(call string) []string {
		return []string{`> {"type":"call_result","call_id":"` + call + `","output":{"error":"` + systemAsks + `"}}`,
			`< {"request": "r1", "type": "error", "code": "screen", "message": "` + systemAsks + `"}`, `< {"type": "ended", "request": "r1"}`}
	}
	afterALook := slices.Concat(lookAndCall(t, 2), []string{
		`> {"type":"call_result","call_id":"c2","output":{"result":"view_changed","message":"` + systemAsks + `"}}`,
		`< {"request": "r1", "type": "call", "call_id": "c3", "name": "look", "arguments": {}}`,
	}, refused("c3"))
	// The click went out, so it is done; the next look ends the task.
	afterAClick := slices.Concat(lookAndCall(t, 2), []string{
		`> {"type":"call_result","call_id":"c2","output":{"result":"done"}}`,
		`< {"request": "r1", "type": "call", "call_id": "c3", "name": "look", "arguments": {}}`,
	}, refused("c3"))
	for name, tc := range map[string]struct {
		looks string // the dialog comes after so many, or after the act
		lines []string
	}{
		"before the first look": {"0", append(lookAndCall(t, 2)[:5], refused("c1")...)},
		"before the click":      {"1", afterALook},
		"after the click":       {"act", afterAClick},
	} {
		t.Run(name, func(t *testing.T) {
			a, item := speakToSGLive(t, sglivetest.Serve(t, tc.lines), sendThe, helpertest.Opt("system-prompt", tc.looks))
			a.pump("the end", func() bool { return !item.snap.State.Busy() })
			saysTheSystemAsks(t, a, item)
		})
	}
}

// A dictation is not typed either, whether the dialog has the keyboard or not.
func TestSGLiveTypesNothingBesideASystemDialog(t *testing.T) {
	for name, option := range map[string]string{
		"it has the keyboard": helpertest.Opt("focus", "system-prompt"),
		"it only shows":       helpertest.Opt("system-prompt", "0"),
	} {
		t.Run(name, func(t *testing.T) {
			lines := slices.Concat(calls(t), []string{
				`> {"type":"call_result","call_id":"c1","output":{"result":"failed","message":"macOS is asking the user something in a system dialog, so Voxt typed nothing."}}`,
				`< {"request": "r1", "type": "error", "code": "screen", "message": "` + systemAsks + `"}`, `< {"type": "ended", "request": "r1"}`})
			a, item := speakToSGLive(t, sglivetest.Serve(t, lines), dictateHere, option)
			a.pump("the end", func() bool { return !item.snap.State.Busy() })
			if got := pastes(t, a); len(got) != 0 {
				t.Errorf("pasted %+v", got)
			}
			saysTheSystemAsks(t, a, item)
		})
	}
}

func saysTheSystemAsks(t *testing.T, a *sessionApp, item *taskItem) {
	t.Helper()
	if item.snap.State != harness.Failed || item.snap.Reason != reasonSGLivePrompt {
		t.Fatalf("state %s, reason %s, %v", item.snap.State, item.snap.Reason, item.snap.Err)
	}
	i18n.SetLocale("zh-Hans")
	defer i18n.SetLocale("en")
	if problem := sgliveCard(a, item).Problem; problem == nil || problem.Text != "macOS 正用系统弹窗向你询问，这类弹窗只能由你自己处理，所以 SGLive 停下了。请先处理弹窗，再重试。" {
		t.Errorf("the card says %+v", problem)
	}
}

// The reason goes away with the dialog.
func TestSGLiveForgetsAnAnsweredDialog(t *testing.T) {
	r := sgliveRunning("a")
	r.blocks(reasonSGLivePrompt)
	r.blocks("")
	r.link.take(nil, sglive.Event{Request: "a", Type: "error", Code: "screen", Message: "Something else"})
	r.link.take(nil, sglive.Event{Request: "a", Type: "ended"})
	if got := r.Snapshot().Reason; got != reasonSGLiveScreen {
		t.Errorf("reason %s", got)
	}
}
