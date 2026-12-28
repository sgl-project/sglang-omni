package main

import (
	"strings"
	"testing"

	"github.com/egoist/mygo/ui"
)

func TestTaskBrowserPreflight(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	t.Setenv("HOME", t.TempDir())
	for _, tc := range []struct {
		enabled, ext bool
		words, hint  string
	}{
		{false, false, "Use Firefox to check Gmail", "Turn on"},
		{true, false, "Check my Chrome tabs", "Isolated Chrome"},
		{true, true, "Read my Chrome tabs", "bridge unavailable"},
		{true, true, "用 Chrome 打开我的订单", "bridge unavailable"},
		{true, true, "Use Chrome to click Archive", "bridge unavailable"},

		{true, true, "Open https://example.org/ and click Next", "bridge unavailable"},
		{true, true, "打开 https://example.org/?q=x", "only read"},
	} {
		a.prefs.Features.TaskComputer, a.prefs.Features.TaskExtension = tc.enabled, tc.ext
		a.tasksUI.draft = tc.words
		a.sendTask()
		frames(tt)
		if len(*runs) != 0 || a.tasksUI.draft != tc.words || a.tasks.problem == nil || !strings.Contains(a.tasks.problem.Text, tc.hint) {
			t.Fatalf("%q: runs %d draft %q problem %+v", tc.words, len(*runs), a.tasksUI.draft, a.tasks.problem)
		}
	}
	send(t, a, tt, "查一下 Gmail 的未读数，不要发送邮件")
	send(t, a, tt, "请用 Firefox 打开 Outlook 收件箱")
	if len(*runs) != 2 {
		t.Fatal("explicit Firefox request was blocked")
	}
}

func TestTaskBrowserSettingsFromSpokenDraft(t *testing.T) {
	r := newPanelRig(t)
	t.Setenv("HOME", t.TempDir())
	a := r.a
	a.prefs.Features.TaskComputer, a.prefs.Features.TaskExtension = true, true
	const words = "Check my Outlook inbox"
	r.speak(words)
	r.key(0, ui.KeyEnter)
	if a.tasks.problem == nil {
		t.Fatal("missing bridge did not block the inbox request")
	}
	click(t, r.tt, "Vocode settings")
	if a.shownPath() != tasksSettingsPath || a.panel.open {
		t.Fatal("did not reach task settings")
	}
	a.navigate(tasksPath)
	for _, run := range *r.runs {
		if len(run.said) != 0 {
			t.Fatal("sent a blocked draft")
		}
	}
	if a.tasksUI.draft != words || a.tasks.selection.Text != "the selected words" || !a.prefs.Features.TaskExtension {
		t.Fatal("opening settings lost the draft, submitted it or switched browsers")
	}
}
