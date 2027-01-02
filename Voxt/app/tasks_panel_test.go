package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// panelRig is the app with fake tasks, the user in another app (Notes),
// a clock the test moves and the panel drawn on its own.
type panelRig struct {
	t      *testing.T
	a      *app
	tt     *ui.Tester
	runs   *[]*fakeTask
	clock  time.Time
	timers []panelTimer
}

type panelTimer struct {
	at time.Time
	fn func()
}

var panelNotes = proto.App{PID: 77, BundleID: "com.apple.Notes", Name: "Notes"}

func newPanelRig(t *testing.T) *panelRig {
	t.Helper()
	a, _, runs := newTasksApp(t)
	a.setTaskCapsule(true) // This rig draws and clicks the folded capsule.
	r := &panelRig{t: t, a: a, runs: runs, clock: time.Now()}
	a.now = func() time.Time { return r.clock }
	a.laterHook = func(d time.Duration, fn func()) { r.timers = append(r.timers, panelTimer{r.clock.Add(d), fn}) }
	a.front = panelNotes
	a.navigate("/home")
	r.tt = ui.NewTester(func(c *ui.Context) {
		s := a.taskPanelModel(r.clock)
		taskPanelView(c, &s, a, &a.tasksUI, taskPanelLook{Radius: 16, Alpha: 0.92})
	}, panelCardW+2*layout.Pad, 640)
	r.tt.SetFocused(true) // the window's: whether the card has the keyboard is the panel's own
	return r
}

// wait moves the clock on by d, running the timers that are due.
func (r *panelRig) wait(d time.Duration) {
	r.clock = r.clock.Add(d)
	for {
		i := slices.IndexFunc(r.timers, func(tm panelTimer) bool { return !tm.at.After(r.clock) })
		if i < 0 {
			break
		}
		fn := r.timers[i].fn
		r.timers = slices.Delete(r.timers, i, i+1)
		fn()
	}
	frames(r.tt)
}

// speak is the task shortcut, pressed as the panel is, and what was said.
func (r *panelRig) speak(text string) {
	r.a.taskKeyPressed()
	r.a.sessionEnded(session.Snapshot{ID: "s-" + text, State: session.Done, Task: true, Result: text, Selection: "the selected words", Target: panelNotes, TaskField: "test-field"})
	frames(r.tt)
}

// key presses a key on the panel.
func (r *panelRig) key(mods ui.Modifiers, key ui.Key) {
	r.tt.Key(mods, key)
	frames(r.tt)
}

// begin speaks and sends the words of a new task.
func (r *panelRig) begin(text string) *taskItem {
	r.t.Helper()
	r.speak(text)
	r.a.talkToTask("") // whatever runs
	n := len(r.a.tasks.items)
	r.key(0, ui.KeyEnter)
	if len(r.a.tasks.items) != n+1 {
		r.t.Fatalf("nothing sent: %+v, %q", r.a.tasks.problem, r.tt.Texts())
	}
	return r.a.tasks.items[0]
}

func (r *panelRig) change(item *taskItem, edit func(*harness.Snapshot)) {
	change(r.a, item, edit)
	frames(r.tt)
}

func (r *panelRig) view() taskPanelViewState { return r.a.taskPanelModel(r.clock) }

func (r *panelRig) has(s string) bool { return has(r.tt, s) }

// helperPastes makes the helper paste, or fail to, where the user is, and
// returns what went in.
func helperPastes(a *app, pid int, works bool) *[]string {
	var pasted []string
	fs := a.host.sup.(*fakeSupervisor)
	fs.handlers[proto.MethodTextFocus] = func(json.RawMessage) (any, error) {
		return proto.FocusResult{PID: pid, Role: "AXTextArea", Editable: true}, nil
	}
	fs.handlers[proto.MethodTextPaste] = func(raw json.RawMessage) (any, error) {
		var p proto.PasteParams
		_ = json.Unmarshal(raw, &p)
		if works {
			pasted = append(pasted, p.Text)
		}
		return proto.PasteResult{Posted: works}, nil
	}
	return &pasted
}

// TestTaskPanelDraft: a task spoken in another app shows as a draft in
// the panel, with the keyboard, and the main window stays where it was;
// Esc leaves it on the Tasks page; it says what keeps it from going.
func TestTaskPanelDraft(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	r.speak("find the delivery date")
	view := r.view()
	if !a.panelVisible() || !view.Open || !view.Drafting || !a.panel.keyed || a.shownPath() != "/home" {
		t.Fatalf("draft: visible %v, view %+v, page %s", a.panelVisible(), view, a.shownPath())
	}
	if view.Draft.Selection == "" || !view.Draft.Ready || r.has("⇧⏎ New line") || !r.has("Record") || !r.has("Send") {
		t.Errorf("the draft: %+v, %q", view.Draft, r.tt.Texts())
	}
	r.key(0, ui.KeyEscape)
	if a.panelVisible() || a.panel.keyed || a.tasksUI.draft == "" || a.tasks.selection.Text == "" || a.notice == nil || a.notice.text != "Draft kept in Vocode" {
		t.Errorf("after Esc: panel %+v, draft %q, notice %+v", a.panel, a.tasksUI.draft, a.notice)
	}
	a.prefs.Features.TaskTold = false
	r.speak("as one sentence")
	view = r.view()
	if a.tasksUI.draft != "find the delivery date\nas one sentence" || view.Draft.Ready || len(view.Draft.Blocks) != 1 || view.Draft.Blocks[0].Action != taskFixTold {
		t.Fatalf("blocked draft: %q, %+v", a.tasksUI.draft, view.Draft)
	}
	if r.key(0, ui.KeyEnter); len(*r.runs) != 0 && len((*r.runs)[0].said) != 0 {
		t.Fatal("sent before Got it")
	}
	click(t, r.tt, "Got it")
	if !r.view().Draft.Ready {
		t.Errorf("after Got it: %+v", r.view().Draft)
	}
}

// TestTasksKeepsWordsSpokenWhileSending: what the user says between Send
// and the task's start is not part of it, and stays in the draft.
func TestTasksKeepsWordsSpokenWhileSending(t *testing.T) {
	r := newPanelRig(t)
	a, runs := r.a, r.runs
	a.findHarness = func() (string, error) {
		a.sessionEnded(session.Snapshot{ID: "s1", State: session.Done, Task: true, Result: "and one more", Selection: "new selection", Target: panelNotes})
		return "/dsh", nil
	}
	a.taskSpoken(" first ", "", panelNotes, "first-field", "")
	a.sendTask()
	frames(r.tt)
	if len(*runs) != 1 || len((*runs)[0].said) != 1 || (*runs)[0].said[0].words != "first" ||
		a.tasksUI.draft != "and one more" || a.tasks.selection.Text != "new selection" || a.tasks.target != panelNotes {
		t.Errorf("sent %d tasks, draft %q with %q in %+v", len(*runs), a.tasksUI.draft, a.tasks.selection.Text, a.tasks.target)
	}
	if !r.view().Drafting || !a.panel.keyed || !a.panelVisible() {
		t.Fatal("the first send covered the next draft")
	}
}

// TestTaskPanelKeepsWhomADraftIsFor: words for a task, left with Esc, are
// still for it when the user speaks on.
func TestTaskPanelKeepsWhomADraftIsFor(t *testing.T) {
	r := newPanelRig(t)
	item := r.begin("tidy the notes")
	r.speak("by date")
	if r.a.tasks.to != item.id {
		t.Fatalf("the words are for %q", r.a.tasks.to)
	}
	r.key(0, ui.KeyEscape)
	r.speak("the newest first")
	r.key(0, ui.KeyEnter)
	if said := (*r.runs)[0].said; len(r.a.tasks.items) != 1 || len(said) != 2 || said[1].words != "by date\nthe newest first" {
		t.Errorf("%d tasks, said %+v", len(r.a.tasks.items), said)
	}
}

// TestTaskFolder: a task works in the folder of the settings, or in Voxt's
// own without one, wherever it is spoken: in a Finder window too.
func TestTaskFolder(t *testing.T) {
	r := newPanelRig(t)
	chosen, trip := t.TempDir(), filepath.Join(r.a.homeDir, "Trip")
	if err := os.Mkdir(trip, 0o755); err != nil {
		t.Fatal(err)
	}
	r.a.host.sup.(*fakeSupervisor).handlers[proto.MethodBrowserURL] = func(json.RawMessage) (any, error) {
		return proto.BrowserURLResult{URL: "file://" + trip + "/", Via: proto.URLViaAXDocument}, nil
	}
	for i, dir := range []string{"", chosen} {
		r.a.updateSettings(func(s *settings.Settings) { s.Features.TaskDir = dir })
		r.a.sessionEnded(session.Snapshot{ID: "s" + itoa(i), State: session.Done, Task: true, Result: "sort these", Target: proto.App{PID: 400, BundleID: "com.apple.finder", Name: "Finder"}})
		frames(r.tt)
		r.key(0, ui.KeyEnter)
		if dir == "" {
			dir = filepath.Join(r.a.homeDir, "Voxt Tasks")
		}
		if len(r.a.tasks.items) != i+1 || r.a.tasks.items[0].dir != dir || (*r.runs)[i].cfg.Dir != dir {
			t.Errorf("%d tasks, the last in %q, not in %q", len(r.a.tasks.items), r.a.tasks.items[0].dir, dir)
		}
	}
}

// An unselected draft folds after Send. A click reopens it until dismissed.
func TestTaskPanelSendsAndFolds(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	r.key(0, ui.KeyEnter) // nothing to send yet
	r.speak("tidy the notes")
	r.key(ui.Shift, ui.KeyEnter) // a new line
	if len(*r.runs) != 1 || !slices.Contains((*r.runs)[0].did, "start") {
		t.Fatal("Harness did not start while the user spoke")
	}
	r.key(0, ui.KeyEnter)
	if len(*r.runs) != 1 || (*r.runs)[0].said[0].words != "tidy the notes" || (*r.runs)[0].said[0].context == "" {
		t.Fatalf("sent %+v", *r.runs)
	}
	item := a.tasks.items[0]
	if view := r.view(); a.panel.keyed || view.Open || view.Card == nil || view.Card.ID != item.id || view.Capsule.Text != "tidy the notes · 0:00" {
		t.Fatalf("after Send: panel %+v, capsule %+v", a.panel, view.Capsule)
	}
	r.change(item, func(s *harness.Snapshot) {
		s.Todos = []harness.Todo{{Text: "Read the notes", Status: "completed"}, {Text: "Rewrite them", Status: "in_progress"}, {Text: "Check", Status: "pending"}}
		s.Steps = []harness.Step{{ID: "1", Tool: "read", Detail: "a.md", Done: true}}
	})
	if view := r.view(); view.Open || !strings.HasPrefix(view.Capsule.Text, "Rewrite them 2/3 · ") || view.Capsule.Fraction != float32(1)/3 {
		t.Fatalf("folded progress: %+v", view.Capsule)
	}
	click(t, r.tt, r.view().Capsule.Text)
	r.wait(time.Minute)
	if !a.panel.open {
		t.Error("work folded without a user action")
	}
	a.panelFold()
	a.panelHovered(true)
	r.wait(time.Minute)
	if a.panel.open || !strings.HasPrefix(r.view().Capsule.Text, "Rewrite them 2/3") {
		t.Fatal("hover opened the capsule or the capsule lost progress")
	}
	click(t, r.tt, r.view().Capsule.Text)
	if !a.panel.open || a.panel.current != item.id {
		t.Fatal("click did not reopen the folded task")
	}
}

// TestTaskPanelSpeaksToTheTaskAtWork: pressed while a task works, the
// shortcut's words are for that task: they show in its card, and Enter
// gives them to it word for word. Its answer's card takes the next ones.
func TestTaskPanelSpeaksToTheTaskAtWork(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	item := r.begin("write the notice")
	r.wait(5 * time.Second)
	r.speak("in English")
	if view := r.view(); a.tasks.to != item.id || view.Card == nil || view.Draft.To != item.id || !a.panel.keyed {
		t.Fatalf("the words: to %q, view %+v", a.tasks.to, view)
	}
	r.key(0, ui.KeyEnter)
	run := (*r.runs)[0]
	if len(*r.runs) != 1 || run.said[1].words != "in English" || a.panel.keyed || a.panel.draft {
		t.Fatalf("said %+v, panel %+v", run.said, a.panel)
	}
	answer(a, item, "The office is closed.")
	frames(r.tt)
	r.speak("more friendly")
	r.key(0, ui.KeyEnter)
	if len(*r.runs) != 1 || run.said[2].words != "more friendly" || len(a.tasks.items) != 1 {
		t.Errorf("after its turn: %d conversations, said %+v", len(*r.runs), run.said)
	}
	// A folded task is still selected until the user starts a new one.
	answer(a, item, "We are closed, see you soon!")
	a.panelFold()
	if a.taskListening() != item.id {
		t.Fatal("fold switched the shortcut to a new task")
	}
	a.newPanelTask()
	r.speak("check the mail")
	if a.tasks.to != "" {
		t.Errorf("a new task's words went to %q", a.tasks.to)
	}
}

// TestTaskPanelPermission: a request opens the card by itself, without
// the keyboard: no key of the user's answers it. The task shortcut takes
// the keyboard to it; ⌘⏎ allows, Enter alone does nothing, and once
// answered the keyboard goes back. Pressed on that card, it speaks.
func TestTaskPanelPermission(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	item := r.begin("write hello into a file at home")
	run := (*r.runs)[0]
	run.did = nil
	r.change(item, func(s *harness.Snapshot) {
		s.State, s.Asks = harness.Asking, []harness.Ask{{ID: "1", Step: harness.Step{ID: "c1", Tool: "write", Input: `{"file_path":"` + a.homeDir + `/voxt-try.txt","content":"你好"}`}}}
	})
	if view := r.view(); !view.Open || a.panel.keyed || view.Capsule.Tone != toneNeed || view.Capsule.Text != "Needs your OK" {
		t.Fatalf("the request: open %v, keyed %v, %+v", view.Open, a.panel.keyed, view.Capsule)
	}
	if !r.has("It wants to write voxt-try.txt") || !r.has("Outside the task folder, in your home folder") || r.has("file_path") {
		t.Errorf("the request in words: %q", r.tt.Texts())
	}
	r.key(0, ui.KeyEnter)
	r.key(0, ui.KeyEscape)
	r.key(ui.Cmd, ui.KeyEnter)
	if len(run.did) != 0 {
		t.Fatalf("keys answered a card without the keyboard: %q", run.did)
	}
	if !a.panelTaskKey() || !a.panel.keyed || a.panel.current != item.id {
		t.Fatalf("the task shortcut: keyed %v, current %q", a.panel.keyed, a.panel.current)
	}
	if a.panelTaskKey() {
		t.Error("pressed again on its card, the shortcut did not speak")
	}
	frames(r.tt)
	r.key(0, ui.KeyEnter)
	if len(run.did) != 0 {
		t.Fatalf("Enter alone allowed: %q", run.did)
	}
	r.key(ui.Cmd, ui.KeyEnter)
	if !slices.Equal(run.did, []string{"allow 1"}) || a.panel.keyed {
		t.Errorf("⌘⏎: %q, keyed %v", run.did, a.panel.keyed)
	}
	run.did = nil
	a.panelTaskKey()
	frames(r.tt)
	r.key(0, ui.KeyEscape)
	if !slices.Equal(run.did, []string{"refuse 1"}) || a.panel.keyed {
		t.Errorf("Esc: %q, keyed %v", run.did, a.panel.keyed)
	}
}

// TestTaskPanelQuestions: with the keyboard a number picks an option, and
// the answer to one question goes at once. Nobody answers: one reminder.
func TestTaskPanelQuestions(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	item := r.begin("make a file")
	run := (*r.runs)[0]
	r.change(item, func(s *harness.Snapshot) {
		s.State = harness.Asking
		s.Asks = []harness.Ask{{ID: "1", Questions: []harness.Question{{ID: "name", Text: "Which name?", Options: []harness.Option{{Label: "red.txt"}, {Label: "blue.txt"}}}}}}
	})
	r.key(0, ui.Key2)
	if len(run.answers) != 0 || r.view().Capsule.Text != "Needs your answer" {
		t.Fatalf("a number answered without the keyboard, or %+v", r.view().Capsule)
	}
	if r.wait(panelRemind); a.notice == nil || a.notice.text != "A task still needs you." {
		t.Errorf("no reminder: %+v", a.notice)
	}
	a.panelTaskKey()
	frames(r.tt)
	r.key(0, ui.Key2)
	if len(run.answers) != 1 || run.answers[0]["name"] != "blue.txt" || a.panel.keyed {
		t.Fatalf("2: answers %v, keyed %v", run.answers, a.panel.keyed)
	}
}

// The result stays in view. Hover enables insert in the original field.
func TestTaskPanelAnswer(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	item := r.begin("find the date")
	r.wait(5 * time.Second)
	answer(a, item, "The first batch ships on 12 December.")
	frames(r.tt)
	view := r.view()
	if view.Open || a.panel.keyed || !view.Card.CanInsert || view.Capsule.Text != "Result ready" || view.Capsule.Hint != "" {
		t.Fatalf("the answer: %+v, %q", view, r.tt.Texts())
	}
	click(t, r.tt, view.Capsule.Text)
	if !r.has("The first batch ships on 12 December.") {
		t.Fatal("missing answer after reopening")
	}
	a.panelFocused(false)
	r.wait(time.Minute)
	r.tt.Move(layout.Pad+120, layout.Pad+60) // and on the card it opened to
	frames(r.tt)
	if !a.panelLetterKeys() {
		t.Fatalf("r and c do not bind on the card: %+v visible %v", a.panel, a.panelVisible())
	}
	generation := a.cardHotkeyGeneration()
	a.meetMgr = meeting.NewManager(meeting.Config{})
	a.meetSnap = meeting.Snapshot{ID: "call", State: meeting.StateRecording}
	if generation == 0 || a.cardHotkeyGeneration() != 0 {
		t.Fatal("hovering over a task must leave the meeting chat its letters")
	}
	a.meetSnap = meeting.Snapshot{}
	if next := a.cardHotkeyGeneration(); next == 0 || next == generation {
		t.Fatal("expected fresh letter bindings after the meeting")
	}
	other := helperPastes(a, panelNotes.PID+1, true)
	a.panelLetter("card.insert")
	if len(*other) != 0 || a.notice == nil || !strings.Contains(a.notice.text, "Notes is no longer in front") ||
		!a.panel.open || !slices.Contains(a.panel.ids, item.id) {
		t.Fatalf("switched apps: pasted %q, notice %+v, panel %+v", *other, a.notice, a.panel)
	}
	a.notice = nil
	helperPastes(a, panelNotes.PID, false)
	a.panelLetter("card.insert")
	if a.notice == nil || !strings.Contains(a.notice.text, "original field") || !slices.Contains(a.panel.ids, item.id) || !a.panel.open {
		t.Errorf("an Insert that failed: notice %+v, panel %+v", a.notice, a.panel)
	}
	pasted := helperPastes(a, panelNotes.PID, true)
	a.panelLetter("card.insert")
	if !slices.Equal(*pasted, []string{"The first batch ships on 12 December."}) || a.task(item.id) == nil || slices.Contains(a.panel.ids, item.id) || a.panelVisible() {
		t.Errorf("after Insert: pasted %q, panel %+v", *pasted, a.panel)
	}
}

func TestTaskPanelInlineFollowUp(t *testing.T) {
	r := newPanelRig(t)
	item := r.begin("find the date")
	answer(r.a, item, "12 December.")
	click(t, r.tt, r.view().Capsule.Text)
	frames(r.tt)
	text, found := r.tt.Find("12 December.")
	button, ok := r.tt.Find("Copy")
	if !found || !ok || button.Y >= text.Y+text.H || button.Y+button.H <= text.Y {
		t.Fatalf("Copy must sit beside the answer: text=%+v copy=%+v", text, button)
	}
	var copied string
	r.a.copyText = func(text string) error { copied = text; return nil }
	click(t, r.tt, "Copy")
	frames(r.tt)
	if copied != "12 December." || !r.has("Copied") || len((*r.runs)[0].said) != 1 {
		t.Fatal("Copy must only copy this reply and show confirmation")
	}
	if r.has("Follow up") || r.has("Resume task") {
		t.Fatal("the card should already have an editor")
	}
	mic, ok := r.tt.Find("Record")
	if !ok {
		t.Fatal("missing microphone below the editor")
	}
	r.tt.ClickAt(mic.X+10, mic.Y-25)
	frames(r.tt)
	r.tt.Type("which year?")
	frames(r.tt)
	if !r.view().Drafting || r.a.tasks.to != item.id || r.a.tasksUI.draft != "which year?" || len((*r.runs)[0].said) != 1 {
		t.Fatal("typing did not start a follow-up on this card")
	}
	r.key(0, ui.KeyEnter)
	if !r.a.panel.open || len(*r.runs) != 1 || len((*r.runs)[0].said) != 2 {
		t.Fatal("follow-up was sent to a different task")
	}
}

func TestTaskPanelPrioritizesUnreadResult(t *testing.T) {
	r := newPanelRig(t)
	first, second := r.begin("first"), r.begin("second")
	answer(r.a, second, "done")
	r.a.panelFold()
	answer(r.a, first, "older result")
	r.a.panelHovered(true)
	r.wait(time.Minute)
	if r.a.panel.open {
		t.Fatal("hover or an older result reopened the panel")
	}
	r.a.reopenTaskPanel()
	if !r.a.panel.open || r.a.panel.current != first.id {
		t.Fatal("the newest unread result did not reopen")
	}
	frames(r.tt)
	click(t, r.tt, "New task")
	if !r.a.panel.draft || r.a.taskListening() != "" {
		t.Fatal("new task reused the old conversation")
	}
	r.speak("fresh draft")
	r.a.panelFold()
	r.change(first, func(s *harness.Snapshot) { s.State = harness.Working })
	r.speak("more")
	if r.a.tasks.to != "" || r.a.tasksUI.draft != "fresh draft\nmore" {
		t.Fatal("background work took over the folded new draft")
	}
}

// Changing status keeps tabs in place.
func TestTaskPanelSeveral(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	first, second := r.begin("run the checks"), r.begin("write the notice")
	r.change(second, func(s *harness.Snapshot) {
		s.State, s.Asks = harness.Asking, []harness.Ask{{ID: "1", Questions: []harness.Question{{ID: "who", Text: "Who is it for?"}}}}
	})
	view := r.view()
	if view.Capsule.Text != "write the notice · Needs your answer" || len(view.Tabs) != 2 || view.Tabs[0].ID != first.id || view.Card.ID != second.id {
		t.Fatalf("two tasks: %+v, tabs %+v", view.Capsule, view.Tabs)
	}
	a.panelTaskKey()
	frames(r.tt)
	if r.key(0, ui.KeyLeft); a.panel.current != first.id {
		t.Errorf("← did not go to the previous tab: %q", a.panel.current)
	}
	if a.panelTaskKey() || a.taskListening() != first.id {
		t.Fatal("a background question redirected the shortcut")
	}
}

// TestTaskPanelGivesWay: no panel while the user records, while the Tasks
// page is in front, or while an answer card is open; it comes back after.
func TestTaskPanelGivesWay(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	r.begin("tidy")
	if !a.panelVisible() {
		t.Fatal("no panel")
	}
	a.sess.State = session.Recording
	if a.panelVisible() {
		t.Error("over a recording")
	}
	a.sess.State = session.Done
	a.front = proto.App{PID: os.Getpid()}
	a.navigate(tasksPath)
	if a.panelVisible() {
		t.Error("over the Tasks page")
	}
	a.front = panelNotes
	a.box.open = true
	if a.panelVisible() {
		t.Error("over the Rewrite card")
	}
	if a.box.open = false; !a.panelVisible() {
		t.Error("it did not come back")
	}
}

// TestTaskPanelLongRequestKeepsItsButtons: a request longer than the card
// scrolls in the middle; its buttons stay in the card, in sight, under it.
func TestTaskPanelLongRequestKeepsItsButtons(t *testing.T) {
	r := newPanelRig(t)
	r.tt.SetSize(panelCardW+2*layout.Pad, panelCardH+200)
	item := r.begin("plan the trip")
	long := strings.Repeat("A long description of this choice, so that the card grows. ", 4)
	var questions []harness.Question
	for q := range 3 {
		question := harness.Question{ID: itoa(q), Text: "Question " + itoa(q+1) + ": " + long}
		for o := range 4 {
			question.Options = append(question.Options, harness.Option{Label: "Option " + itoa(q+1) + "." + itoa(o+1), Detail: long})
		}
		questions = append(questions, question)
	}
	r.change(item, func(s *harness.Snapshot) {
		s.State, s.Asks = harness.Asking, []harness.Ask{{ID: "1", Questions: questions}}
	})
	frames(r.tt)
	send, ok := r.tt.Find("Don't answer")
	cardBottom := float32(layout.Pad + panelCardH)
	if !ok || send.Y+send.H > cardBottom || send.Y < float32(layout.Pad) {
		t.Fatalf("the buttons are out of the card: %+v (card ends at %v)", send, cardBottom)
	}
	if title, ok := r.tt.Find("plan the trip"); !ok || title.Y > send.Y {
		t.Errorf("the head moved: %+v", title)
	}
}

// TestTaskPanelLeftRunning: service controls stay visible under a long answer.
func TestTaskPanelLeftRunning(t *testing.T) {
	r := newPanelRig(t)
	r.tt.SetSize(panelCardW+2*layout.Pad, panelCardH+200)
	item := r.begin("serve the page")
	click(t, r.tt, r.view().Capsule.Text)
	(*r.runs)[0].services = []harness.Service{{Name: "node", PID: 4101}, {Name: "python", PID: 4102}}
	r.change(item, func(s *harness.Snapshot) {
		s.State, s.Result, s.Ended = harness.Waiting, strings.Repeat("A long answer. ", 200), time.Now()
	})
	frames(r.tt)
	stop, ok := r.tt.Find("Stop process 4102")
	copyButton, copyOK := r.tt.Find("Copy")
	mic, micOK := r.tt.Find("Record")
	if !ok || !copyOK || !micOK || copyButton.Y < layout.Pad || copyButton.Y+copyButton.H > stop.Y || stop.Y+stop.H > mic.Y || mic.Y+mic.H > float32(layout.Pad+panelCardH) {
		t.Errorf("out of sight: Stop %+v, Copy %+v, Record %+v", stop, copyButton, mic)
	}
}

// TestTaskPanelShowsTheLastTurn: after some turns the card shows what was
// said last and its answer, which Insert takes; the user can scroll up,
// and stays there.
func TestTaskPanelShowsTheLastTurn(t *testing.T) {
	r := newPanelRig(t)
	r.tt.SetSize(panelCardW+2*layout.Pad, panelCardH+200)
	item := r.begin("plan the trip")
	click(t, r.tt, r.view().Capsule.Text)
	for i := range 6 {
		r.change(item, func(s *harness.Snapshot) {
			s.State, s.Result, s.Ended = harness.Waiting, strings.Repeat("A long answer. ", 20)+itoa(i), time.Now()
		})
		r.change(item, func(s *harness.Snapshot) {
			*s = harness.Snapshot{ID: s.ID, State: harness.Working, Words: []string{"and then " + itoa(i)}, Started: time.Now().Add(time.Duration(i+1) * time.Second)}
		})
	}
	r.change(item, func(s *harness.Snapshot) {
		s.State, s.Result, s.Ended = harness.Waiting, "The last answer.", time.Now()
	})
	frames(r.tt)
	inSight := func(text string) bool {
		box, ok := r.tt.Find(text)
		editor, visible := r.tt.Find("Record")
		head, _ := r.tt.Find("Result ready")
		return ok && visible && box.Y >= head.Y+head.H && box.Y+box.H <= editor.Y
	}
	if !inSight("and then 5") || !inSight("The last answer.") {
		t.Errorf("the last turn is out of sight")
	}
	r.a.tasksUI.panelScroll.Y = 0
	frames(r.tt)
	frames(r.tt)
	if r.a.tasksUI.panelScroll.Y != 0 || inSight("The last answer.") {
		t.Errorf("it did not stay where the user scrolled: %v", r.a.tasksUI.panelScroll.Y)
	}
}

func TestTaskPanelKeepsBothSizes(t *testing.T) {
	a, _, _ := newTasksApp(t)
	a.panel.open = true
	a.panel.win.area = mygo.Rectangle{Width: 1500, Height: 1000}
	before := a.panelFrame()
	a.resizeTaskCard(cardEdgeTop|cardEdgeLeft, -80, -60)
	after := a.panelFrame()
	if after.Width != before.Width+80 || after.Height != before.Height+60 || after.X+after.Width != before.X+before.Width || after.Y+after.Height != before.Y+before.Height {
		t.Fatalf("resize moved the opposite corner: %+v -> %+v", before, after)
	}
	a.endTaskResize()
	a.panel.open = false
	a.measureTaskCapsule(224, panelCapsuleH)
	a.panel.open = true
	if got := a.panelFrame(); got != after {
		t.Fatalf("reopened card = %+v, want %+v", got, after)
	}
	a.panel.open = false
	if w, _ := a.panelFace(); w != 224 {
		t.Errorf("folded capsule width = %d, want 224", w)
	}
}

func TestTaskPanelStillPointerAfterResize(t *testing.T) {
	a, _, _ := newTasksApp(t)
	old := overlayCursor
	t.Cleanup(func() {
		overlayCursor = old
		a.panel.win.w = nil
	})
	a.panel.win.w = new(mygo.Window)
	a.panel.win.shown = true
	a.panel.win.frame = mygo.Rectangle{X: -500, Y: 80, Width: 396, Height: 250}
	a.panel.open, a.panel.hover = true, true
	cursor := mygo.Point{X: -400, Y: 150}
	overlayCursor = func() mygo.Point { return cursor }
	a.panelHovered(false)
	if !a.panel.hover {
		t.Error("card lost hover while the pointer was still inside")
	}
	cursor.X = a.panel.win.frame.X + layout.Pad - 1
	a.panelHovered(false)
	if a.panel.hover {
		t.Error("window padding counts as part of the card")
	}
}

func TestTaskPanelScroll(t *testing.T) {
	r := newPanelRig(t)
	item := r.begin("long answer")
	click(t, r.tt, r.view().Capsule.Text)
	frame := r.a.panelFrame()
	answer(r.a, item, strings.Repeat("A line in the answer.\n", 120))
	frames(r.tt)
	r.tt.Scroll(150, 215, 0, 250)
	frames(r.tt)
	if r.a.tasksUI.panelScroll.Y <= 0 || r.a.panelFrame() != frame {
		t.Fatal("long answer did not scroll in a stable frame")
	}
}

func TestTaskPanelCompactDraft(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	a.setSessionsOn(true)
	a.taskKeyPressed()
	a.panelListen()
	a.sess = session.Snapshot{ID: "first", Task: true, State: session.Recording, StartedAt: r.clock.Add(-8 * time.Second), Partial: "draft", Target: panelNotes}
	frames(r.tt)
	v := r.view()
	if v.Height > 210 || !v.Ticking || r.has("Send") || a.tasksUI.draft != "" {
		t.Fatalf("recording: %dx%d, %q", v.Width, v.Height, r.tt.Texts())
	}
	for _, width := range []int{layout.AnswerW, panelCardW, 360} {
		// Check the shared minimum, then both standalone task widths.
		a.setSessionsOn(width == layout.AnswerW)
		a.prefs.Features.CardFrames = map[string]settings.CardFrame{"task": {W: width, H: v.Height}}
		r.tt.SetSize(width+2*layout.Pad, v.Height+2*layout.Pad)
		frames(r.tt)
		end, ok := r.tt.Find("Stop recording")
		cancel, found := r.tt.Find("Cancel")
		if r.view().Width != width || !ok || !found || end.X+end.W > cancel.X || cancel.X+cancel.W > float32(width+layout.Pad) || end.Y+end.H > float32(v.Height+layout.Pad) {
			t.Fatalf("recording controls at %d: cancel=%+v stop=%+v", width, cancel, end)
		}
	}
	a.sess.State, a.sess.Result = session.Done, "draft"
	a.sessionEnded(a.sess)
	frames(r.tt)
	send, ok := r.tt.Find("Send")
	if !ok || send.Y+send.H > float32(v.Height+layout.Pad) || r.view().Height != v.Height || len(a.tasks.items) != 0 || a.tasksUI.draft != "draft" {
		t.Fatalf("review: send=%+v, %q", send, r.tt.Texts())
	}
}

func TestTaskPanelRevealsDetails(t *testing.T) {
	r := newPanelRig(t)
	item := r.begin("review the report")
	click(t, r.tt, r.view().Capsule.Text)
	r.change(item, func(s *harness.Snapshot) {
		s.Steps = []harness.Step{{Tool: "bash", Detail: "pwd"}, {Tool: "read", Detail: "report.txt"}}
	})
	answer(r.a, item, strings.Repeat("A paragraph of the report.\n", 28))
	frames(r.tt)
	r.tt.Scroll(150, 215, 0, 5000)
	frames(r.tt)
	before := r.a.tasksUI.panelScroll.Y
	click(t, r.tt, r.view().Card.DetailsLine)
	frames(r.tt)
	step, ok := r.tt.Find("Reads report.txt")
	editor, visible := r.tt.Find("Record")
	if !ok || step.H <= 0 || !visible || step.Y+step.H > editor.Y || r.a.tasksUI.panelScroll.Y <= before {
		t.Fatalf("expanded steps outside the conversation: step=%+v editor=%+v scroll=%v -> %v", step, editor, before, r.a.tasksUI.panelScroll.Y)
	}
	r.tt.Scroll(150, 215, 0, -5000)
	frames(r.tt)
	if r.a.tasksUI.panelScroll.Y != 0 {
		t.Fatal("expanded details pulled the reader back down")
	}
}

func TestTaskPanelOpensList(t *testing.T) {
	r := newPanelRig(t)
	item := r.begin("review the report")
	answer(r.a, item, "Done.")
	r.a.reopenTaskPanel()
	r.a.panelOpenMain()
	view := r.a.tasksPageModel(r.clock)
	if len(view.Days) != 1 || len(view.Days[0].Tasks) != 1 || view.Days[0].Tasks[0].Open || r.a.tasksUI.reveal != item.id {
		t.Fatal("Open in Voxt should locate the finished task in the list")
	}
}

func TestTaskPanelCapsuleDrag(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	item := r.begin("find the date")
	answer(a, item, "12 December")
	a.panel.win.area = mygo.Rectangle{Width: 1500, Height: 1000}
	frames(r.tt)
	box, ok := r.tt.Find("Result ready")
	if !ok {
		t.Fatal("missing folded result")
	}
	x, y := box.X+box.W/2, box.Y+box.H/2
	before := a.panelFrame()
	r.tt.Press(x, y)
	frames(r.tt)
	r.tt.Move(x+18, y-5)
	frames(r.tt)
	r.tt.Release(x+18, y-5)
	frames(r.tt)
	moved := a.panelFrame()
	if a.panel.open || moved.X != before.X+18 || moved.Y != before.Y-5 {
		t.Fatalf("drag: %v -> %v, open=%v", before, moved, a.panel.open)
	}
	r.tt.Press(x, y)
	frames(r.tt)
	r.tt.Move(x+1, y)
	frames(r.tt)
	r.tt.Release(x+1, y)
	frames(r.tt)
	if !a.panel.open {
		t.Fatal("a click with slight pointer movement should open the result")
	}
	a.panelFold()
	frames(r.tt)
	if a.panelFrame() != moved {
		t.Fatal("folding lost the dragged position")
	}
}

// The panel does not make VoxtNew the front app, so what it opens has to.
func TestTaskModelButtonBringsSettingsForward(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	p := settings.Provider{ID: "custom", Endpoint: "http://localhost:9000/v1", Model: "local"}
	a.updateSettings(func(s *settings.Settings) { providers.Put(s, p) })
	a.setTaskModel(p.ID)
	a.fixTask("", taskFixTold)
	p.Endpoint = "http://localhost:9001/v1"
	a.updateSettings(func(s *settings.Settings) { providers.Put(s, p) })
	win := &fakeWindow{}
	a.life = win
	r.speak("Shorten this")
	click(t, r.tt, "Task model")
	if !win.visible || !win.focused {
		t.Fatalf("the main window stayed behind: shown %v, focused %v", win.visible, win.focused)
	}
	if !a.settingsOpen || a.shownPath() != tasksSettingsPath {
		t.Fatalf("opened %q, settings %v", a.shownPath(), a.settingsOpen)
	}
}
