package main

import (
	"context"
	"errors"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

// TestNotesPage: the sidebar opens it; empty, it says how to record a
// note; it lists the notes newest first and deletes one through its
// button; Settings → Shortcuts' row opens it; the shortcut changes here.
func TestNotesPage(t *testing.T) {
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 1200)
	frames(tt)
	click(t, tt, "Notes") // the sidebar's
	if a.shownPath() != "/notes" {
		t.Fatalf("went to %s", a.shownPath())
	}
	if !has(tt, "No notes yet") || !has(tt, "Press Right ⌘ in any app, speak, and press it again.") {
		t.Errorf("empty: %q", firstTexts(tt))
	}
	repo := a.lib.store.Notes()
	t0 := time.Now().Add(-2 * time.Hour)
	for i, text := range []string{"buy milk", "call Ana"} {
		note := store.Note{ID: "n" + itoa(i), Text: text, CreatedAt: t0.Add(time.Duration(i) * time.Minute)}
		if i == 1 {
			note.AppName = "Slack"
		}
		if err := repo.Put(context.Background(), note); err != nil {
			t.Fatal(err)
		}
	}
	a.loadNotes()
	frames(tt)
	texts := tt.Texts()
	if i, j := slices.Index(texts, "call Ana"), slices.Index(texts, "buy milk"); i < 0 || j < 0 || i > j || !hasExact(tt, "2 notes") || !hasExact(tt, "2 hours ago") || !hasExact(tt, "1 hour ago · Slack") {
		t.Errorf("list: %q", texts)
	}
	for _, l := range []string{"Delete call Ana", "Delete buy milk", "Keys to record a note"} {
		if !slices.Contains(tt.AccessLabels(), l) {
			t.Errorf("no control %q: %q", l, tt.AccessLabels())
		}
	}
	if err := tt.ClickControl("Delete call Ana"); err != nil {
		t.Fatal(err)
	}
	frames(tt)
	if list, _ := repo.List(context.Background()); len(list) != 1 || list[0].Text != "buy milk" || hasExact(tt, "call Ana") {
		t.Errorf("after delete: %+v, %q", list, tt.Texts())
	}

	a.navigate("/settings/shortcuts")
	click(t, tt, "Notes "+uitext.HotkeyText(settings.DefaultNote))
	if a.settingsOpen || a.shownPath() != "/notes" {
		t.Fatalf("Notes row: %v %s", a.settingsOpen, a.shownPath())
	}
	click(t, tt, "Keys to record a note")
	click(t, tt, "Off")
	if k := a.lib.settings.Get().Features.Note.Keys; k != "" {
		t.Fatalf("note keys %q", k)
	}
	click(t, tt, "Keys to record a note")
	click(t, tt, uitext.HotkeyText("RightShift"))
	if k := a.lib.settings.Get().Features.Note; k.Keys != "RightShift" || k.Trigger != settings.TriggerTap {
		t.Fatalf("note keys %+v", k)
	}
}

// TestNoteCopyEditAndCancel: Copy takes the whole text; Cancel keeps the
// stored note; Save keeps its time and source app and survives a restart.
func TestNoteCopyEditAndCancel(t *testing.T) {
	dir := testDir(t)
	a, _, tt := newTestAppIn(t, dir)
	tt.SetSize(windowWidth, 1200)
	original := "buy milk, coffee, and tea after the design review tomorrow morning"
	edited := "buy milk after the review"
	at := time.Now().Add(-time.Hour).Truncate(time.Millisecond)
	repo := a.lib.store.Notes()
	if err := repo.Put(context.Background(), store.Note{ID: "n1", Text: original, CreatedAt: at, AppName: "Slack"}); err != nil {
		t.Fatal(err)
	}
	a.navigate("/notes")
	frames(tt)
	click(t, tt, "Copy: "+noteExcerpt(original))
	if got := tt.Clipboard(); got != original {
		t.Fatalf("clipboard %q", got)
	}

	click(t, tt, "Edit "+noteExcerpt(original))
	tt.Key(ui.Cmd, ui.KeyA)
	tt.Type("discard this")
	click(t, tt, "Cancel")
	list, err := repo.List(context.Background())
	if err != nil || len(list) != 1 || list[0].Text != original || !has(tt, original) {
		t.Fatalf("cancel: %+v, %v, %q", list, err, tt.Texts())
	}

	click(t, tt, "Edit "+noteExcerpt(original))
	tt.Key(ui.Cmd, ui.KeyA)
	tt.Type(edited)
	click(t, tt, "Save")
	list, err = repo.List(context.Background())
	if err != nil || len(list) != 1 || list[0].Text != edited || !list[0].CreatedAt.Equal(at) || list[0].AppName != "Slack" {
		t.Fatalf("save: %+v, %v", list, err)
	}

	a.quit()
	a.lib.close()
	b, _, bt := newTestAppIn(t, dir)
	bt.SetSize(windowWidth, 1200)
	b.navigate("/notes")
	if !has(bt, edited) || has(bt, original) || !has(bt, "Slack") {
		t.Fatalf("after restart: %q", bt.Texts())
	}
}

// TestNotesExpandAndCollapse exercises the real list, including its row
// heights, the editor, and the clipboard when the note shows a preview.
func TestNotesExpandAndCollapse(t *testing.T) {
	a, _, tt := newTestApp(t)
	tt.SetSize(800, 1200)
	multiline := "Review notes\n第二段\n\nNext steps\nFollow-up\nDecisions\nFinal paragraph"
	wrapped := strings.TrimSpace(strings.Repeat("Check the next milestone with the team. ", 8))
	short := "One\nTwo\nThree"
	at := time.Now()
	for i, body := range []string{multiline, wrapped, short} {
		n := store.Note{ID: itoa(i), Text: body, CreatedAt: at.Add(-time.Duration(i) * time.Minute)}
		if err := a.lib.store.Notes().Put(context.Background(), n); err != nil {
			t.Fatal(err)
		}
	}
	a.navigate("/notes")
	frames(tt)

	first := noteExcerpt(multiline)
	second := noteExcerpt(wrapped)
	labels := tt.AccessLabels()
	if !slices.Contains(labels, "Expand "+first) || !slices.Contains(labels, "Expand "+second) || slices.Contains(labels, "Expand "+noteExcerpt(short)) {
		t.Fatalf("expected a disclosure on just the two long notes: %q", labels)
	}
	shortY := func() float32 {
		t.Helper()
		r, ok := tt.Find(short)
		if !ok {
			t.Fatal("the three-line note is missing")
		}
		return r.Y
	}
	folded := shortY()
	click(t, tt, "Expand "+first)
	if shortY() <= folded || !slices.Contains(tt.AccessLabels(), "Expand "+second) {
		t.Fatal("expanding the first note should grow its row and leave the second folded")
	}
	firstOpen := shortY()
	click(t, tt, "Expand "+second)
	if shortY() <= firstOpen || !slices.Contains(tt.AccessLabels(), "Collapse "+first) {
		t.Fatal("both rows should expand independently")
	}
	click(t, tt, "Collapse "+second)
	click(t, tt, "Collapse "+first)
	if got := shortY(); got != folded {
		t.Fatalf("the following note moved from %v to %v after both rows were collapsed", folded, got)
	}

	click(t, tt, "Copy: "+first)
	if got := tt.Clipboard(); got != multiline {
		t.Fatalf("copying a folded note returned %q", got)
	}
	click(t, tt, "Edit "+first)
	tt.SetClipboard("")
	tt.Key(ui.Cmd, ui.KeyA)
	tt.Key(ui.Cmd, ui.KeyC)
	if got := tt.Clipboard(); got != multiline {
		t.Fatalf("selecting and copying the editor's contents returned %q", got)
	}
	click(t, tt, "Cancel")

	// Compare to three real lines in the selected font, independent of
	// the platform's font metrics.
	a.updateSettings(func(s *settings.Settings) { s.Appearance.Font = settings.FontMono })
	frames(tt)
	preview, foundPreview := tt.Find(wrapped)
	three, foundThree := tt.Find(short)
	if !foundPreview || !foundThree || preview.H != three.H {
		t.Fatalf("Mono preview height = %v, want three lines (%v)", preview.H, three.H)
	}

	// The paragraph fits three lines in a wide window, but wraps in a
	// narrower one. Explicit newlines still overflow at either width.
	tt.SetSize(2000, 1200)
	frames(tt)
	labels = tt.AccessLabels()
	if slices.Contains(labels, "Expand "+second) || !slices.Contains(labels, "Expand "+first) {
		t.Fatalf("resizing should update just the wrapped note: %q", labels)
	}
	tt.SetSize(800, 1200)
	frames(tt)
	if !slices.Contains(tt.AccessLabels(), "Expand "+second) {
		t.Fatal("the wrapped note lost its disclosure after narrowing the window")
	}
	click(t, tt, "Expand "+second)
	tt.SetSize(2000, 1200)
	frames(tt)
	if slices.Contains(tt.AccessLabels(), "Collapse "+second) {
		t.Fatal("an expanded note that fits at the new width still offers Collapse")
	}

	click(t, tt, "Expand "+first)
	click(t, tt, "Edit "+first)
	tt.Key(ui.Cmd, ui.KeyA)
	tt.Type("Finished.")
	click(t, tt, "Save")
	labels = tt.AccessLabels()
	if !hasExact(tt, "Finished.") || slices.Contains(labels, "Collapse Finished.") || slices.Contains(labels, "Expand Finished.") {
		t.Fatal("saving an expanded note as one line should remove its disclosure")
	}
}

// TestNoteNotices: a saved note says so in the overlay, as done and not
// as an error (the note shortcut did what it is for); one that could
// not be saved says the answer card shows it.
func TestNoteNotices(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.sessionEnded(session.Snapshot{ID: "s1", Kind: store.KindTranscribe, State: session.Done, Note: true, Result: "buy milk"})
	if a.notice == nil || a.notice.text != "Saved to Notes" || !a.notice.ok || a.notice.warn {
		t.Errorf("saved: %+v", a.notice)
	}
	a.sessionEnded(session.Snapshot{ID: "s2", Kind: store.KindTranscribe, State: session.Done, Note: true, Result: "buy milk", Card: true,
		Problem: &session.Problem{Code: session.ProblemInternal, Err: errors.New("disk full"), Degraded: true}})
	if a.notice == nil || a.notice.text != "Could not save the note, so the card shows it." || !a.answer.open {
		t.Errorf("not saved: %+v, card %v", a.notice, a.answer.open)
	}
}

// TestNoteNoticesLanguageModel: a note whose language model failed is
// saved as recognised, and the overlay says it went to Notes, not where
// the cursor is.
func TestNoteNoticesLanguageModel(t *testing.T) {
	a, _, _ := newTestApp(t)
	for _, tc := range []struct {
		err  error
		want string
	}{
		{errors.New("bad gateway"), "The language model failed, so the recognised text was saved to Notes."},
		{context.DeadlineExceeded, "The language model did not answer in time, so the recognised text was saved to Notes."},
	} {
		a.sessionEnded(session.Snapshot{ID: "s3", Kind: store.KindTranscribe, State: session.Done, Note: true, Result: "buy milk",
			Problem: &session.Problem{Code: session.ProblemLLM, Err: tc.err, Degraded: true}})
		if a.notice == nil || a.notice.text != tc.want || !a.notice.warn {
			t.Errorf("%v: %+v", tc.err, a.notice)
		}
	}
}

// TestNotesPageAsksForAShortcut: with the note's shortcut off, or taken by
// another shortcut, the page asks for one and does not offer its keys.
func TestNotesPageAsksForAShortcut(t *testing.T) {
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 1200)
	a.navigate("/notes")
	a.updateSettings(func(s *settings.Settings) { s.Features.Note = settings.Hotkey{} })
	frames(tt)
	if !has(tt, "Set a shortcut to record notes.") {
		t.Errorf("off: %q", firstTexts(tt))
	}
	a.updateSettings(func(s *settings.Settings) {
		s.Features.Note = settings.Hotkey{Keys: settings.DefaultNote, Trigger: settings.TriggerTap}
		s.Features.Transcribe.Hotkeys = []settings.Hotkey{{Keys: settings.DefaultNote, Trigger: settings.TriggerTap}}
	})
	frames(tt)
	if has(tt, "Press Right ⌘ in any app, speak, and press it again.") || !has(tt, "No notes yet") {
		t.Errorf("taken: %q", firstTexts(tt))
	}
}

// notesShots renders a note and its in-place editor (TestSnapshots).
func notesShots(t *testing.T, a *app, tt *ui.Tester, save func(string)) {
	note := store.Note{ID: "note-shot", Text: "Buy milk, coffee, and tea after the design review.", CreatedAt: time.Now().Add(-5 * time.Minute), AppName: "Slack"}
	if err := a.lib.store.Notes().Put(context.Background(), note); err != nil {
		t.Fatal(err)
	}
	a.navigate("/notes")
	a.loadNotes()
	save("page-notes-list")
	click(t, tt, i18n.T("Edit %s", noteExcerpt(note.Text)))
	save("page-notes-edit")
	click(t, tt, i18n.T("Cancel"))
}

func TestNotesPageModelAppliesCompletedRead(t *testing.T) {
	a, _, _ := newTestApp(t)
	repo := a.lib.store.Notes()
	if err := repo.Put(context.Background(), store.Note{ID: "note-1", Text: "first", CreatedAt: time.Now()}); err != nil {
		t.Fatal(err)
	}
	posts := make(chan func(), 8)
	a.postQueue = func(fn func()) { posts <- fn }
	a.navigate("/notes")
	model := a.notesPageModel(time.Now())
	if !model.Loading || len(model.Rows) != 0 {
		t.Fatalf("initial model: loading %t, rows %d", model.Loading, len(model.Rows))
	}
	drainPosts(posts)
	model = a.notesPageModel(time.Now())
	if model.Loading || len(model.Rows) != 1 {
		t.Fatalf("completed model: loading %t, rows %d", model.Loading, len(model.Rows))
	}
	if err := repo.Put(context.Background(), store.Note{ID: "note-2", Text: "second", CreatedAt: time.Now()}); err != nil {
		t.Fatal(err)
	}
	a.loadNotes()
	drainPosts(posts)
	if model := a.notesPageModel(time.Now()); len(model.Rows) != 2 {
		t.Fatalf("reloaded model has %d rows", len(model.Rows))
	}
}

func TestNotesPageModelTracksShortcutConflicts(t *testing.T) {
	a, _, _ := newTestApp(t)
	if problems := a.notesPageModel(time.Now()).Shortcut.Problems; len(problems) != 0 {
		t.Fatalf("initial problems %q", problems)
	}
	a.updateSettings(func(s *settings.Settings) {
		s.Features.Transcribe.Hotkeys = []settings.Hotkey{{Keys: settings.DefaultNote, Trigger: settings.TriggerTap}}
	})
	if problems := a.notesPageModel(time.Now()).Shortcut.Problems; len(problems) == 0 {
		t.Fatal("new Transcribe conflict is missing")
	}
	a.updateSettings(func(s *settings.Settings) {
		s.Features.Transcribe.Hotkeys = []settings.Hotkey{{Keys: settings.DefaultTranscribe, Trigger: settings.TriggerTap}}
	})
	if problems := a.notesPageModel(time.Now()).Shortcut.Problems; len(problems) != 0 {
		t.Fatalf("removed conflict remains %q", problems)
	}
}
