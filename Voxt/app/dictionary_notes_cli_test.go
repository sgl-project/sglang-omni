package main

import (
	"context"
	"strings"
	"testing"
)

// `Voxt dictionary notes set` replaces the personal dictionary in the
// running app: the settings, the open page and the next read have the
// new text, with no restart.
func TestCommandReplacesThePersonalDictionary(t *testing.T) {
	a, tt := dictTester(t)
	ctx := context.Background()
	const text = "| 繁齐 | `凡奇` → 繁齐 | PrivateName |"
	if err := a.setNotesForCommand(ctx, text); err != nil {
		t.Fatal(err)
	}
	frames(tt)
	if got := a.prefs.Dictionary.Notes; got != text {
		t.Errorf("settings have %q, want %q", got, text)
	}
	if got := a.dictUI.notes.text; got != text {
		t.Errorf("the page has %q, want %q", got, text)
	}
	if got, err := a.notesForCommand(ctx); err != nil || got != text {
		t.Errorf("notesForCommand = %q, %v, want %q", got, err, text)
	}
	for _, entry := range a.logs.Tail(10, dictionarySource) {
		if strings.Contains(entry.Message, "PrivateName") || strings.Contains(entry.Message, "繁齐") {
			t.Errorf("the log has the personal dictionary's text: %q", entry.Message)
		}
	}
}

// An edit the user has not saved yet wins: the command is refused and
// nothing changes. Bytes that are not text are refused too.
func TestCommandLeavesAnUnsavedEditAlone(t *testing.T) {
	a, tt := dictTester(t)
	ctx := context.Background()
	if err := a.setNotesForCommand(ctx, "saved"); err != nil {
		t.Fatal(err)
	}
	frames(tt)
	notes := &a.dictUI.notes
	notes.text, notes.dirty = "the user's edit", true
	if err := a.setNotesForCommand(ctx, "from the command"); err == nil || !strings.Contains(err.Error(), "being edited") {
		t.Fatalf("with an unsaved edit: %v, want a refusal", err)
	}
	if a.prefs.Dictionary.Notes != "saved" || notes.text != "the user's edit" {
		t.Errorf("settings %q, page %q: the refused command changed them", a.prefs.Dictionary.Notes, notes.text)
	}
	notes.dirty = false
	if err := a.setNotesForCommand(ctx, "bad \xff bytes"); err == nil {
		t.Error("bytes that are not UTF-8 were saved")
	}
	if a.prefs.Dictionary.Notes != "saved" {
		t.Errorf("settings %q after the refused bytes", a.prefs.Dictionary.Notes)
	}
}
