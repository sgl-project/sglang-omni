package main

// The socket of `Voxt dictionary import` (dictionary_cli.go,
// internal/dictapi): open while the app runs, in the default data folder,
// 0600. It takes a dictionary file and merges its terms as Dictionary →
// Import… does (dictionary_import.go); it reads nothing of the user's and
// answers only the counts. `Voxt dictionary notes` reads and replaces the
// personal dictionary's Markdown through it (the settings file holds the
// same text, readable by the same account).

import (
	"context"
	"errors"
	"fmt"
	"log"
	"path/filepath"
	"time"
	"unicode/utf8"

	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/dictapi"
	"github.com/sgl-project/sglang-omni/Voxt/internal/historyapi"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// dictionarySource is the logs' source of the command's imports.
const dictionarySource = "dictionary"

type dictionarySocketState struct {
	dictionaryStop context.CancelFunc
}

// openDictionarySocket runs once, when the app is ready.
func (a *app) openDictionarySocket() {
	ln, err := historyapi.Listen(filepath.Join(a.home(), dictapi.SocketName))
	if err != nil {
		log.Printf("dictionary socket: %v", err)
		return
	}
	ctx, cancel := context.WithCancel(context.Background())
	srv := &dictapi.Server{Import: a.importForCommand, Notes: a.notesForCommand, SetNotes: a.setNotesForCommand}
	go func() {
		if err := srv.Serve(ctx, ln); err != nil {
			log.Printf("dictionary socket: %v", err)
		}
	}()
	a.dictionaryStop = cancel
}

// closeDictionarySocket ends an import running and removes the socket,
// for quitting.
func (a *app) closeDictionarySocket() {
	if a.dictionaryStop != nil {
		a.dictionaryStop()
	}
}

// importForCommand merges a file the command sent, on the socket's
// goroutine; the page and the logs hear of it on the main thread.
func (a *app) importForCommand(ctx context.Context, name string, data []byte, dryRun bool) (dictapi.Result, error) {
	ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	res, err := importData(ctx, a.lib.store.Dictionary(), name, data, dryRun)
	res.DryRun = dryRun
	a.post(func() { a.commandImported(res, err) })
	return res, err
}

// commandImported notes a command's import in the logs (the counts, not
// the terms or errors), refreshes the page after a real run, and toasts a save.
func (a *app) commandImported(res dictapi.Result, err error) {
	what := "imported terms for the command line"
	if res.DryRun {
		what = "counted terms for the command line (dry run)"
	}
	e := core.LogEntry{Time: time.Now(), Level: core.SeverityInfo, Source: dictionarySource,
		Message: fmt.Sprintf("%s: %d new, %d updated, %d rows skipped", what, res.Added, res.Updated, res.Skipped)}
	if err != nil {
		e.Level, e.Message = core.SeverityWarning, what+": failed"
	}
	a.logs.Append(e)
	if !res.DryRun && (err != nil || res.Added+res.Updated > 0) {
		a.loadDict()
	}
	if err != nil || res.DryRun || res.Added+res.Updated == 0 {
		return
	}
	a.toast(importMessage(res))
}

// notesForCommand reads the personal dictionary on the main thread for
// the socket's goroutine.
func (a *app) notesForCommand(ctx context.Context) (string, error) {
	got := make(chan string, 1)
	a.post(func() { got <- a.prefs.Dictionary.Notes })
	select {
	case text := <-got:
		return text, nil
	case <-ctx.Done():
		return "", ctx.Err()
	}
}

// setNotesForCommand replaces the personal dictionary with text, as
// saving the Dictionary page's Markdown does: the next dictation's prompt
// has it, with no restart.
func (a *app) setNotesForCommand(ctx context.Context, text string) error {
	if !utf8.ValidString(text) {
		return errors.New("the file is not UTF-8 text")
	}
	done := make(chan error, 1)
	a.post(func() { done <- a.commandSetNotes(text) })
	select {
	case err := <-done:
		return err
	case <-ctx.Done():
		return ctx.Err()
	}
}

// commandSetNotes saves a command's Markdown, unless the page holds an
// edit the user has not saved yet: its autosave would write over the
// command's text a moment later.
func (a *app) commandSetNotes(text string) error {
	notes := &a.dictUI.notes
	e := core.LogEntry{Time: time.Now(), Level: core.SeverityInfo, Source: dictionarySource,
		Message: fmt.Sprintf("saved the personal dictionary for the command line: %d bytes", len(text))}
	if notes.dirty {
		e.Level, e.Message = core.SeverityWarning, "the personal dictionary was not saved for the command line: it is being edited"
		a.logs.Append(e)
		return errors.New("the personal dictionary is being edited in Voxt; finish the edit there, then run the command again")
	}
	if text != a.prefs.Dictionary.Notes {
		a.updateSettings(func(s *settings.Settings) { s.Dictionary.Notes = text })
	}
	notes.text, notes.seen = text, text // an open page shows it at once
	a.logs.Append(e)
	return nil
}
