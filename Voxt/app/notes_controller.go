package main

import (
	"context"
	"errors"
	"slices"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

type notesState struct {
	nv   notesView
	nvUI notesLocalUI
}

type notesView struct {
	list    []store.Note
	read    bool
	seq     int
	loading bool
	err     string
	view    notesViewState
	viewKey notesViewCacheKey
}

type notesViewCacheKey struct {
	seq         int
	locale      string
	loading     bool
	problems    string
	minute      int64
	location    string
	zoneOffset  int
	keys        string
	recording   keyRecording
	edit        notesEditViewState
	readingFont string
}

func (a *app) loadNotes() {
	notes := &a.nv
	notes.seq++
	notes.loading = true
	seq := notes.seq
	repo := a.lib.store.Notes()
	a.async(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		list, err := repo.List(ctx)
		a.post(func() {
			notes := &a.nv
			if seq != notes.seq {
				return
			}
			notes.loading, notes.read = false, true
			if err != nil {
				notes.err = err.Error()
				return
			}
			notes.list, notes.err = list, ""
		})
	})
}

func (a *app) prepareNotesPage() {
	if !a.nv.read && !a.nv.loading {
		a.loadNotes()
	}
}

func (a *app) notesPageModel(now time.Time) notesViewState {
	local := &a.nvUI
	current := a.prefs.Features.Note.Keys
	_, zoneOffset := now.Zone()
	problems := uitext.HotkeyProblemsFor(i18n.CurrentTranslator(), a.prefs.Features, hotkey.Note)[0]
	font := settings.ResolveFont(a.prefs.Appearance.Font)
	key := notesViewCacheKey{
		seq: a.nv.seq, locale: i18n.Locale(), loading: a.nv.loading, problems: strings.Join(problems, "\x00"),
		minute: now.Unix() / 60, location: now.Location().String(), zoneOffset: zoneOffset,
		keys: current, recording: a.keyRec.keyRecording,
		edit: notesEditViewState{ID: local.editID, Draft: local.draft, Saving: local.saving}, readingFont: font,
	}
	if key != a.nv.viewKey {
		a.nv.view = buildNotesViewState(i18n.CurrentTranslator(), notesViewStateInput{
			Notes: a.nv.list, Read: a.nv.read, Loading: a.nv.loading, Error: a.nv.err,
			Features: a.prefs.Features, HotkeysInstalled: a.hotkeys.Installed, ReadingFont: font, Now: now, Recording: key.recording, Edit: key.edit,
		})
		a.nv.viewKey = key
	}
	return a.nv.view
}

func (a *app) copyNote(text string) { a.copyFeatureText(text) }

func (a *app) saveAnswerNote() {
	if !a.answer.open || strings.TrimSpace(a.answer.text) == "" {
		return
	}
	now := time.Now()
	note := store.Note{ID: core.NewID(now), Text: a.answer.text, CreatedAt: now, AppName: a.answer.target.Name}
	repo := a.lib.store.Notes()
	a.async(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		err := repo.Put(ctx, note)
		a.post(func() {
			if err != nil {
				a.toast(i18n.T("Could not save the note: %v", err))
				return
			}
			a.loadNotes()
			a.toast(i18n.T("Saved to Notes"))
		})
	})
}

// saveNoteEdit saves text as the note id, keeping its time and source app.
func (a *app) saveNoteEdit(id, text string) {
	index := slices.IndexFunc(a.nv.list, func(note store.Note) bool { return note.ID == id })
	if index < 0 {
		return
	}
	note := a.nv.list[index]
	note.Text = text
	a.nvUI.saving = true
	repo := a.lib.store.Notes()
	a.async(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		err := repo.Put(ctx, note)
		a.post(func() {
			local := &a.nvUI
			local.saving = false
			if err != nil {
				a.toast(i18n.T("Could not save the note: %v", err))
				return
			}
			if local.editID == note.ID {
				local.editID, local.draft = "", ""
			}
			a.loadNotes()
		})
	})
}

func (a *app) deleteDictionaryNote(id, text string) {
	a.deleteNote(store.Note{ID: id, Text: text})
}

func (a *app) deleteNote(note store.Note) {
	repo := a.lib.store.Notes()
	a.async(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		err := repo.Delete(ctx, note.ID)
		a.post(func() {
			if err != nil && !errors.Is(err, core.ErrNotFound) {
				a.toast(i18n.T("Could not delete the note: %v", err))
				return
			}
			a.toast(i18n.T("Deleted “%s”", noteExcerpt(note.Text)))
			a.loadNotes()
		})
	})
}
