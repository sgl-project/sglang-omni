package main

import (
	"errors"
	"slices"
	"strconv"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/foldersnap"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

type taskUndo struct {
	files          []undoFileViewState
	message, saved string
}

// Keep the exact path and turn for the confirmation, even if the panel
// and the Tasks page are open on different files from the same turn.
type undoFileViewState struct {
	Name, Kind string
	target     *foldersnap.Undo
	turn       time.Time
}

// Escape paths and bind actions off the UI thread. A card can contain
// thousands of files, but displays only a handful at a time.
func undoChoices(turn time.Time, files []foldersnap.Undo) taskUndo {
	var u taskUndo
	for i := range files {
		f := &files[i]
		u.files = append(u.files, undoFileViewState{Name: strconv.Quote(f.Path), Kind: f.Kind, target: f, turn: turn})
	}
	return u
}

func (a *app) undoTaskFile(id string, file undoFileViewState) {
	item := a.task(id)
	if item == nil || a.tasks.sending || !item.atRest() || !file.turn.Equal(item.snap.Started) {
		return
	}
	i := slices.Index(item.undo.files, file)
	if i < 0 {
		return
	}
	for _, other := range a.tasks.items {
		if !other.atRest() || other.before != nil || other.services != nil && len(other.services.list) > 0 {
			item.undo.message = i18n.T("Wait for running tasks to finish and stop their background services before undoing changes.")
			return
		}
	}
	a.tasks.sending, item.sending = true, true
	a.async(func() {
		saved, err := file.target.Apply(item.dir)
		a.post(func() {
			a.tasks.sending, item.sending = false, false
			if a.task(id) != item || !file.turn.Equal(item.snap.Started) {
				return
			}
			u := &item.undo
			u.saved = saved
			switch {
			case errors.Is(err, foldersnap.ErrChanged):
				// note (Xinhao Tan): every retry fails the same check, so the file leaves the list.
				u.files = slices.Delete(u.files, i, i+1)
				u.message = i18n.T("The file or backup changed. Voxt could not undo this change.")
			case err != nil:
				u.message = i18n.T("Could not finish undoing the change. Check the folder and backup.")
			default:
				u.files = slices.Delete(u.files, i, i+1)
				u.message = i18n.T("Undid the change to %s.", file.Name)
			}
			a.syncTaskPanel()
		})
	})
}
