package main

// Deleting a task: off the page, and the conversations DeepSeek Harness
// keeps of it. The files it made stay.

import (
	"log"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// know keeps the names of the conversations snap tells of: the task's own,
// another one if dsh lost that, and its subagents'.
func (item *taskItem) know(snap harness.Snapshot) {
	for _, id := range append([]string{snap.ID}, snap.Agents...) {
		if id != "" && !slices.Contains(item.sessions, id) {
			item.sessions = append(item.sessions, id)
		}
	}
}

// atRest: item can go. One at work, or with words on their way, cannot.
func (item *taskItem) atRest() bool { return !item.sending && !item.snap.State.Busy() }

// Bulk deletion leaves parked drafts available for review.
// A clear must supersede a pending read even if there is nothing on screen.
func (a *app) forgetTasks() int {
	a.discardUnreadTasks()
	n := 0
	for _, item := range slices.Clone(a.tasks.items) {
		if item.atRest() && item.waitingDraft == nil {
			a.forgetTask(item)
			n++
		}
	}
	return n
}

// Prune at rest only. A live service must keep its Stop button even if
// it has aged past the normal history limit.
func (a *app) pruneTasks(now time.Time) bool {
	if !a.tasks.loaded || !a.prefs.Privacy.KeepHistory {
		return false
	}
	h := a.prefs.History
	cutoff, limit := h.Cutoff(now), h.PerKind()
	if limit == 0 || limit > tasksKept {
		limit = tasksKept
	}
	kept := 0
	var expired []*taskItem
	for _, item := range a.tasks.items {
		if item.private {
			continue
		}
		end := item.snap.Ended
		tooOld := !end.IsZero() && end.Before(cutoff)
		// A file can still be loading before the first keystroke. Protect the
		// active editor just like a parked draft until it is cleared or sent.
		activeDraft := a.tasks.to == item.id && (a.tasksUI.draft != "" || a.tasks.selection.files != nil || a.tasks.selection.Text != "")
		if (tooOld || kept >= limit) && item.atRest() && !item.inserting && item.services == nil && item.waitingDraft == nil && !activeDraft {
			expired = append(expired, item)
			continue
		}
		kept++
	}
	for _, item := range expired {
		a.forgetTask(item)
	}
	return len(expired) > 0
}

// forgetTask deletes item, which is at rest; the caller saves the list.
func (a *app) forgetTask(item *taskItem) {
	a.stopTaskFile(item.id)
	forget := a.forgetting(item)
	item.detachRun() // forgetting closes the run before removing its files
	a.panelDrop(item.id)
	a.tasks.items = slices.DeleteFunc(a.tasks.items, func(other *taskItem) bool { return other == item })
	if a.tasks.to == item.id {
		a.tasks.to, a.tasks.problem = "", nil
		if a.tasksUI.draft != "" {
			a.showNotice(sessionNotice{text: i18n.T("The task was deleted. Its unsent draft was cleared."), warn: true})
		}
		a.showTaskDraft(waitingTaskDraft{})
	}
	a.tasks.forgets.Add(1) // closeTasks waits for it
	a.async(func() { defer a.tasks.forgets.Done(); forget() })
}

// forgetting deletes item's conversations, once its dsh has ended.
func (a *app) forgetting(item *taskItem) func() {
	run, names, sessions := item.run, &taskItem{sessions: slices.Clone(item.sessions)}, filepath.Join(a.taskHome(), "sessions")
	return func() {
		if run != nil {
			run.Close()
			names.know(run.Snapshot())
		}
		forgetConversations(sessions, names.sessions)
	}
}

// conversationName is a name of dsh's conversations: never a path.
var conversationName = regexp.MustCompile(`^[0-9A-Za-z-]+$`)

// forgetConversations deletes the conversations ids from dsh's sessions
// folder, which has a folder for each folder worked in, and one in that
// for each conversation.
func forgetConversations(sessions string, ids []string) {
	places, _ := os.ReadDir(sessions) // none before the first task
	for _, place := range places {
		for _, id := range ids {
			dir := filepath.Join(sessions, place.Name(), id)
			if _, err := os.Lstat(dir); err != nil || !place.IsDir() || !conversationName.MatchString(id) {
				continue
			}
			if err := os.RemoveAll(dir); err != nil {
				log.Printf("tasks: could not delete a conversation: %v", err)
			}
			_ = os.Remove(filepath.Dir(dir)) // the last one's folder; one with others in it stays
		}
	}
}
