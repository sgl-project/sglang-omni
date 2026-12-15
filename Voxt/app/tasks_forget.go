package main

// Deleting a task: off the page, and the conversations DeepSeek Harness
// keeps of it. The files it made stay.

import (
	"log"
	"os"
	"path/filepath"
	"regexp"
	"slices"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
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

// forgetTasks deletes every task at rest and returns how many; the caller
// saves the list.
func (a *app) forgetTasks() int {
	n := 0
	for _, item := range slices.Clone(a.tasks.items) {
		if item.atRest() {
			a.forgetTask(item)
			n++
		}
	}
	return n
}

// forgetTask deletes item, which is at rest; the caller saves the list.
func (a *app) forgetTask(item *taskItem) {
	forget := a.forgetting(item)
	a.leaveTaskRun(item)
	a.panelDrop(item.id)
	a.tasks.items = slices.DeleteFunc(a.tasks.items, func(other *taskItem) bool { return other == item })
	if a.tasks.to == item.id {
		a.tasks.to = ""
	}
	a.tasks.forgets.Add(1) // closeTasks waits for it
	a.async(func() { defer a.tasks.forgets.Done(); forget() })
}

// forgetting deletes item's conversations, once its dsh has ended.
func (a *app) forgetting(item *taskItem) func() {
	run, names, sessions := item.run, &taskItem{sessions: slices.Clone(item.sessions)}, filepath.Join(a.harnessDir(), "home", "sessions")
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
