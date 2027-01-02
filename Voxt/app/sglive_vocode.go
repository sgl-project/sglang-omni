package main

import (
	"fmt"
	"path/filepath"
	"strings"
	"time"
	"unicode"

	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive"
)

// Owned by the main thread. A restarted bar cannot address a previous bar's
// jobs, and a later turn sent manually in Vocode is not the delegated turn.
type vocodeSession struct {
	latest   int
	starting *taskItem
	notify   func(string)
}
type vocodeJob struct {
	start, number   int
	turn            time.Time
	cancelRequested bool
}

func (a *app) vocodeCurrent(item *taskItem) bool {
	job := item.delegation
	return job != nil && a.bar.vocode.notify != nil && job.start == a.bar.start && (job.turn.IsZero() || job.turn.Equal(item.snap.Started))
}

func (a *app) vocodeEnabled() bool {
	f := a.prefs.Features
	return f.TasksOn && f.TaskTold && !f.TaskToldSGLive && !a.tasks.sglive && !a.tasks.setup.busy
}

func (a *app) handleVocode(req sglive.VocodeRequest) {
	v := &a.bar.vocode
	if a.quitting || v.notify == nil || req.Number < 0 {
		return
	}
	if req.Tool == "delegate_to_vocode" {
		if req.Number <= v.latest {
			return
		}
		v.latest = req.Number
		words := strings.TrimSpace(req.Text)
		f := a.prefs.Features
		if words == "" || !a.vocodeEnabled() || a.taskModelProblem(nil) != nil {
			v.notify(i18n.T("Set up Vocode in Voxt before sending a background task."))
			return
		}
		if a.tasks.sending || v.starting != nil || a.sess.State.Live() {
			v.notify(i18n.T("Vocode is busy. Try again shortly."))
			return
		}
		// No selection, pending attachment, temporary grant or editable text from
		// the foreground draft may become part of this request.
		item := &taskItem{
			id: core.NewID(time.Now()), dir: a.tasksDir(), model: f.TaskModel,
			background: true,
			delegation: &vocodeJob{start: a.bar.start, number: req.Number},
		}
		v.starting = item
		a.vocodeStatus(item)
		a.sayToTask(item, words, "", false, "")
		if v.starting == item && !item.sending {
			a.vocodeStartFailed(item)
		}
		return
	}
	if req.Tool != "get_task_status" && req.Tool != "cancel_task" {
		return
	}
	number := req.Number
	if number == 0 {
		number = v.latest
	}
	var target *taskItem
	active := 0
	for _, item := range a.tasks.items {
		if !a.vocodeCurrent(item) {
			continue
		}
		if item.snap.State.Busy() {
			active++
		}
		if item.delegation.number == number {
			target = item
		}
	}
	if pending := v.starting; pending != nil {
		active++
		if pending.delegation.number == number {
			target = pending
		}
	}
	if target == nil || !a.prefs.Features.TasksOn {
		v.notify(i18n.T("No matching Vocode task in this session."))
		return
	}
	if req.Tool == "cancel_task" {
		if req.Number == 0 && active > 1 {
			v.notify(i18n.T("Say the Vocode task number to stop."))
			return
		}
		if target == v.starting {
			target.sendStopped = true
			target.delegation.cancelRequested = true
		} else if target.snap.State.Busy() && target.snap.State != harness.Stopping {
			if !target.delegation.cancelRequested {
				target.delegation.cancelRequested = true
				a.stopTask(target.id)
			}
			v.notify(fmt.Sprintf("Vocode #%d · %s", number, i18n.T("Stopping…")))
			return
		}
	}
	a.vocodeStatus(target)
}

func (a *app) vocodeStartFailed(item *taskItem) {
	v := &a.bar.vocode
	if v.starting != item {
		return
	}
	v.starting = nil
	if item.delegation.cancelRequested {
		status, _ := taskStatus(i18n.CurrentTranslator(), harness.Snapshot{State: harness.Stopped})
		v.notify(fmt.Sprintf("Vocode #%d · %s", item.delegation.number, status))
		return
	}
	v.notify(i18n.T("Vocode did not start the task. Check Vocode in Voxt."))
}

func (a *app) vocodeChanged(item *taskItem) {
	if !a.vocodeCurrent(item) {
		return
	}
	item.delegation.turn = item.snap.Started
	// The bar already acknowledged its own cancel command. A stop from
	// Vocode itself still needs this notification.
	if item.snap.State == harness.Stopping && item.delegation.cancelRequested {
		return
	}
	a.vocodeStatus(item)
}

func (a *app) vocodeStatus(item *taskItem) {
	status, _ := taskStatus(i18n.CurrentTranslator(), item.visibleSnapshot())
	if item == a.bar.vocode.starting {
		status = i18n.T("Starting…")
		if item.sendStopped {
			status = i18n.T("Stopping…")
		}
	}
	if path := a.vocodeFile(item); path != "" {
		status += " · " + path
	}
	a.bar.vocode.notify(fmt.Sprintf("Vocode #%d · %s", item.delegation.number, status))
}

// Only a completed, unshared folder scan can supply a result path. A model
// reply is never treated as a path, and no file is opened automatically.
func (a *app) vocodeFile(item *taskItem) string {
	if !a.vocodeCurrent(item) || item.private || !a.prefs.Privacy.KeepHistory || item.snap.State != harness.Waiting {
		return ""
	}
	for _, file := range item.files {
		name := file.To
		if name == "" {
			name = file.Path
		}
		if file.Kind == "deleted" || !filepath.IsLocal(name) || strings.IndexFunc(name, unicode.IsControl) >= 0 {
			continue
		}
		return homeShort(filepath.Join(item.dir, name), a.homeDir)
	}
	return ""
}
