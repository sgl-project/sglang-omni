package main

import (
	"slices"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// A task keeps this state until a check confirms that no services remain.
type taskServices struct {
	urls     map[int]string
	list     []harness.Service
	checking bool
	stopping int
	problem  string
}

// checkTaskServices refreshes the card, optionally stopping one service first.
func (a *app) checkTaskServices(id string, stop *taskServiceViewState) {
	item := a.task(id)
	if item == nil || item.run == nil || item.snap.State.Busy() {
		return
	}
	state := &taskServices{checking: true}
	if stop != nil {
		previous := item.services
		if item.sending || previous == nil || previous.stopping != 0 || !slices.Contains(previous.list, stop.target) {
			return
		}
		state.list, state.stopping = previous.list, stop.PID
	}
	item.services = state
	answer := item.snap.Result
	run := item.run
	a.async(func() {
		var stopErr error
		if stop != nil {
			stopErr = run.StopService(stop.target)
		}
		list, err := run.Services()
		urls := taskServiceURLs(list, answer)
		a.post(func() {
			if item.services != state || item.run != run || item.snap.State.Busy() {
				return // The next turn owns the card now.
			}
			state.checking, state.stopping = false, 0
			state.list, state.urls = list, urls
			if err != nil {
				state.list = nil
				state.problem = i18n.T("Could not check background services.")
			} else if stopErr != nil {
				state.problem = i18n.T("Could not confirm that process %d stopped.", stop.PID)
			} else if len(list) == 0 {
				item.services = nil
			}
			a.syncTaskPanel()
		})
	})
}
