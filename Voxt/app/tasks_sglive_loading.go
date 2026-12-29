package main

import (
	"slices"

	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive"
)

// load keeps the local models that the gateway says are still loading. It needs
// mu.
func (l *sgliveLink) load(e sglive.Event) {
	l.loading = e.Loading
	if l.run != nil {
		l.run.touch()
	}
}

// loads reports whether the model that run's request waits for has not answered
// the gateway yet, for the task that spoke last. That is the router until the
// gateway says what it does with the request, and afterwards the model that sees
// the screen, if the request went to it.
func (l *sgliveLink) loads(run taskRun) bool {
	l.mu.Lock()
	defer l.mu.Unlock()
	r := l.run
	if r == nil || run != taskRun(r) {
		return false
	}
	if !r.turn.Routed() && slices.Contains(l.loading, "router") {
		return true
	}
	return slices.Contains(l.loading, "executor") && r.turn.Looking()
}
