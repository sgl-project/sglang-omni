package session

import "time"

func (r *run) recordStopAt(at time.Time) time.Time {
	r.stopAtMu.Lock()
	defer r.stopAtMu.Unlock()
	if r.stopAt.IsZero() {
		r.stopAt = at
	}
	return r.stopAt
}

func (r *run) stoppedAt() time.Time {
	r.stopAtMu.Lock()
	defer r.stopAtMu.Unlock()
	return r.stopAt
}

func (r *run) stopRecording() {
	r.stopOnce.Do(func() {
		r.recordStopAt(r.now())
		close(r.stop)
	})
}
