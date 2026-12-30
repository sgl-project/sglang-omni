package local

import (
	"context"
	"errors"
	"sync"
	"time"
)

type backgroundKey struct{}

// Background marks ctx's calls as meeting background work, which yields
// to user-class requests. Calls are user-class unless marked.
func Background(ctx context.Context) context.Context {
	return context.WithValue(ctx, backgroundKey{}, true)
}

// IsBackground reports whether ctx was marked with Background.
func IsBackground(ctx context.Context) bool {
	return ctx != nil && ctx.Value(backgroundKey{}) == true
}

// ErrPreempted is a background LLM call's result when a user request
// preempted it and it was not retried transparently (deltas already went
// to the caller, or its one retry was preempted too). The meeting summary
// layer retries it once with a fresh draft.
var ErrPreempted = errors.New("local: background request preempted")

// Queue is the scheduler user-priority local ASR and local LLM calls
// share. User-class calls admit at once (running beside other users) and,
// on the first concurrent user, cancel admitted preemptible background
// calls. Background calls admit once no user call is admitted. One Queue
// is shared by local ASR and local LLM services. Goroutine-safe.
type Queue struct {
	mu      sync.Mutex
	users   int
	changed chan struct{}
	bg      map[*bgCall]struct{}
}

type bgCall struct {
	preempted bool // under Queue.mu
	cancel    context.CancelFunc
}

// NewQueue returns a queue with no active calls.
func NewQueue() *Queue {
	return &Queue{changed: make(chan struct{}), bg: map[*bgCall]struct{}{}}
}

// admission is one call's place on a Queue and its run context.
type admission struct {
	q         *Queue
	user      bool
	b         *bgCall // set for preemptible background admissions
	ctx       context.Context
	cancel    context.CancelFunc
	stopTimer context.CancelFunc
	after     func() bool
	released  bool
}

func budgetOf(ctx context.Context) (time.Duration, bool) {
	dl, ok := ctx.Deadline()
	if !ok {
		return 0, false
	}
	return time.Until(dl), true
}

// acquire admits ctx on q. Budget is the caller's timeout budget captured
// before queueing; a background call's run context starts that full budget
// once admitted, and propagates only real cancellation (never an ordinary
// parent deadline).
func (q *Queue) acquire(ctx context.Context, preemptible bool, budget time.Duration, hasBudget bool) (*admission, error) {
	if !IsBackground(ctx) {
		q.mu.Lock()
		ad := &admission{q: q, user: true}
		q.users++
		if q.users == 1 {
			for b := range q.bg {
				b.preempted = true
				b.cancel()
			}
		}
		q.notifyLocked()
		q.mu.Unlock()
		return ad, nil
	}
	if ctx.Err() == context.Canceled {
		return nil, context.Canceled
	}
	manual := make(chan struct{})
	stopManual := context.AfterFunc(ctx, func() {
		if ctx.Err() == context.Canceled {
			close(manual)
		}
	})
	defer stopManual()
	for {
		q.mu.Lock()
		if ctx.Err() == context.Canceled {
			q.mu.Unlock()
			return nil, context.Canceled
		}
		if q.users == 0 {
			ad := q.newAdmission(ctx, budget, hasBudget)
			if preemptible {
				ad.b = &bgCall{cancel: ad.cancel}
				q.bg[ad.b] = struct{}{}
			}
			q.mu.Unlock()
			return ad, nil
		}
		changed := q.changed
		q.mu.Unlock()
		select {
		case <-changed:
		case <-manual:
			return nil, context.Canceled
		}
	}
}

// newAdmission builds runCtx (q.mu held): ctx's values, a fresh budget
// timer and manual-cancellation propagation, no parent deadline.
func (q *Queue) newAdmission(ctx context.Context, budget time.Duration, hasBudget bool) *admission {
	runCtx, cancel := context.WithCancel(context.WithoutCancel(ctx))
	ad := &admission{q: q, ctx: runCtx, cancel: cancel}
	if hasBudget {
		ad.ctx, ad.stopTimer = context.WithTimeout(runCtx, budget)
	}
	ad.after = context.AfterFunc(ctx, func() {
		if ctx.Err() == context.Canceled {
			cancel()
		}
	})
	return ad
}

func (ad *admission) preempted() bool {
	ad.q.mu.Lock()
	defer ad.q.mu.Unlock()
	return ad.b != nil && ad.b.preempted
}

func (ad *admission) release() {
	ad.q.mu.Lock()
	if ad.released {
		ad.q.mu.Unlock()
		return
	}
	ad.released = true
	if ad.user {
		ad.q.users--
		ad.q.notifyLocked()
	}
	if ad.b != nil {
		delete(ad.q.bg, ad.b)
	}
	ad.q.mu.Unlock()
	if ad.after != nil {
		ad.after()
	}
	if ad.stopTimer != nil {
		ad.stopTimer()
	}
	if ad.cancel != nil {
		ad.cancel()
	}
}

func (q *Queue) notifyLocked() {
	close(q.changed)
	q.changed = make(chan struct{})
}
