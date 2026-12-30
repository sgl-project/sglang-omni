package local

import (
	"context"
	"sync/atomic"

	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
)

// WrapChat returns c scheduled on q: user-class calls run at once;
// background calls yield to users, are cancelled on a user's arrival and
// retry at most once after that user finishes when no delta was emitted.
func (q *Queue) WrapChat(c Chat) Chat {
	if q == nil || c == nil {
		return c
	}
	return &chatWrap{c: c, q: q}
}

type chatWrap struct {
	c Chat
	q *Queue
}

func (w *chatWrap) Chat(ctx context.Context, req llm.Request) (llm.Response, error) {
	if !IsBackground(ctx) {
		ad, err := w.q.acquire(ctx, false, 0, false)
		if err != nil {
			return llm.Response{}, err
		}
		defer ad.release()
		return w.c.Chat(ctx, req)
	}
	budget, hasBudget := budgetOf(ctx)
	for attempt := 0; ; attempt++ {
		ad, err := w.q.acquire(ctx, true, budget, hasBudget)
		if err != nil {
			return llm.Response{}, err
		}
		r := req
		var emitted atomic.Bool
		if req.OnDelta != nil {
			r.OnDelta = func(s string) {
				emitted.Store(true)
				req.OnDelta(s)
			}
		}
		resp, err := w.c.Chat(ad.ctx, r)
		preempted := ad.preempted()
		ad.release()
		if err == nil || !preempted || ctx.Err() == context.Canceled {
			return resp, err
		}
		if attempt >= 1 || emitted.Load() {
			// No blind retry over a partial draft (the summary layer
			// retries once with a fresh builder); never loop on users.
			return llm.Response{}, ErrPreempted
		}
	}
}

// Prefill forwards prompt prefill (warm-up stays user-class, unqueued).
func (w *chatWrap) Prefill(ctx context.Context, req llm.Request) error {
	if p, ok := w.c.(llm.Prefiller); ok {
		return p.Prefill(ctx, req)
	}
	return nil
}

// CanPrefill reports whether the wrapped model really prefills.
func (w *chatWrap) CanPrefill() bool {
	if _, ok := w.c.(llm.Prefiller); !ok {
		return false
	}
	if pc, ok := w.c.(llm.PrefillCapability); ok {
		return pc.CanPrefill()
	}
	return true
}

// Connect forwards connection warm-up.
func (w *chatWrap) Connect(ctx context.Context) error {
	if c, ok := w.c.(llm.Connector); ok {
		return c.Connect(ctx)
	}
	return nil
}
