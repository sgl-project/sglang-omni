package voxtcore

import (
	"context"
	"sync"
	"sync/atomic"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

// waitingContext closes waiting when a wait first asks for Done, so a test can cancel a wait that has begun.
type waitingContext struct {
	context.Context
	once    sync.Once
	waiting chan struct{}
}

func newWaitingContext() *waitingContext {
	return &waitingContext{Context: context.Background(), waiting: make(chan struct{})}
}

func (c *waitingContext) Done() <-chan struct{} {
	c.once.Do(func() { close(c.waiting) })
	return c.Context.Done()
}

// stuckStream is an ASR stream whose events never end; closing closes when it is closed.
type stuckStream struct {
	events  chan asr.Event
	closed  atomic.Bool
	closing chan struct{}
}

func (s *stuckStream) Send([]byte) error { return nil }
func (s *stuckStream) Finish() error     { return nil }
func (s *stuckStream) Close() { // intentionally does NOT close events!
	if !s.closed.Swap(true) {
		close(s.closing)
	}
}
func (s *stuckStream) Events() <-chan asr.Event { return s.events }
