package meeting

import (
	"cmp"
	"context"
	"sync"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

type liveFakeStreamer struct {
	mu      sync.Mutex
	streams []*liveFakeStream
	reqs    []asr.StreamRequest
	partial string // partial text each Send reports; "" means "line"
	endAll  bool   // every stream has ended as it opens
	heard   string // the language each Final reports
	refuse  bool   // every Open after the first fails
}

func (f *liveFakeStreamer) Caps() asr.Caps { return asr.Caps{Stream: true} }

func (f *liveFakeStreamer) Open(_ context.Context, req asr.StreamRequest) (asr.Stream, error) {
	f.mu.Lock()
	refused := f.refuse && len(f.streams) > 0
	if refused {
		f.reqs = append(f.reqs, req)
	}
	f.mu.Unlock()
	if refused {
		return nil, &asr.Error{Kind: asr.KindProtocol, Detail: "refused"}
	}
	s := &liveFakeStream{events: make(chan asr.Event, 8), partial: f.partial, heard: f.heard}
	if f.endAll {
		s.done = true
		close(s.events)
	}
	if s.partial == "" {
		s.partial = "line"
	}
	f.mu.Lock()
	f.streams = append(f.streams, s)
	f.reqs = append(f.reqs, req)
	f.mu.Unlock()
	return s, nil
}

type liveFakeStream struct {
	mu      sync.Mutex
	data    []byte
	closed  bool
	done    bool
	events  chan asr.Event
	partial string
	final   string // the Final's text; "" means "line"
	heard   string // the Final's language
}

func (s *liveFakeStream) Send(pcm []byte) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed || s.done {
		return &asr.Error{Kind: asr.KindProtocol, Detail: "ended"}
	}
	s.data = append(s.data, pcm...)
	select {
	case s.events <- asr.Event{Kind: asr.EventPartial, Text: s.partial}:
	default:
	}
	return nil
}

func (s *liveFakeStream) Finish() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.done {
		return nil
	}
	s.done = true
	final := cmp.Or(s.final, "line")
	s.events <- asr.Event{Kind: asr.EventFinal, Text: final, Result: asr.Result{Text: final, Lang: s.heard}}
	close(s.events)
	return nil
}

func (s *liveFakeStream) Close() {
	s.mu.Lock()
	s.closed = true
	s.mu.Unlock()
}

func (s *liveFakeStream) Events() <-chan asr.Event { return s.events }

type tickingClock struct {
	mu sync.Mutex
	t  time.Time
}

func (c *tickingClock) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.t
}

func (c *tickingClock) advance(d time.Duration) {
	c.mu.Lock()
	c.t = c.t.Add(d)
	c.mu.Unlock()
}
