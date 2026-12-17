package ane

import (
	"context"
	"fmt"
	"sync"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

// stream is one stream of a process; Send, Finish and Close never wait for
// the reader.
type stream struct {
	p      *proc
	id     byte
	stereo bool      // PCM16LE stereo (Engine.Stereo)
	spk    *speakers // its meeting's numbering (StreamRequest.Speakers)
	events chan asr.Event
	done   chan struct{}

	mu    sync.Mutex
	last  string // the latest text, for Salvage
	bytes int64  // the audio sent
}

func (st *stream) Send(pcm []byte) error {
	if st.ended() {
		return nil
	}
	st.mu.Lock()
	st.bytes += int64(len(pcm))
	st.mu.Unlock()
	if st.stereo {
		return st.p.write('S', st.id, pcm)
	}
	return st.p.write('A', st.id, pcm)
}

func (st *stream) Finish() error {
	if st.ended() {
		return nil
	}
	return st.p.write('F', st.id, nil)
}

func (st *stream) Close() { st.end(asr.Event{}, true) }

func (st *stream) Events() <-chan asr.Event { return st.events }

// SetChannels tells a stereo stream which channels carry audio ('C').
func (st *stream) SetChannels(mic, system bool) error {
	if !st.stereo || st.ended() {
		return nil
	}
	var mask byte
	if mic {
		mask |= 1
	}
	if system {
		mask |= 2
	}
	return st.p.write('C', st.id, []byte{mask})
}

// Salvage returns the latest text: committed sentences plus the latest partial.
func (st *stream) Salvage() string {
	st.mu.Lock()
	defer st.mu.Unlock()
	return st.last
}

func (st *stream) ended() bool {
	select {
	case <-st.done:
		return true
	default:
		return false
	}
}

// sent is how much audio the stream was sent.
func (st *stream) sent() time.Duration {
	st.mu.Lock()
	defer st.mu.Unlock()
	n := st.bytes / 2
	if st.stereo {
		n /= 2
	}
	return time.Duration(n) * time.Second / asr.SampleRate
}

// send delivers a partial or a piece.
func (st *stream) send(ev asr.Event) {
	st.mu.Lock()
	defer st.mu.Unlock()
	if st.ended() {
		return
	}
	st.last = ev.Text
	st.push(ev)
}

// push puts ev on events without blocking. When the channel is full, a
// partial is dropped; any other event replaces the oldest one, which is safe
// because piece and final text include all earlier pieces. Caller holds st.mu.
func (st *stream) push(ev asr.Event) {
	for {
		select {
		case st.events <- ev:
			return
		default:
		}
		if ev.Kind == asr.EventPartial {
			return
		}
		select {
		case <-st.events:
		default:
		}
	}
}

// end delivers the last event (none when Kind is 0) and closes events;
// abandon also tells the process to drop the stream.
func (st *stream) end(last asr.Event, abandon bool) {
	st.mu.Lock()
	defer st.mu.Unlock()
	if st.ended() {
		return
	}
	close(st.done)
	if st.p.forget(st) && abandon {
		_ = st.p.write('X', st.id, nil) // a process that died has nothing to drop
	}
	if last.Kind != 0 {
		st.push(last)
	}
	close(st.events)
}

// Transcribe recognises a recording as one stream: its sentences joined.
func (e *Engine) Transcribe(ctx context.Context, req asr.FileRequest) (asr.Result, error) {
	if req.Format != "pcm" {
		return asr.Result{}, &asr.Error{Kind: asr.KindConfig, Provider: provider, Detail: fmt.Sprintf("format %q, want pcm", req.Format)}
	}
	s, err := e.Open(ctx, asr.StreamRequest{SampleRate: req.SampleRate, Lang: req.Lang})
	if err != nil {
		return asr.Result{}, err
	}
	defer s.Close()
	if err := s.Send(req.Audio); err != nil {
		return asr.Result{}, err
	}
	if err := s.Finish(); err != nil {
		return asr.Result{}, err
	}
	for ev := range s.Events() {
		switch ev.Kind {
		case asr.EventFinal:
			return ev.Result, nil
		case asr.EventError:
			return asr.Result{}, ev.Err
		}
	}
	return asr.Result{}, &asr.Error{Kind: asr.KindServer, Provider: provider, Detail: "no final"}
}
