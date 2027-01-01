package muse

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"strings"
	"sync/atomic"
	"time"

	"github.com/coder/websocket"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

var errFinalTimeout = errors.New("muse final timeout")

type stream struct {
	client   *Client
	conn     *websocket.Conn
	ctx      context.Context
	cancel   context.CancelCauseFunc
	events   chan asr.Event
	done     chan struct{}
	closed   atomic.Bool
	finished atomic.Pointer[time.Time]
}

// Open waits for a session ID before letting audio reach the socket.
func (c *Client) Open(ctx context.Context, req asr.StreamRequest) (asr.Stream, error) {
	if c.stream != nil && !*c.stream {
		return nil, asr.Errorf(ID, asr.KindConfig, "non-streaming upload was selected")
	}
	if req.SampleRate != 0 && req.SampleRate != asr.SampleRate {
		return nil, asr.Errorf(ID, asr.KindAudio, "expected 16 kHz PCM")
	}
	conn, _, err := asr.Dial(ctx, ID, c.realtime, asr.WSOptions{Client: c.ws})
	if err != nil {
		return nil, asr.HideKey(err, c.key)
	}
	handshake := struct {
		request
		Authorization     map[string]string `json:"authorization"`
		PartialMode       string            `json:"partialMode"`
		EmitAudioProgress bool              `json:"emitAudioProgress"`
	}{request: c.settings("PCM_16KHZ", req.Lang, req.Hints),
		Authorization: map[string]string{"accessToken": "Bearer " + c.key}, PartialMode: "CUMULATIVE"}
	payload, err := json.Marshal(handshake)
	if err != nil {
		_ = conn.CloseNow() // no session to finish
		return nil, asr.Errorf(ID, asr.KindConfig, "invalid handshake")
	}
	ackCtx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	err = conn.Write(ackCtx, websocket.MessageText, payload)
	if err == nil {
		var ack message
		ack, err = receive(ackCtx, conn)
		if err == nil && (ack.SessionID == "" || ack.Type != "") {
			err = asr.Errorf(ID, asr.KindProtocol, "expected a session ID")
		}
	}
	if err != nil {
		_ = conn.CloseNow() // rejected or timed out
		return nil, asr.HideKey(socketError(ctx, err), c.key)
	}
	streamCtx, stop := context.WithCancelCause(ctx)
	s := &stream{client: c, conn: conn, ctx: streamCtx, cancel: stop, events: make(chan asr.Event, 16), done: make(chan struct{})}
	go s.read()
	return s, nil
}

type message struct {
	Type, SessionID               string
	Transcript                    *string
	Final                         bool
	AudioProcessedMS              int64
	Message, ErrorType, ErrorCode string
}

func receive(ctx context.Context, conn *websocket.Conn) (message, error) {
	kind, body, err := conn.Read(ctx)
	if err != nil {
		return message{}, err
	}
	var m message
	if kind != websocket.MessageText || json.Unmarshal(body, &m) != nil {
		return message{}, asr.Errorf(ID, asr.KindProtocol, "expected a JSON text frame")
	}
	if m.Type == "error" {
		e := asr.Errorf(ID, asr.KindProtocol, "%s", asr.Clip(m.Message, 300))
		e.Code = cmp.Or(m.ErrorCode, m.ErrorType)
		switch m.ErrorType {
		case "authentication_error":
			e.Kind = asr.KindAuth
		case "rate_limit_error":
			e.Kind, e.Retryable = asr.KindQuota, true
		case "server_error":
			e.Kind, e.Retryable = asr.KindServer, true
		}
		return message{}, e
	}
	return m, nil
}

func socketError(ctx context.Context, err error) error {
	e := asr.WSError(ctx, ID, err)
	if ctx.Err() == nil {
		switch websocket.CloseStatus(err) {
		case websocket.StatusTryAgainLater:
			e.Kind, e.Retryable = asr.KindQuota, true
		case websocket.StatusPolicyViolation:
			// Muse also uses 1008 for invalid requests and audio pacing.
			reason := strings.ToLower(e.Detail)
			if e.Kind == asr.KindAuth && !strings.Contains(reason, "auth") && !strings.Contains(reason, "key") && !strings.Contains(reason, "token") {
				e.Kind = asr.KindProtocol
			}
		}
	}
	return e
}

func (s *stream) read() {
	defer close(s.done)
	defer close(s.events)
	defer s.cancel(nil)
	defer s.conn.CloseNow()
	var final asr.Result
	for {
		m, err := receive(s.ctx, s.conn)
		if err != nil {
			if s.closed.Load() {
				return
			}
			if websocket.CloseStatus(err) == websocket.StatusNormalClosure && final.Model != "" {
				s.events <- asr.Event{Kind: asr.EventFinal, Text: final.Text, Result: final}
			} else if context.Cause(s.ctx) == errFinalTimeout {
				s.events <- asr.Event{Kind: asr.EventError, Err: &asr.Error{Kind: asr.KindNetwork, Provider: ID, Detail: "no final result in time", Retryable: true}}
			} else {
				s.events <- asr.Event{Kind: asr.EventError, Err: asr.HideKey(socketError(s.ctx, err), s.client.key)}
			}
			return
		}
		if m.Type != "transcript" {
			continue
		}
		finished := s.finished.Load()
		if m.Transcript == nil || final.Model != "" || (m.Final && finished == nil) {
			s.events <- asr.Event{Kind: asr.EventError, Err: asr.Errorf(ID, asr.KindProtocol, "unexpected transcript")}
			return
		}
		if m.Final {
			final = asr.Result{Text: *m.Transcript, Model: s.client.model, Duration: time.Duration(m.AudioProcessedMS) * time.Millisecond, Latency: time.Since(*finished)}
			continue // drain through the server's normal close
		}
		// Cumulative partials replace one another. Reserve one slot for the terminal event.
		if len(s.events) < cap(s.events)-1 {
			s.events <- asr.Event{Kind: asr.EventPartial, Text: *m.Transcript}
		}
	}
}

func (s *stream) write(kind websocket.MessageType, data []byte) error {
	if s.closed.Load() {
		return asr.Errorf(ID, asr.KindCancelled, "the stream was closed")
	}
	if s.finished.Load() != nil {
		return asr.Errorf(ID, asr.KindProtocol, "the stream is finished")
	}
	if kind == websocket.MessageText {
		now := time.Now()
		s.finished.Store(&now)
	}
	if len(data) > 0 {
		if err := s.conn.Write(s.ctx, kind, data); err != nil {
			return asr.HideKey(socketError(s.ctx, err), s.client.key)
		}
	}
	return nil
}

func (s *stream) Send(pcm []byte) error {
	return s.write(websocket.MessageBinary, pcm)
}

func (s *stream) Finish() error {
	if err := s.write(websocket.MessageText, []byte(`{"type":"endStream"}`)); err != nil {
		return err
	}
	// Meetings consume Events directly. Bound the wait for a normal close
	// even when a relay has already forwarded the last transcript.
	timer := time.AfterFunc(s.client.finalTimeout, func() { s.cancel(errFinalTimeout) })
	context.AfterFunc(s.ctx, func() { timer.Stop() })
	return nil
}

func (s *stream) Events() <-chan asr.Event { return s.events }

func (s *stream) Close() {
	s.closed.Store(true)
	s.cancel(nil)
	<-s.done
}
