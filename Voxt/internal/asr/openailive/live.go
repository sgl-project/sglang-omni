// Package openailive sends one dictation per OpenAI Realtime transcription
// session. The OpenAI-compatible multipart service keeps its own settings.
package openailive

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"slices"
	"strings"
	"sync/atomic"
	"time"

	"github.com/coder/websocket"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/lang"
)

const (
	ID              = "openai-live"
	DefaultEndpoint = "wss://api.openai.com/v1/realtime?intent=transcription"
	DefaultModel    = "gpt-live-transcribe"
	prefix          = "conversation.item.input_audio_transcription."
)

// Client opens a separate WebSocket for each recording.
type Client struct {
	endpoint, model, key string
	ws                   *http.Client
	finalTimeout         time.Duration
}

// New validates the address before any credentials leave the device.
func New(cfg asr.Config) (*Client, error) {
	key := strings.TrimSpace(cfg.Key)
	if key == "" {
		return nil, asr.Errorf(ID, asr.KindConfig, "no API key")
	}
	u, err := asr.CheckEndpoint(ID, cmp.Or(strings.TrimSpace(cfg.Endpoint), DefaultEndpoint), "wss")
	if err != nil {
		return nil, err
	}
	q := u.Query()
	if q.Has("model") || (q.Has("intent") && q.Get("intent") != "transcription") {
		return nil, asr.Errorf(ID, asr.KindConfig, "expected a transcription endpoint without a model parameter")
	}
	q.Set("intent", "transcription")
	u.RawQuery = q.Encode()
	ws := asr.WSClient(cfg.HTTPClient)
	ws.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	return &Client{
		endpoint: u.String(), model: cmp.Or(strings.TrimSpace(cfg.Model), DefaultModel),
		key: key, ws: ws, finalTimeout: asr.FinalTimeout,
	}, nil
}

func (c *Client) Caps() asr.Caps { return asr.Caps{Stream: true, Prompt: true, Hints: true} }

// Close discards the recording. Cancellation by the caller of Open must
// instead report KindCancelled through Events.
var (
	errDiscard = errors.New("dictation discarded")
	errNoFinal = errors.New("no final result in time")
	errBadPCM  = errors.New("empty or incomplete PCM audio")
)

type stream struct {
	client *Client
	conn   *websocket.Conn
	ctx    context.Context
	cancel context.CancelCauseFunc
	done   chan struct{}
	events chan asr.Event // single writer, one replaceable preview

	// Only the sender touches pcm. The reader needs the commit time to
	// reject premature completions and measure time to the final text.
	pcm         converter
	committedAt atomic.Pointer[time.Time]
}

type session struct {
	Type  string `json:"type"`
	Audio struct {
		Input struct {
			Format struct {
				Type string `json:"type"`
				Rate int    `json:"rate"`
			} `json:"format"`
			Transcription struct {
				Model     string   `json:"model"`
				Prompt    string   `json:"prompt,omitempty"`
				Languages []string `json:"languages,omitempty"`
				Keywords  []string `json:"keywords,omitempty"`
			} `json:"transcription"`
			TurnDetection *struct{} `json:"turn_detection"` // explicitly null for manual commit
		} `json:"input"`
	} `json:"audio"`
}

// https://developers.openai.com/api/docs/guides/realtime-transcription
func (c *Client) configure(ctx context.Context, conn *websocket.Conn, req asr.StreamRequest) error {
	cfg := session{Type: "transcription"}
	input := &cfg.Audio.Input
	input.Format.Type, input.Format.Rate = "audio/pcm", 24000
	tr := &input.Transcription
	tr.Model, tr.Prompt = c.model, req.Prompt
	// An unsupported language rejects the whole session. Voxt canonicalizes
	// regional tags to a base language and keeps Cantonese distinct.
	for _, tag := range append([]string{req.Lang}, req.OtherLanguages...) {
		code := lang.Canonical(tag)
		if (len(code) == 2 || code == "yue") && !slices.Contains(tr.Languages, code) {
			tr.Languages = append(tr.Languages, code)
		}
	}
	for _, hint := range req.Hints {
		if term := strings.TrimSpace(hint); term != "" && !strings.ContainsAny(term, "<>\r\n") {
			tr.Keywords = append(tr.Keywords, term)
		}
	}
	update := map[string]any{"type": "session.update", "session": cfg}
	if err := write(ctx, conn, update); err != nil {
		return err
	}
	for {
		m, err := receive(ctx, conn)
		if err != nil {
			return err
		}
		switch m.Type {
		case "session.created":
			continue
		case "session.updated":
			// The server reports the effective configuration. Optional format
			// fields may be absent, but conflicting settings cannot be used.
			if m.Session == nil || m.Session.Type != cfg.Type {
				return asr.Errorf(ID, asr.KindProtocol, "expected a transcription session")
			}
			got := m.Session.Audio.Input
			if got.TurnDetection != nil || (got.Format.Type != "" && got.Format.Type != input.Format.Type) ||
				(got.Format.Rate != 0 && got.Format.Rate != input.Format.Rate) {
				return asr.Errorf(ID, asr.KindProtocol, "expected 24 kHz PCM with manual commit")
			}
			if model := got.Transcription.Model; model != c.model && !strings.HasPrefix(model, c.model+"-") {
				return asr.Errorf(ID, asr.KindProtocol, "unexpected transcription model")
			}
			return nil
		default:
			return asr.Errorf(ID, asr.KindProtocol, "expected session.updated")
		}
	}
}

// Open waits for the server to accept manual turn boundaries before streaming.
func (c *Client) Open(ctx context.Context, req asr.StreamRequest) (asr.Stream, error) {
	if req.SampleRate != 0 && req.SampleRate != asr.SampleRate {
		return nil, asr.Errorf(ID, asr.KindAudio, "expected 16 kHz PCM")
	}
	header := http.Header{"Authorization": {"Bearer " + c.key}}
	conn, _, err := asr.Dial(ctx, ID, c.endpoint, asr.WSOptions{Client: c.ws, Header: header})
	if err != nil {
		return nil, asr.HideKey(err, c.key)
	}
	setup, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	if err = c.configure(setup, conn, req); err != nil {
		_ = conn.CloseNow() // no active stream
		return nil, c.socketError(setup, err)
	}
	child, stop := context.WithCancelCause(ctx)
	s := &stream{
		client: c, conn: conn, ctx: child, cancel: stop,
		done: make(chan struct{}), events: make(chan asr.Event, 1),
	}
	go s.read()
	return s, nil
}

type message struct {
	Type, Delta string
	Session     *session
	Item        string `json:"item_id"`
	Transcript  *string
	Error       struct{ Code, Type string }
}

// A close reason can echo private context in both Detail and the wrapped
// error. Keep the status and retry classification, without the server text.
func (c *Client) socketError(ctx context.Context, err error) error {
	e := asr.WSError(ctx, ID, err)
	if websocket.CloseStatus(err) != -1 {
		e.Detail, e.Err = "the service closed the connection early", nil
	}
	return asr.HideKey(e, c.key)
}

func receive(ctx context.Context, conn *websocket.Conn) (message, error) {
	kind, body, err := conn.Read(ctx)
	var m message
	if err != nil {
		return m, err
	}
	if kind != websocket.MessageText || json.Unmarshal(body, &m) != nil || m.Type == "" {
		return m, asr.Errorf(ID, asr.KindProtocol, "expected a JSON event")
	}
	if m.Type == "error" || m.Type == prefix+"failed" {
		// A server message can quote the recognition prompt or dictionary.
		e := asr.Errorf(ID, asr.KindProtocol, "the service rejected the transcription request")
		// Keep recognized codes only. A relay can put arbitrary text
		// in code and type as well as in message.
		code := m.Error.Code
		switch {
		case code == "invalid_api_key" || m.Error.Type == "authentication_error":
			e.Kind = asr.KindAuth
			if code == "invalid_api_key" {
				e.Code = code
			}
		case code == "insufficient_quota":
			e.Kind, e.Code = asr.KindQuota, code
		case code == "rate_limit_exceeded" || m.Error.Type == "rate_limit_error":
			e.Kind, e.Code, e.Retryable = asr.KindQuota, "rate_limit_exceeded", true
		case code == "server_error" || m.Error.Type == "server_error":
			e.Kind, e.Code, e.Retryable = asr.KindServer, "server_error", true
		case code == "model_not_found" || code == "invalid_value" || code == "unsupported_parameter":
			e.Kind, e.Code = asr.KindConfig, code
		}
		return m, e
	}
	return m, nil
}

// The reader publishes cumulative text. Remove a stale preview before
// sending its replacement so a slow UI never holds up the socket.
func (s *stream) publish(ev asr.Event) {
	select {
	case <-s.events:
	default:
	}
	if context.Cause(s.ctx) != errDiscard {
		s.events <- ev
	}
}

func (s *stream) read() {
	defer close(s.done)
	defer close(s.events)
	defer s.cancel(nil)
	defer s.conn.CloseNow()

	result, err := s.transcript()
	switch context.Cause(s.ctx) {
	case nil:
	case errNoFinal:
		err = &asr.Error{Provider: ID, Kind: asr.KindNetwork, Detail: errNoFinal.Error(), Retryable: true}
	case errBadPCM:
		err = asr.Errorf(ID, asr.KindAudio, "%s", errBadPCM)
	default:
		err = s.ctx.Err()
	}
	if err != nil {
		s.publish(asr.Event{Kind: asr.EventError, Err: s.client.socketError(s.ctx, err)})
		return
	}
	s.publish(asr.Event{Kind: asr.EventFinal, Text: result.Text, Result: result})
}

// With server VAD off there is just one input item. Completion and
// acknowledgment may arrive in either order. Only a matched pair is a Final.
func (s *stream) transcript() (asr.Result, error) {
	var item string
	var text strings.Builder
	var committed bool
	var final *string
	for {
		m, err := receive(s.ctx, s.conn)
		if err != nil {
			return asr.Result{}, err
		}
		switch m.Type {
		case prefix + "delta", prefix + "completed", "input_audio_buffer.committed":
		default:
			continue
		}
		if m.Item == "" || (item != "" && item != m.Item) {
			return asr.Result{}, asr.Errorf(ID, asr.KindProtocol, "unexpected transcription item")
		}
		item = m.Item
		if m.Type == prefix+"delta" {
			if final == nil && m.Delta != "" {
				text.WriteString(m.Delta)
				s.publish(asr.Event{Kind: asr.EventPartial, Text: text.String()})
			}
			continue
		}
		end := s.committedAt.Load()
		if end == nil {
			return asr.Result{}, asr.Errorf(ID, asr.KindProtocol, "unexpected end of turn")
		}
		if m.Type == "input_audio_buffer.committed" {
			committed = true
		} else {
			if m.Transcript == nil {
				return asr.Result{}, asr.Errorf(ID, asr.KindProtocol, "missing final transcript")
			}
			final = m.Transcript
		}
		if committed && final != nil {
			return asr.Result{Text: *final, Model: s.client.model, Latency: time.Since(*end)}, nil
		}
	}
}

func write(ctx context.Context, conn *websocket.Conn, event any) error {
	b, err := json.Marshal(event)
	if err != nil {
		return asr.Errorf(ID, asr.KindProtocol, "invalid client event")
	}
	return conn.Write(ctx, websocket.MessageText, b)
}

func (s *stream) send(pcm []byte, finish bool) error {
	if context.Cause(s.ctx) == errDiscard {
		return asr.Errorf(ID, asr.KindCancelled, "the stream was closed")
	}
	if s.committedAt.Load() != nil {
		return asr.Errorf(ID, asr.KindProtocol, "the stream is finished")
	}
	if finish {
		if !s.pcm.started || s.pcm.odd {
			s.cancel(errBadPCM) // unblock callers waiting for Events after a failed Finish
			return asr.Errorf(ID, asr.KindAudio, "%s", errBadPCM)
		}
		// Bound the flush, commit and both server events, including when
		// the caller keeps the recording context alive indefinitely.
		timer := time.AfterFunc(s.client.finalTimeout, func() { s.cancel(errNoFinal) })
		context.AfterFunc(s.ctx, func() { timer.Stop() })
	}
	data := s.pcm.convert(pcm, finish)
	if len(data) > 0 {
		// json.Marshal encodes []byte as base64.
		if err := write(s.ctx, s.conn, map[string]any{"type": "input_audio_buffer.append", "audio": data}); err != nil {
			return s.client.socketError(s.ctx, err)
		}
	}
	if finish {
		now := time.Now()
		s.committedAt.Store(&now)
		if err := write(s.ctx, s.conn, map[string]string{"type": "input_audio_buffer.commit"}); err != nil {
			return s.client.socketError(s.ctx, err)
		}
	}
	return nil
}

func (s *stream) Send(pcm []byte) error {
	// Live frames are usually 100 ms. Bound larger writes too, including
	// the base64 expansion, well below the service's 15 MiB event limit.
	for len(pcm) > asr.BytesPerSecond {
		if err := s.send(pcm[:asr.BytesPerSecond], false); err != nil {
			return err
		}
		pcm = pcm[asr.BytesPerSecond:]
	}
	return s.send(pcm, false)
}

func (s *stream) Finish() error            { return s.send(nil, true) }
func (s *stream) Events() <-chan asr.Event { return s.events }
func (s *stream) Close() {
	s.cancel(errDiscard)
	<-s.done
}
