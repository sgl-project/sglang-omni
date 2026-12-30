// Package soniox implements the Soniox real-time streaming speech-to-text
// WebSocket client (wss://stt-rt.soniox.com/transcribe-websocket).
//
// Wire protocol:
//
//   - Connect over WSS with Authorization: Bearer <api_key>
//   - Send one JSON config frame (model, audio_format=pcm_s16le, sample_rate,
//     num_channels=1, language_hints, context{terms,text}, enable_endpoint_detection)
//   - Stream raw 16-bit little-endian mono PCM as binary WebSocket frames
//   - Receive JSON frames with tokens[{text, is_final}] and finished:true
//   - Send an empty text frame ("") on Finish to flush final tokens
package soniox

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/coder/websocket"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

// ID is the provider's preset identifier.
const ID = "soniox"

// DefaultEndpoint is Soniox's real-time WebSocket endpoint.
const DefaultEndpoint = "wss://stt-rt.soniox.com/transcribe-websocket"

// DefaultModel is Soniox's flagship real-time multilingual streaming model.
const DefaultModel = "stt-rt-v6"

// Models lists Soniox's real-time streaming speech models for the model menu.
var Models = []string{
	"stt-rt-v6",
	"stt-rt-v4",
	"stt-rt-preview",
}

const (
	// 100 ms of 16 kHz mono PCM16 = 3200 bytes.
	frameBytes   = 3200
	finalTimeout = 15 * time.Second
)

// Client is a configured Soniox real-time + async batch ASR client. Goroutine-safe.
type Client struct {
	endpoint        string
	restEndpoint    string
	model           string
	key             string
	stream          *bool
	http            *http.Client
	restClient      *http.Client
	DisableRealtime bool
}

var _ asr.Streamer = (*Client)(nil)

// New validates cfg and returns a Soniox streaming ASR client.
func New(cfg asr.Config) (*Client, error) {
	key := strings.TrimSpace(cfg.Key)
	if key == "" {
		return nil, asr.Errorf(ID, asr.KindConfig, "no API key")
	}
	model := strings.TrimSpace(cfg.Model)
	if model == "" {
		model = DefaultModel
	}
	ep := strings.TrimSpace(cfg.Endpoint)
	if ep == "" {
		ep = DefaultEndpoint
	}
	if _, err := asr.CheckEndpoint(ID, ep, "wss"); err != nil {
		return nil, err
	}
	return &Client{
		endpoint:   ep,
		model:      model,
		key:        key,
		stream:     cfg.Stream,
		http:       asr.WSClient(cfg.HTTPClient),
		restClient: cfg.HTTPClient,
	}, nil
}

// Model returns the configured Soniox model ID.
func (c *Client) Model() string { return c.model }

// Caps reports both real-time WebSocket streaming (for live dictation) and fast
// async file transcription (for saved recordings & History retries), with native
// hotword terms and context prompt support.
func (c *Client) Caps() asr.Caps {
	return asr.Caps{
		File:   true,
		Stream: !c.DisableRealtime && (c.stream == nil || *c.stream),
		Hints:  true,
		Prompt: true,
	}
}

type startConfig struct {
	Model                    string         `json:"model"`
	AudioFormat              string         `json:"audio_format"`
	SampleRate               int            `json:"sample_rate"`
	NumChannels              int            `json:"num_channels"`
	LanguageHints            []string       `json:"language_hints,omitempty"`
	LanguageHintsStrict      bool           `json:"language_hints_strict,omitempty"`
	Context                  *contextConfig `json:"context,omitempty"`
	EnableEndpointDetection  bool           `json:"enable_endpoint_detection,omitempty"`
	EnableSpeakerDiarization bool           `json:"enable_speaker_diarization,omitempty"`
}

type contextConfig struct {
	Terms []string `json:"terms,omitempty"`
	Text  string   `json:"text,omitempty"`
}

// flexSpeaker unmarshals Soniox speaker tags whether sent as string ("1") or integer (1).
type flexSpeaker string

func (f *flexSpeaker) UnmarshalJSON(data []byte) error {
	s := strings.TrimSpace(string(data))
	if s == "" || s == "null" {
		*f = ""
		return nil
	}
	var str string
	if err := json.Unmarshal(data, &str); err == nil {
		*f = flexSpeaker(strings.TrimSpace(str))
		return nil
	}
	var num int
	if err := json.Unmarshal(data, &num); err == nil {
		*f = flexSpeaker(fmt.Sprintf("%d", num))
		return nil
	}
	*f = flexSpeaker(strings.Trim(s, `"`))
	return nil
}

type serverToken struct {
	Text    string      `json:"text"`
	IsFinal bool        `json:"is_final"`
	Speaker flexSpeaker `json:"speaker,omitempty"`
	StartMS int64       `json:"start_ms,omitempty"`
	EndMS   int64       `json:"end_ms,omitempty"`
}

type serverMessage struct {
	Tokens       []serverToken `json:"tokens"`
	Finished     bool          `json:"finished"`
	ErrorCode    int           `json:"error_code"`
	ErrorType    string        `json:"error_type"`
	ErrorMessage string        `json:"error_message"`
}

func buildStartConfig(model string, req asr.StreamRequest) startConfig {
	rate := req.SampleRate
	if rate <= 0 {
		rate = asr.SampleRate
	}
	cfg := startConfig{
		Model:                    model,
		AudioFormat:              "pcm_s16le",
		SampleRate:               rate,
		NumChannels:              1,
		EnableEndpointDetection:  true,
		EnableSpeakerDiarization: req.EnableSpeakerDiarization,
	}
	if langs := resolveLanguageHints(req.Lang, req.LanguageHints); len(langs) > 0 {
		cfg.LanguageHints = langs
		cfg.LanguageHintsStrict = true
	}
	var terms []string
	seen := map[string]bool{}
	for _, h := range req.Hints {
		h = strings.TrimSpace(h)
		if h == "" || seen[h] {
			continue
		}
		seen[h] = true
		terms = append(terms, h)
	}
	prompt := strings.TrimSpace(req.Prompt)
	if len(terms) > 0 || prompt != "" {
		cfg.Context = &contextConfig{Terms: terms, Text: prompt}
	}
	return cfg
}

func normalizeLang(lang string) string {
	lang = strings.ToLower(strings.TrimSpace(lang))
	if lang == "" {
		return ""
	}
	if idx := strings.IndexAny(lang, "-_"); idx >= 0 {
		lang = lang[:idx]
	}
	// Soniox handles Cantonese and Mandarin varieties under "zh".
	switch lang {
	case "yue", "cmn", "wuu", "nan", "hak":
		return "zh"
	}
	if len(lang) != 2 {
		return ""
	}
	return lang
}

func resolveLanguageHints(primary string, extra []string) []string {
	var out []string
	seen := make(map[string]bool, 1+len(extra))
	add := func(raw string) {
		code := normalizeLang(raw)
		if code == "" || seen[code] {
			return
		}
		seen[code] = true
		out = append(out, code)
	}
	add(primary)
	for _, h := range extra {
		add(h)
	}
	return out
}

// isControlToken filters Soniox's internal endpoint/finalization markers
// (e.g. "<end>", "<fin>") so they never leak into transcripts.
func isControlToken(tok string) bool {
	return tok == "<end>" || tok == "<fin>"
}

// Open dials Soniox's real-time WebSocket endpoint and sends the initial JSON config.
func (c *Client) Open(ctx context.Context, req asr.StreamRequest) (asr.Stream, error) {
	if c.stream != nil && !*c.stream {
		return nil, asr.Errorf(ID, asr.KindConfig, "non-streaming upload was selected")
	}
	if req.SampleRate <= 0 {
		req.SampleRate = asr.SampleRate
	}
	h := http.Header{}
	h.Set("Authorization", "Bearer "+c.key)
	conn, _, err := asr.Dial(ctx, ID, c.endpoint, asr.WSOptions{Client: c.http, Header: h})
	if err != nil {
		return nil, asr.HideKey(err, c.key)
	}
	cfgBytes, err := json.Marshal(buildStartConfig(c.model, req))
	if err != nil {
		conn.Close(websocket.StatusInternalError, "marshal")
		return nil, asr.Errorf(ID, asr.KindConfig, "marshal config: %v", err)
	}
	if err := conn.Write(ctx, websocket.MessageText, cfgBytes); err != nil {
		conn.Close(websocket.StatusNormalClosure, "init failed")
		return nil, asr.HideKey(asr.WSError(ctx, ID, err), c.key)
	}

	s := &stream{
		ctx:        ctx,
		conn:       conn,
		model:      c.model,
		rate:       req.SampleRate,
		key:        c.key,
		events:     make(chan asr.Event, 32),
		done:       make(chan struct{}),
		readerDone: make(chan struct{}),
	}
	s.rechunk.Size = frameBytes
	go s.read()
	return s, nil
}

type stream struct {
	ctx        context.Context
	conn       *websocket.Conn
	model      string
	rate       int
	key        string
	events     chan asr.Event
	done       chan struct{}
	readerDone chan struct{}
	closeOnce  sync.Once

	rechunk    asr.Rechunk
	sent       atomic.Int64
	finishing  atomic.Bool
	finishedAt atomic.Int64
	timedOut   atomic.Bool
	timerMu    sync.Mutex
	timer      *time.Timer
}

func (s *stream) Events() <-chan asr.Event { return s.events }

func (s *stream) Send(pcm []byte) error {
	if len(pcm) == 0 {
		return nil
	}
	select {
	case <-s.done:
		return &asr.Error{Kind: asr.KindCancelled, Provider: ID, Detail: "stream closed"}
	default:
	}
	for _, frame := range s.rechunk.Add(pcm) {
		if err := s.writeBinary(frame); err != nil {
			return err
		}
	}
	return nil
}

func (s *stream) writeBinary(frame []byte) error {
	s.sent.Add(int64(len(frame)))
	if err := s.conn.Write(s.ctx, websocket.MessageBinary, frame); err != nil {
		return asr.HideKey(asr.WSError(s.ctx, ID, err), s.key)
	}
	return nil
}

func (s *stream) Finish() error {
	if rem := s.rechunk.Rest(); len(rem) > 0 {
		if err := s.writeBinary(rem); err != nil {
			return err
		}
	}
	s.finishing.Store(true)
	s.finishedAt.Store(time.Now().UnixNano())
	s.timerMu.Lock()
	s.timer = time.AfterFunc(finalTimeout, func() {
		s.timedOut.Store(true)
		s.Close()
	})
	s.timerMu.Unlock()

	// Empty frame signals end-of-audio per Soniox WebSocket spec.
	if err := s.conn.Write(s.ctx, websocket.MessageText, []byte{}); err != nil {
		return asr.HideKey(asr.WSError(s.ctx, ID, err), s.key)
	}
	return nil
}

func (s *stream) Close() {
	s.closeOnce.Do(func() {
		s.timerMu.Lock()
		if s.timer != nil {
			s.timer.Stop()
		}
		s.timerMu.Unlock()
		close(s.done)
		_ = s.conn.Close(websocket.StatusNormalClosure, "close")
	})
}

func (s *stream) read() {
	defer close(s.readerDone)
	defer close(s.events)
	defer s.Close()

	var settled strings.Builder
	var settledTokens []serverToken
	var lastEmitted string
	var lastSegKey string

	for {
		typ, data, err := s.conn.Read(s.ctx)
		if err != nil {
			if s.timedOut.Load() {
				s.emit(asr.Event{
					Kind: asr.EventError,
					Err:  &asr.Error{Kind: asr.KindNetwork, Provider: ID, Detail: "timed out waiting for final transcript", Retryable: true},
				})
				return
			}
			// If we already sent Finish and have accumulated text, treat graceful close as Final.
			if s.finishing.Load() && strings.TrimSpace(settled.String()) != "" {
				s.emitFinal(strings.TrimSpace(settled.String()), buildSpeakerSegments(settledTokens, nil))
				return
			}
			select {
			case <-s.done:
				return
			default:
			}
			s.emit(asr.Event{Kind: asr.EventError, Err: asr.HideKey(asr.WSError(s.ctx, ID, err), s.key)})
			return
		}
		if typ != websocket.MessageText || len(data) == 0 {
			continue
		}
		// Reset finish idle timer whenever the server reports active decoding progress.
		if s.finishing.Load() {
			s.timerMu.Lock()
			if s.timer != nil {
				s.timer.Reset(finalTimeout)
			}
			s.timerMu.Unlock()
		}
		var msg serverMessage
		if err := json.Unmarshal(data, &msg); err != nil {
			continue
		}
		if msg.ErrorCode != 0 || msg.ErrorMessage != "" {
			code := msg.ErrorType
			if code == "" && msg.ErrorCode != 0 {
				code = fmt.Sprintf("%d", msg.ErrorCode)
			}
			detail := msg.ErrorMessage
			if detail == "" {
				detail = "soniox error"
			}
			status := msg.ErrorCode
			if status == 0 {
				status = http.StatusBadGateway
			}
			s.emit(asr.Event{
				Kind: asr.EventError,
				Err:  asr.HideKey(asr.HTTPError(ID, status, code, detail), s.key),
			})
			return
		}

		var provisional strings.Builder
		var provisionalTokens []serverToken
		for _, tok := range msg.Tokens {
			if isControlToken(tok.Text) {
				continue
			}
			if tok.IsFinal {
				settled.WriteString(tok.Text)
				settledTokens = append(settledTokens, tok)
			} else {
				provisional.WriteString(tok.Text)
				provisionalTokens = append(provisionalTokens, tok)
			}
		}

		current := strings.TrimSpace(settled.String() + provisional.String())
		segs := buildSpeakerSegments(settledTokens, provisionalTokens)
		segKey := speakerSegmentsKey(segs)
		if current != "" && (current != lastEmitted || segKey != lastSegKey) && !msg.Finished {
			lastEmitted = current
			lastSegKey = segKey
			s.emit(asr.Event{
				Kind: asr.EventPartial,
				Text: current,
				Result: asr.Result{
					Text:     current,
					Segments: segs,
				},
			})
		}

		if msg.Finished {
			finalText := strings.TrimSpace(settled.String() + provisional.String())
			finalSegs := segs
			if len(provisionalTokens) > 0 {
				allFinal := make([]serverToken, 0, len(settledTokens)+len(provisionalTokens))
				allFinal = append(allFinal, settledTokens...)
				allFinal = append(allFinal, provisionalTokens...)
				finalSegs = buildSpeakerSegments(allFinal, nil)
			}
			s.emitFinal(finalText, finalSegs)
			return
		}
	}
}

func (s *stream) emitFinal(text string, segments []asr.SpeakerSegment) {
	var lat time.Duration
	if t0 := s.finishedAt.Load(); t0 > 0 {
		lat = time.Since(time.Unix(0, t0))
	}
	dur := time.Duration(float64(s.sent.Load()) / float64(s.rate*2) * float64(time.Second))
	s.emit(asr.Event{
		Kind: asr.EventFinal,
		Text: text,
		Result: asr.Result{
			Text:     text,
			Model:    s.model,
			Duration: dur,
			Latency:  lat,
			Segments: segments,
		},
	})
}

func normalizeSonioxSpeaker(raw flexSpeaker) string {
	s := strings.TrimSpace(string(raw))
	if s == "" {
		return ""
	}
	lower := strings.ToLower(s)
	if strings.HasPrefix(lower, "s") && len(lower) > 1 {
		return lower
	}
	if _, err := strconv.Atoi(s); err == nil {
		if s == "0" {
			return "s1"
		}
		return "s" + s
	}
	return lower
}

func buildSpeakerSegments(settled, provisional []serverToken) []asr.SpeakerSegment {
	total := len(settled) + len(provisional)
	if total == 0 {
		return nil
	}
	hasSpeaker := false
	for _, tok := range settled {
		if tok.Speaker != "" {
			hasSpeaker = true
			break
		}
	}
	if !hasSpeaker {
		for _, tok := range provisional {
			if tok.Speaker != "" {
				hasSpeaker = true
				break
			}
		}
	}
	if !hasSpeaker {
		return nil
	}
	var out []asr.SpeakerSegment
	appendTok := func(tok serverToken, isFinal bool) {
		sp := normalizeSonioxSpeaker(tok.Speaker)
		start := time.Duration(max(tok.StartMS, 0)) * time.Millisecond
		end := time.Duration(max(tok.EndMS, tok.StartMS)) * time.Millisecond
		if len(out) > 0 && out[len(out)-1].Final == isFinal && (sp == "" || out[len(out)-1].Speaker == sp) {
			last := &out[len(out)-1]
			last.Text += tok.Text
			if end > last.End {
				last.End = end
			}
			if last.Start == 0 && start > 0 {
				last.Start = start
			}
			return
		}
		if sp == "" && len(out) > 0 {
			sp = out[len(out)-1].Speaker
		}
		out = append(out, asr.SpeakerSegment{
			Start:   start,
			End:     end,
			Speaker: sp,
			Text:    tok.Text,
			Final:   isFinal,
		})
	}
	for _, tok := range settled {
		appendTok(tok, true)
	}
	for _, tok := range provisional {
		appendTok(tok, false)
	}
	trimmed := out[:0]
	for _, seg := range out {
		seg.Text = strings.TrimSpace(seg.Text)
		if seg.Text == "" {
			continue
		}
		trimmed = append(trimmed, seg)
	}
	return trimmed
}

func speakerSegmentsKey(segs []asr.SpeakerSegment) string {
	if len(segs) == 0 {
		return ""
	}
	var b strings.Builder
	for _, seg := range segs {
		b.WriteString(seg.Speaker)
		b.WriteByte(':')
		if seg.Final {
			b.WriteByte('1')
		} else {
			b.WriteByte('0')
		}
		b.WriteByte(':')
		b.WriteString(seg.Text)
		b.WriteByte('|')
	}
	return b.String()
}

func (s *stream) emit(ev asr.Event) {
	select {
	case s.events <- ev:
	case <-s.done:
	}
}
