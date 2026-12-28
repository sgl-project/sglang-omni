package openai

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"time"

	"github.com/coder/websocket"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

const (
	realtimeSampleRate   = 24000
	realtimeCommitMinPCM = realtimeSampleRate * 2 / 10 // 100 ms of 24 kHz mono PCM16
	realtimeFinishWait   = 4 * time.Second
)

// SupportsRealtime reports whether an OpenAI-compatible endpoint and model
// can use the Realtime transcription API. A credential is checked separately.
func SupportsRealtime(endpoint, model string) bool {
	u, err := url.Parse(endpoint)
	if err != nil {
		return false
	}
	if strings.ToLower(u.Hostname()) != "api.openai.com" {
		return false
	}
	switch model {
	case "gpt-4o-mini-transcribe", "gpt-4o-transcribe", "whisper-1":
		return true
	default:
		return false
	}
}

func (c *Client) supportsRealtime() bool {
	if c.stream != nil && !*c.stream {
		return false
	}
	if c.Basic || strings.TrimSpace(c.key) == "" {
		return false
	}
	if c.realtimeEndpoint != "" {
		return true
	}
	return SupportsRealtime(c.endpoint, c.model)
}

func (c *Client) realtimeURL() (string, error) {
	if c.realtimeEndpoint != "" {
		return c.realtimeEndpoint, nil
	}
	u, err := url.Parse(c.endpoint)
	if err != nil {
		return "", err
	}
	switch u.Scheme {
	case "https":
		u.Scheme = "wss"
	case "http":
		u.Scheme = "ws"
	default:
		return "", fmt.Errorf("unsupported scheme %q", u.Scheme)
	}
	u.Path = "/v1/realtime"
	u.RawQuery = "intent=transcription"
	return u.String(), nil
}

// Open starts a live OpenAI Realtime Transcription WebSocket session so speech
// streams while the user speaks (eliminating multi-second batch ASR waits at Stop
// and feeding Speculative HeadStart with live partial transcripts).
func (c *Client) Open(ctx context.Context, req asr.StreamRequest) (asr.Stream, error) {
	if !c.supportsRealtime() {
		return nil, asr.Errorf(ID, asr.KindConfig, "realtime streaming not supported for endpoint %q / model %q", c.endpoint, c.model)
	}
	wsURL, err := c.realtimeURL()
	if err != nil {
		return nil, &asr.Error{Kind: asr.KindConfig, Provider: ID, Detail: "realtime url", Err: err}
	}
	headers := http.Header{
		"Authorization": []string{"Bearer " + c.key},
	}
	conn, _, err := websocket.Dial(ctx, wsURL, &websocket.DialOptions{
		HTTPClient: asr.WSClient(c.http),
		HTTPHeader: headers,
	})
	if err != nil {
		return nil, asr.HideKey(&asr.Error{Kind: asr.KindNetwork, Provider: ID, Retryable: true, Detail: "realtime dial", Err: err}, c.key)
	}
	conn.SetReadLimit(4 << 20)

	inRate := req.SampleRate
	if inRate <= 0 {
		inRate = asr.SampleRate
	}
	prompt := Prompt(req.Prompt, req.Hints)
	transcriptionCfg := map[string]any{
		"model": c.model,
	}
	if lang := isoLanguage(req.Lang); lang != "" {
		transcriptionCfg["language"] = lang
	}
	if prompt != "" {
		transcriptionCfg["prompt"] = prompt
	}
	updatePayload := map[string]any{
		"type": "session.update",
		"session": map[string]any{
			"type": "transcription",
			"audio": map[string]any{
				"input": map[string]any{
					"format": map[string]any{
						"type": "audio/pcm",
						"rate": realtimeSampleRate,
					},
					"transcription": transcriptionCfg,
					"turn_detection": map[string]any{
						"type":                "server_vad",
						"threshold":           0.45,
						"prefix_padding_ms":   250,
						"silence_duration_ms": 450,
					},
				},
			},
		},
	}
	initBytes, err := json.Marshal(updatePayload)
	if err != nil {
		conn.Close(websocket.StatusInternalError, "marshal")
		return nil, err
	}
	if err := conn.Write(ctx, websocket.MessageText, initBytes); err != nil {
		conn.Close(websocket.StatusAbnormalClosure, "init")
		return nil, asr.HideKey(&asr.Error{Kind: asr.KindNetwork, Provider: ID, Retryable: true, Detail: "realtime init", Err: err}, c.key)
	}

	readCtx, readCancel := context.WithCancel(ctx)
	finishWait := c.realtimeFinishWait
	if finishWait <= 0 {
		finishWait = realtimeFinishWait
	}
	s := &realtimeStream{
		conn:       conn,
		parent:     ctx,
		readCtx:    readCtx,
		readCancel: readCancel,
		model:      c.model,
		key:        c.key,
		inRate:     inRate,
		finishWait: finishWait,
		events:     make(chan asr.Event, 32),
		done:       make(chan struct{}),
		abandoned:  make(chan struct{}),
		completed:  make(map[string]string),
		deltas:     make(map[string]string),
		startedAt:  time.Now(),
	}
	go s.readLoop(readCtx)
	return s, nil
}

type realtimeStream struct {
	conn       *websocket.Conn
	parent     context.Context
	readCtx    context.Context
	readCancel context.CancelFunc
	model      string
	key        string
	inRate     int
	finishWait time.Duration
	events     chan asr.Event
	done       chan struct{}
	abandoned  chan struct{}

	writeMu sync.Mutex
	mu      sync.Mutex
	// Ordered item IDs as seen from server VAD / commits.
	itemOrder      []string
	seenItem       map[string]bool
	completed      map[string]string
	usageByItem    map[string]asr.Usage
	deltas         map[string]string
	uncommittedPCM int
	totalSentPCM   int
	finishing      bool
	finishNow      bool
	timedOut       bool
	commitErr      error
	commitPending  bool
	commitSent     bool
	awaitingItemID string
	closed         bool
	ended          bool
	startedAt      time.Time
	finishAt       time.Time
	closeOnce      sync.Once
	finishTimer    *time.Timer
}

var _ asr.Stream = (*realtimeStream)(nil)
var _ asr.Salvager = (*realtimeStream)(nil)

func (s *realtimeStream) Events() <-chan asr.Event { return s.events }

func (s *realtimeStream) Send(pcm []byte) error {
	if len(pcm) < 2 {
		return nil
	}
	pcm24 := resamplePCM16(pcm, s.inRate, realtimeSampleRate)
	if len(pcm24) == 0 {
		return nil
	}
	payload, err := json.Marshal(map[string]any{
		"type":  "input_audio_buffer.append",
		"audio": base64.StdEncoding.EncodeToString(pcm24),
	})
	if err != nil {
		return err
	}
	s.writeMu.Lock()
	defer s.writeMu.Unlock()
	ctx, cancel := context.WithTimeout(s.writeBaseCtx(), 5*time.Second)
	defer cancel()
	if err := s.conn.Write(ctx, websocket.MessageText, payload); err != nil {
		if s.parent != nil && s.parent.Err() != nil {
			return asr.HideKey(asr.WSError(s.parent, ID, err), s.key)
		}
		return asr.HideKey(&asr.Error{Kind: asr.KindNetwork, Provider: ID, Retryable: true, Detail: "realtime send", Err: err}, s.key)
	}
	s.mu.Lock()
	s.uncommittedPCM += len(pcm24)
	s.totalSentPCM += len(pcm24)
	s.mu.Unlock()
	return nil
}

func (s *realtimeStream) Finish() error {
	s.mu.Lock()
	if s.finishing || s.closed || s.ended {
		s.mu.Unlock()
		return nil
	}
	s.finishing = true
	s.finishAt = time.Now()
	needCommit := s.uncommittedPCM >= realtimeCommitMinPCM || (s.totalSentPCM >= realtimeCommitMinPCM && !s.allItemsCompletedLocked())
	if needCommit {
		s.commitPending = true
	}
	hasText := strings.TrimSpace(s.joinedLocked()) != ""
	allDone := s.allItemsCompletedLocked()
	if !needCommit && hasText && allDone {
		// All speech was already committed and transcribed by server VAD during pauses;
		// interrupt the reader so readLoop delivers EventFinal on its own goroutine.
		s.finishNow = true
		s.mu.Unlock()
		_ = s.conn.CloseNow()
		return nil
	}
	s.mu.Unlock()

	if needCommit {
		s.writeMu.Lock()
		// Before the write: the server's answer can arrive while Write is still returning.
		s.mu.Lock()
		s.commitSent = true
		s.mu.Unlock()
		ctx, cancel := context.WithTimeout(s.writeBaseCtx(), 5*time.Second)
		err := s.conn.Write(ctx, websocket.MessageText, []byte(`{"type":"input_audio_buffer.commit"}`))
		cancel()
		s.writeMu.Unlock()
		if err != nil {
			s.mu.Lock()
			if !s.closed && !s.ended {
				s.finishNow = true
				s.commitErr = err
			}
			s.mu.Unlock()
			_ = s.conn.CloseNow()
			return nil
		}
	}

	// Hard ceiling so Stop never hangs if the server has no trailing audio to transcribe.
	wait := s.finishWait
	if wait <= 0 {
		wait = realtimeFinishWait
	}
	s.mu.Lock()
	if s.closed || s.ended {
		s.mu.Unlock()
		return nil
	}
	var timer *time.Timer
	timer = time.AfterFunc(wait, func() {
		s.mu.Lock()
		if s.closed || s.ended || s.finishTimer != timer {
			s.mu.Unlock()
			return
		}
		s.timedOut = true
		s.mu.Unlock()
		_ = s.conn.CloseNow()
	})
	s.finishTimer = timer
	s.mu.Unlock()
	return nil
}

func (s *realtimeStream) Close() {
	s.closeOnce.Do(func() {
		s.mu.Lock()
		s.closed = true
		abandoned := s.abandonedChanLocked()
		timer := s.finishTimer
		s.finishTimer = nil
		cancel := s.readCancel
		s.mu.Unlock()
		close(abandoned)
		if timer != nil {
			timer.Stop()
		}
		if cancel != nil {
			cancel()
		}
		_ = s.conn.CloseNow()
	})
	<-s.done
}

func (s *realtimeStream) Salvage() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return strings.TrimSpace(s.joinedLocked())
}

func (s *realtimeStream) writeBaseCtx() context.Context {
	if s.readCtx != nil {
		return s.readCtx
	}
	return context.Background()
}

func (s *realtimeStream) abandonedChanLocked() chan struct{} {
	if s.abandoned == nil {
		s.abandoned = make(chan struct{})
	}
	return s.abandoned
}

func (s *realtimeStream) abandonedChan() <-chan struct{} {
	s.mu.Lock()
	ch := s.abandonedChanLocked()
	s.mu.Unlock()
	return ch
}

// deliverFinal is called only on readLoop so EventFinal delivery and close(s.events) are serialized.
func (s *realtimeStream) deliverFinal(abandoned <-chan struct{}) {
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return
	}
	text := strings.TrimSpace(s.joinedLocked())
	usage := s.transcriptionUsageLocked()
	lat := time.Since(s.finishAt)
	if s.finishAt.IsZero() {
		lat = time.Since(s.startedAt)
	}
	s.mu.Unlock()

	s.emitTerminal(asr.Event{
		Kind: asr.EventFinal,
		Text: text,
		Result: asr.Result{
			Text: text, Usage: usage,
			Model:   s.model,
			Latency: lat,
		},
	}, abandoned)
}

// emitTerminal delivers a final or error event on readLoop, never dropping it on a full buffer
// unless Close abandons the stream.
func (s *realtimeStream) emitTerminal(ev asr.Event, abandoned <-chan struct{}) {
	s.mu.Lock()
	closed := s.closed
	s.mu.Unlock()
	if closed {
		return
	}
	select {
	case <-abandoned:
		return
	default:
	}
	select {
	case s.events <- ev:
	case <-abandoned:
	}
}

func (s *realtimeStream) tryEmit(ev asr.Event) {
	// Reserve one slot so a terminal EventFinal/EventError can always be queued without blocking.
	if cap(s.events) > 1 && len(s.events) >= cap(s.events)-1 {
		return
	}
	select {
	case s.events <- ev:
	default:
	}
}

type rtServerEvent struct {
	Type       string          `json:"type"`
	ItemID     string          `json:"item_id"`
	Delta      string          `json:"delta"`
	Transcript string          `json:"transcript"`
	Usage      json.RawMessage `json:"usage"`
	Error      *struct {
		Code    string `json:"code"`
		Message string `json:"message"`
	} `json:"error"`
}

func (s *realtimeStream) readLoop(ctx context.Context) {
	abandoned := s.abandonedChan()
	parent := s.parent
	if parent == nil {
		parent = ctx
	}
	defer func() {
		s.mu.Lock()
		timer := s.finishTimer
		s.finishTimer = nil
		s.ended = true
		cancel := s.readCancel
		s.mu.Unlock()
		if timer != nil {
			timer.Stop()
		}
		if cancel != nil {
			cancel()
		}
		close(s.events)
		close(s.done)
		// Close asynchronously so an in-flight Write on s.conn cannot block Events closure.
		go func() { _ = s.conn.CloseNow() }()
	}()

	for {
		_, data, err := s.conn.Read(ctx)
		if err != nil {
			s.mu.Lock()
			closed := s.closed
			finishing := s.finishing
			finishNow := s.finishNow
			timedOut := s.timedOut
			commitPending := s.commitPending
			commitErr := s.commitErr
			allDone := s.allItemsCompletedLocked()
			text := strings.TrimSpace(s.joinedLocked())
			s.mu.Unlock()
			if closed {
				return
			}
			if parent.Err() != nil {
				s.emitTerminal(asr.Event{
					Kind: asr.EventError,
					Err:  asr.HideKey(asr.WSError(parent, ID, err), s.key),
				}, abandoned)
				return
			}
			st := websocket.CloseStatus(err)
			switch {
			case finishNow && commitErr != nil:
				s.emitTerminal(asr.Event{
					Kind: asr.EventError,
					Err:  asr.HideKey(&asr.Error{Kind: asr.KindNetwork, Provider: ID, Retryable: true, Detail: "realtime commit", Err: commitErr}, s.key),
				}, abandoned)
			case finishNow:
				s.deliverFinal(abandoned)
			case timedOut && (text != "" || (!commitPending && allDone)):
				s.deliverFinal(abandoned)
			case timedOut:
				s.emitTerminal(asr.Event{
					Kind: asr.EventError,
					Err:  &asr.Error{Kind: asr.KindNetwork, Provider: ID, Detail: "no final result in time", Retryable: true},
				}, abandoned)
			case finishing && !commitPending && allDone && (st == websocket.StatusNormalClosure || st == websocket.StatusGoingAway):
				s.deliverFinal(abandoned)
			default:
				s.emitTerminal(asr.Event{
					Kind: asr.EventError,
					Err:  asr.HideKey(asr.WSError(parent, ID, err), s.key),
				}, abandoned)
			}
			return
		}
		var ev rtServerEvent
		if err := json.Unmarshal(data, &ev); err != nil {
			continue
		}
		switch ev.Type {
		case "input_audio_buffer.committed":
			s.mu.Lock()
			s.uncommittedPCM = 0
			s.trackItemLocked(ev.ItemID)
			if s.finishing && s.commitSent {
				s.commitPending = false
				s.awaitingItemID = ev.ItemID
			}
			s.mu.Unlock()

		case "conversation.item.input_audio_transcription.delta":
			s.mu.Lock()
			s.trackItemLocked(ev.ItemID)
			s.deltas[ev.ItemID] += ev.Delta
			full := strings.TrimSpace(s.joinedLocked())
			s.mu.Unlock()
			if full != "" {
				s.tryEmit(asr.Event{Kind: asr.EventPartial, Text: full})
			}

		case "conversation.item.input_audio_transcription.completed":
			s.mu.Lock()
			s.trackItemLocked(ev.ItemID)
			s.completed[ev.ItemID] = strings.TrimSpace(ev.Transcript)
			if len(ev.Usage) > 0 {
				if s.usageByItem == nil {
					s.usageByItem = make(map[string]asr.Usage)
				}
				s.usageByItem[ev.ItemID] = parseSpeechUsage(ev.Usage)
			}
			piece := strings.TrimSpace(s.completedPrefixLocked())
			shouldFinish := s.finishing && !s.commitPending && s.allItemsCompletedLocked() && (s.awaitingItemID == "" || s.awaitingItemID == ev.ItemID)
			s.mu.Unlock()
			if piece != "" {
				s.tryEmit(asr.Event{Kind: asr.EventPiece, Text: piece})
			}
			if shouldFinish {
				s.deliverFinal(abandoned)
				return
			}

		case "conversation.item.input_audio_transcription.failed":
			code, msg := "transcription_failed", "realtime transcription failed"
			if ev.Error != nil {
				if ev.Error.Code != "" {
					code = ev.Error.Code
				}
				if ev.Error.Message != "" {
					msg = ev.Error.Message
				}
			}
			s.emitTerminal(asr.Event{
				Kind: asr.EventError,
				Err:  asr.HideKey(asr.Errorf(ID, asr.KindProtocol, "%s: %s", code, msg), s.key),
			}, abandoned)
			return

		case "error":
			code := ""
			msg := "realtime error"
			if ev.Error != nil {
				code = ev.Error.Code
				msg = ev.Error.Message
			}
			// Ignore harmless commit-empty error at Finish when earlier VAD turns already finished.
			if code == "input_audio_buffer_commit_empty" {
				s.mu.Lock()
				s.commitPending = false
				canFinish := s.allItemsCompletedLocked()
				s.mu.Unlock()
				if canFinish {
					s.deliverFinal(abandoned)
					return
				}
				continue
			}
			s.emitTerminal(asr.Event{
				Kind: asr.EventError,
				Err:  asr.HideKey(asr.Errorf(ID, asr.KindProtocol, "%s: %s", code, msg), s.key),
			}, abandoned)
			return
		}
	}
}
