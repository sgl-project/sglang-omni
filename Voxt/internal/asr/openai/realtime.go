package openai

import (
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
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

	s := &realtimeStream{
		conn:      conn,
		model:     c.model,
		key:       c.key,
		inRate:    inRate,
		events:    make(chan asr.Event, 32),
		done:      make(chan struct{}),
		completed: make(map[string]string),
		deltas:    make(map[string]string),
		startedAt: time.Now(),
	}
	go s.readLoop(ctx)
	return s, nil
}

type realtimeStream struct {
	conn   *websocket.Conn
	model  string
	key    string
	inRate int
	events chan asr.Event
	done   chan struct{}

	writeMu sync.Mutex
	mu      sync.Mutex
	// Ordered item IDs as seen from server VAD / commits.
	itemOrder       []string
	seenItem        map[string]bool
	completed       map[string]string
	deltas          map[string]string
	uncommittedPCM  int
	totalSentPCM    int
	finishing       bool
	commitPending   bool
	commitSent      bool
	awaitingItemID  string
	closed          bool
	startedAt       time.Time
	finishAt        time.Time
	closeOnce       sync.Once
	finishTimerStop func()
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
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := s.conn.Write(ctx, websocket.MessageText, payload); err != nil {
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
	if s.finishing || s.closed {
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
	s.mu.Unlock()

	if needCommit {
		s.writeMu.Lock()
		// Before the write: the server's answer can arrive while Write is still returning.
		s.mu.Lock()
		s.commitSent = true
		s.mu.Unlock()
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		err := s.conn.Write(ctx, websocket.MessageText, []byte(`{"type":"input_audio_buffer.commit"}`))
		cancel()
		s.writeMu.Unlock()
		if err != nil {
			s.emitFinalAndClose()
			return nil
		}
	} else if hasText && allDone {
		// All speech was already committed and transcribed by server VAD during pauses!
		s.emitFinalAndClose()
		return nil
	}

	// Hard ceiling so Stop never hangs if the server has no trailing audio to transcribe.
	t := time.AfterFunc(realtimeFinishWait, func() {
		s.emitFinalAndClose()
	})
	s.mu.Lock()
	s.finishTimerStop = func() { t.Stop() }
	s.mu.Unlock()
	return nil
}

func (s *realtimeStream) Close() {
	s.closeOnce.Do(func() {
		s.mu.Lock()
		s.closed = true
		stop := s.finishTimerStop
		s.mu.Unlock()
		if stop != nil {
			stop()
		}
		_ = s.conn.Close(websocket.StatusNormalClosure, "done")
	})
	<-s.done
}

func (s *realtimeStream) Salvage() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return strings.TrimSpace(s.joinedLocked())
}

func (s *realtimeStream) emitFinalAndClose() {
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return
	}
	text := strings.TrimSpace(s.joinedLocked())
	lat := time.Since(s.finishAt)
	if s.finishAt.IsZero() {
		lat = time.Since(s.startedAt)
	}
	s.mu.Unlock()

	if text != "" {
		s.tryEmit(asr.Event{
			Kind: asr.EventFinal,
			Text: text,
			Result: asr.Result{
				Text:    text,
				Model:   s.model,
				Latency: lat,
			},
		})
	}
	_ = s.conn.Close(websocket.StatusNormalClosure, "final")
}

func (s *realtimeStream) tryEmit(ev asr.Event) {
	select {
	case s.events <- ev:
	default:
	}
}

func (s *realtimeStream) trackItemLocked(id string) {
	if id == "" {
		return
	}
	if s.seenItem == nil {
		s.seenItem = make(map[string]bool)
	}
	if !s.seenItem[id] {
		s.seenItem[id] = true
		s.itemOrder = append(s.itemOrder, id)
	}
}

func (s *realtimeStream) allItemsCompletedLocked() bool {
	for _, id := range s.itemOrder {
		if _, ok := s.completed[id]; !ok {
			return false
		}
	}
	return true
}

func (s *realtimeStream) joinedLocked() string {
	var parts []string
	for _, id := range s.itemOrder {
		if t := strings.TrimSpace(s.completed[id]); t != "" {
			parts = append(parts, t)
		} else if d := strings.TrimSpace(s.deltas[id]); d != "" {
			parts = append(parts, d)
		}
	}
	return joinSegments(parts)
}

func joinSegments(parts []string) string {
	if len(parts) == 0 {
		return ""
	}
	var b strings.Builder
	for i, p := range parts {
		if i > 0 {
			prev := []rune(parts[i-1])
			cur := []rune(p)
			if len(prev) > 0 && len(cur) > 0 && needsSpaceBetween(prev[len(prev)-1], cur[0]) {
				b.WriteByte(' ')
			}
		}
		b.WriteString(p)
	}
	return b.String()
}

func needsSpaceBetween(a, b rune) bool {
	if a == ' ' || b == ' ' || a == '\n' || b == '\n' {
		return false
	}
	isCJK := func(r rune) bool {
		return (r >= 0x4E00 && r <= 0x9FFF) || (r >= 0x3000 && r <= 0x303F) || (r >= 0xFF00 && r <= 0xFFEF)
	}
	return !isCJK(a) || !isCJK(b)
}

type rtServerEvent struct {
	Type       string `json:"type"`
	ItemID     string `json:"item_id"`
	Delta      string `json:"delta"`
	Transcript string `json:"transcript"`
	Error      *struct {
		Code    string `json:"code"`
		Message string `json:"message"`
	} `json:"error"`
}

func (s *realtimeStream) readLoop(ctx context.Context) {
	defer func() {
		s.mu.Lock()
		stop := s.finishTimerStop
		s.closed = true
		s.mu.Unlock()
		if stop != nil {
			stop()
		}
		close(s.events)
		close(s.done)
	}()

	for {
		_, data, err := s.conn.Read(ctx)
		if err != nil {
			s.mu.Lock()
			finishing := s.finishing
			text := strings.TrimSpace(s.joinedLocked())
			s.mu.Unlock()
			if !finishing && !errors.Is(err, context.Canceled) && text == "" {
				s.tryEmit(asr.Event{
					Kind: asr.EventError,
					Err:  asr.HideKey(&asr.Error{Kind: asr.KindNetwork, Provider: ID, Retryable: true, Detail: "realtime read", Err: err}, s.key),
				})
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
			full := strings.TrimSpace(s.joinedLocked())
			shouldFinish := s.finishing && !s.commitPending && s.allItemsCompletedLocked() && (s.awaitingItemID == "" || s.awaitingItemID == ev.ItemID)
			s.mu.Unlock()
			if full != "" {
				s.tryEmit(asr.Event{Kind: asr.EventPiece, Text: full})
			}
			if shouldFinish {
				s.emitFinalAndClose()
				return
			}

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
					s.emitFinalAndClose()
					return
				}
				continue
			}
			s.tryEmit(asr.Event{
				Kind: asr.EventError,
				Err:  asr.Errorf(ID, asr.KindProtocol, "%s: %s", code, msg),
			})
			return
		}
	}
}

// resamplePCM16 linearly resamples mono 16-bit little-endian PCM from inRate to outRate.
func resamplePCM16(pcm []byte, inRate, outRate int) []byte {
	nIn := len(pcm) / 2
	if nIn == 0 {
		return nil
	}
	if inRate <= 0 || outRate <= 0 || inRate == outRate {
		out := make([]byte, nIn*2)
		copy(out, pcm[:nIn*2])
		return out
	}
	nOut := int(int64(nIn) * int64(outRate) / int64(inRate))
	if nOut <= 0 {
		return nil
	}
	out := make([]byte, nOut*2)
	step := float64(inRate) / float64(outRate)
	for i := 0; i < nOut; i++ {
		pos := float64(i) * step
		idx := int(pos)
		frac := pos - float64(idx)
		s0 := float64(int16(binary.LittleEndian.Uint16(pcm[idx*2:])))
		s1 := s0
		if idx+1 < nIn {
			s1 = float64(int16(binary.LittleEndian.Uint16(pcm[(idx+1)*2:])))
		}
		val := s0 + (s1-s0)*frac
		if val > 32767 {
			val = 32767
		} else if val < -32768 {
			val = -32768
		}
		binary.LittleEndian.PutUint16(out[i*2:], uint16(int16(val)))
	}
	return out
}
