package openai

import (
	"context"
	"encoding/json"
	"errors"
	"slices"
	"strings"

	"github.com/coder/websocket"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/lang"
)

func (c *Client) sessionUpdate(req asr.StreamRequest) ([]byte, error) {
	transcriptionCfg, turnDetection := c.transcriptionSettings(req)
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
					"transcription":  transcriptionCfg,
					"turn_detection": turnDetection,
				},
			},
		},
	}
	return json.Marshal(updatePayload)
}

// https://developers.openai.com/api/docs/guides/realtime-transcription
// LiveModel accepts multiple languages and literal keywords. It requires
// manual commits, so the second return value encodes as turn_detection:null.
func (c *Client) transcriptionSettings(req asr.StreamRequest) (map[string]any, map[string]any) {
	tr := map[string]any{"model": c.model}
	if c.model != LiveModel {
		if code := isoLanguage(req.Lang); code != "" {
			tr["language"] = code
		}
		if prompt := Prompt(req.Prompt, req.Hints); prompt != "" {
			tr["prompt"] = prompt
		}
		return tr, map[string]any{"type": "server_vad", "threshold": 0.45, "prefix_padding_ms": 250, "silence_duration_ms": 450}
	}
	if req.Prompt != "" {
		tr["prompt"] = req.Prompt
	}
	var languages, keywords []string
	for _, tag := range append([]string{req.Lang}, req.LanguageHints...) {
		code := lang.Canonical(tag)
		// The Realtime guide also lists yue (Cantonese) among supported ISO 639-3 hints.
		if (len(code) == 2 || code == "yue") && !slices.Contains(languages, code) {
			languages = append(languages, code)
		}
	}
	for _, hint := range req.Hints {
		if word := strings.TrimSpace(hint); word != "" && !strings.ContainsAny(word, "<>\r\n") {
			keywords = append(keywords, word)
		}
	}
	if len(languages) > 0 {
		tr["languages"] = languages
	}
	if len(keywords) > 0 {
		tr["keywords"] = keywords
	}
	return tr, nil
}

// Wait for the effective configuration before sending microphone data.
func awaitLiveSession(ctx context.Context, conn *websocket.Conn) error {
	ctx, cancel := context.WithTimeout(ctx, asr.ConnectTimeout)
	defer cancel()
	for {
		_, data, err := conn.Read(ctx)
		if err != nil {
			return asr.NetError(ctx, ID, errors.New("connection closed during live transcription setup"))
		}
		var reply struct {
			rtServerEvent
			Session struct {
				Type  string
				Audio struct {
					Input struct {
						Format struct {
							Type string
							Rate int
						}
						Transcription struct{ Model string }
						Turn          any `json:"turn_detection"`
					}
				}
			}
		}
		if json.Unmarshal(data, &reply) != nil {
			return asr.Errorf(ID, asr.KindProtocol, "invalid session event")
		}
		switch reply.Type {
		case "session.created":
			continue
		case "error":
			return reply.rejection(LiveModel)
		case "session.updated":
			in := reply.Session.Audio.Input
			model := in.Transcription.Model
			if reply.Session.Type == "transcription" && in.Turn == nil &&
				(model == LiveModel || strings.HasPrefix(model, LiveModel+"-")) &&
				(in.Format.Type == "" || in.Format.Type == "audio/pcm") &&
				(in.Format.Rate == 0 || in.Format.Rate == realtimeSampleRate) {
				return nil
			}
		}
		return asr.Errorf(ID, asr.KindProtocol, "expected a manual 24 kHz live transcription session")
	}
}

// WebSocket close reasons can also echo request data.
func privateClose(err error) error {
	if code := websocket.CloseStatus(err); code != -1 {
		return asr.Errorf(ID, asr.KindNetwork, "realtime connection closed (%d)", code)
	}
	return err
}

func (ev rtServerEvent) rejection(model string) error {
	if ev.Error != nil {
		switch ev.Error.Code {
		case "invalid_api_key":
			return asr.Errorf(ID, asr.KindAuth, "realtime authentication failed")
		case "rate_limit_exceeded", "insufficient_quota":
			return asr.Errorf(ID, asr.KindQuota, "realtime limit reached")
		}
		// Preserve legacy diagnostics. Live errors can quote private prompts and keywords.
		if model != LiveModel {
			return asr.Errorf(ID, asr.KindProtocol, "%s: %s", ev.Error.Code, ev.Error.Message)
		}
	}
	return asr.Errorf(ID, asr.KindProtocol, "realtime transcription request rejected")
}

func (s *realtimeStream) partial(ev rtServerEvent) {
	s.mu.Lock()
	s.trackItemLocked(ev.ItemID)
	s.deltas[ev.ItemID] += ev.Delta
	full := strings.TrimSpace(s.joinedLocked())
	s.mu.Unlock()
	if full != "" {
		s.tryEmit(asr.Event{Kind: asr.EventPartial, Text: full})
	}
}

// One dictation has one item. The server may complete it before acknowledging
// the commit. Never promote an unmatched completion or a preview to a final.
func (s *realtimeStream) liveEvent(ev rtServerEvent) (bool, error) {
	switch ev.Type {
	case "error", "conversation.item.input_audio_transcription.failed":
		return false, ev.rejection(s.model)
	case "input_audio_buffer.committed", "conversation.item.input_audio_transcription.completed", "conversation.item.input_audio_transcription.delta":
	default:
		return false, nil
	}
	// Only readLoop changes the item order.
	if ev.ItemID == "" || (len(s.itemOrder) > 0 && s.itemOrder[0] != ev.ItemID) {
		return false, asr.Errorf(ID, asr.KindProtocol, "unexpected live transcription item")
	}
	if ev.Type == "conversation.item.input_audio_transcription.delta" {
		s.partial(ev)
		return false, nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if !s.commitSent {
		return false, asr.Errorf(ID, asr.KindProtocol, "unexpected result before commit")
	}
	s.trackItemLocked(ev.ItemID)
	if ev.Type == "input_audio_buffer.committed" {
		s.commitPending = false
		s.awaitingItemID = ev.ItemID
	} else {
		if ev.Transcript == nil {
			return false, asr.Errorf(ID, asr.KindProtocol, "missing live transcript")
		}
		s.completed[ev.ItemID] = strings.TrimSpace(*ev.Transcript)
	}
	return s.awaitingItemID == ev.ItemID && s.allItemsCompletedLocked(), nil
}
