package muse_test

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/coder/websocket"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr/asrtest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr/muse"
)

const testKey = "muse-fake-secret"

func TestMuseDictation(t *testing.T) {
	pcm := []byte{1, 2, 3, 4}
	endpoint := asrtest.WSServer(t, "/v1/asr/realtime", func(c *asrtest.Conn) {
		kind, payload := c.Read()
		var setup struct {
			Authorization                           struct{ AccessToken string }
			Model, Mode, AudioEncoding, PartialMode string
			Keywords, LanguageBias                  []string
		}
		if kind != websocket.MessageText || json.Unmarshal(payload, &setup) != nil ||
			setup.Authorization.AccessToken != "Bearer "+testKey || c.Req.Header.Get("Authorization") != "" || c.Req.URL.RawQuery != "" ||
			setup.Model != "muse-voice-transcribe-1.0" || setup.Mode != "PUSH_TO_TALK" || setup.AudioEncoding != "PCM_16KHZ" ||
			setup.PartialMode != "CUMULATIVE" || !slices.Equal(setup.LanguageBias, []string{"Mandarin Chinese"}) ||
			!slices.Equal(setup.Keywords, []string{"Voxt"}) || bytes.Contains(payload, []byte("private context")) {
			t.Errorf("handshake: %s", payload)
		}
		c.WriteText(`{"sessionId":"test"}`)
		if kind, frame := c.Read(); kind != websocket.MessageBinary || !bytes.Equal(frame, pcm) {
			t.Errorf("audio: %v %x", kind, frame)
		}
		c.WriteText(`{"type":"audioProgress","audioProcessedMs":1}`)
		c.WriteText(`{"type":"transcript","transcript":"vox","final":false}`)
		c.WriteText(`{"type":"transcript","transcript":"Voxt","final":false}`)
		if kind, frame := c.Read(); kind != websocket.MessageText || string(frame) != `{"type":"endStream"}` {
			t.Errorf("end: %v %s", kind, frame)
		}
		c.WriteText(`{"type":"transcript","transcript":"Voxt!","final":true,"audioProcessedMs":120}`)
	})
	client, err := muse.New(asr.Config{Key: testKey, Endpoint: endpoint})
	if err != nil {
		t.Fatal(err)
	}
	var preview []string
	result, err := asr.StreamAll(t.Context(), client, asr.StreamRequest{Lang: "zh-Hans", Hints: []string{"Voxt"}, Prompt: "private context"}, pcm,
		asr.Feed{OnPartial: func(text string) { preview = append(preview, text) }})
	if err != nil || !slices.Equal(preview, []string{"vox", "Voxt"}) || result.Text != "Voxt!" ||
		result.Model != "muse-voice-transcribe-1.0" || result.Duration != 120*time.Millisecond {
		t.Fatalf("partials %q, final %+v, err %v", preview, result, err)
	}
}

func TestMuseStreamErrors(t *testing.T) {
	for _, tc := range []struct {
		name, ack, event string
		want             asr.Kind
	}{
		{"refused", `{"type":"error","errorType":"authentication_error","message":"bad key muse-fake-secret"}`, "", asr.KindAuth},
		{"missing session", `{}`, "", asr.KindProtocol},
		{"limited", `{"sessionId":"test"}`, `{"type":"error","errorType":"rate_limit_error","message":"slow down muse-fake-secret"}`, asr.KindQuota},
		{"incomplete", `{"sessionId":"test"}`, `{"type":"transcript","transcript":"unfinished","final":false}`, asr.KindProtocol},
	} {
		t.Run(tc.name, func(t *testing.T) {
			endpoint := asrtest.WSServer(t, "/realtime", func(c *asrtest.Conn) {
				c.Read()
				c.WriteText(tc.ack)
				if tc.event != "" {
					c.Read()
					c.WriteText(tc.event)
				}
			})
			client, err := muse.New(asr.Config{Key: testKey, Endpoint: endpoint})
			if err != nil {
				t.Fatal(err)
			}
			s, err := client.Open(t.Context(), asr.StreamRequest{})
			if tc.event != "" {
				if err != nil {
					t.Fatal(err)
				}
				defer s.Close()
				if err = s.Finish(); err != nil {
					t.Fatal(err)
				}
				for ev := range s.Events() {
					if ev.Kind == asr.EventFinal {
						t.Fatal("accepted an incomplete transcript")
					}
					err = ev.Err
				}
			}
			if asr.KindOf(err) != tc.want || strings.Contains(err.Error(), testKey) {
				t.Fatalf("want %s without key, got %v", tc.want, err)
			}
		})
	}
}

func TestMuseCancel(t *testing.T) {
	endpoint := asrtest.WSServer(t, "/realtime", func(c *asrtest.Conn) {
		c.Read()
		c.WriteText(`{"sessionId":"test"}`)
		c.TryRead()
	})
	client, err := muse.New(asr.Config{Key: testKey, Endpoint: endpoint})
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	s, err := client.Open(ctx, asr.StreamRequest{})
	if err != nil {
		t.Fatal(err)
	}
	cancel()
	if ev := <-s.Events(); ev.Kind != asr.EventError || asr.KindOf(ev.Err) != asr.KindCancelled {
		t.Fatalf("cancel: %+v", ev)
	}
	s.Close()
	s.Close()
	if _, ok := <-s.Events(); ok {
		t.Fatal("extra event after cancellation")
	}
}

func TestMuseRecording(t *testing.T) {
	pcm := asr.Silence(time.Second)
	pcm[0], pcm[len(pcm)-1] = 1, 2
	var received bytes.Buffer
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/proxy/v1/asr/transcribe" || r.Method != http.MethodPost || r.Header.Get("Authorization") != "Bearer "+testKey {
			t.Errorf("upload %s %s, authorization %q", r.Method, r.URL, r.Header.Get("Authorization"))
		}
		parts, err := r.MultipartReader()
		if err != nil {
			t.Error(err)
			return
		}
		part, err := parts.NextPart()
		if err != nil || part.FormName() != "request" || part.Header.Get("Content-Type") != "application/json" {
			t.Errorf("request: %v, %v", part, err)
			return
		}
		var request struct {
			Model, Mode, AudioEncoding string
			LanguageBias, Keywords     []string
			Authorization              json.RawMessage
		}
		if json.NewDecoder(part).Decode(&request) != nil || request.Model != "custom-model" || request.Mode != "PUSH_TO_TALK" ||
			request.AudioEncoding != "WAV" || request.Authorization != nil || !slices.Equal(request.LanguageBias, []string{"French"}) || !slices.Equal(request.Keywords, []string{"Voxt"}) {
			t.Errorf("request: %+v", request)
		}
		part, err = parts.NextPart()
		if err != nil || part.FormName() != "audio" || part.Header.Get("Content-Type") != "audio/wav" {
			t.Errorf("audio: %v, %v", part, err)
			return
		}
		wav, err := io.ReadAll(part)
		frame, rate, channels, decodeErr := asr.ReadWAV(wav)
		if err != nil || decodeErr != nil || len(wav) > 20000 || rate != 16000 || channels != 1 {
			t.Errorf("audio: %v %v %d bytes at %d Hz, channels %d", err, decodeErr, len(wav), rate, channels)
		}
		received.Write(frame)
		_, _ = io.WriteString(w, `{"transcript":"Bonjour","audioDurationMs":500}`)
	}))
	defer server.Close()
	client, err := muse.New(asr.Config{Key: testKey, Endpoint: "ws" + strings.TrimPrefix(server.URL, "http") + "/proxy/v1/asr/realtime", Model: "custom-model"})
	if err != nil {
		t.Fatal(err)
	}
	result, err := client.Transcribe(t.Context(), asr.FileRequest{Audio: pcm, Format: "pcm", Lang: "fr-FR", Hints: []string{"Voxt"}, MaxBytes: 20000})
	if err != nil || result.Text != "Bonjour Bonjour" || result.Duration != time.Second || !bytes.Equal(received.Bytes(), pcm) {
		t.Fatalf("result %+v, %d bytes, err %v", result, received.Len(), err)
	}
}
