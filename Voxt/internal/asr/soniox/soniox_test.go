package soniox

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/coder/websocket"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

func TestSonioxStreamHandshakePartialsAndFinal(t *testing.T) {
	var gotAuth string
	var gotCfg startConfig
	var audioBytes int

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAuth = r.Header.Get("Authorization")
		conn, err := websocket.Accept(w, r, nil)
		if err != nil {
			return
		}
		defer conn.Close(websocket.StatusNormalClosure, "")

		// 1. Read initial config frame
		typ, data, err := conn.Read(r.Context())
		if err != nil || typ != websocket.MessageText {
			t.Errorf("expected initial text config frame, got typ=%v err=%v", typ, err)
			return
		}
		if err := json.Unmarshal(data, &gotCfg); err != nil {
			t.Errorf("unmarshal startConfig: %v", err)
			return
		}

		// 2. Read binary audio frames until empty finish frame
		sentPartial := false
		for {
			typ, payload, err := conn.Read(r.Context())
			if err != nil {
				return
			}
			if typ == websocket.MessageText && len(payload) == 0 {
				// Client signaled Finish: return remaining final tokens + finished:true
				resp := serverMessage{
					Tokens: []serverToken{
						{Text: "延迟", IsFinal: true},
						{Text: "很低。", IsFinal: true},
						{Text: "<end>", IsFinal: true},
					},
					Finished: true,
				}
				b, _ := json.Marshal(resp)
				_ = conn.Write(r.Context(), websocket.MessageText, b)
				return
			}
			if typ == websocket.MessageBinary {
				audioBytes += len(payload)
				if !sentPartial {
					sentPartial = true
					resp := serverMessage{
						Tokens: []serverToken{
							{Text: "Voxt ", IsFinal: true},
							{Text: "流式", IsFinal: false},
						},
					}
					b, _ := json.Marshal(resp)
					_ = conn.Write(r.Context(), websocket.MessageText, b)
				}
			}
		}
	}))
	defer srv.Close()

	wsURL := "ws" + strings.TrimPrefix(srv.URL, "http")
	client, err := New(asr.Config{
		Key:      "test-soniox-key",
		Endpoint: wsURL,
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	if !client.Caps().Stream || !client.Caps().Hints || !client.Caps().Prompt {
		t.Fatalf("unexpected caps: %+v", client.Caps())
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	st, err := client.Open(ctx, asr.StreamRequest{
		SampleRate: 16000,
		Lang:       "zh-Hans",
		Hints:      []string{"Voxt", "SGLang", "Voxt"},
		Prompt:     "Tech dictation",
	})
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer st.Close()

	// Send 200ms of PCM (6400 bytes)
	pcm := make([]byte, 6400)
	if err := st.Send(pcm); err != nil {
		t.Fatalf("Send: %v", err)
	}
	if err := st.Finish(); err != nil {
		t.Fatalf("Finish: %v", err)
	}

	var partials []string
	var finalEv *asr.Event
	for ev := range st.Events() {
		switch ev.Kind {
		case asr.EventPartial:
			partials = append(partials, ev.Text)
		case asr.EventFinal:
			cp := ev
			finalEv = &cp
		case asr.EventError:
			t.Fatalf("unexpected stream error: %v", ev.Err)
		}
	}

	if gotAuth != "Bearer test-soniox-key" {
		t.Fatalf("got auth %q, want Bearer header", gotAuth)
	}
	if gotCfg.Model != DefaultModel || gotCfg.AudioFormat != "pcm_s16le" || gotCfg.SampleRate != 16000 || gotCfg.NumChannels != 1 {
		t.Fatalf("unexpected config: %+v", gotCfg)
	}
	if len(gotCfg.LanguageHints) != 1 || gotCfg.LanguageHints[0] != "zh" || !gotCfg.LanguageHintsStrict {
		t.Fatalf("unexpected language_hints=%+v strict=%v", gotCfg.LanguageHints, gotCfg.LanguageHintsStrict)
	}
	if gotCfg.Context == nil || len(gotCfg.Context.Terms) != 2 || gotCfg.Context.Text != "Tech dictation" {
		t.Fatalf("unexpected context: %+v", gotCfg.Context)
	}
	if audioBytes != 6400 {
		t.Fatalf("audioBytes=%d, want 6400", audioBytes)
	}
	if len(partials) == 0 || partials[0] != "Voxt 流式" {
		t.Fatalf("unexpected partials: %v", partials)
	}
	if finalEv == nil || finalEv.Text != "Voxt 延迟很低。" {
		t.Fatalf("unexpected final event: %+v", finalEv)
	}
}

func TestSonioxServerErrorHidesKey(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := websocket.Accept(w, r, nil)
		if err != nil {
			return
		}
		defer conn.Close(websocket.StatusNormalClosure, "")
		_, _, _ = conn.Read(r.Context())
		b, _ := json.Marshal(serverMessage{
			ErrorCode:    401,
			ErrorType:    "unauthenticated",
			ErrorMessage: "Invalid key secret-demo-key",
		})
		_ = conn.Write(r.Context(), websocket.MessageText, b)
	}))
	defer srv.Close()

	wsURL := "ws" + strings.TrimPrefix(srv.URL, "http")
	client, err := New(asr.Config{Key: "secret-demo-key", Endpoint: wsURL})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	st, err := client.Open(ctx, asr.StreamRequest{SampleRate: 16000})
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer st.Close()

	var gotErr error
	for ev := range st.Events() {
		if ev.Kind == asr.EventError {
			gotErr = ev.Err
		}
	}
	if gotErr == nil {
		t.Fatal("expected auth error, got nil")
	}
	if strings.Contains(gotErr.Error(), "secret-demo-key") {
		t.Fatalf("error leaked API key: %v", gotErr)
	}
}

func TestTranscribeAsyncFileFlow(t *testing.T) {
	var deletedFile, deletedTx bool
	var gotModel string
	polls := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer test-key" {
			http.Error(w, "unauthorized", http.StatusUnauthorized)
			return
		}
		switch {
		case r.Method == http.MethodPost && r.URL.Path == "/files":
			_, _ = w.Write([]byte(`{"id":"file-123"}`))
		case r.Method == http.MethodPost && r.URL.Path == "/transcriptions":
			var body struct {
				Model  string `json:"model"`
				FileID string `json:"file_id"`
			}
			_ = json.NewDecoder(r.Body).Decode(&body)
			gotModel = body.Model
			_, _ = w.Write([]byte(`{"id":"tx-456","status":"queued"}`))
		case r.Method == http.MethodGet && r.URL.Path == "/transcriptions/tx-456":
			polls++
			if polls == 1 {
				_, _ = w.Write([]byte(`{"id":"tx-456","status":"processing"}`))
			} else {
				_, _ = w.Write([]byte(`{"id":"tx-456","status":"completed"}`))
			}
		case r.Method == http.MethodGet && r.URL.Path == "/transcriptions/tx-456/transcript":
			_, _ = w.Write([]byte(`{"text":"57秒录音一次重试成功。"}`))
		case r.Method == http.MethodDelete && r.URL.Path == "/transcriptions/tx-456":
			deletedTx = true
			w.WriteHeader(http.StatusNoContent)
		case r.Method == http.MethodDelete && r.URL.Path == "/files/file-123":
			deletedFile = true
			w.WriteHeader(http.StatusNoContent)
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	client, err := New(asr.Config{Key: "test-key", Model: "stt-rt-v6"})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	client.restEndpoint = srv.URL

	res, err := client.Transcribe(context.Background(), asr.FileRequest{
		Audio:      make([]byte, 32000),
		Format:     "pcm",
		SampleRate: 16000,
		Lang:       "zh",
		Hints:      []string{"Voxt"},
	})
	if err != nil {
		t.Fatalf("Transcribe: %v", err)
	}
	if gotModel != "stt-async-v6" {
		t.Fatalf("expected mapped async model stt-async-v6, got %q", gotModel)
	}
	if res.Text != "57秒录音一次重试成功。" {
		t.Fatalf("unexpected transcript: %q", res.Text)
	}
	if !deletedTx || !deletedFile {
		t.Fatalf("expected remote cleanup delete (tx=%v, file=%v)", deletedTx, deletedFile)
	}
}

func TestSonioxMultilingualStrictLanguageHints(t *testing.T) {
	var gotHints []string
	var gotStrict bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPost && r.URL.Path == "/files":
			_, _ = w.Write([]byte(`{"id":"f1"}`))
		case r.Method == http.MethodPost && r.URL.Path == "/transcriptions":
			var body struct {
				LanguageHints       []string `json:"language_hints"`
				LanguageHintsStrict bool     `json:"language_hints_strict"`
			}
			_ = json.NewDecoder(r.Body).Decode(&body)
			gotHints = body.LanguageHints
			gotStrict = body.LanguageHintsStrict
			_, _ = w.Write([]byte(`{"id":"t1","status":"completed"}`))
		case r.Method == http.MethodGet && r.URL.Path == "/transcriptions/t1":
			_, _ = w.Write([]byte(`{"id":"t1","status":"completed"}`))
		case r.Method == http.MethodGet && r.URL.Path == "/transcriptions/t1/transcript":
			_, _ = w.Write([]byte(`{"text":"他们现在流程已经这么慢了？"}`))
		default:
			w.WriteHeader(http.StatusNoContent)
		}
	}))
	defer srv.Close()

	client, err := New(asr.Config{Key: "test-key", Model: "stt-rt-v6"})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	client.restEndpoint = srv.URL

	// Simulates multilingual user (main=zh, other=[yue, en, ja]) where single Lang is empty.
	_, err = client.Transcribe(context.Background(), asr.FileRequest{
		Audio:         make([]byte, 32000),
		Format:        "pcm",
		SampleRate:    16000,
		Lang:          "",
		LanguageHints: []string{"zh-Hans", "yue", "en-US", "ja", "zh"},
	})
	if err != nil {
		t.Fatalf("Transcribe: %v", err)
	}
	want := []string{"zh", "en", "ja"}
	if len(gotHints) != len(want) || gotHints[0] != want[0] || gotHints[1] != want[1] || gotHints[2] != want[2] {
		t.Fatalf("got language_hints=%v, want %v", gotHints, want)
	}
	if !gotStrict {
		t.Fatalf("expected language_hints_strict=true when language_hints are provided")
	}

	// Stream config uses the exact same normalization and strict flag.
	sc := buildStartConfig(DefaultModel, asr.StreamRequest{
		SampleRate:    16000,
		LanguageHints: []string{"zh", "yue", "en", "ja"},
	})
	if len(sc.LanguageHints) != 3 || sc.LanguageHints[0] != "zh" || sc.LanguageHints[1] != "en" || sc.LanguageHints[2] != "ja" || !sc.LanguageHintsStrict {
		t.Fatalf("unexpected stream startConfig: hints=%v strict=%v", sc.LanguageHints, sc.LanguageHintsStrict)
	}
}

func TestTranscribeAsyncM4APreservesContainerAndFilename(t *testing.T) {
	// Realistic M4A container prefix (ISOBMFF ftyp box) that must NEVER be wrapped in a RIFF/WAV header.
	fakeM4A := append([]byte{0x00, 0x00, 0x00, 0x1c, 'f', 't', 'y', 'p', 'M', '4', 'A', ' '}, bytes.Repeat([]byte{0xAB}, 4096)...)
	var gotFilename string
	var gotPayload []byte

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPost && r.URL.Path == "/files":
			mr, err := r.MultipartReader()
			if err != nil {
				t.Errorf("MultipartReader: %v", err)
				http.Error(w, "bad multipart", http.StatusBadRequest)
				return
			}
			part, err := mr.NextPart()
			if err != nil {
				t.Errorf("NextPart: %v", err)
				http.Error(w, "missing part", http.StatusBadRequest)
				return
			}
			gotFilename = part.FileName()
			gotPayload, _ = io.ReadAll(part)
			_, _ = w.Write([]byte(`{"id":"file-m4a"}`))
		case r.Method == http.MethodPost && r.URL.Path == "/transcriptions":
			_, _ = w.Write([]byte(`{"id":"tx-m4a","status":"completed"}`))
		case r.Method == http.MethodGet && r.URL.Path == "/transcriptions/tx-m4a":
			_, _ = w.Write([]byte(`{"id":"tx-m4a","status":"completed"}`))
		case r.Method == http.MethodGet && r.URL.Path == "/transcriptions/tx-m4a/transcript":
			_, _ = w.Write([]byte(`{"text":"23.9秒两声道会议录音转写成功。"}`))
		default:
			w.WriteHeader(http.StatusNoContent)
		}
	}))
	defer srv.Close()

	client, err := New(asr.Config{Key: "test-key", Model: "stt-rt-v6"})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	client.restEndpoint = srv.URL

	res, err := client.Transcribe(context.Background(), asr.FileRequest{
		Audio:      fakeM4A,
		Format:     "m4a",
		SampleRate: 16000,
		Lang:       "zh",
	})
	if err != nil {
		t.Fatalf("Transcribe m4a: %v", err)
	}
	if gotFilename != "audio.m4a" {
		t.Fatalf("uploaded filename = %q, want %q", gotFilename, "audio.m4a")
	}
	if bytes.HasPrefix(gotPayload, []byte("RIFF")) {
		t.Fatalf("uploaded m4a was corrupted with a RIFF/WAV header (%d bytes vs input %d bytes)", len(gotPayload), len(fakeM4A))
	}
	if !bytes.Equal(gotPayload, fakeM4A) {
		t.Fatalf("uploaded m4a bytes altered: got %d bytes, want %d bytes", len(gotPayload), len(fakeM4A))
	}
	if res.Text != "23.9秒两声道会议录音转写成功。" {
		t.Fatalf("unexpected transcript: %q", res.Text)
	}
}

// A connection lost after Finish, before the service said it finished, has
// not brought the last words: the stream fails, and the session goes on with
// the preview and says so. The words so far are not the final result.
func TestSonioxConnectionLostAfterFinishIsNotFinal(t *testing.T) {
	for name, drop := range map[string]func(*websocket.Conn){
		"dropped": func(c *websocket.Conn) { _ = c.CloseNow() },
		"closed":  func(c *websocket.Conn) { _ = c.Close(websocket.StatusGoingAway, "") },
	} {
		t.Run(name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				conn, err := websocket.Accept(w, r, nil)
				if err != nil {
					return
				}
				defer conn.CloseNow()
				_, _, _ = conn.Read(r.Context()) // the config
				b, _ := json.Marshal(serverMessage{Tokens: []serverToken{
					{Text: "Send it to Anna ", IsFinal: true},
					{Text: "but not to Bob", IsFinal: false},
				}})
				_ = conn.Write(r.Context(), websocket.MessageText, b)
				for {
					typ, payload, err := conn.Read(r.Context())
					if err != nil {
						return
					}
					if typ == websocket.MessageText && len(payload) == 0 {
						drop(conn)
						return
					}
				}
			}))
			defer srv.Close()

			client, err := New(asr.Config{Key: "k", Endpoint: "ws" + strings.TrimPrefix(srv.URL, "http")})
			if err != nil {
				t.Fatalf("New: %v", err)
			}
			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			st, err := client.Open(ctx, asr.StreamRequest{SampleRate: 16000})
			if err != nil {
				t.Fatalf("Open: %v", err)
			}
			defer st.Close()
			if ev := <-st.Events(); ev.Kind != asr.EventPartial || ev.Text != "Send it to Anna but not to Bob" {
				t.Fatalf("preview = %+v", ev)
			}
			if err := st.Finish(); err != nil {
				t.Fatalf("Finish: %v", err)
			}
			ev, ok := <-st.Events()
			if !ok || ev.Kind != asr.EventError {
				t.Fatalf("got %+v (open %v), want an error", ev, ok)
			}
		})
	}
}
