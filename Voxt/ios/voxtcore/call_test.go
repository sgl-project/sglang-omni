package voxtcore

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/coder/websocket"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

type replyOf[T any] struct {
	Result T      `json:"result"`
	Error  *Error `json:"error"`
}

func call[T any](t *testing.T, c *Calls, id, method string, params any) replyOf[T] {
	t.Helper()
	data, err := json.Marshal(params)
	if err != nil {
		t.Fatal(err)
	}
	var r replyOf[T]
	if err := json.Unmarshal(c.Call(id, method, data), &r); err != nil {
		t.Fatal(err)
	}
	return r
}

func TestCallPresetsIncludesSignIn(t *testing.T) {
	r := call[[]Preset](t, &Calls{}, "", MethodPresets, nil)
	if r.Error != nil || len(r.Result) == 0 {
		t.Fatalf("reply = %+v", r)
	}
	byID := map[string]Preset{}
	for _, p := range r.Result {
		byID[p.ID] = p
	}
	if !byID["codex"].SignIn || byID["openai"].ID == "" || byID["custom"].ID == "" || byID["ollama"].ID == "" {
		t.Fatalf("presets %v: want codex sign-in alongside key and local services", byID)
	}
}

func TestCallLanguages(t *testing.T) {
	r := call[[]Language](t, &Calls{}, "", MethodLanguages, nil)
	byCode := map[string]Language{}
	for _, l := range r.Result {
		byCode[l.Code] = l
	}
	if r.Error != nil || len(r.Result) < 50 || byCode["zh"].Chinese != "中文" || byCode["en"].Name != "English" || byCode["ja"].Native == "" {
		t.Fatalf("%d languages, zh %+v en %+v ja %+v", len(r.Result), byCode["zh"], byCode["en"], byCode["ja"])
	}
}

func TestCallProcessAndErrors(t *testing.T) {
	_, p := serveChat(t, "Hello.")
	c := &Calls{}
	ok := call[ProcessResult](t, c, "a", MethodProcess, ProcessRequest{Task: "rewrite", Text: "hello", Instruction: "fix", MainLanguage: "en", Provider: p})
	if ok.Error != nil || ok.Result.Text != "Hello." {
		t.Fatalf("reply = %+v", ok)
	}
	for _, tc := range []struct {
		method      string
		params      any
		code, field string
	}{
		{"nope", nil, CodeMethod, ""},
		{MethodProcess, "not an object", CodeParams, ""},
		{MethodProcess, ProcessRequest{Task: "transcribe", Provider: p}, CodeNoText, ""},
		{MethodProcess, ProcessRequest{Task: "translate", Text: "x", Provider: Provider{Preset: "nope"}}, CodeConfig, FieldPreset},
		{MethodTestProvider, Provider{Preset: "codex"}, CodeConfig, FieldSignIn},
		{MethodTestProvider, Provider{Preset: "openai"}, CodeConfig, FieldKey},
		{MethodTestProvider, Provider{Preset: "custom", Model: "m"}, CodeConfig, FieldAddress},
		{MethodTestProvider, Provider{Preset: "omlx"}, CodeConfig, FieldModel},
		{MethodTestProvider, Provider{Preset: "custom", BaseURL: "ftp://x/v1", Model: "m"}, CodeConfig, ""}, // Resolve's own error
	} {
		r := call[json.RawMessage](t, c, "", tc.method, tc.params)
		if r.Error == nil || r.Error.Code != tc.code || r.Error.Field != tc.field {
			t.Errorf("%s %v: error %+v, want code %s field %q", tc.method, tc.params, r.Error, tc.code, tc.field)
		}
	}
	if len(c.running) != 0 {
		t.Fatalf("%d calls still registered", len(c.running))
	}
}

func TestCallLanguageModelFailure(t *testing.T) {
	f := &fakeChat{t: t, answers: []fakeAnswer{{status: http.StatusUnauthorized}}}
	p := startChat(t, f)
	r := call[json.RawMessage](t, &Calls{}, "", MethodProcess, ProcessRequest{Task: "rewrite", Text: "x", Instruction: "y", Provider: p})
	if r.Error == nil || r.Error.Code != CodeConfig {
		t.Fatalf("error %+v, want %s: a refused key is the settings to fix", r.Error, CodeConfig)
	}
	f = &fakeChat{t: t, answers: []fakeAnswer{{status: http.StatusBadRequest}}}
	p = startChat(t, f)
	r = call[json.RawMessage](t, &Calls{}, "", MethodProcess, ProcessRequest{Task: "rewrite", Text: "x", Instruction: "y", Provider: p})
	if r.Error == nil || r.Error.Code != CodeLanguageModel {
		t.Fatalf("error %+v, want %s", r.Error, CodeLanguageModel)
	}
	f = &fakeChat{t: t, answers: []fakeAnswer{{text: "partial", finishReason: "length"}}}
	p = startChat(t, f)
	r = call[json.RawMessage](t, &Calls{}, "", MethodProcess, ProcessRequest{Task: "translate", Text: "你好", TargetLanguage: "en", MainLanguage: "zh", Typed: true, Provider: p})
	if r.Error == nil || r.Error.Code != CodeTruncated {
		t.Fatalf("error %+v, want %s", r.Error, CodeTruncated)
	}
}

func TestCancelEndsARunningCall(t *testing.T) {
	f := &fakeChat{t: t, block: true, arrived: make(chan struct{}, 1)}
	p := startChat(t, f)
	c := &Calls{}
	done := make(chan replyOf[json.RawMessage], 1)
	go func() {
		done <- call[json.RawMessage](t, c, "run-1", MethodProcess, ProcessRequest{Task: "rewrite", Text: "x", Instruction: "y", Provider: p})
	}()
	<-f.arrived
	if !c.Cancel("run-1") {
		t.Fatal("Cancel found no call")
	}
	if r := <-done; r.Error == nil || r.Error.Code != CodeCancelled {
		t.Fatalf("error %+v, want %s", r.Error, CodeCancelled)
	}
	if c.Cancel("run-1") {
		t.Fatal("a finished call is still cancellable")
	}
}

func TestCancelBeforeCallStartsAbortsImmediately(t *testing.T) {
	f, p := serveChat(t, "unused")
	c := &Calls{}
	if c.Cancel("pre-1") {
		t.Fatal("pre-cancel reported a running call")
	}
	r := call[json.RawMessage](t, c, "pre-1", MethodProcess, ProcessRequest{Task: "rewrite", Text: "x", Instruction: "y", Provider: p})
	if r.Error == nil || r.Error.Code != CodeCancelled {
		t.Fatalf("error %+v, want %s", r.Error, CodeCancelled)
	}
	if n := len(f.calls()); n != 0 {
		t.Fatalf("%d HTTP requests sent for a pre-cancelled call", n)
	}
}

func TestCallTestProvider(t *testing.T) {
	f, p := serveChat(t, "ok")
	r := call[TestResult](t, &Calls{}, "", MethodTestProvider, p)
	if r.Error != nil || len(f.calls()) != 1 {
		t.Fatalf("reply %+v after %d requests", r, len(f.calls()))
	}
}

func TestCallTranscribeSendsTheRecording(t *testing.T) {
	wav := asr.WAV([]byte{0, 0, 1, 0, 2, 0, 3, 0}, asr.SampleRate)
	var got struct {
		file, model, prompt string
		auth                string
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/audio/transcriptions" {
			http.NotFound(w, r)
			return
		}
		if err := r.ParseMultipartForm(1 << 20); err != nil {
			t.Errorf("form: %v", err)
		}
		f, _, err := r.FormFile("file")
		if err == nil {
			data, _ := io.ReadAll(f) // a small test upload
			got.file = string(data)
		}
		got.model, got.prompt, got.auth = r.FormValue("model"), r.FormValue("prompt"), r.Header.Get("Authorization")
		if got.auth != "Bearer sk-test" {
			http.Error(w, `{"error":{"message":"bad key"}}`, http.StatusUnauthorized)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"text":"hello world","language":"en"}`) // a response writer in a test
	}))
	t.Cleanup(srv.Close)
	path := filepath.Join(t.TempDir(), "take.wav")
	if err := os.WriteFile(path, wav, 0o600); err != nil {
		t.Fatal(err)
	}
	r := call[SpeechResult](t, &Calls{}, "", MethodTranscribe, SpeechRequest{
		Path: path, Preset: "openai", Endpoint: srv.URL + "/v1", Model: "whisper-1", Key: "sk-test", Terms: []Term{{Term: "Voxt"}},
	})
	if r.Error != nil || r.Result.Text != "hello world" {
		t.Fatalf("reply = %+v", r)
	}
	if got.file != string(wav) || got.model != "whisper-1" || got.auth != "Bearer sk-test" || !strings.Contains(got.prompt, "Voxt") {
		t.Fatalf("request: %+v", got)
	}
	missing := call[SpeechResult](t, &Calls{}, "", MethodTranscribe, SpeechRequest{Path: filepath.Join(t.TempDir(), "none.wav"), Endpoint: srv.URL + "/v1", Key: "k"})
	if missing.Error == nil || missing.Error.Code != CodeSpeech {
		t.Fatalf("missing file: %+v", missing.Error)
	}
	refused := call[SpeechResult](t, &Calls{}, "", MethodTranscribe, SpeechRequest{Path: path, Preset: "openai", Endpoint: srv.URL + "/v1", Key: "wrong"})
	if refused.Error == nil || refused.Error.Code != CodeConfig {
		t.Fatalf("refused key: %+v, want %s (the settings to check)", refused.Error, CodeConfig)
	}
}

func TestALanguageModelFailureWorthRetryingIsRetried(t *testing.T) {
	f := &fakeChat{t: t, answers: []fakeAnswer{{status: http.StatusServiceUnavailable}, {text: "Hello."}}}
	p := startChat(t, f)
	r := call[ProcessResult](t, &Calls{}, "", MethodProcess, ProcessRequest{Task: "rewrite", Text: "hello", Instruction: "fix", MainLanguage: "en", Provider: p})
	if r.Error != nil || r.Result.Text != "Hello." || len(f.calls()) != 2 {
		t.Fatalf("reply %+v after %d calls, want the second attempt's answer", r, len(f.calls()))
	}
}

func TestCallTranscribeRejectsNon16kMonoWAV(t *testing.T) {
	dir := t.TempDir()
	bad := filepath.Join(dir, "bad.wav")
	if err := os.WriteFile(bad, []byte("not a wav"), 0o600); err != nil {
		t.Fatal(err)
	}
	wrongRate := filepath.Join(dir, "44k.wav")
	if err := os.WriteFile(wrongRate, asr.WAV([]byte{0, 0, 1, 0}, 44100), 0o600); err != nil {
		t.Fatal(err)
	}
	for name, p := range map[string]string{"corrupt": bad, "44.1kHz": wrongRate} {
		r := call[SpeechResult](t, &Calls{}, "", MethodTranscribe, SpeechRequest{Path: p, Preset: "openai", Endpoint: "http://127.0.0.1:1/v1", Key: "k"})
		if r.Error == nil || r.Error.Code != CodeSpeech {
			t.Errorf("%s: error %+v, want %s", name, r.Error, CodeSpeech)
		}
	}
}

func TestSpeechPresetsAndTestSpeech(t *testing.T) {
	r := call[[]SpeechPreset](t, &Calls{}, "", MethodSpeechPresets, struct{}{})
	if r.Error != nil {
		t.Fatalf("speech presets error: %+v", r.Error)
	}
	var aliyunPreset *SpeechPreset
	for i := range r.Result {
		if r.Result[i].ID == "aliyun" {
			aliyunPreset = &r.Result[i]
			break
		}
	}
	if aliyunPreset == nil || !slices.Contains(aliyunPreset.Models, "qwen3-asr-flash-realtime") {
		t.Fatalf("aliyun preset missing qwen3-asr-flash-realtime: %+v", aliyunPreset)
	}
	bad := call[TestResult](t, &Calls{}, "", MethodTestSpeech, SpeechProvider{Preset: "unknown", Key: "k"})
	if bad.Error == nil || bad.Error.Code != CodeConfig {
		t.Fatalf("unknown speech preset: %+v", bad.Error)
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.Header.Get("Authorization") {
		case "Bearer bad-key":
			http.Error(w, `{"error":{"message":"invalid key"}}`, http.StatusUnauthorized)
			return
		case "Bearer server-err":
			http.Error(w, `{"error":{"message":"boom"}}`, http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"text":""}`)
	}))
	t.Cleanup(srv.Close)
	ok := call[TestResult](t, &Calls{}, "", MethodTestSpeech, SpeechProvider{Preset: "openai", Endpoint: srv.URL + "/v1", Key: "k"})
	if ok.Error != nil {
		t.Fatalf("test speech failed: %+v", ok.Error)
	}
	unauth := call[TestResult](t, &Calls{}, "", MethodTestSpeech, SpeechProvider{Preset: "openai", Endpoint: srv.URL + "/v1", Key: "bad-key"})
	if unauth.Error == nil || unauth.Error.Code != CodeConfig {
		t.Fatalf("unauth test speech: %+v, want %s", unauth.Error, CodeConfig)
	}
	serverErr := call[TestResult](t, &Calls{}, "", MethodTestSpeech, SpeechProvider{Preset: "openai", Endpoint: srv.URL + "/v1", Key: "server-err"})
	if serverErr.Error == nil || serverErr.Error.Code != CodeSpeech {
		t.Fatalf("server err test speech: %+v, want %s", serverErr.Error, CodeSpeech)
	}
}

func TestCallTranscribeStreamsAliyunQwen3Realtime(t *testing.T) {
	// Valid 16 kHz mono 16-bit PCM WAV header + 4 samples.
	wav := []byte{
		'R', 'I', 'F', 'F', 44, 0, 0, 0, 'W', 'A', 'V', 'E',
		'f', 'm', 't', ' ', 16, 0, 0, 0, 1, 0, 1, 0,
		0x80, 0x3e, 0, 0, 0x00, 0x7d, 0, 0, 2, 0, 16, 0,
		'd', 'a', 't', 'a', 8, 0, 0, 0,
		0, 0, 1, 0, 2, 0, 3, 0,
	}
	var gotModel, gotAuth string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotModel = r.URL.Query().Get("model")
		gotAuth = r.Header.Get("Authorization")
		conn, err := websocket.Accept(w, r, nil)
		if err != nil {
			return
		}
		defer conn.CloseNow()
		ctx := context.Background()
		for {
			_, data, err := conn.Read(ctx)
			if err != nil {
				return
			}
			var msg struct {
				Type string `json:"type"`
			}
			if json.Unmarshal(data, &msg) != nil {
				continue
			}
			switch msg.Type {
			case "session.update":
				_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"session.updated"}`))
			case "session.finish":
				_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"conversation.item.input_audio_transcription.completed","item_id":"1","transcript":"你好世界","language":"zh"}`))
				_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"session.finished"}`))
				_ = conn.Close(websocket.StatusNormalClosure, "")
				return
			}
		}
	}))
	t.Cleanup(srv.Close)
	path := filepath.Join(t.TempDir(), "take.wav")
	if err := os.WriteFile(path, wav, 0o600); err != nil {
		t.Fatal(err)
	}
	r := call[SpeechResult](t, &Calls{}, "", MethodTranscribe, SpeechRequest{
		Path: path, Preset: "aliyun", Endpoint: srv.URL, Model: "qwen3-asr-flash-realtime", Key: "sk-qwen", Language: "zh",
	})
	if r.Error != nil || r.Result.Text != "你好世界" || r.Result.Language != "zh" {
		t.Fatalf("reply = %+v", r)
	}
	if gotModel != "qwen3-asr-flash-realtime" || gotAuth != "Bearer sk-qwen" {
		t.Fatalf("model=%q auth=%q", gotModel, gotAuth)
	}
	// Invalid (non-WAV) recording fails with CodeSpeech before opening the stream.
	badWav := filepath.Join(t.TempDir(), "bad.wav")
	if err := os.WriteFile(badWav, []byte("not-a-wav"), 0o600); err != nil {
		t.Fatal(err)
	}
	badRes := call[SpeechResult](t, &Calls{}, "", MethodTranscribe, SpeechRequest{
		Path: badWav, Preset: "aliyun", Endpoint: srv.URL, Model: "qwen3-asr-flash-realtime", Key: "sk-qwen",
	})
	if badRes.Error == nil || badRes.Error.Code != CodeSpeech {
		t.Fatalf("bad wav reply = %+v, want %s", badRes.Error, CodeSpeech)
	}
	// HTTP 401 on the WebSocket handshake maps to CodeConfig.
	authSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "unauthorized", http.StatusUnauthorized)
	}))
	t.Cleanup(authSrv.Close)
	authRes := call[SpeechResult](t, &Calls{}, "", MethodTranscribe, SpeechRequest{
		Path: path, Preset: "aliyun", Endpoint: authSrv.URL, Model: "qwen3-asr-flash-realtime", Key: "sk-wrong",
	})
	if authRes.Error == nil || authRes.Error.Code != CodeConfig {
		t.Fatalf("auth stream reply = %+v, want %s", authRes.Error, CodeConfig)
	}
}

type panickingRoundTripper struct{}

func (panickingRoundTripper) RoundTrip(*http.Request) (*http.Response, error) {
	panic("simulated transport panic")
}

func TestCallRecoversPanicAsStructuredInternalError(t *testing.T) {
	c := &Calls{HTTP: &http.Client{Transport: panickingRoundTripper{}}}
	r := call[json.RawMessage](t, c, "panic-1", MethodTestProvider, Provider{
		Preset:  "custom",
		BaseURL: "http://127.0.0.1:1/v1",
		Model:   "m",
	})
	if r.Error == nil || r.Error.Code != CodeInternal || !strings.Contains(r.Error.Message, "simulated transport panic") {
		t.Fatalf("panic reply = %+v, want %s error with panic message", r.Error, CodeInternal)
	}
	if len(c.running) != 0 {
		t.Fatalf("%d calls still registered after panic recovery", len(c.running))
	}
}

func TestTranscribeRetriesRetryableStreamEOF(t *testing.T) {
	// Valid 16 kHz mono 16-bit PCM WAV header + 4 samples.
	wav := []byte{
		'R', 'I', 'F', 'F', 44, 0, 0, 0, 'W', 'A', 'V', 'E',
		'f', 'm', 't', ' ', 16, 0, 0, 0, 1, 0, 1, 0,
		0x80, 0x3e, 0, 0, 0x00, 0x7d, 0, 0, 2, 0, 16, 0,
		'd', 'a', 't', 'a', 8, 0, 0, 0,
		0, 0, 1, 0, 2, 0, 3, 0,
	}
	var attempts atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := attempts.Add(1)
		conn, err := websocket.Accept(w, r, nil)
		if err != nil {
			return
		}
		defer conn.CloseNow()
		ctx := r.Context()
		if n == 1 {
			// Simulate DashScope/Envoy dropping first connection with raw TCP EOF.
			conn.CloseNow()
			return
		}
		_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"session.created"}`))
		for {
			_, data, err := conn.Read(ctx)
			if err != nil {
				return
			}
			var msg struct {
				Type string `json:"type"`
			}
			if json.Unmarshal(data, &msg) != nil {
				continue
			}
			switch msg.Type {
			case "session.update":
				_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"session.updated"}`))
			case "session.finish":
				_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"conversation.item.input_audio_transcription.completed","item_id":"1","transcript":"重试成功","language":"zh"}`))
				_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"session.finished"}`))
				_ = conn.Close(websocket.StatusNormalClosure, "")
				return
			}
		}
	}))
	t.Cleanup(srv.Close)

	path := filepath.Join(t.TempDir(), "take.wav")
	if err := os.WriteFile(path, wav, 0o600); err != nil {
		t.Fatal(err)
	}
	r := call[SpeechResult](t, &Calls{}, "", MethodTranscribe, SpeechRequest{
		Path: path, Preset: "aliyun", Endpoint: srv.URL, Model: "qwen3-asr-flash-realtime-2026-02-10", Key: "sk-qwen", Language: "zh",
	})
	if r.Error != nil {
		t.Fatalf("expected retry to recover from initial EOF, got error: %+v", r.Error)
	}
	if r.Result.Text != "重试成功" {
		t.Fatalf("result text = %q, want %q", r.Result.Text, "重试成功")
	}
	if attempts.Load() < 2 {
		t.Fatalf("attempts = %d, want >= 2", attempts.Load())
	}
}

func TestStreamFeedAttemptZeroIsUnpacedAndRetryIsPaced(t *testing.T) {
	pcm := make([]byte, 6400)
	if got := streamFeed(pcm, 0); got.Pace != 0 {
		t.Fatalf("attempt 0 Pace = %v, want 0", got.Pace)
	}
	if got := streamFeed(pcm, 1); got.Pace != 6 {
		t.Fatalf("attempt 1 Pace = %v, want 6", got.Pace)
	}
	if got := streamFeed(make([]byte, 3200), 1); got.Pace != 0 {
		t.Fatalf("short pcm retry Pace = %v, want 0", got.Pace)
	}
}
