package providers

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr/asrtest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr/doubao"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestSpeechPresets: every model of every speech service builds a client
// with the defaults, which streams exactly when the preset says the
// model does (Realtime), and refuses an address of the wrong scheme.
func TestSpeechPresets(t *testing.T) {
	for _, pr := range SpeechPresets() {
		if pr.ID == CustomASR {
			if _, err := NewASR(settings.Provider{ID: CustomASR}, "k", nil); asr.KindOf(err) != asr.KindConfig {
				t.Errorf("custom without endpoint/model accepted: %v", err)
			}
			if _, err := NewASR(settings.Provider{ID: CustomASR, Endpoint: "https://api.minimax.io/v1/speech_to_text", Model: "asr-1.0"}, "k", nil); err != nil {
				t.Errorf("custom MiniMax rejected: %v", err)
			}
			if _, err := NewASR(settings.Provider{ID: CustomASR, Endpoint: "https://dashscope.aliyuncs.com/compatible-mode/v1", Model: "qwen3-asr-flash"}, "k", nil); err != nil {
				t.Errorf("custom Qwen chat-audio rejected: %v", err)
			}
			continue
		}
		if pr.Model == "" || len(pr.Models) == 0 || pr.KeyURL == "" {
			t.Errorf("%s: preset %+v", pr.ID, pr)
		}
		for _, model := range pr.Models {
			c, err := NewASR(settings.Provider{ID: pr.ID, Model: model}, "k", nil)
			if err != nil {
				t.Errorf("%s %s: %v", pr.ID, model, err)
				continue
			}
			caps := c.Caps()
			if pr.Streams(model) && !caps.Stream {
				t.Errorf("%s %s: expected Stream capability, got caps %+v", pr.ID, model, caps)
			}
			if !pr.Streams(model) && !caps.File {
				t.Errorf("%s %s: expected File capability, got caps %+v", pr.ID, model, caps)
			}
			bad := "http://example.com/x"
			if pr.Streams(model) {
				bad = "ws://example.com/x"
			}
			if _, err := NewASR(settings.Provider{ID: pr.ID, Model: model, Endpoint: bad}, "k", nil); asr.KindOf(err) != asr.KindConfig {
				t.Errorf("%s %s accepts %s: %v", pr.ID, model, bad, err)
			}
		}
		if _, err := NewASR(settings.Provider{ID: pr.ID}, "", nil); asr.KindOf(err) != asr.KindConfig {
			t.Errorf("%s works without a key: %v", pr.ID, err)
		}
	}
}

// TestSpeechStreamingChoice checks the shared remote setup seam used by
// dictation and meetings: nil keeps the old route, an explicit choice wins,
// and an unsupported choice is refused instead of silently sending the other
// kind of request.
func TestSpeechStreamingChoice(t *testing.T) {
	on, off := true, false
	for _, tc := range []struct {
		name     string
		provider settings.Provider
		stream   bool
		file     bool
		wantErr  bool
	}{
		{"default", settings.Provider{ID: "soniox"}, true, true, false},
		{"explicit stream", settings.Provider{ID: "soniox", Stream: &on}, true, true, false},
		{"explicit upload", settings.Provider{ID: "soniox", Stream: &off}, false, true, false},
		{"muse upload", settings.Provider{ID: "muse", Stream: &off}, false, true, false},
		{"openai upload", settings.Provider{ID: "openai", Stream: &off}, false, true, false},
		{"openai stream", settings.Provider{ID: "openai", Stream: &on}, true, true, false},
		{"stream only cannot upload", settings.Provider{ID: "gemini", Stream: &off}, false, false, true},
		{"upload only cannot stream", settings.Provider{ID: "mimo", Stream: &on}, false, false, true},
		{"streaming model cannot upload", settings.Provider{ID: "doubao", Stream: &off}, false, false, true},
		{"flash model cannot stream", settings.Provider{ID: "doubao", Model: "volc.bigasr.auc_turbo", Stream: &on}, false, false, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c, err := NewASR(tc.provider, "k", nil)
			if tc.wantErr {
				if asr.KindOf(err) != asr.KindConfig {
					t.Fatalf("NewASR error = %v, want config error", err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			caps := c.Caps()
			if caps.Stream != tc.stream || caps.File != tc.file {
				t.Fatalf("caps = %+v, want stream=%v file=%v", caps, tc.stream, tc.file)
			}
			_, isStreamer := c.(asr.Streamer)
			if isStreamer && caps.Stream != tc.stream {
				t.Fatalf("Streamer with Caps.Stream=%v", caps.Stream)
			}
		})
	}
}

// TestSpeechReady: a speech setup is offered once its key is saved (an
// OpenAI-compatible server on this Mac needs none), in the presets' order;
// removing one puts the features that used it back on automatic, and
// leaves the language models alone.
func TestSpeechReady(t *testing.T) {
	var s settings.Settings
	PutSpeech(&s, settings.Provider{ID: "gemini"})
	PutSpeech(&s, settings.Provider{ID: "doubao", AppID: "a"})
	PutSpeech(&s, settings.Provider{ID: "openai"}) // no key
	PutSpeech(&s, settings.Provider{ID: "doubao", AppID: "b", Model: "volc.bigasr.sauc.duration"})
	PutSpeech(&s, settings.Provider{ID: StepFunASR, Endpoint: "http://127.0.0.1:8000/v1"}) // a Whisper server on this Mac: no key needed
	Put(&s, settings.Provider{ID: "openai"})
	hasKey := func(id string) bool { return id != "openai" && id != StepFunASR }
	var got []string
	for _, p := range SpeechReady(s, hasKey) {
		got = append(got, p.ID+"="+SpeechModel(p)+"/"+p.AppID)
	}
	if strings.Join(got, " ") != "doubao=volc.bigasr.sauc.duration/b stepfun=step-asr/ gemini=gemini-3.5-transcribe-live/" || len(s.Providers.ASR) != 4 {
		t.Fatalf("ready %q, setups %+v", got, s.Providers.ASR)
	}
	s.Features.Transcribe.ASR, s.Features.Rewrite.ASR, s.Features.Translate.LLM, s.Features.Meeting.ASR = "openai", "asr.local", "openai", "openai"
	RemoveSpeech(&s, "openai")
	if _, ok := SpeechSetup(s, "openai"); ok || s.Features.Transcribe.ASR != "" || s.Features.Rewrite.ASR != "asr.local" || s.Features.Meeting.ASR != "" ||
		s.Features.Translate.LLM != "openai" || len(s.Providers.LLM) != 1 {
		t.Fatalf("after RemoveSpeech: %+v %+v", s.Providers, s.Features)
	}
}

// localSpeech is a local.Services with one speech model.
type localSpeech struct{ local.NotInstalled }

var localASR = local.Model{Kind: local.ASR, ID: "asr.qwen3", Name: "Qwen3-ASR 1.7B (8bit)"}

func (localSpeech) Installed(kind local.Kind) []local.Model {
	if kind == local.ASR {
		return []local.Model{localASR}
	}
	return nil
}

func (localSpeech) ASR(_ context.Context, id string) (asr.Provider, local.Model, error) {
	return nil, localASR, nil
}

// TestServicesSpeech: the ready speech services come after the local
// speech model in every speech menu, never in the language models'; a
// feature's choice opens the remote one, automatic keeps the local one;
// a named speech model that is not installed is never replaced by a remote
// service (its audio would leave the computer).
func TestServicesSpeech(t *testing.T) {
	opened := ""
	svc := NewServices(localSpeech{}, func(kind local.Kind, p settings.Provider) string { return string(kind) + ":" + p.ID },
		nil, func(_ context.Context, p settings.Provider) (asr.Provider, error) {
			opened = p.ID
			return NewASR(p, "k", nil)
		})
	svc.SetReady(local.ASR, []settings.Provider{{ID: "doubao"}, {ID: "openai"}})
	list := svc.Installed(local.ASR)
	if len(list) != 3 || list[0].ID != localASR.ID || list[1].ID != "doubao" || list[1].Name != "asr:doubao" || list[1].Kind != local.ASR || len(svc.Installed(local.LLM)) != 0 {
		t.Fatalf("installed %+v", list)
	}
	if !list[1].Stream || !list[2].Stream {
		t.Errorf("streams: doubao %v, openai %v", list[1].Stream, list[2].Stream)
	}
	if _, m, err := svc.ASR(context.Background(), ""); err != nil || m.ID != localASR.ID || opened != "" {
		t.Fatalf("automatic: %+v %v %q", m, err, opened)
	}
	p, m, err := svc.ASR(context.Background(), "doubao")
	if err != nil || m.ID != "doubao" || opened != "doubao" || !p.Caps().Stream {
		t.Fatalf("remote: %+v %v %q", m, err, opened)
	}
	svc.SetReady(local.ASR, []settings.Provider{{ID: "doubao", Model: doubao.ModelFlash}})
	if list := svc.Installed(local.ASR); list[1].Stream {
		t.Error("Doubao's flash recognition streams")
	}
	off := false
	svc.SetReady(local.ASR, []settings.Provider{
		{ID: "soniox", Stream: &off}, {ID: "muse", Stream: &off},
		{ID: "openai", Endpoint: "http://127.0.0.1:8000/v1"},
	})
	for _, model := range svc.Installed(local.ASR)[1:] {
		client, selected, err := svc.ASR(context.Background(), model.ID)
		if err != nil {
			t.Fatal(err)
		}
		if model.Stream || selected.Stream || client.Caps().Stream {
			t.Errorf("%s: upload selected, menu=%v selected=%v client=%v", model.ID, model.Stream, selected.Stream, client.Caps().Stream)
		}
	}
	svc.SetReady(local.ASR, nil)
	if _, m, _ := svc.ASR(context.Background(), "doubao"); m.ID != localASR.ID {
		t.Fatalf("not ready any more: %+v", m)
	}

	opened = ""
	none := NewServices(local.NotInstalled{}, func(kind local.Kind, p settings.Provider) string { return p.ID }, nil,
		func(_ context.Context, p settings.Provider) (asr.Provider, error) {
			opened = p.ID
			return NewASR(p, "k", nil)
		})
	none.SetReady(local.ASR, []settings.Provider{{ID: GroqASR}})
	if _, m, err := none.ASR(context.Background(), "asr.accurate"); opened != "" || !errors.Is(err, local.ErrNotInstalled) {
		t.Fatalf("a missing on-device model opened %q (model %+v, err %v)", opened, m, err)
	}
	if _, m, err := none.ASR(context.Background(), GroqASR); err != nil || m.ID != GroqASR || opened != GroqASR {
		t.Fatalf("the named remote service: %+v %v %q", m, err, opened)
	}
}

// TestSpeechTest: the connection test recognises a second of silence:
// Zhipu's upload gets its form (file, model, no language) and the answer
// "" works; a refused key fails, and the log line never shows it.
func TestSpeechTest(t *testing.T) {
	status, form := 200, ""
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		r.ParseMultipartForm(1 << 20)
		form = r.URL.Path + " " + r.Header.Get("Authorization") + " model=" + r.FormValue("model") + " language=" + r.FormValue("language")
		w.WriteHeader(status)
		if status != 200 {
			io.WriteString(w, `{"error":{"code":"1000","message":"身份验证失败 key zk-secret-9"}}`)
			return
		}
		io.WriteString(w, `{"id":"x","model":"glm-asr-2512","text":""}`)
	}))
	defer srv.Close()
	p := settings.Provider{ID: ZhipuASR, Endpoint: srv.URL + "/api/paas/v4/audio/transcriptions"}
	if res := TestSpeech(context.Background(), p, "zk-secret-9", nil); res.Err != nil || res.Latency <= 0 ||
		form != "/api/paas/v4/audio/transcriptions Bearer zk-secret-9 model=glm-asr-2512 language=" {
		t.Fatalf("test %+v, request %q", res, form)
	}
	status = 401
	res := TestSpeech(context.Background(), p, "zk-secret-9", nil)
	if asr.KindOf(res.Err) != asr.KindAuth {
		t.Fatalf("refused: %v", res.Err)
	}
	if level, msg := SpeechTestLog(p, res, "zk-secret-9"); level != "warning" || strings.Contains(msg, "zk-secret-9") || !strings.Contains(msg, "speech service zhipu (model glm-asr-2512)") {
		t.Errorf("log %s %q", level, msg)
	}
}

// TestSpeechErrorsHideKey: every speech service whose server quotes the
// key in a refusal (an upload's 400, a WebSocket handshake's) returns the
// error with the key blanked out, also when the message is long enough
// for the detail's 300-byte clip to cut the key in two.
func TestSpeechErrorsHideKey(t *testing.T) {
	const key = "sk-speech-secret-31-0123456789abcdefghijklmnopqrstuvwxyz0123456789abcdefghijklmnopqrstuvwxyz"
	for _, pad := range []string{"", strings.Repeat("x", 252)} {
		for _, pr := range speechPresets {
			for _, model := range append([]string{""}, pr.Uploads...) {
				url := asrtest.RefuseServer(t, 400, `{"error":{"message":"`+pad+`bad key `+key+`"}}`)
				if !pr.Streams(model) {
					url = "http" + strings.TrimPrefix(url, "ws")
				}
				testModel := model
				if pr.ID == CustomASR && testModel == "" {
					testModel = "asr-1.0"
				}
				c, err := NewASR(settings.Provider{ID: pr.ID, Model: testModel, Endpoint: url}, key, nil)
				if err != nil {
					t.Fatalf("%s %s: %v", pr.ID, model, err)
				}
				_, err = asr.Recognize(context.Background(), c, asr.Silence(time.Second), "", nil, "", asr.Feed{})
				if err == nil || strings.Contains(err.Error(), key[:12]) || !strings.Contains(err.Error(), "[key]") {
					t.Errorf("%s %s (%d bytes before the key): %v", pr.ID, model, len(pad), err)
				}
			}
		}
	}
}

func TestSpeechPresetsIncludeMiniMaxMOSSAndQwen3ASRFlash(t *testing.T) {
	mm, ok := LookupSpeech("minimax")
	if !ok {
		t.Fatal("missing minimax speech preset")
	}
	if mm.Endpoint != "https://api.minimaxi.com/v1/speech_to_text" || mm.Model != "asr-1.0" {
		t.Errorf("unexpected minimax preset: %+v", mm)
	}

	moss, ok := LookupSpeech("moss")
	if !ok {
		t.Fatal("missing moss speech preset")
	}
	if moss.Endpoint != "https://api.mosi.cn/v1/audio/transcriptions" || moss.Model != "moss-transcribe-diarize-pro" {
		t.Errorf("unexpected moss preset: %+v", moss)
	}
	if !slices.Contains(moss.Models, "moss-transcribe-diarize-pro") || !slices.Contains(moss.Models, "moss-transcribe-diarize-flash-2026-09-02") {
		t.Errorf("moss models missing pro/flash: %v", moss.Models)
	}

	sf, ok := LookupSpeech("siliconflow")
	if !ok {
		t.Fatal("missing siliconflow speech preset")
	}
	if sf.Endpoint != "https://api.siliconflow.cn/v1/audio/transcriptions" || sf.Model != "Qwen/Qwen3-ASR-1.7B" {
		t.Errorf("unexpected siliconflow preset: %+v", sf)
	}

	or, ok := LookupSpeech("openrouter")
	if !ok {
		t.Fatal("missing openrouter speech preset")
	}
	if or.Endpoint != "https://openrouter.ai/api/v1/audio/transcriptions" || or.Model != "qwen/qwen3-asr-1.7b" {
		t.Errorf("unexpected openrouter preset: %+v", or)
	}

	al, ok := LookupSpeech("aliyun")
	if !ok {
		t.Fatal("missing aliyun speech preset")
	}
	if al.Streams("qwen3-asr-flash") {
		t.Errorf("qwen3-asr-flash should be HTTP upload, not WebSocket stream")
	}
	if !al.Streams("qwen3-asr-flash-realtime") {
		t.Errorf("qwen3-asr-flash-realtime should stream")
	}
}

func TestAliyunQwen3ASRFlashRoutesToChatCompletionsWithSystemContext(t *testing.T) {
	var gotPath, gotBody string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPath = r.URL.Path
		b, _ := io.ReadAll(r.Body)
		gotBody = string(b)
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(`{"choices":[{"message":{"content":"今天测试一下 vLLM 和 Qwen3 ASR"}}]}`))
	}))
	defer srv.Close()

	// Even when the user left Aliyun's default WebSocket inference path, selecting qwen3-asr-flash
	// must seamlessly route to /compatible-mode/v1/chat/completions over HTTP(S).
	wsStyle := "ws" + strings.TrimPrefix(srv.URL, "http") + "/api-ws/v1/inference"
	c, err := NewASR(settings.Provider{ID: "aliyun", Model: "qwen3-asr-flash", Endpoint: wsStyle}, "sk-dashscope", srv.Client())
	if err != nil {
		t.Fatalf("NewASR aliyun qwen3-asr-flash failed: %v", err)
	}
	res, err := asr.Recognize(context.Background(), c, asr.Silence(time.Second), "zh", []string{"vLLM", "Qwen3"}, "技术词典：vLLM 推理引擎", asr.Feed{})
	if err != nil {
		t.Fatalf("Recognize failed: %v", err)
	}
	if gotPath != "/compatible-mode/v1/chat/completions" {
		t.Errorf("path = %q, want /compatible-mode/v1/chat/completions", gotPath)
	}
	if !strings.Contains(gotBody, `"role":"system"`) || !strings.Contains(gotBody, "vLLM") {
		t.Errorf("expected system context with vLLM in body: %.240s", gotBody)
	}
	if res.Text != "今天测试一下 vLLM 和 Qwen3 ASR" {
		t.Errorf("text = %q", res.Text)
	}
}

func TestSpeechPresetsDeclarativeCapabilities(t *testing.T) {
	presets := SpeechPresets()
	if len(presets) != 17 {
		t.Fatalf("expected 17 speech presets, got %d", len(presets))
	}
	wantContext := map[string]bool{
		"soniox":      true,
		"aliyun":      true,
		"openai":      true,
		"doubao":      true,
		"custom":      true,
		"groq":        true,
		"mistral":     false,
		"fireworks":   false,
		"siliconflow": false,
		"mimo":        false,
		"gemini":      false,
		"muse":        true,
		"moss":        false,
		"zhipu":       false,
		"stepfun":     false,
		"minimax":     false,
		"openrouter":  false,
	}
	wantCodec := map[string]string{
		"openai":      "m4a",
		"siliconflow": "m4a",
		"openrouter":  "m4a",
		"soniox":      "m4a",
		"minimax":     "m4a",
		"moss":        "m4a",
		"stepfun":     "m4a",
		"zhipu":       "m4a",
		"groq":        "m4a",
		"mistral":     "m4a",
		"fireworks":   "m4a",
		"aliyun":      "wav",
		"doubao":      "wav",
		"mimo":        "wav",
		"gemini":      "wav",
		"muse":        "wav",
		"custom":      "wav",
	}
	seen := map[string]bool{}
	for _, pr := range presets {
		seen[pr.ID] = true
		wc, ok := wantContext[pr.ID]
		if !ok {
			t.Errorf("unexpected preset id %q", pr.ID)
			continue
		}
		if pr.SupportsContext != wc {
			t.Errorf("%s: SupportsContext = %v, want %v", pr.ID, pr.SupportsContext, wc)
		}
		if pr.BatchCodec != wantCodec[pr.ID] {
			t.Errorf("%s: BatchCodec = %q, want %q", pr.ID, pr.BatchCodec, wantCodec[pr.ID])
		}
		if pr.Transport == "" {
			t.Errorf("%s: Transport must not be empty", pr.ID)
		}
	}
	for id := range wantContext {
		if !seen[id] {
			t.Errorf("missing expected speech preset %q", id)
		}
	}
}

func TestSpeechTransportsAndResolution(t *testing.T) {
	cases := []struct {
		name string
		p    settings.Provider
		want []string
	}{
		{"openai gpt-4o-mini-transcribe", settings.Provider{ID: "openai", Model: "gpt-4o-mini-transcribe"}, []string{"websocket", "sse", "batch"}},
		{"openai gpt-4o-transcribe", settings.Provider{ID: "openai", Model: "gpt-4o-transcribe"}, []string{"websocket", "sse", "batch"}},
		{"openai whisper-1", settings.Provider{ID: "openai", Model: "whisper-1"}, []string{"websocket", "sse", "batch"}},
		{"openai diarize", settings.Provider{ID: "openai", Model: "gpt-4o-transcribe-diarize"}, []string{"sse", "batch"}},
		{"openai proxy host", settings.Provider{ID: "openai", Endpoint: "https://proxy.example.com/v1", Model: "gpt-4o-mini-transcribe"}, []string{"sse", "batch"}},
		{"soniox", settings.Provider{ID: "soniox", Model: "stt-rt-v6"}, []string{"websocket", "batch"}},
		{"moss", settings.Provider{ID: "moss", Model: "moss-transcribe-diarize-pro"}, []string{"sse", "batch"}},
		{"mistral", settings.Provider{ID: "mistral", Model: "voxtral-mini-transcribe-3-0"}, []string{"sse", "batch"}},
		{"groq", settings.Provider{ID: "groq", Model: "whisper-large-v3-turbo"}, []string{"sse", "batch"}},
		{"siliconflow", settings.Provider{ID: "siliconflow", Model: "Qwen/Qwen3-ASR-1.7B"}, []string{"sse", "batch"}},
		{"openrouter", settings.Provider{ID: "openrouter", Model: "openai/whisper-large-v3-turbo"}, []string{"sse", "batch"}},
		{"stepfun", settings.Provider{ID: "stepfun", Model: "step-asr"}, []string{"sse", "batch"}},
		{"fireworks", settings.Provider{ID: "fireworks", Model: "whisper-v3-turbo"}, []string{"sse", "batch"}},
		{"custom multipart", settings.Provider{ID: "custom", Endpoint: "https://relay.example.com/v1", Model: "custom-stt"}, []string{"sse", "batch"}},
		{"custom chat completions", settings.Provider{ID: "custom", Endpoint: "https://relay.example.com/v1/chat/completions", Model: "custom-audio"}, []string{"batch"}},
		{"zhipu basic", settings.Provider{ID: "zhipu", Model: "glm-asr-2512"}, []string{"batch"}},
		{"minimax", settings.Provider{ID: "minimax", Model: "asr-1.0"}, []string{"batch"}},
		{"mimo", settings.Provider{ID: "mimo", Model: "mimo-v2.5-asr"}, []string{"batch"}},
		{"aliyun qwen3-asr-flash", settings.Provider{ID: "aliyun", Model: "qwen3-asr-flash"}, []string{"batch"}},
		{"doubao auc_turbo", settings.Provider{ID: "doubao", Model: "volc.bigasr.auc_turbo"}, []string{"batch"}},
		{"gemini", settings.Provider{ID: "gemini", Model: "gemini-3.5-transcribe-live"}, []string{"websocket"}},
		{"aliyun fun-asr-realtime", settings.Provider{ID: "aliyun", Model: "fun-asr-realtime"}, []string{"websocket"}},
		{"doubao sauc", settings.Provider{ID: "doubao", Model: "volc.seedasr.sauc.duration"}, []string{"websocket"}},
	}
	for _, tc := range cases {
		if got := SpeechTransports(tc.p); !slices.Equal(got, tc.want) {
			t.Errorf("%s: SpeechTransports = %v, want %v", tc.name, got, tc.want)
		}
	}

	// Resolution: auto NEVER defaults to sse.
	if got := ResolveSpeechTransport(settings.Provider{ID: "moss"}, true); got != SpeechTransportBatch {
		t.Errorf("moss auto(live=true) = %q, want batch", got)
	}
	if got := ResolveSpeechTransport(settings.Provider{ID: "custom", Endpoint: "https://relay.example.com/v1", Model: "m"}, true); got != SpeechTransportBatch {
		t.Errorf("custom auto(live=true) = %q, want batch", got)
	}
	if got := ResolveSpeechTransport(settings.Provider{ID: "openai", Model: "whisper-1"}, true); got != SpeechTransportWebSocket {
		t.Errorf("openai whisper-1 auto(live=true) = %q, want websocket", got)
	}
	if got := ResolveSpeechTransport(settings.Provider{ID: "openai", Model: "whisper-1"}, false); got != SpeechTransportBatch {
		t.Errorf("openai whisper-1 auto(live=false) = %q, want batch", got)
	}
	if got := ResolveSpeechTransport(settings.Provider{ID: "moss", SpeechTransport: "sse"}, false); got != SpeechTransportSSE {
		t.Errorf("moss explicit sse = %q, want sse", got)
	}
	if got := ResolveSpeechTransport(settings.Provider{ID: "soniox", SpeechTransport: "batch"}, true); got != SpeechTransportBatch {
		t.Errorf("soniox explicit batch = %q, want batch", got)
	}
	if got := ResolveSpeechTransport(settings.Provider{ID: "gemini", SpeechTransport: "batch"}, false); got != SpeechTransportWebSocket {
		t.Errorf("gemini unsupported batch = %q, want websocket", got)
	}
	if got := NormalizeSpeechTransport("realtimeWebSocket"); got != SpeechTransportWebSocket {
		t.Errorf("legacy realtimeWebSocket = %q", got)
	}
	if got := NormalizeSpeechTransport("httpStream"); got != SpeechTransportSSE {
		t.Errorf("legacy httpStream = %q", got)
	}
	if got := NormalizeSpeechTransport("httpBatch"); got != SpeechTransportBatch {
		t.Errorf("legacy httpBatch = %q", got)
	}
	if got := NormalizeSpeechTransport("automatic"); got != SpeechTransportAuto {
		t.Errorf("legacy automatic = %q", got)
	}

	// NewASR honors SpeechTransport for Caps().Stream on OpenAI & Soniox.
	oaiBatch, err := NewASR(settings.Provider{ID: "openai", Model: "gpt-4o-mini-transcribe", SpeechTransport: "batch"}, "sk-test", nil)
	if err != nil {
		t.Fatalf("NewASR openai batch: %v", err)
	}
	if oaiBatch.Caps().Stream {
		t.Errorf("openai explicit batch must disable Caps().Stream")
	}
	oaiSSE, err := NewASR(settings.Provider{ID: "openai", Model: "gpt-4o-mini-transcribe", SpeechTransport: "sse"}, "sk-test", nil)
	if err != nil {
		t.Fatalf("NewASR openai sse: %v", err)
	}
	if oaiSSE.Caps().Stream {
		t.Errorf("openai explicit sse must disable Caps().Stream")
	}
	sxBatch, err := NewASR(settings.Provider{ID: "soniox", SpeechTransport: "batch"}, "sk-test", nil)
	if err != nil {
		t.Fatalf("NewASR soniox batch: %v", err)
	}
	if sxBatch.Caps().Stream {
		t.Errorf("soniox explicit batch must disable Caps().Stream")
	}
	sxAuto, err := NewASR(settings.Provider{ID: "soniox"}, "sk-test", nil)
	if err != nil {
		t.Fatalf("NewASR soniox auto: %v", err)
	}
	if !sxAuto.Caps().Stream {
		t.Errorf("soniox auto must keep Caps().Stream=true")
	}
}
