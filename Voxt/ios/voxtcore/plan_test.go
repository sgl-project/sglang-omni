package voxtcore

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
)

func TestResolveASRPlanSecretFreeDeterministicAndCompact(t *testing.T) {
	const secret = "sk-live-never-leak-9876543210"
	var bigTerms []Term
	for i := 0; i < 120; i++ {
		bigTerms = append(bigTerms, Term{Term: "TermLongIdentifier_" + strings.Repeat("x", 20)})
	}
	req := ASRPlanRequest{
		Preset:        "soniox",
		Endpoint:      "wss://relay.example.com/transcribe-websocket",
		Model:         "stt-rt-v6",
		Key:           secret,
		Language:      "zh-Hans",
		LanguageHints: []string{"en", "yue"},
		Prompt:        strings.Repeat("语音识别上下文提示词 ", 300),
		Terms:         bigTerms,
	}

	p1, err := ResolveASRPlan(req)
	if err != nil {
		t.Fatalf("ResolveASRPlan: %v", err)
	}
	p2, err := ResolveASRPlan(req)
	if err != nil {
		t.Fatalf("ResolveASRPlan second call: %v", err)
	}
	b1, err := json.Marshal(p1)
	if err != nil {
		t.Fatal(err)
	}
	b2, err := json.Marshal(p2)
	if err != nil {
		t.Fatal(err)
	}
	if string(b1) != string(b2) {
		t.Fatalf("plan JSON is not deterministic:\n1=%s\n2=%s", b1, b2)
	}
	if len(b1) >= 3072 {
		t.Fatalf("plan JSON is %d bytes, must be < 3072 bytes", len(b1))
	}
	if strings.Contains(string(b1), secret) {
		t.Fatalf("plan JSON leaked API key: %s", b1)
	}
	if p1.Headers["Authorization"] != "Bearer ${API_KEY}" {
		t.Fatalf("Authorization header = %q, want Bearer ${API_KEY}", p1.Headers["Authorization"])
	}
	if p1.RestBaseURL != "https://relay.example.com/v1" {
		t.Fatalf("RestBaseURL = %q, want https://relay.example.com/v1", p1.RestBaseURL)
	}
	if p1.AsyncModel != "stt-async-v6" {
		t.Fatalf("AsyncModel = %q, want stt-async-v6", p1.AsyncModel)
	}
	if p1.Context == nil || len(p1.Context.Terms) == 0 || p1.Context.Text == "" {
		t.Fatalf("expected Soniox context.terms and context.text, got %+v", p1.Context)
	}
	if !slices.Equal(p1.LanguageHints, []string{"zh", "en"}) {
		t.Fatalf("LanguageHints = %v, want [zh en]", p1.LanguageHints)
	}
	if !p1.SupportsContext || p1.BatchCodec != "m4a" {
		t.Fatalf("Soniox caps: SupportsContext=%v BatchCodec=%q", p1.SupportsContext, p1.BatchCodec)
	}
}

func TestResolveASRPlanProviderSpecificsAndRPC(t *testing.T) {
	c := &Calls{}

	// 1. Zhipu Basic mode (no response_format, no language form field).
	zhipu := call[ResolvedASRPlan](t, c, "", MethodSpeechPlan, ASRPlanRequest{
		Preset:   "zhipu",
		Language: "zh-Hans",
		Key:      "zk-secret",
	})
	if zhipu.Error != nil {
		t.Fatalf("zhipu: %v", zhipu.Error)
	}
	zp := zhipu.Result
	if !zp.Basic || zp.Transport != "http_multipart" || zp.BatchCodec != "m4a" || zp.SupportsContext {
		t.Fatalf("zhipu plan = %+v", zp)
	}
	if _, hasRF := zp.FormFields["response_format"]; hasRF {
		t.Errorf("zhipu Basic must not set response_format: %v", zp.FormFields)
	}
	if _, hasLang := zp.FormFields["language"]; hasLang {
		t.Errorf("zhipu Basic must not set language form field: %v", zp.FormFields)
	}
	if zp.Headers["Authorization"] != "Bearer ${API_KEY}" {
		t.Errorf("zhipu Authorization = %q", zp.Headers["Authorization"])
	}

	// 2. MiniMax language header (no language/prompt form fields).
	mm := call[ResolvedASRPlan](t, c, "", MethodSpeechPlan, ASRPlanRequest{
		Preset:   "minimax",
		Language: "zh-Hans",
		Prompt:   "ignored",
		Terms:    []Term{{Term: "Voxt"}},
	})
	if mm.Error != nil {
		t.Fatalf("minimax: %v", mm.Error)
	}
	mp := mm.Result
	if mp.Endpoint != "https://api.minimaxi.com/v1/speech_to_text" || mp.LanguageHeader != "language" || mp.Headers["language"] != "zh" {
		t.Fatalf("minimax plan = %+v", mp)
	}
	if _, ok := mp.FormFields["language"]; ok {
		t.Errorf("minimax must not put language in formFields: %v", mp.FormFields)
	}
	if _, ok := mp.FormFields["prompt"]; ok {
		t.Errorf("minimax must not put prompt in formFields: %v", mp.FormFields)
	}
	if mp.SupportsContext || mp.BatchCodec != "m4a" {
		t.Errorf("minimax caps: SupportsContext=%v BatchCodec=%q", mp.SupportsContext, mp.BatchCodec)
	}

	// 3. MOSS diarize post-strip regex strips [S01] and [0.11] tags.
	moss := call[ResolvedASRPlan](t, c, "", MethodSpeechPlan, ASRPlanRequest{
		Preset: "moss",
		Model:  "moss-transcribe-diarize",
	})
	if moss.Error != nil {
		t.Fatalf("moss: %v", moss.Error)
	}
	if moss.Result.PostStripRegex == "" {
		t.Fatalf("moss plan missing PostStripRegex: %+v", moss.Result)
	}
	re, err := regexp.Compile(moss.Result.PostStripRegex)
	if err != nil {
		t.Fatalf("invalid PostStripRegex %q: %v", moss.Result.PostStripRegex, err)
	}
	cleaned := strings.Join(strings.Fields(re.ReplaceAllString("[0.11] [S01] 今天测试 vLLM [1.03]", " ")), " ")
	if cleaned != "今天测试 vLLM" {
		t.Errorf("moss strip got %q, want %q", cleaned, "今天测试 vLLM")
	}

	// 4. StepFun NoSpeech silence substrings.
	sf := call[ResolvedASRPlan](t, c, "", MethodSpeechPlan, ASRPlanRequest{Preset: "stepfun"})
	if sf.Error != nil {
		t.Fatalf("stepfun: %v", sf.Error)
	}
	if !slices.Contains(sf.Result.SilenceSubstrings, "no speech") || sf.Result.BatchCodec != "m4a" || sf.Result.SupportsContext {
		t.Fatalf("stepfun plan = %+v", sf.Result)
	}

	// 5. Aliyun qwen3-asr-flash chat-audio vs realtime/inference WS.
	alHTTP := call[ResolvedASRPlan](t, c, "", MethodSpeechPlan, ASRPlanRequest{
		Preset:   "aliyun",
		Model:    "qwen3-asr-flash",
		Endpoint: "wss://dashscope.aliyuncs.com/api-ws/v1/inference",
		Language: "zh",
		Terms:    []Term{{Term: "vLLM"}},
	})
	if alHTTP.Error != nil {
		t.Fatalf("aliyun flash: %v", alHTTP.Error)
	}
	if alHTTP.Result.Transport != "http_chat_audio" || alHTTP.Result.Stream ||
		alHTTP.Result.Endpoint != "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions" ||
		!alHTTP.Result.SupportsContext || alHTTP.Result.BatchCodec != "wav" {
		t.Fatalf("aliyun flash plan = %+v", alHTTP.Result)
	}

	alWS := call[ResolvedASRPlan](t, c, "", MethodSpeechPlan, ASRPlanRequest{
		Preset: "aliyun",
		Model:  "qwen3-asr-flash-realtime",
	})
	if alWS.Error != nil {
		t.Fatalf("aliyun ws: %v", alWS.Error)
	}
	if alWS.Result.Transport != "ws_aliyun_realtime" || !alWS.Result.Stream ||
		!strings.HasPrefix(alWS.Result.Endpoint, "wss://dashscope.aliyuncs.com/api-ws/v1/realtime?model=qwen3-asr-flash-realtime") {
		t.Fatalf("aliyun ws plan = %+v", alWS.Result)
	}

	// 6. OpenRouter '/' namespaced model stays on multipart /audio/transcriptions.
	or := call[ResolvedASRPlan](t, c, "", MethodSpeechPlan, ASRPlanRequest{
		Preset:   "openrouter",
		Endpoint: "https://openrouter.ai/api/v1",
		Model:    "qwen/qwen-audio-3.1-asr-flash",
	})
	if or.Error != nil {
		t.Fatalf("openrouter: %v", or.Error)
	}
	if or.Result.Transport != "http_multipart" || or.Result.Endpoint != "https://openrouter.ai/api/v1/audio/transcriptions" ||
		or.Result.BatchCodec != "m4a" || or.Result.SupportsContext {
		t.Fatalf("openrouter plan = %+v", or.Result)
	}

	// 7. SpeechPresets RPC exposes SupportsContext and BatchCodec.
	sp := call[[]SpeechPreset](t, c, "", MethodSpeechPresets, struct{}{})
	if sp.Error != nil || len(sp.Result) != 17 {
		t.Fatalf("speech.presets = %+v (len %d)", sp.Error, len(sp.Result))
	}
	byID := map[string]SpeechPreset{}
	for _, p := range sp.Result {
		byID[p.ID] = p
	}
	if !byID["soniox"].SupportsContext || byID["soniox"].BatchCodec != "m4a" ||
		byID["soniox"].RestEndpoint != "https://api.soniox.com/v1" ||
		byID["siliconflow"].SupportsContext || byID["siliconflow"].BatchCodec != "m4a" ||
		!byID["aliyun"].SupportsContext || byID["aliyun"].BatchCodec != "wav" {
		t.Fatalf("speech.presets capabilities wrong: soniox=%+v siliconflow=%+v aliyun=%+v",
			byID["soniox"], byID["siliconflow"], byID["aliyun"])
	}

	// 8. MOSS hosted preset defaults to moss-transcribe-diarize-pro and sends bounded keyterms JSON instead of prompt.
	var manyTerms []Term
	for i := 0; i < 25; i++ {
		manyTerms = append(manyTerms, Term{Term: "Keyterm" + string(rune('A'+i))})
	}
	mossPlan := call[ResolvedASRPlan](t, c, "", MethodSpeechPlan, ASRPlanRequest{
		Preset: "moss",
		Prompt: "ignored freeform prompt",
		Terms:  manyTerms,
	})
	if mossPlan.Error != nil {
		t.Fatalf("moss plan: %v", mossPlan.Error)
	}
	if mossPlan.Result.Model != "moss-transcribe-diarize-pro" || mossPlan.Result.BatchCodec != "m4a" || mossPlan.Result.SupportsContext {
		t.Fatalf("moss plan metadata = %+v", mossPlan.Result)
	}
	if _, hasPrompt := mossPlan.Result.FormFields["prompt"]; hasPrompt {
		t.Errorf("moss plan should omit prompt form field: %v", mossPlan.Result.FormFields)
	}
	var kt []string
	if err := json.Unmarshal([]byte(mossPlan.Result.FormFields["keyterms"]), &kt); err != nil || len(kt) != 20 {
		t.Errorf("moss plan keyterms invalid (len=%d, err=%v): %q", len(kt), err, mossPlan.Result.FormFields["keyterms"])
	}
}

func TestResolveASRPlanAll13PresetsUnder3KBAndSecretFree(t *testing.T) {
	const secret = "sk-never-serialize-me-42"
	for _, pr := range SpeechPresets() {
		req := ASRPlanRequest{
			Preset:   pr.ID,
			Key:      secret,
			Language: "zh-Hans",
			Prompt:   "Context for Voxt",
			Terms:    []Term{{Term: "Voxt"}, {Term: "SGLang"}},
		}
		if pr.ID == "custom" {
			if _, err := ResolveASRPlan(req); err == nil {
				t.Errorf("custom without endpoint/model should fail")
			}
			req.Endpoint = "https://relay.example.com/v1"
			req.Model = "whisper-large-v3-turbo"
		}
		plan, err := ResolveASRPlan(req)
		if err != nil {
			t.Errorf("%s: ResolveASRPlan failed: %v", pr.ID, err)
			continue
		}
		raw, err := json.Marshal(plan)
		if err != nil {
			t.Fatalf("%s: marshal: %v", pr.ID, err)
		}
		if len(raw) >= 3072 {
			t.Errorf("%s: plan JSON is %d bytes (>= 3072)", pr.ID, len(raw))
		}
		if strings.Contains(string(raw), secret) {
			t.Errorf("%s: plan leaked secret", pr.ID)
		}
		if !strings.Contains(string(raw), "${API_KEY}") {
			t.Errorf("%s: plan missing ${API_KEY} placeholder: %s", pr.ID, raw)
		}
		if plan.BatchCodec != "m4a" && plan.BatchCodec != "wav" {
			t.Errorf("%s: unexpected BatchCodec %q", pr.ID, plan.BatchCodec)
		}
		if pr.ID == "openai" && plan.RealtimeURL == "" {
			t.Errorf("openai default preset should include RealtimeURL")
		}
		if pr.ID == "gemini" && plan.Headers["x-goog-api-key"] != "${API_KEY}" {
			t.Errorf("gemini headers = %v", plan.Headers)
		}
		if pr.ID == "muse" && (plan.Transport != "ws_muse" || !plan.Stream || plan.Context == nil || len(plan.Context.Terms) != 2 || plan.Prompt != "") {
			t.Errorf("muse plan = %+v", plan)
		}
	}

	// Doubao flash upload vs streaming.
	flash, err := ResolveASRPlan(ASRPlanRequest{Preset: "doubao", Model: "volc.bigasr.auc_turbo", AppID: "app1"})
	if err != nil || flash.Transport != "http_doubao_flash" || flash.Stream || flash.Headers["X-Api-App-Key"] != "app1" || flash.Headers["X-Api-Access-Key"] != "${API_KEY}" {
		t.Fatalf("doubao flash = %+v err=%v", flash, err)
	}
}

func TestTranscribeAcceptsM4AFileDirectly(t *testing.T) {
	var gotFilename, gotContentType string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if err := r.ParseMultipartForm(1 << 20); err != nil {
			t.Errorf("parse multipart: %v", err)
			http.Error(w, "bad form", http.StatusBadRequest)
			return
		}
		_, hdr, err := r.FormFile("file")
		if err != nil {
			t.Errorf("form file: %v", err)
			http.Error(w, "missing file", http.StatusBadRequest)
			return
		}
		gotFilename = hdr.Filename
		gotContentType = hdr.Header.Get("Content-Type")
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"text":"compressed m4a ok"}`))
	}))
	defer srv.Close()

	m4aPath := filepath.Join(t.TempDir(), "long-clip.m4a")
	fakeM4A := append([]byte{0x00, 0x00, 0x00, 0x18, 'f', 't', 'y', 'p', 'M', '4', 'A', ' '}, make([]byte, 128)...)
	if err := os.WriteFile(m4aPath, fakeM4A, 0o600); err != nil {
		t.Fatal(err)
	}
	res, err := Transcribe(context.Background(), SpeechRequest{
		Path:     m4aPath,
		Preset:   "openai",
		Endpoint: srv.URL + "/v1/audio/transcriptions",
		Model:    "gpt-4o-mini-transcribe",
		Key:      "test-key",
		Language: "zh",
	}, srv.Client())
	if err != nil {
		t.Fatalf("Transcribe(.m4a) failed: %v", err)
	}
	if res.Text != "compressed m4a ok" {
		t.Fatalf("text = %q, want compressed m4a ok", res.Text)
	}
	if !strings.HasSuffix(gotFilename, ".m4a") {
		t.Fatalf("uploaded filename = %q, want *.m4a", gotFilename)
	}
	if gotContentType != "audio/mp4" && gotContentType != "application/octet-stream" {
		t.Fatalf("uploaded content-type = %q", gotContentType)
	}
}

func TestResolveASRPlanRejectsEmptyPreset(t *testing.T) {
	if _, err := ResolveASRPlan(ASRPlanRequest{}); err == nil {
		t.Fatalf("expected error for empty ASR preset")
	}
}

func TestResolveASRPlanSpeechTransportAcrossProviders(t *testing.T) {
	// 1. Default ("") NEVER enables HTTP SSE; MOSS, OpenAI proxy, and custom default to batch.
	mossDefault, err := ResolveASRPlan(ASRPlanRequest{Preset: "moss"})
	if err != nil {
		t.Fatalf("moss default plan: %v", err)
	}
	if mossDefault.ResponseStream || mossDefault.FormFields["stream"] != "" || mossDefault.ResolvedTransport != "batch" {
		t.Fatalf("moss default should stay batch (no SSE): %+v", mossDefault)
	}
	if strings.Join(mossDefault.SupportedTransports, ",") != "sse,batch" {
		t.Fatalf("moss supportedTransports = %v, want [sse batch]", mossDefault.SupportedTransports)
	}

	// 2. Explicit "sse" enables HTTP SSE on MOSS and custom endpoints.
	mossSSE, err := ResolveASRPlan(ASRPlanRequest{Preset: "moss", SpeechTransport: "sse"})
	if err != nil {
		t.Fatalf("moss sse plan: %v", err)
	}
	if !mossSSE.ResponseStream || mossSSE.FormFields["stream"] != "true" || !strings.Contains(mossSSE.Headers["Accept"], "text/event-stream") || mossSSE.ResolvedTransport != "sse" {
		t.Fatalf("moss sse plan should enable HTTP SSE stream: %+v", mossSSE)
	}
	customSSE, err := ResolveASRPlan(ASRPlanRequest{
		Preset:          "custom",
		Endpoint:        "https://relay.example.com/v1",
		Model:           "custom-stt-v2",
		SpeechTransport: "sse",
	})
	if err != nil {
		t.Fatalf("custom sse: %v", err)
	}
	if !customSSE.ResponseStream || customSSE.FormFields["stream"] != "true" {
		t.Fatalf("custom sse override failed: %+v", customSSE)
	}

	// 3. OpenAI whisper-1 & gpt-4o-mini-transcribe expose all 3 transports; explicit batch disables RealtimeURL.
	oaiWhisper, err := ResolveASRPlan(ASRPlanRequest{Preset: "openai", Model: "whisper-1"})
	if err != nil {
		t.Fatalf("openai whisper-1 plan: %v", err)
	}
	if strings.Join(oaiWhisper.SupportedTransports, ",") != "websocket,sse,batch" || oaiWhisper.RealtimeURL == "" || oaiWhisper.ResolvedTransport != "websocket" || oaiWhisper.ResponseStream {
		t.Fatalf("openai whisper-1 default plan mismatch: %+v", oaiWhisper)
	}
	oaiBatch, err := ResolveASRPlan(ASRPlanRequest{Preset: "openai", Model: "gpt-4o-mini-transcribe", SpeechTransport: "batch"})
	if err != nil {
		t.Fatalf("openai batch plan: %v", err)
	}
	if oaiBatch.RealtimeURL != "" || oaiBatch.ResponseStream || oaiBatch.ResolvedTransport != "batch" {
		t.Fatalf("openai batch plan should disable WS & SSE: %+v", oaiBatch)
	}
	liveFalse := false
	oaiLiveOff, err := ResolveASRPlan(ASRPlanRequest{Preset: "openai", Model: "gpt-4o-mini-transcribe", LiveStreaming: &liveFalse})
	if err != nil {
		t.Fatalf("openai liveStreaming=false: %v", err)
	}
	if oaiLiveOff.RealtimeURL != "" || oaiLiveOff.ResolvedTransport != "batch" {
		t.Fatalf("openai liveStreaming=false should resolve to batch: %+v", oaiLiveOff)
	}

	// 4. Soniox explicit batch disables Stream.
	sxBatch, err := ResolveASRPlan(ASRPlanRequest{Preset: "soniox", SpeechTransport: "batch"})
	if err != nil {
		t.Fatalf("soniox batch: %v", err)
	}
	if sxBatch.Stream || sxBatch.ResolvedTransport != "batch" || strings.Join(sxBatch.SupportedTransports, ",") != "websocket,batch" {
		t.Fatalf("soniox batch mismatch: %+v", sxBatch)
	}
}

func TestSpeechRequestCarriesSpeechTransport(t *testing.T) {
	req := SpeechRequest{
		Path:            "/tmp/test.wav",
		Preset:          "moss",
		SpeechTransport: "sse",
	}
	raw, err := json.Marshal(req)
	if err != nil {
		t.Fatalf("marshal SpeechRequest: %v", err)
	}
	var decoded SpeechRequest
	if err := json.Unmarshal(raw, &decoded); err != nil {
		t.Fatalf("unmarshal SpeechRequest: %v", err)
	}
	if decoded.SpeechTransport != "sse" {
		t.Fatalf("expected decoded SpeechTransport=sse, got %q", decoded.SpeechTransport)
	}
}
