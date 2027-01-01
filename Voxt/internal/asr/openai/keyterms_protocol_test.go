package openai

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

func TestSelfHostedMTDSendsKeytermsWithoutOverwritingPrompt(t *testing.T) {
	var gotKeyterms, gotPrompt string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if err := r.ParseMultipartForm(4 << 20); err != nil {
			t.Errorf("parse multipart: %v", err)
		}
		gotKeyterms = r.FormValue("keyterms")
		gotPrompt = r.FormValue("prompt")
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"text":"[0.00][S01]今天讨论RadixArk和SGLang[3.20]"}`))
	}))
	defer srv.Close()

	c, err := New(asr.Config{
		Endpoint:   srv.URL + "/v1/audio/transcriptions",
		Model:      "OpenMOSS-Team/MOSS-Transcribe-Diarize",
		HTTPClient: srv.Client(),
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	// Of 25 terms the server takes 20 (it answers 400 for more), and neither
	// they nor a free prompt may replace the model's instruction.
	hints := make([]string, 25)
	for i := range hints {
		hints[i] = "Term" + string(rune('A'+i))
	}
	res, err := c.Transcribe(context.Background(), asr.FileRequest{
		Audio:      make([]byte, 3200),
		Format:     "pcm",
		SampleRate: 16000,
		Hints:      hints,
		Prompt:     "Weekly sync",
	})
	if err != nil {
		t.Fatalf("Transcribe: %v", err)
	}
	var parsed []string
	if err := json.Unmarshal([]byte(gotKeyterms), &parsed); err != nil || len(parsed) != 20 {
		t.Fatalf("self-hosted MTD keyterms = %q (len %d), want 20-item JSON array", gotKeyterms, len(parsed))
	}
	if gotPrompt != "" {
		t.Fatalf("self-hosted MTD prompt = %q, want empty (never overwrite instruction with bare hotwords)", gotPrompt)
	}
	if res.Text != "今天讨论RadixArk和SGLang" {
		t.Fatalf("stripped text = %q, want CJK-safe %q", res.Text, "今天讨论RadixArk和SGLang")
	}
}

func TestStripMOSSDiarizeTagsIsCJKSafeAndHandlesOrphans(t *testing.T) {
	cases := []struct {
		in, want string
	}{
		{"[0.31][S01]今天下午三点开会，[6.45][7.11][S01]讨论VoxtNew。[9.91]", "今天下午三点开会，讨论VoxtNew。"},
		{"[0.00][S01]Hello [1,25]world[2,40]", "Hello world"},
		{"0.00]S01]你好世界[1.20]", "你好世界"},
	}
	for _, tc := range cases {
		if got := stripMOSSDiarizeTags(tc.in); got != tc.want {
			t.Errorf("strip(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}
