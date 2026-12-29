package openai

import (
	"context"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

func TestDiarizeRequestsDiarizedJSONAndParsesSegments(t *testing.T) {
	var gotFormat string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if err := r.ParseMultipartForm(4 << 20); err != nil {
			t.Errorf("ParseMultipartForm: %v", err)
		}
		gotFormat = r.FormValue("response_format")
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
			"text":"[0.10][S01] Hello everyone. [2.40][2.50][S02] Let's begin. [4.10]",
			"language":"en",
			"duration":4.2,
			"segments":[
				{"start":0.1,"end":2.4,"speaker":"S01","text":"Hello everyone."},
				{"start":2.5,"end":4.1,"speaker":"S02","text":"Let's begin."}
			]
		}`))
	}))
	defer srv.Close()

	c, err := New(asr.Config{Endpoint: srv.URL, Model: "moss-transcribe-diarize-pro", Key: "test-key", HTTPClient: srv.Client()})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	res, err := c.Diarize(context.Background(), asr.FileRequest{
		Audio:      make([]byte, 3200),
		Format:     "pcm",
		SampleRate: 16000,
	})
	if err != nil {
		t.Fatalf("Diarize: %v", err)
	}
	if gotFormat != "diarized_json" {
		t.Fatalf("response_format = %q, want diarized_json", gotFormat)
	}
	if len(res.Segments) != 2 {
		t.Fatalf("len(Segments) = %d, want 2 (%+v)", len(res.Segments), res.Segments)
	}
	if res.Segments[0].Speaker != "S01" || res.Segments[0].Text != "Hello everyone." {
		t.Fatalf("seg0 = %+v", res.Segments[0])
	}
	if res.Segments[1].Speaker != "S02" || res.Segments[1].Start != 2500*time.Millisecond {
		t.Fatalf("seg1 = %+v", res.Segments[1])
	}
}

func TestDiarizeParsesInlineMOSSTagsWhenSegmentsOmitted(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"text":"[0.20][S01] 第一句测试 [3.50][4.00][S02] 第二位发言 [7.20]"}`))
	}))
	defer srv.Close()

	c, err := New(asr.Config{Endpoint: srv.URL, Model: "moss-transcribe-diarize-pro", Key: "test-key", HTTPClient: srv.Client()})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	res, err := c.Diarize(context.Background(), asr.FileRequest{
		Audio:      make([]byte, 3200),
		Format:     "pcm",
		SampleRate: 16000,
	})
	if err != nil {
		t.Fatalf("Diarize inline fallback: %v", err)
	}
	if len(res.Segments) != 2 {
		t.Fatalf("len(Segments) = %d, want 2 (%+v)", len(res.Segments), res.Segments)
	}
	if res.Segments[0].Speaker != "S01" || res.Segments[0].Text != "第一句测试" {
		t.Fatalf("seg0 = %+v", res.Segments[0])
	}
	if res.Segments[1].Speaker != "S02" || res.Segments[1].Text != "第二位发言" {
		t.Fatalf("seg1 = %+v", res.Segments[1])
	}
}
