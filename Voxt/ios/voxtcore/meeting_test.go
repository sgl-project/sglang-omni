package voxtcore

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

func TestMeetingDiarizeAndSummarizeRPCs(t *testing.T) {
	asrSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
			"text":"Hello from speaker one. Reply from speaker two.",
			"segments":[
				{"start":0.0,"end":2.0,"speaker":"S01","text":"Hello from speaker one."},
				{"start":2.2,"end":4.0,"speaker":"S02","text":"Reply from speaker two."}
			]
		}`))
	}))
	defer asrSrv.Close()

	llmSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
			"choices":[{"message":{"content":"{\"title\":\"Quick Sync\",\"body\":\"Discussed speaker separation.\",\"todos\":[\"Verify TestFlight\"]}"}}]
		}`))
	}))
	defer llmSrv.Close()

	wavPath := filepath.Join(t.TempDir(), "sample.wav")
	wavBytes := asr.WAV(make([]byte, 16000*2*2), 16000)
	if err := os.WriteFile(wavPath, wavBytes, 0o600); err != nil {
		t.Fatalf("write wav: %v", err)
	}

	calls := &Calls{HTTP: asrSrv.Client()}
	diarParams, _ := json.Marshal(SpeechRequest{
		Path:     wavPath,
		Preset:   "openai",
		Endpoint: asrSrv.URL,
		Model:    "moss-transcribe-diarize-pro",
		Key:      "test-key",
	})
	diarRaw := calls.Call("d1", MethodDiarize, diarParams)
	var diarEnv struct {
		Result *SpeechResult `json:"result"`
		Error  *Error        `json:"error"`
	}
	if err := json.Unmarshal(diarRaw, &diarEnv); err != nil {
		t.Fatalf("unmarshal diarize: %v (%s)", err, diarRaw)
	}
	if diarEnv.Error != nil || diarEnv.Result == nil || len(diarEnv.Result.Segments) != 2 {
		t.Fatalf("unexpected diarize envelope: %s", diarRaw)
	}
	if diarEnv.Result.Segments[0].Speaker != "s1" || diarEnv.Result.Segments[1].Speaker != "s2" {
		t.Fatalf("unexpected diarize speakers: %+v", diarEnv.Result.Segments)
	}

	calls.HTTP = llmSrv.Client()
	sumParams, _ := json.Marshal(MeetingSummaryRequest{
		Segments:   diarEnv.Result.Segments,
		DurationMS: 180_000,
		Provider: Provider{
			Preset:  "custom",
			BaseURL: llmSrv.URL,
			Model:   "fake-llm",
			Key:     "test-key",
		},
	})
	sumRaw := calls.Call("s1", MethodMeetingSummarize, sumParams)
	var sumEnv struct {
		Result *MeetingSummaryResult `json:"result"`
		Error  *Error                `json:"error"`
	}
	if err := json.Unmarshal(sumRaw, &sumEnv); err != nil {
		t.Fatalf("unmarshal summarize: %v (%s)", err, sumRaw)
	}
	if sumEnv.Error != nil || sumEnv.Result == nil {
		t.Fatalf("unexpected summarize envelope: %s", sumRaw)
	}
	if sumEnv.Result.Title != "Quick Sync" || len(sumEnv.Result.Todos) != 1 {
		t.Fatalf("unexpected summarize result: %+v", sumEnv.Result)
	}
	_ = context.Background()
}
