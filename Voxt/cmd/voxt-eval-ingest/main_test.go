package main

import (
	"archive/zip"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func writeTestZip(t *testing.T, entries map[string][]byte) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), "bundle.zip")
	f, err := os.Create(p)
	if err != nil {
		t.Fatal(err)
	}
	zw := zip.NewWriter(f)
	for name, data := range entries {
		w, err := zw.Create(name)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := w.Write(data); err != nil {
			t.Fatal(err)
		}
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestIngestZipStructuredAnonymizeAndAppend(t *testing.T) {
	snr := 9.2
	stopMs := 2261
	bundle := evalBundle{
		SchemaVersion: 1,
		AppVersion:    "1.0.0 (64)",
		SpeechSummary: "Soniox",
		LLMSummary:    "siliconflow",
		Samples: []evalSample{
			{
				ID:            "case-20261214-120000",
				Source:        "history",
				Feature:       "transcribe",
				Lang:          "zh",
				RawASR:        "把日志发给 test@example.com 或者打 13800138000，key 是 sk-abcdef1234567890abcd",
				CleanedOutput: "把日志发给 test@example.com 或致电 13800138000。",
				AudioFile:     "audio/raw.wav",
				AudioStats:    &audioStats{EstSNRDB: &snr},
				Timing:        &timingInfo{TotalStopMs: &stopMs},
			},
		},
	}
	rawJSON, err := json.Marshal(bundle)
	if err != nil {
		t.Fatal(err)
	}
	zipPath := writeTestZip(t, map[string][]byte{
		"eval_samples.json": rawJSON,
		"audio/raw.wav":     []byte("RIFFmockwavdata"),
	})

	// 1. Without --anonymize, detects PII.
	_, _, _, detected, err := ingestZip(zipPath, false, "user-debug")
	if err != nil {
		t.Fatalf("ingestZip: %v", err)
	}
	if len(detected) < 3 {
		t.Fatalf("expected email, phone, secret detected, got %v", detected)
	}

	// 2. With --anonymize, scrubs PII cleanly and writes deduplicated compose + audio clips.
	parsed, cases, blobs, _, err := ingestZip(zipPath, true, "user-debug")
	if err != nil {
		t.Fatalf("ingestZip(anon): %v", err)
	}
	if len(cases) != 1 {
		t.Fatalf("expected 1 case, got %d", len(cases))
	}
	if strings.Contains(cases[0].Input, "test@example.com") || strings.Contains(cases[0].Input, "13800138000") || strings.Contains(cases[0].Input, "sk-abcdef") {
		t.Fatalf("PII leaked into anonymized input: %s", cases[0].Input)
	}
	if !strings.Contains(cases[0].Input, "[EMAIL]") || !strings.Contains(cases[0].Input, "[PHONE]") || !strings.Contains(cases[0].Input, "[SECRET]") {
		t.Fatalf("expected redaction placeholders, got: %s", cases[0].Input)
	}

	composePath := filepath.Join(t.TempDir(), "compose_cases.json")
	added1, err := appendComposeCases(composePath, cases)
	if err != nil || added1 != 1 {
		t.Fatalf("first append: added=%d err=%v", added1, err)
	}
	added2, err := appendComposeCases(composePath, cases)
	if err != nil || added2 != 0 {
		t.Fatalf("duplicate append should add 0: added=%d err=%v", added2, err)
	}

	audioDir := filepath.Join(t.TempDir(), "private-audio")
	clipsAdded, err := writeAudioClips(audioDir, parsed, blobs)
	if err != nil || clipsAdded != 1 {
		t.Fatalf("writeAudioClips: added=%d err=%v", clipsAdded, err)
	}
	if _, err := os.Stat(filepath.Join(audioDir, "case-20261214-120000.wav")); err != nil {
		t.Fatalf("expected extracted wav: %v", err)
	}
}

func TestIngestLegacyReportFallback(t *testing.T) {
	rep := "App: 1.0.0 (62)\n[2026-12-14T11:58:47.535Z] kb.webkit.text | raw=测试一下延迟 | out=测试一下延迟。\n"
	zipPath := writeTestZip(t, map[string][]byte{"report.txt": []byte(rep)})
	_, cases, _, detected, err := ingestZip(zipPath, true, "user-debug")
	if err != nil {
		t.Fatalf("ingestZip legacy: %v", err)
	}
	if len(detected) != 0 {
		t.Fatalf("expected clean legacy text, got %v", detected)
	}
	if len(cases) != 1 || cases[0].Input != "测试一下延迟" {
		t.Fatalf("unexpected legacy cases: %+v", cases)
	}
}
