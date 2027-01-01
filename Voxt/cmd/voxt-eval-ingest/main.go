// Command voxt-eval-ingest converts any shared Voxt iOS debug bundle (.zip)
// into anonymized offline evaluation records for both:
//   - LLM compose regression cases (`testdata/eval/compose_cases.json`)
//   - Local/private ASR audio regression clips (`clips.json` + `.wav`)
//
// Usage:
//
//	go run ./cmd/voxt-eval-ingest <bundle.zip> [flags]
//
// Flags:
//
//	--anonymize          Force PII redaction (emails, phones, secrets, URLs, paths, IPs, long IDs)
//	--set <name>         Eval set tag for generated compose cases (default: "user-debug")
//	--write-compose <p>  Append deduplicated compose cases to the given JSON file
//	--write-audio-dir <d> Extract bundled WAV + update clips.json inside a local directory
package main

import (
	"archive/zip"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
)

type evalBundle struct {
	SchemaVersion int          `json:"schemaVersion"`
	GeneratedAt   string       `json:"generatedAt"`
	AppVersion    string       `json:"appVersion"`
	OSVersion     string       `json:"osVersion"`
	SpeechSummary string       `json:"speechSummary"`
	LLMSummary    string       `json:"llmSummary"`
	Anonymized    bool         `json:"anonymized"`
	Redactions    []string     `json:"redactions"`
	Samples       []evalSample `json:"samples"`
}

type evalSample struct {
	ID              string      `json:"id"`
	Timestamp       string      `json:"timestamp"`
	Source          string      `json:"source"`
	Feature         string      `json:"feature"`
	Lang            string      `json:"lang"`
	RawASR          string      `json:"rawASR"`
	CleanedOutput   string      `json:"cleanedOutput"`
	DurationSeconds *float64    `json:"durationSeconds,omitempty"`
	AudioFile       string      `json:"audioFile,omitempty"`
	AudioStats      *audioStats `json:"audioStats,omitempty"`
	Timing          *timingInfo `json:"timing,omitempty"`
}

type audioStats struct {
	P10FloorDB  *float64 `json:"p10FloorDB,omitempty"`
	P90SpeechDB *float64 `json:"p90SpeechDB,omitempty"`
	EstSNRDB    *float64 `json:"estSNRDB,omitempty"`
	RawMs       *int     `json:"rawMs,omitempty"`
	StartMs     *int     `json:"startMs,omitempty"`
	GainDB      *float64 `json:"gainDB,omitempty"`
}

type timingInfo struct {
	Path        string `json:"path,omitempty"`
	Turns       *int   `json:"turns,omitempty"`
	HeadStart   string `json:"headStart,omitempty"`
	ASRMs       *int   `json:"asrMs,omitempty"`
	LLMMs       *int   `json:"llmMs,omitempty"`
	LLMModel    string `json:"llmModel,omitempty"`
	TotalStopMs *int   `json:"totalStopMs,omitempty"`
}

type composeSuite struct {
	Dictionary []string      `json:"dictionary"`
	Cases      []composeCase `json:"cases"`
}

type composeCase struct {
	ID            string   `json:"id"`
	Set           string   `json:"set"`
	Task          string   `json:"task"`
	Lang          string   `json:"lang"`
	Structure     bool     `json:"structure"`
	Input         string   `json:"input"`
	Must          []string `json:"must,omitempty"`
	MustNot       []string `json:"mustNot,omitempty"`
	MinParagraphs int      `json:"minParagraphs,omitempty"`
	MaxParagraphs int      `json:"maxParagraphs,omitempty"`
	Notes         string   `json:"notes,omitempty"`
}

type audioClipRecord struct {
	ID        string   `json:"id"`
	File      string   `json:"file"`
	Lang      string   `json:"lang"`
	Reference string   `json:"reference"`
	Observed  string   `json:"observedRawASR,omitempty"`
	SNRDB     *float64 `json:"estSNRDB,omitempty"`
	Notes     string   `json:"notes,omitempty"`
}

type piiRule struct {
	category    string
	placeholder string
	re          *regexp.Regexp
}

var piiRules = []piiRule{
	{"secret", "[SECRET]", regexp.MustCompile(`(?i)\b(?:bearer\s+[A-Za-z0-9._\-]{16,}|sk-[A-Za-z0-9_\-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z\-_]{20,}|xox[baprs]-[0-9A-Za-z\-]{16,})`)},
	{"email", "[EMAIL]", regexp.MustCompile(`\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b`)},
	{"url", "[URL]", regexp.MustCompile(`\b(?:https?|wss?)://[^\s<>"'）】》]+`)},
	{"path", "[PATH]", regexp.MustCompile(`(?:/(?:Users|Volumes|home|private/var)/[^\s,;"'）】》]+|[A-Za-z]:\\Users\\[^\s,;"'）】》]+)`)},
	{"ip", "[IP]", regexp.MustCompile(`\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b`)},
	{"phone", "[PHONE]", regexp.MustCompile(`(?:\+\d{1,3}[\s\-]?)?(?:1[3-9]\d[\s\-]?\d{4}[\s\-]?\d{4}|\(\d{3}\)[\s\-]?\d{3}[\s\-]?\d{4}|\d{3}[\s\-]\d{3}[\s\-]\d{4})`)},
	{"id", "[ID]", regexp.MustCompile(`\b\d{13,19}\b`)},
}

func anonymizeText(s string) (string, []string) {
	out := s
	var hits []string
	for _, r := range piiRules {
		if r.re.MatchString(out) {
			out = r.re.ReplaceAllString(out, r.placeholder)
			if !slices.Contains(hits, r.category) {
				hits = append(hits, r.category)
			}
		}
	}
	return out, hits
}

func scanPrivacy(s string) []string {
	_, hits := anonymizeText(s)
	return hits
}

func ingestZip(zipPath string, forceAnonymize bool, setName string) (*evalBundle, []composeCase, map[string][]byte, []string, error) {
	zr, err := zip.OpenReader(zipPath)
	if err != nil {
		return nil, nil, nil, nil, fmt.Errorf("open zip: %w", err)
	}
	defer zr.Close()

	files := make(map[string][]byte)
	for _, f := range zr.File {
		rc, err := f.Open()
		if err != nil {
			return nil, nil, nil, nil, fmt.Errorf("read %s: %w", f.Name, err)
		}
		b, err := io.ReadAll(rc)
		rc.Close()
		if err != nil {
			return nil, nil, nil, nil, fmt.Errorf("read %s: %w", f.Name, err)
		}
		files[f.Name] = b
	}

	var bundle evalBundle
	if raw, ok := files["eval_samples.json"]; ok {
		if err := json.Unmarshal(raw, &bundle); err != nil {
			return nil, nil, nil, nil, fmt.Errorf("parse eval_samples.json: %w", err)
		}
	} else if rep, ok := files["report.txt"]; ok {
		bundle = parseLegacyReport(string(rep))
	} else {
		return nil, nil, nil, nil, fmt.Errorf("zip contains neither eval_samples.json nor report.txt")
	}

	var detected []string
	addDetected := func(cats []string) {
		for _, c := range cats {
			if !slices.Contains(detected, c) {
				detected = append(detected, c)
			}
		}
	}

	var cases []composeCase
	for i := range bundle.Samples {
		s := &bundle.Samples[i]
		addDetected(scanPrivacy(s.RawASR))
		addDetected(scanPrivacy(s.CleanedOutput))
		if forceAnonymize {
			var h1, h2 []string
			s.RawASR, h1 = anonymizeText(s.RawASR)
			s.CleanedOutput, h2 = anonymizeText(s.CleanedOutput)
			addDetected(h1)
			addDetected(h2)
			bundle.Anonymized = true
		}
		text := strings.TrimSpace(s.RawASR)
		if text == "" {
			continue
		}
		lang := strings.TrimSpace(s.Lang)
		if lang == "" {
			lang = "zh"
		}
		task := strings.TrimSpace(s.Feature)
		if task == "" || task == "rewrite" {
			task = "transcribe"
		}
		noteParts := []string{}
		if s.AudioStats != nil && s.AudioStats.EstSNRDB != nil {
			noteParts = append(noteParts, fmt.Sprintf("snr=%.1fdB", *s.AudioStats.EstSNRDB))
		}
		if s.Timing != nil && s.Timing.TotalStopMs != nil {
			noteParts = append(noteParts, fmt.Sprintf("stopMs=%d", *s.Timing.TotalStopMs))
		}
		if s.CleanedOutput != "" {
			noteParts = append(noteParts, "observedOut="+s.CleanedOutput)
		}
		cases = append(cases, composeCase{
			ID:            "debug-" + sanitizeID(s.ID),
			Set:           setName,
			Task:          task,
			Lang:          lang,
			Structure:     true,
			Input:         text,
			MinParagraphs: 1,
			MaxParagraphs: 3,
			Notes:         strings.Join(noteParts, " | "),
		})
	}

	audioBlobs := make(map[string][]byte)
	for name, b := range files {
		if strings.HasPrefix(name, "audio/") && strings.HasSuffix(strings.ToLower(name), ".wav") {
			audioBlobs[name] = b
		}
	}
	return &bundle, cases, audioBlobs, detected, nil
}

func parseLegacyReport(report string) evalBundle {
	b := evalBundle{SchemaVersion: 1}
	idx := 0
	for _, line := range strings.Split(report, "\n") {
		line = strings.TrimSpace(line)
		if strings.HasPrefix(line, "App:") {
			b.AppVersion = strings.TrimSpace(strings.TrimPrefix(line, "App:"))
		}
		if strings.Contains(line, "kb.webkit.text |") {
			parts := strings.SplitN(line, "kb.webkit.text |", 2)
			detail := strings.TrimSpace(parts[1])
			raw, out := detail, ""
			if sp := strings.SplitN(detail, " | out=", 2); len(sp) == 2 {
				raw = strings.TrimPrefix(sp[0], "raw=")
				out = sp[1]
			}
			idx++
			b.Samples = append(b.Samples, evalSample{
				ID:            fmt.Sprintf("legacy-%d", idx),
				Source:        "keyboard",
				Feature:       "transcribe",
				Lang:          "zh",
				RawASR:        strings.TrimSpace(raw),
				CleanedOutput: strings.TrimSpace(out),
			})
		}
	}
	return b
}

func sanitizeID(raw string) string {
	var b strings.Builder
	for _, r := range strings.ToLower(raw) {
		if (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') || r == '-' {
			b.WriteRune(r)
		} else {
			b.WriteRune('-')
		}
	}
	s := strings.Trim(b.String(), "-")
	if s == "" {
		return "sample"
	}
	return s
}

func appendComposeCases(path string, incoming []composeCase) (int, error) {
	var suite composeSuite
	if raw, err := os.ReadFile(path); err == nil {
		if err := json.Unmarshal(raw, &suite); err != nil {
			return 0, fmt.Errorf("parse %s: %w", path, err)
		}
	}
	seenIDs := make(map[string]bool, len(suite.Cases))
	seenInputs := make(map[string]bool, len(suite.Cases))
	for _, c := range suite.Cases {
		seenIDs[c.ID] = true
		seenInputs[strings.TrimSpace(c.Input)] = true
	}
	added := 0
	for _, c := range incoming {
		if seenIDs[c.ID] || seenInputs[strings.TrimSpace(c.Input)] {
			continue
		}
		suite.Cases = append(suite.Cases, c)
		seenIDs[c.ID] = true
		seenInputs[strings.TrimSpace(c.Input)] = true
		added++
	}
	if added == 0 {
		return 0, nil
	}
	encoded, err := json.MarshalIndent(suite, "", "  ")
	if err != nil {
		return 0, err
	}
	encoded = append(encoded, '\n')
	if err := os.WriteFile(path, encoded, 0o644); err != nil {
		return 0, err
	}
	return added, nil
}

func writeAudioClips(dir string, bundle *evalBundle, audioBlobs map[string][]byte) (int, error) {
	if len(audioBlobs) == 0 {
		return 0, nil
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return 0, err
	}
	clipsPath := filepath.Join(dir, "clips.json")
	var clips []audioClipRecord
	if raw, err := os.ReadFile(clipsPath); err == nil {
		_ = json.Unmarshal(raw, &clips)
	}
	seen := make(map[string]bool, len(clips))
	for _, c := range clips {
		seen[c.ID] = true
	}
	added := 0
	for _, s := range bundle.Samples {
		if s.AudioFile == "" {
			continue
		}
		blob, ok := audioBlobs[s.AudioFile]
		if !ok || len(blob) == 0 {
			continue
		}
		clipID := sanitizeID(s.ID)
		if seen[clipID] {
			continue
		}
		wavName := clipID + ".wav"
		if err := os.WriteFile(filepath.Join(dir, wavName), blob, 0o600); err != nil {
			return added, err
		}
		var snr *float64
		if s.AudioStats != nil {
			snr = s.AudioStats.EstSNRDB
		}
		clips = append(clips, audioClipRecord{
			ID:        clipID,
			File:      wavName,
			Lang:      s.Lang,
			Reference: s.CleanedOutput,
			Observed:  s.RawASR,
			SNRDB:     snr,
			Notes:     fmt.Sprintf("app=%s speech=%s", bundle.AppVersion, bundle.SpeechSummary),
		})
		seen[clipID] = true
		added++
	}
	if added > 0 {
		encoded, err := json.MarshalIndent(clips, "", "  ")
		if err != nil {
			return added, err
		}
		encoded = append(encoded, '\n')
		if err := os.WriteFile(clipsPath, encoded, 0o600); err != nil {
			return added, err
		}
	}
	return added, nil
}

func main() {
	forceAnon := flag.Bool("anonymize", false, "redact emails, phones, secrets, URLs, paths, IPs, and long IDs before output")
	setName := flag.String("set", "user-debug", "eval set label for generated compose cases")
	writeCompose := flag.String("write-compose", "", "append deduplicated cases to a compose_cases.json file")
	writeAudioDir := flag.String("write-audio-dir", "", "extract WAV audio and append clips.json in a local directory")
	flag.Parse()

	if flag.NArg() < 1 {
		fmt.Fprintf(os.Stderr, "usage: voxt-eval-ingest [--anonymize] [--set user-debug] [--write-compose file] [--write-audio-dir dir] <debug-bundle.zip>\n")
		os.Exit(2)
	}
	zipPath := flag.Arg(0)

	bundle, cases, audioBlobs, detected, err := ingestZip(zipPath, *forceAnon, *setName)
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(1)
	}

	if len(detected) == 0 {
		fmt.Println("PRIVACY: CLEAN (no emails/phones/secrets/URLs/paths detected)")
	} else if *forceAnon {
		fmt.Printf("PRIVACY: REDACTED (%s)\n", strings.Join(detected, ", "))
	} else {
		fmt.Printf("PRIVACY: WARNING detected (%s) — re-run with --anonymize before writing to shared eval sets\n", strings.Join(detected, ", "))
	}

	if *writeCompose != "" {
		if len(detected) > 0 && !*forceAnon {
			fmt.Fprintf(os.Stderr, "refusing to write unredacted PII (%s) into %s; pass --anonymize\n", strings.Join(detected, ","), *writeCompose)
			os.Exit(1)
		}
		added, err := appendComposeCases(*writeCompose, cases)
		if err != nil {
			fmt.Fprintf(os.Stderr, "write-compose error: %v\n", err)
			os.Exit(1)
		}
		fmt.Printf("COMPOSE: added %d new case(s) to %s\n", added, *writeCompose)
	}

	if *writeAudioDir != "" {
		added, err := writeAudioClips(*writeAudioDir, bundle, audioBlobs)
		if err != nil {
			fmt.Fprintf(os.Stderr, "write-audio-dir error: %v\n", err)
			os.Exit(1)
		}
		fmt.Printf("AUDIO: extracted %d clip(s) into %s\n", added, *writeAudioDir)
	}

	out, _ := json.MarshalIndent(cases, "", "  ")
	fmt.Println(string(out))
}
