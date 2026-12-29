package dsp

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"sync"
	"testing"
)

type corpusBenchItem struct {
	ID        string `json:"id"`
	InputWAV  string `json:"input_wav"`
	OutputWAV string `json:"output_wav"`
	Mode      string `json:"mode"` // "stream" (default) or "batch"
}

type corpusBenchResult struct {
	ID     string         `json:"id"`
	Mode   string         `json:"mode"`
	Report AdaptiveReport `json:"report"`
	Error  string         `json:"error,omitempty"`
}

// TestRealCorpusBench runs Voxt's exact production AdaptiveFrontEnd (streaming
// 200 ms chunks + Flush, or batch ProcessAdaptiveFile) across an external JSON
// manifest of real-world noisy speech & live field WAV clips.
// Skipped automatically unless VOXT_CORPUS_MANIFEST is set.
func TestRealCorpusBench(t *testing.T) {
	manifestPath := os.Getenv("VOXT_CORPUS_MANIFEST")
	if manifestPath == "" {
		t.Skip("VOXT_CORPUS_MANIFEST not set")
	}
	reportOut := os.Getenv("VOXT_CORPUS_REPORT")
	if reportOut == "" {
		reportOut = filepath.Join(filepath.Dir(manifestPath), "dsp_reports.json")
	}

	rawManifest, err := os.ReadFile(manifestPath)
	if err != nil {
		t.Fatalf("read manifest: %v", err)
	}
	var items []corpusBenchItem
	if err := json.Unmarshal(rawManifest, &items); err != nil {
		t.Fatalf("parse manifest: %v", err)
	}

	results := make([]corpusBenchResult, len(items))
	workers := min(max(runtime.NumCPU(), 2), 8)
	ch := make(chan int, len(items))
	for i := range items {
		ch <- i
	}
	close(ch)

	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for idx := range ch {
				it := items[idx]
				mode := it.Mode
				if mode == "" {
					mode = "stream"
				}
				res := corpusBenchResult{ID: it.ID, Mode: mode}
				if err := runSingleWAV(it.InputWAV, it.OutputWAV, mode, &res.Report); err != nil {
					res.Error = err.Error()
				}
				results[idx] = res
			}
		}()
	}
	wg.Wait()

	outBytes, err := json.MarshalIndent(results, "", "  ")
	if err != nil {
		t.Fatalf("marshal report: %v", err)
	}
	if err := os.WriteFile(reportOut, outBytes, 0o644); err != nil {
		t.Fatalf("write report: %v", err)
	}
	failed := 0
	for _, r := range results {
		if r.Error != "" {
			failed++
			t.Errorf("clip %s failed: %s", r.ID, r.Error)
		}
	}
	t.Logf("processed %d clips (%d failed) -> %s", len(results), failed, reportOut)
}

func runSingleWAV(inPath, outPath, mode string, rep *AdaptiveReport) error {
	if err := os.MkdirAll(filepath.Dir(outPath), 0o755); err != nil {
		return err
	}
	pcm, rate, err := readPCM16MonoWAV(inPath)
	if err != nil {
		return err
	}
	params := AdaptiveDefaults()
	if os.Getenv("VOXT_BENCH_DENOISE_OFF") == "1" {
		params.DenoiseOff = true
	}
	if v := os.Getenv("VOXT_BENCH_MAX_WET"); v != "" {
		if f, err := strconv.ParseFloat(v, 64); err == nil && f > 0 && f <= 1.0 {
			params.DenoiseMaxWet = f
		}
	}
	if mode == "batch" {
		cleaned, r := ProcessAdaptiveFile(pcm, rate, params)
		*rep = r
		return writePCM16MonoWAV(outPath, cleaned, rate)
	}

	// Production streaming path: 16 kHz mono PCM16 in 200 ms chunks (3200 samples = 6400 bytes), matching iOS/macOS.
	fe := NewAdaptiveFrontEnd(rate, params)
	defer fe.Close()

	chunkBytes := (rate / 5) * 2 // 200 ms
	if chunkBytes <= 0 {
		chunkBytes = 6400
	}
	cleaned := make([]byte, 0, len(pcm))
	for off := 0; off < len(pcm); off += chunkBytes {
		end := min(off+chunkBytes, len(pcm))
		if out := fe.Process(pcm[off:end]); len(out) > 0 {
			cleaned = append(cleaned, out...)
		}
	}
	if tail := fe.Flush(); len(tail) > 0 {
		cleaned = append(cleaned, tail...)
	}
	*rep = fe.Report()
	return writePCM16MonoWAV(outPath, cleaned, rate)
}

func readPCM16MonoWAV(path string) ([]byte, int, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, 0, err
	}
	if len(data) < 44 || string(data[:4]) != "RIFF" || string(data[8:12]) != "WAVE" {
		return nil, 0, fmt.Errorf("not a WAV file: %s", path)
	}
	var rate int
	var channels uint16
	var bits uint16
	var pcm []byte
	for off := 12; off+8 <= len(data); {
		id := string(data[off : off+4])
		size := int(binary.LittleEndian.Uint32(data[off+4 : off+8]))
		bodyStart := off + 8
		bodyEnd := bodyStart + size
		if bodyEnd > len(data) {
			bodyEnd = len(data)
		}
		switch id {
		case "fmt ":
			if bodyEnd-bodyStart >= 16 {
				channels = binary.LittleEndian.Uint16(data[bodyStart+2 : bodyStart+4])
				rate = int(binary.LittleEndian.Uint32(data[bodyStart+4 : bodyStart+8]))
				bits = binary.LittleEndian.Uint16(data[bodyStart+14 : bodyStart+16])
			}
		case "data":
			pcm = data[bodyStart:bodyEnd]
		}
		off = bodyEnd + (size & 1)
	}
	if rate <= 0 || channels != 1 || bits != 16 || len(pcm) == 0 {
		return nil, 0, fmt.Errorf("expected 16-bit mono PCM WAV, got rate=%d ch=%d bits=%d len=%d", rate, channels, bits, len(pcm))
	}
	return pcm, rate, nil
}

func writePCM16MonoWAV(path string, pcm []byte, rate int) error {
	var hdr [44]byte
	copy(hdr[0:4], "RIFF")
	binary.LittleEndian.PutUint32(hdr[4:8], uint32(36+len(pcm)))
	copy(hdr[8:12], "WAVE")
	copy(hdr[12:16], "fmt ")
	binary.LittleEndian.PutUint32(hdr[16:20], 16)
	binary.LittleEndian.PutUint16(hdr[20:22], 1)
	binary.LittleEndian.PutUint16(hdr[22:24], 1)
	binary.LittleEndian.PutUint32(hdr[24:28], uint32(rate))
	binary.LittleEndian.PutUint32(hdr[28:32], uint32(rate*2))
	binary.LittleEndian.PutUint16(hdr[32:34], 2)
	binary.LittleEndian.PutUint16(hdr[34:36], 16)
	copy(hdr[36:40], "data")
	binary.LittleEndian.PutUint32(hdr[40:44], uint32(len(pcm)))

	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	if _, err := f.Write(hdr[:]); err != nil {
		return err
	}
	_, err = f.Write(pcm)
	return err
}
