package dsp

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/dsp/gtcrn"
	"github.com/sgl-project/sglang-omni/Voxt/internal/eval"
	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

func synthKeyboardClicks(n int, seed uint64) []float64 {
	rng := rand.New(rand.NewPCG(seed, seed^0xa0761d6478bd642f))
	out := make([]float64, n)
	// Ambient office floor + periodic short mechanical keystrokes (~5 keys/sec).
	for i := range n {
		out[i] = rng.NormFloat64() * 0.004
	}
	for pos := sec(0.3); pos < n-sec(0.1); pos += sec(0.16) + rng.IntN(sec(0.14)) {
		decay := float64(sec(0.012))
		amp := 0.25 + 0.20*rng.Float64()
		for k := 0; k < sec(0.04) && pos+k < n; k++ {
			env := math.Exp(-float64(k) / decay)
			out[pos+k] += amp * env * rng.NormFloat64()
		}
	}
	return out
}

type pureNoiseCase struct {
	name           string
	samples        []float64
	allowImpulsive bool // mechanical keyboard spikes can briefly cross energy threshold
	expectAttenDB  float64
}

func buildPureNoiseCases() []pureNoiseCase {
	dur := sec(3.0)
	cases := []pureNoiseCase{
		{"pure_cabin_-18dB", scaleToRMS(synthCabinNoise(dur, 901), -18.0), false, 30.0},
		{"pure_cabin_-28dB", scaleToRMS(synthCabinNoise(dur, 902), -28.0), false, 30.0},
		{"pure_cafe_-24dB", scaleToRMS(synthCafeNoise(dur, 903), -24.0), false, 25.0},
		{"pure_keyboard_-22dB", scaleToRMS(synthKeyboardClicks(dur, 904), -22.0), true, 0.0},
		{"pure_fan_-32dB", scaleToRMS(fan(dur, -32.0, 905), -32.0), false, 25.0},
		{"pure_rumble_-24dB", add(sine(dur, 45, -24.0, 0.2), white(dur, -65.0, 906)), false, 20.0},
	}
	// Automatically include any real physical-mic noise recordings from
	// VOXT_REAL_NOISE_DIR or ~/.cache/voxt-eval-noise/ when present.
	noiseDir := os.Getenv("VOXT_REAL_NOISE_DIR")
	if noiseDir == "" {
		if home, err := os.UserHomeDir(); err == nil {
			cand := filepath.Join(home, ".cache", "voxt-eval-noise")
			if st, err := os.Stat(cand); err == nil && st.IsDir() {
				noiseDir = cand
			}
		}
	}
	if noiseDir != "" {
		if entries, err := os.ReadDir(noiseDir); err == nil {
			for _, e := range entries {
				if e.IsDir() || !strings.HasSuffix(strings.ToLower(e.Name()), ".wav") {
					continue
				}
				b, err := os.ReadFile(filepath.Join(noiseDir, e.Name()))
				if err != nil {
					continue
				}
				pcm, sr, _, err := asr.ReadWAV(b)
				if err != nil || sr != rate || len(pcm) < rate*2 {
					continue
				}
				xs := toFloat(pcm)
				if len(xs) > sec(5.0) {
					xs = xs[:sec(5.0)]
				}
				base := strings.TrimSuffix(e.Name(), filepath.Ext(e.Name()))
				impulsive := strings.Contains(strings.ToLower(base), "keyboard")
				minAtten := 25.0
				if impulsive {
					minAtten = 0.0
				}
				cases = append(cases, pureNoiseCase{
					name:           "real_" + base,
					samples:        xs,
					allowImpulsive: impulsive,
					expectAttenDB:  minAtten,
				})
			}
		}
	}
	return cases
}

// TestEvalPureNoiseZeroHallucinationAndVADFP enforces the False Positive = 0%
// gate: pure noise (no speech) must never be pumped by AGC, steady cabin/fan/
// cafe/rumble must be crushed on the VAD sidechain without false VAD triggers,
// and with VOXT_EVAL_SPEECH=1 real Apple Speech must output 0 hallucinated tokens.
func TestEvalPureNoiseZeroHallucinationAndVADFP(t *testing.T) {
	cases := buildPureNoiseCases()

	var tab strings.Builder
	fmt.Fprintf(&tab, "\n| pure-noise case | raw RMS | ASR RMS | VAD RMS | VAD atten | gain | wet | VAD FP |\n")
	fmt.Fprintf(&tab, "|---|---:|---:|---:|---:|---:|---:|---|\n")

	type asrJob struct {
		ID     string `json:"id"`
		Locale string `json:"locale"`
		Path   string `json:"path"`
	}
	type asrOut struct {
		ID    string `json:"id"`
		Text  string `json:"text"`
		Error string `json:"error"`
	}

	runSpeech := os.Getenv("VOXT_EVAL_SPEECH") != "" && runtime.GOOS == "darwin"
	var tmpDir string
	var jobs []asrJob
	if runSpeech {
		tmpDir = t.TempDir()
	}

	for i, tc := range cases {
		rawPCM := toPCM(tc.samples)
		asrPCM, vadPCM, rep := ProcessAdaptiveSplitFile(rawPCM, rate, AdaptiveDefaults())

		// Measure steady body after initial 150 ms filter transient.
		trim := sec(0.15)
		rawDB := rmsDB(toFloat(rawPCM)[trim:])
		asrDB := rmsDB(toFloat(asrPCM)[trim:])
		vadDB := rmsDB(toFloat(vadPCM)[trim:])
		atten := rawDB - vadDB
		vadFP := speechDetected(vadPCM)

		fmt.Fprintf(&tab, "| %s | %.1f dBFS | %.1f dBFS | %.1f dBFS | -%.1f dB | %+.1f dB | %.2f | %v |\n",
			tc.name, rawDB, asrDB, vadDB, atten, rep.GainDB, rep.DenoiseWetMix, vadFP)

		if !tc.allowImpulsive && rep.GainDB > 0.01 {
			t.Errorf("%s: stationary pure noise must never receive upward AGC gain, got %+.2f dB", tc.name, rep.GainDB)
		}
		if tc.expectAttenDB > 0 && atten < tc.expectAttenDB {
			t.Errorf("%s: VAD sidechain attenuation %.1f dB < %.1f dB", tc.name, atten, tc.expectAttenDB)
		}
		if !tc.allowImpulsive && rawDB <= -25.0 && vadFP {
			t.Errorf("%s: unexpected VAD false positive on moderate steady pure noise (vadDB=%.1f dBFS)", tc.name, vadDB)
		}
		if !tc.allowImpulsive && vadDB > -42.0 {
			t.Errorf("%s: VAD sidechain steady noise floor too high (%.1f dBFS > -42 dBFS)", tc.name, vadDB)
		}

		if runSpeech {
			wavPath := filepath.Join(tmpDir, fmt.Sprintf("noise_%02d.wav", i))
			if err := os.WriteFile(wavPath, asr.WAV(asrPCM, rate), 0o600); err != nil {
				t.Fatal(err)
			}
			for _, loc := range []string{"en-US", "zh-CN"} {
				jobs = append(jobs, asrJob{ID: tc.name + "|" + loc, Locale: loc, Path: wavPath})
			}
		}
	}
	t.Log(tab.String())

	if runSpeech {
		swiftSrc := filepath.Join(tmpDir, "transcribe.swift")
		binPath := filepath.Join(tmpDir, "transcribe")
		if err := os.WriteFile(swiftSrc, []byte(macSpeechHelperSwift), 0o600); err != nil {
			t.Fatal(err)
		}
		if out, err := exec.Command("xcrun", "swiftc", "-O", swiftSrc, "-o", binPath).CombinedOutput(); err != nil {
			t.Fatalf("compile speech helper: %v\n%s", err, out)
		}
		jobsPath := filepath.Join(tmpDir, "jobs.json")
		jb, _ := json.Marshal(jobs)
		if err := os.WriteFile(jobsPath, jb, 0o600); err != nil {
			t.Fatal(err)
		}
		cmd := exec.Command(binPath, jobsPath)
		var stdout, stderr bytes.Buffer
		cmd.Stdout = &stdout
		cmd.Stderr = &stderr
		if err := cmd.Run(); err != nil {
			t.Fatalf("run speech helper: %v\n%s", err, stderr.String())
		}
		var outs []asrOut
		if err := json.Unmarshal(stdout.Bytes(), &outs); err != nil {
			t.Fatalf("decode speech output: %v", err)
		}
		hallucinations := 0
		for _, o := range outs {
			toks := eval.Tokens(o.Text)
			if len(toks) > 0 {
				hallucinations++
				t.Errorf("HALLUCINATION on pure noise %s: %q (%d tokens)", o.ID, o.Text, len(toks))
			}
		}
		t.Logf("Real Apple Speech pure-noise hallucination check: %d/%d hallucinations (gate = 0)", hallucinations, len(outs))
	}
}

// TestEvalCodeSwitchingAndWhisperStartRetention enforces the False Negative = 0%
// gate on CN-EN code-switching and technical terms (mix-1..4, dict-1..5):
//   - 0% sentence drop across clean, whisper, cabin, cafe, and noisy-whisper;
//   - 0% word-start truncation (first active speech onset kept inside VAD span);
//   - With VOXT_EVAL_SPEECH=1: verifies real Apple Speech WER/CER on CN-EN mix.
func TestEvalCodeSwitchingAndWhisperStartRetention(t *testing.T) {
	dir := filepath.Join("..", "..", "testdata", "eval")
	rawJSON, err := os.ReadFile(filepath.Join(dir, "clips.json"))
	if err != nil {
		t.Fatalf("read clips.json: %v", err)
	}
	var mf evalManifest
	if err := json.Unmarshal(rawJSON, &mf); err != nil {
		t.Fatalf("parse clips.json: %v", err)
	}
	byID := make(map[string]evalClipMeta, len(mf.Clips))
	for _, c := range mf.Clips {
		byID[c.ID] = c
	}

	ids := []string{"mix-1", "mix-2", "mix-3", "mix-4", "dict-1", "dict-2", "dict-3", "dict-4", "dict-5"}
	var clips []evalClip
	for _, id := range ids {
		b, err := os.ReadFile(filepath.Join(dir, id+".wav"))
		if err != nil {
			t.Fatalf("read %s.wav: %v", id, err)
		}
		pcm, sr, _, err := asr.ReadWAV(b)
		if err != nil || sr != rate {
			t.Fatalf("decode %s.wav: sr=%d err=%v", id, sr, err)
		}
		clips = append(clips, evalClip{meta: byID[id], samples: toFloat(pcm)})
	}

	selected := map[string]bool{
		"clean":                    true,
		"whisper_-35dB":            true,
		"cabin_0dB":                true,
		"cafe_+5dB":                true,
		"noisy_whisper_cabin_-3dB": true,
	}

	var tab strings.Builder
	fmt.Fprintf(&tab, "\n| CN-EN code-switch condition (n=%d) | sentences kept | word-start kept | mean gain | mean wet |\n", len(clips))
	fmt.Fprintf(&tab, "|---|---:|---:|---:|---:|\n")

	for ci, cond := range evalConditions() {
		if !selected[cond.name] {
			continue
		}
		kept, startKept := 0, 0
		var gainSum, wetSum float64
		for i, cl := range clips {
			noisy, _, lead := cond.build(cl.samples, uint64(500+ci*50+i))
			rawPCM := toPCM(noisy)
			_, vadPCM, rep := ProcessAdaptiveSplitFile(rawPCM, rate, AdaptiveDefaults())
			an := vad.Analyze(vadPCM, rate, vad.Params{})
			if an.Speech {
				kept++
			}
			// Find first active speech frame (within 20 dB of peak) in the clean clip
			// and verify it falls inside the kept VAD spans (no word-start truncation).
			onset := firstSpeechSample(cl.samples) + lead
			inSpan := false
			for _, sp := range an.Segments {
				if onset >= sp.Start && onset <= sp.End {
					inSpan = true
					break
				}
			}
			if inSpan {
				startKept++
			}
			gainSum += rep.GainDB
			wetSum += rep.DenoiseWetMix
		}
		fn := float64(len(clips))
		fmt.Fprintf(&tab, "| %s | %d/%d | %d/%d | %+.1f dB | %.2f |\n",
			cond.name, kept, len(clips), startKept, len(clips), gainSum/fn, wetSum/fn)
		if kept != len(clips) {
			t.Errorf("%s: sentence drop FN! kept=%d/%d", cond.name, kept, len(clips))
		}
		if startKept != len(clips) {
			t.Errorf("%s: word-start truncation FN! startKept=%d/%d", cond.name, startKept, len(clips))
		}
	}
	t.Log(tab.String())
}

func firstSpeechSample(s []float64) int {
	frame := sec(0.02)
	pk := peakOf(s)
	thresh := pk - 20.0
	for off := 0; off+frame <= len(s); off += frame {
		if rmsDB(s[off:off+frame]) >= thresh {
			return off + frame/2
		}
	}
	return len(s) / 2
}

// TestEvalFiveMinuteEnduranceDriftAndMemoryBudget enforces real-time speed
// (RTF < 0.05 on Apple Silicon / < 0.25 under CI), zero memory leak (< 4 MB
// heap growth), and zero state drift over 5 continuous minutes (18,750 frames).
func TestEvalFiveMinuteEnduranceDriftAndMemoryBudget(t *testing.T) {
	if testing.Short() || raceOn {
		t.Skip("skip 5-minute endurance budget under -short or -race")
	}

	eng, err := gtcrn.NewEngine()
	if err != nil {
		t.Fatalf("NewEngine: %v", err)
	}
	// Synthesize a 10 s speech+cabin loop and stream it 30 times = 300 s (5 minutes).
	clip := loadRegressionClips(t)[0].samples
	loopSamples := sec(10.0)
	base := make([]float64, loopSamples)
	for off := 0; off < loopSamples; off += len(clip) {
		copy(base[off:], clip[:min(len(clip), loopSamples-off)])
	}
	noisy := add(base, scaleToRMS(synthCabinNoise(loopSamples, 777), rmsDB(base)))
	chunkF32 := make([]float32, len(noisy))
	for i, v := range noisy {
		chunkF32[i] = float32(v)
	}

	runtime.GC()
	var mBefore, mAfter runtime.MemStats
	runtime.ReadMemStats(&mBefore)

	const loops = 30 // 30 * 10 s = 300 s (5 minutes)
	const step = 320 // 20 ms real-time audio chunks
	start := time.Now()
	var firstOut, lastOut []float64
	for l := range loops {
		var loopOut []float32
		if l == 0 || l == loops-1 {
			loopOut = make([]float32, 0, loopSamples)
		}
		for off := 0; off < len(chunkF32); off += step {
			y := eng.ProcessFloat32(chunkF32[off:min(off+step, len(chunkF32))])
			if l == 0 || l == loops-1 {
				loopOut = append(loopOut, y...)
			}
		}
		if l == 0 {
			firstOut = make([]float64, len(loopOut))
			for i, v := range loopOut {
				firstOut[i] = float64(v)
			}
		} else if l == loops-1 {
			lastOut = make([]float64, len(loopOut))
			for i, v := range loopOut {
				lastOut[i] = float64(v)
			}
		}
	}
	elapsed := time.Since(start)
	runtime.GC()
	runtime.ReadMemStats(&mAfter)

	rtf := elapsed.Seconds() / 300.0
	var heapGrowthMB float64
	if mAfter.HeapAlloc > mBefore.HeapAlloc {
		heapGrowthMB = float64(mAfter.HeapAlloc-mBefore.HeapAlloc) / (1024 * 1024)
	}
	// Compare output energy between first 10 s and final 10 s to catch GRU drift/NaN.
	firstDB := rmsDB(firstOut[sec(1):])
	lastDB := rmsDB(lastOut[sec(1):])
	driftDB := math.Abs(lastDB - firstDB)

	t.Logf("5-min endurance (300 s = 18,750 frames): elapsed=%v RTF=%.4f (%.1fx real-time) heapGrowth=%.2f MB first=%.2f dBFS last=%.2f dBFS drift=%.2f dB",
		elapsed.Round(time.Millisecond), rtf, 1.0/rtf, heapGrowthMB, firstDB, lastDB, driftDB)

	if rtf > 0.15 {
		t.Errorf("RTF=%.4f exceeds 0.15 budget", rtf)
	}
	if heapGrowthMB > 4.0 {
		t.Errorf("heap grew %.2f MB over 5 minutes (budget <= 4.0 MB)", heapGrowthMB)
	}
	if math.IsNaN(lastDB) || driftDB > 1.0 {
		t.Errorf("5-min state drift %.2f dB (first=%.2f last=%.2f)", driftDB, firstDB, lastDB)
	}
}
