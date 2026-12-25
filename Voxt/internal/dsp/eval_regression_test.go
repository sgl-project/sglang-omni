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

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/eval"
	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

type evalClipMeta struct {
	ID   string `json:"id"`
	Lang string `json:"lang"`
	Text string `json:"text"`
}

type evalManifest struct {
	Clips []evalClipMeta `json:"clips"`
}

type evalClip struct {
	meta    evalClipMeta
	samples []float64
}

var regressionClipIDs = []string{
	"en-1", "en-2", "en-3", "en-4", "en-5",
	"zh-filler-1", "zh-filler-2", "zh-filler-3", "zh-filler-4", "zh-filler-5", "zh-plain-1",
}

func loadRegressionClips(t *testing.T) []evalClip {
	t.Helper()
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
	out := make([]evalClip, 0, len(regressionClipIDs))
	for _, id := range regressionClipIDs {
		meta, ok := byID[id]
		if !ok {
			t.Fatalf("missing clip %q in clips.json", id)
		}
		b, err := os.ReadFile(filepath.Join(dir, id+".wav"))
		if err != nil {
			t.Fatalf("read %s.wav: %v", id, err)
		}
		pcm, sr, _, err := asr.ReadWAV(b)
		if err != nil || sr != rate {
			t.Fatalf("decode %s.wav: sr=%d err=%v", id, sr, err)
		}
		out = append(out, evalClip{meta: meta, samples: toFloat(pcm)})
	}
	return out
}

type acousticCondition struct {
	name  string
	build func(clean []float64, seed uint64) (noisy, refSpeech []float64, leadSamples int)
}

func synthCabinNoise(n int, seed uint64) []float64 {
	rng := rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
	out := make([]float64, n)
	var b0, b1, b2, brown float64
	for i := range n {
		w := rng.NormFloat64()
		b0 = 0.997*b0 + w*0.029
		b1 = 0.985*b1 + w*0.032
		b2 = 0.950*b2 + w*0.048
		brown = 0.992*brown + w*0.08
		t := float64(i) / float64(rate)
		drone := 0.55*math.Sin(2*math.Pi*82*t) +
			0.35*math.Sin(2*math.Pi*164*t+0.7) +
			0.20*math.Sin(2*math.Pi*246*t+1.4)
		out[i] = 0.70*drone + 1.15*brown + 0.55*(b0+b1+b2)
	}
	return out
}

func synthCafeNoise(n int, seed uint64) []float64 {
	rng := rand.New(rand.NewPCG(seed, seed^0x517cc1b727220a95))
	out := make([]float64, n)
	var lp1, lp2, hp float64
	var prev float64
	for i := range n {
		w := rng.NormFloat64()
		// Band-shaped ~200 Hz–3 kHz babble proxy with speech-rate AM envelope.
		lp1 = 0.85*lp1 + 0.15*w
		lp2 = 0.75*lp2 + 0.25*lp1
		hp = 0.92 * (hp + lp2 - prev)
		prev = lp2
		t := float64(i) / float64(rate)
		env := 0.65 + 0.35*math.Sin(2*math.Pi*2.7*t+float64(seed%7)) + 0.20*math.Sin(2*math.Pi*4.3*t)
		out[i] = hp * env
	}
	return out
}

func scaleToRMS(x []float64, targetDB float64) []float64 {
	cur := rmsDB(x)
	if cur <= minDB {
		return make([]float64, len(x))
	}
	return gainOf(x, targetDB-cur)
}

func padWithLeadTail(clean []float64, leadSec, tailSec float64) ([]float64, int) {
	lead := sec(leadSec)
	tail := sec(tailSec)
	out := make([]float64, lead+len(clean)+tail)
	copy(out[lead:], clean)
	return out, lead
}

func evalConditions() []acousticCondition {
	return []acousticCondition{
		{
			name: "clean",
			build: func(clean []float64, seed uint64) ([]float64, []float64, int) {
				sp, lead := padWithLeadTail(clean, 0.8, 0.6)
				room := white(len(sp), -75, seed)
				return add(sp, room), sp, lead
			},
		},
		{
			name: "iphone_indoor_-44dB_14dB_SNR",
			build: func(clean []float64, seed uint64) ([]float64, []float64, int) {
				// Real iPhone quiet indoor room profile (measured -44 dBFS hardware floor,
				// -30 dBFS conversational speech, ~14 dB SNR): MUST 100% bypass GTCRN.
				sp, lead := padWithLeadTail(scaleToRMS(clean, -30.0), 0.7, 0.5)
				noise := scaleToRMS(synthCafeNoise(len(sp), seed+19), -44.0)
				return add(sp, noise), sp, lead
			},
		},
		{
			name: "whisper_-35dB",
			build: func(clean []float64, seed uint64) ([]float64, []float64, int) {
				// Quiet whispered speech (-35 dBFS) in a quiet room (-65 dBFS) with
				// 45 Hz close-mic breath/handling rumble (-24 dBFS).
				quiet := scaleToRMS(clean, -35.0)
				sp, lead := padWithLeadTail(quiet, 0.8, 0.6)
				rumble := sine(len(sp), 45, -24, float64(seed%5)*0.4)
				room := white(len(sp), -65, seed+11)
				return add(add(sp, rumble), room), sp, lead
			},
		},
		{
			name: "whisper_-44dB",
			build: func(clean []float64, seed uint64) ([]float64, []float64, int) {
				// Very soft midnight/office whisper (-44 dBFS) in a quiet room (-72 dBFS).
				quiet := scaleToRMS(clean, -44.0)
				sp, lead := padWithLeadTail(quiet, 0.8, 0.6)
				room := white(len(sp), -72, seed+17)
				return add(sp, room), sp, lead
			},
		},
		{
			name: "cabin_+5dB",
			build: func(clean []float64, seed uint64) ([]float64, []float64, int) {
				sp, lead := padWithLeadTail(clean, 1.0, 0.8)
				speechDB := rmsDB(clean)
				noise := scaleToRMS(synthCabinNoise(len(sp), seed+21), speechDB-5.0)
				return add(sp, noise), sp, lead
			},
		},
		{
			name: "cabin_0dB",
			build: func(clean []float64, seed uint64) ([]float64, []float64, int) {
				sp, lead := padWithLeadTail(clean, 1.0, 0.8)
				speechDB := rmsDB(clean)
				noise := scaleToRMS(synthCabinNoise(len(sp), seed+31), speechDB)
				return add(sp, noise), sp, lead
			},
		},
		{
			name: "cabin_-5dB",
			build: func(clean []float64, seed uint64) ([]float64, []float64, int) {
				// Loud jet cabin cruise/climb (-5 dB SNR: engine noise 5 dB louder than voice).
				sp, lead := padWithLeadTail(clean, 1.0, 0.8)
				speechDB := rmsDB(clean)
				noise := scaleToRMS(synthCabinNoise(len(sp), seed+37), speechDB+5.0)
				return add(sp, noise), sp, lead
			},
		},
		{
			name: "cafe_+5dB",
			build: func(clean []float64, seed uint64) ([]float64, []float64, int) {
				sp, lead := padWithLeadTail(clean, 1.0, 0.8)
				speechDB := rmsDB(clean)
				noise := scaleToRMS(synthCafeNoise(len(sp), seed+41), speechDB-5.0)
				return add(sp, noise), sp, lead
			},
		},
		{
			name: "cafe_0dB",
			build: func(clean []float64, seed uint64) ([]float64, []float64, int) {
				// Loud cafe / street babble at 0 dB SNR.
				sp, lead := padWithLeadTail(clean, 1.0, 0.8)
				speechDB := rmsDB(clean)
				noise := scaleToRMS(synthCafeNoise(len(sp), seed+51), speechDB)
				return add(sp, noise), sp, lead
			},
		},
		{
			name: "noisy_whisper_office_+3dB",
			build: func(clean []float64, seed uint64) ([]float64, []float64, int) {
				// Whispering (-35 dBFS) in a noisy office/cafe (-38 dBFS modulated noise, +3 dB SNR).
				quiet := scaleToRMS(clean, -35.0)
				sp, lead := padWithLeadTail(quiet, 1.0, 0.8)
				noise := scaleToRMS(synthCafeNoise(len(sp), seed+61), -38.0)
				return add(sp, noise), sp, lead
			},
		},
		{
			name: "noisy_whisper_cabin_0dB",
			build: func(clean []float64, seed uint64) ([]float64, []float64, int) {
				// Whispering (-35 dBFS) in an airplane/train cabin (-35 dBFS cabin noise, 0 dB SNR).
				quiet := scaleToRMS(clean, -35.0)
				sp, lead := padWithLeadTail(quiet, 1.0, 0.8)
				noise := scaleToRMS(synthCabinNoise(len(sp), seed+71), -35.0)
				return add(sp, noise), sp, lead
			},
		},
		{
			name: "noisy_whisper_cabin_-3dB",
			build: func(clean []float64, seed uint64) ([]float64, []float64, int) {
				// Extreme: very quiet whisper (-38 dBFS) under louder cabin noise (-35 dBFS, -3 dB SNR).
				quiet := scaleToRMS(clean, -38.0)
				sp, lead := padWithLeadTail(quiet, 1.0, 0.8)
				noise := scaleToRMS(synthCabinNoise(len(sp), seed+81), -35.0)
				return add(sp, noise), sp, lead
			},
		},
	}
}

func speechDetected(pcm []byte) bool {
	return vad.Analyze(pcm, rate, vad.Params{}).Speech
}

// TestAudioFrontEndAcousticRegression evaluates the shared adaptive front-end
// across 11 real English + Mandarin clips and 5 realistic acoustic conditions
// (clean, whispered speech, cabin +5/0 dB SNR, modulated cafe +5 dB SNR).
func TestAudioFrontEndAcousticRegression(t *testing.T) {
	clips := loadRegressionClips(t)
	conds := evalConditions()

	type agg struct {
		n            int
		rawSISNR     float64
		hpfSISNR     float64
		gtcrnSISNR   float64
		vadSISNR     float64
		rawLeadDB    float64
		gtcrnLeadDB  float64
		vadLeadDB    float64
		outSpeechDB  float64
		gainDB       float64
		wetMix       float64
		bypassed     int
		rawVADHits   int
		gtcrnVADHits int
		maxPeakDB    float64
	}

	var tab strings.Builder
	fmt.Fprintf(&tab, "\n| condition (n=%d) | raw SI-SNR | HPF+AGC SI-SNR | GTCRN ASR SI-SNR | GTCRN VAD SI-SNR | lead noise (raw -> ASR -> VAD) | gain | wet | bypass | VAD (raw -> split) |\n", len(clips))
	fmt.Fprintf(&tab, "|---|---:|---:|---:|---:|---|---:|---:|---:|---|\n")

	results := make(map[string]agg, len(conds))
	for ci, cond := range conds {
		a := agg{maxPeakDB: minDB}
		for i, cl := range clips {
			noisy, ref, lead := cond.build(cl.samples, uint64(ci*100+i+1))
			rawPCM := toPCM(noisy)

			// Branch 1 baseline: HPF + Whisper AGC only (DenoiseOff: true).
			hpfParams := AdaptiveDefaults()
			hpfParams.DenoiseOff = true
			hpfPCM, _ := ProcessAdaptiveFile(rawPCM, rate, hpfParams)

			// Branch 2 full pipeline: HPF + SNR-gated GTCRN Split-Bus + Whisper AGC.
			asrPCM, vadPCM, rep := ProcessAdaptiveSplitFile(rawPCM, rate, AdaptiveDefaults())

			speechEnd := lead + len(cl.samples)
			leadEnd := max(lead-sec(0.1), sec(0.2))
			leadStart := sec(0.15)

			// Align the clean reference through the same 95 Hz 4th-order HPF so
			// IIR group delay does not artificially penalize phase-shifted SI-SNR.
			refHP := toFloat(NewHighPass(rate, AdaptiveDefaults().HighPassHz).Process(toPCM(ref)))

			rawF := toFloat(rawPCM)
			hpfF := toFloat(hpfPCM)
			asrF := toFloat(asrPCM)
			vadF := toFloat(vadPCM)

			a.n++
			a.rawSISNR += siSNR(ref[lead:speechEnd], rawF[lead:speechEnd])
			a.hpfSISNR += siSNR(refHP[lead:speechEnd], hpfF[lead:speechEnd])
			a.gtcrnSISNR += siSNR(refHP[lead:speechEnd], asrF[lead:speechEnd])
			a.vadSISNR += siSNR(refHP[lead:speechEnd], vadF[lead:speechEnd])
			a.rawLeadDB += rmsDB(rawF[leadStart:leadEnd])
			a.gtcrnLeadDB += rmsDB(asrF[leadStart:leadEnd])
			a.vadLeadDB += rmsDB(vadF[leadStart:leadEnd])
			a.outSpeechDB += rmsDB(asrF[lead:speechEnd])
			a.gainDB += rep.GainDB
			a.wetMix += rep.DenoiseWetMix
			if rep.DenoiseBypassed {
				a.bypassed++
			}
			if speechDetected(rawPCM) {
				a.rawVADHits++
			}
			if speechDetected(vadPCM) {
				a.gtcrnVADHits++
			}
			if pk := peakOf(asrF); pk > a.maxPeakDB {
				a.maxPeakDB = pk
			}
		}

		fn := float64(a.n)
		results[cond.name] = a
		fmt.Fprintf(&tab, "| %s | %+.2f dB | %+.2f dB | %+.2f dB | %+.2f dB | %.1f -> %.1f -> %.1f dBFS | %+.1f dB | %.2f | %d/%d | %d/%d -> %d/%d |\n",
			cond.name,
			a.rawSISNR/fn, a.hpfSISNR/fn, a.gtcrnSISNR/fn, a.vadSISNR/fn,
			a.rawLeadDB/fn, a.gtcrnLeadDB/fn, a.vadLeadDB/fn,
			a.gainDB/fn, a.wetMix/fn, a.bypassed, a.n, a.rawVADHits, a.n, a.gtcrnVADHits, a.n,
		)
	}
	t.Log(tab.String())

	// Objective regression gates (prevent silent regressions in CI):
	n := float64(len(clips))
	clean := results["clean"]
	if clean.bypassed != len(clips) || clean.gtcrnSISNR/n < 35.0 {
		t.Errorf("clean must bypass GTCRN with lossless fidelity: bypass=%d/%d SI-SNR=%.2f", clean.bypassed, len(clips), clean.gtcrnSISNR/n)
	}

	indoor := results["iphone_indoor_-44dB_14dB_SNR"]
	if indoor.bypassed != len(clips) || indoor.wetMix > 0.001 {
		t.Errorf("real iPhone indoor room (-44 dBFS floor, 14 dB SNR) MUST 100%% bypass GTCRN, got bypass=%d/%d wet=%.2f",
			indoor.bypassed, len(clips), indoor.wetMix/n)
	}

	whisper := results["whisper_-35dB"]
	if whisper.bypassed != len(clips) {
		t.Errorf("whisper must auto-bypass GTCRN (100%% whisper-safe), got bypass=%d/%d", whisper.bypassed, len(clips))
	}
	if whisper.gainDB/n < 11.0 {
		t.Errorf("whisper mean gain=%.2f dB, want >= +11.0 dB", whisper.gainDB/n)
	}
	if whisper.maxPeakDB > -2.9 {
		t.Errorf("whisper peak=%.2f dBFS exceeds -3 dBFS limiter ceiling", whisper.maxPeakDB)
	}
	if whisper.gtcrnVADHits != len(clips) {
		t.Errorf("whisper VAD hits=%d/%d, want 100%%", whisper.gtcrnVADHits, len(clips))
	}

	cabin0 := results["cabin_0dB"]
	if cabin0.bypassed != 0 {
		t.Errorf("cabin_0dB must engage GTCRN on all clips, bypassed=%d", cabin0.bypassed)
	}
	if cabin0.gainDB/n > 0.01 {
		t.Errorf("cabin_0dB must never pump noise (gain=%.2f dB)", cabin0.gainDB/n)
	}
	if (cabin0.gtcrnSISNR-cabin0.hpfSISNR)/n < 1.0 {
		t.Errorf("cabin_0dB GTCRN ASR SI-SNR gain over HPF=%.2f dB, want >= +1.0 dB", (cabin0.gtcrnSISNR-cabin0.hpfSISNR)/n)
	}
	if (cabin0.vadLeadDB-cabin0.rawLeadDB)/n > -18.0 {
		t.Errorf("cabin_0dB VAD sidechain lead attenuation=%.2f dB, want <= -18 dB", (cabin0.vadLeadDB-cabin0.rawLeadDB)/n)
	}

	cafe := results["cafe_+5dB"]
	if (cafe.gtcrnSISNR-cafe.rawSISNR)/n < 0.8 {
		t.Errorf("cafe_+5dB GTCRN ASR SI-SNR gain over raw=%.2f dB, want >= +0.8 dB", (cafe.gtcrnSISNR-cafe.rawSISNR)/n)
	}

	nwOffice := results["noisy_whisper_office_+3dB"]
	if nwOffice.bypassed != 0 {
		t.Errorf("noisy_whisper_office_+3dB must engage SNR-gated GTCRN, bypassed=%d", nwOffice.bypassed)
	}
	if nwOffice.gainDB/n < 3.0 {
		t.Errorf("noisy_whisper_office_+3dB must still rescue quiet voice after denoising, gain=%.2f dB", nwOffice.gainDB/n)
	}
	if (nwOffice.gtcrnSISNR-nwOffice.hpfSISNR)/n < 0.5 {
		t.Errorf("noisy_whisper_office_+3dB GTCRN ASR SI-SNR gain over HPF=%.2f dB, want >= +0.5 dB", (nwOffice.gtcrnSISNR-nwOffice.hpfSISNR)/n)
	}

	nwCabin := results["noisy_whisper_cabin_0dB"]
	if nwCabin.bypassed != 0 || nwCabin.gainDB/n < 5.0 {
		t.Errorf("noisy_whisper_cabin_0dB must both denoise and rescue quiet voice: bypassed=%d gain=%.2f dB", nwCabin.bypassed, nwCabin.gainDB/n)
	}
	if (nwCabin.vadLeadDB-nwCabin.rawLeadDB)/n > -25.0 {
		t.Errorf("noisy_whisper_cabin_0dB VAD sidechain lead attenuation=%.2f dB, want <= -25 dB", (nwCabin.vadLeadDB-nwCabin.rawLeadDB)/n)
	}
}

const macSpeechHelperSwift = `
import Foundation
import Speech

struct Job: Codable {
    let id: String
    let locale: String
    let path: String
}
struct Out: Codable {
    let id: String
    let text: String
    let error: String?
}

let args = CommandLine.arguments
guard args.count >= 2 else { exit(2) }
let data = try Data(contentsOf: URL(fileURLWithPath: args[1]))
let jobs = try JSONDecoder().decode([Job].self, from: data)

var results: [Out] = []
var recognizers: [String: SFSpeechRecognizer] = [:]
let bgQueue = OperationQueue()
bgQueue.maxConcurrentOperationCount = 1

for job in jobs {
    let rec: SFSpeechRecognizer
    if let cached = recognizers[job.locale] {
        rec = cached
    } else {
        guard let r = SFSpeechRecognizer(locale: Locale(identifier: job.locale)), r.isAvailable else {
            results.append(Out(id: job.id, text: "", error: "recognizer unavailable for \(job.locale)"))
            continue
        }
        r.queue = bgQueue
        recognizers[job.locale] = r
        rec = r
    }
    let req = SFSpeechURLRecognitionRequest(url: URL(fileURLWithPath: job.path))
    req.requiresOnDeviceRecognition = true
    req.shouldReportPartialResults = false
    let sem = DispatchSemaphore(value: 0)
    var best = ""
    var errMsg: String? = nil
    var finished = false
    let task = rec.recognitionTask(with: req) { res, err in
        if let res {
            best = res.bestTranscription.formattedString
            if res.isFinal && !finished {
                finished = true
                sem.signal()
            }
        }
        if let err, !finished {
            errMsg = err.localizedDescription
            finished = true
            sem.signal()
        }
    }
    if sem.wait(timeout: .now() + .seconds(15)) == .timedOut {
        task.cancel()
        if best.isEmpty { errMsg = "timeout" }
    }
    results.append(Out(id: job.id, text: best, error: errMsg))
}

let outData = try JSONEncoder().encode(results)
FileHandle.standardOutput.write(outData)
`

// TestAudioFrontEndRealASRRegression runs real on-device macOS SFSpeechRecognizer
// (en-US + zh-CN) across all 11 clips x 5 acoustic conditions comparing Raw,
// HPF+AGC (Branch 1), and Adaptive GTCRN at multiple Observation Addition wet
// levels (0.35, 0.50, 0.65, 1.00). Opt-in via VOXT_EVAL_SPEECH=1 on macOS.
func TestAudioFrontEndRealASRRegression(t *testing.T) {
	if os.Getenv("VOXT_EVAL_SPEECH") == "" {
		t.Skip("set VOXT_EVAL_SPEECH=1 on macOS to run real on-device Apple Speech WER/CER regression")
	}
	if runtime.GOOS != "darwin" {
		t.Skip("macOS SFSpeechRecognizer requires darwin")
	}

	tmp := t.TempDir()
	swiftSrc := filepath.Join(tmp, "transcribe.swift")
	binPath := filepath.Join(tmp, "transcribe")
	if err := os.WriteFile(swiftSrc, []byte(macSpeechHelperSwift), 0o600); err != nil {
		t.Fatal(err)
	}
	build := exec.Command("xcrun", "swiftc", "-O", swiftSrc, "-o", binPath)
	if out, err := build.CombinedOutput(); err != nil {
		t.Fatalf("compile macOS speech helper: %v\n%s", err, out)
	}

	clips := loadRegressionClips(t)
	conds := evalConditions()
	modes := []struct {
		name string
		run  func(pcm []byte) []byte
	}{
		{"raw", func(pcm []byte) []byte { return pcm }},
		{"hpf_agc", func(pcm []byte) []byte {
			p := AdaptiveDefaults()
			p.DenoiseOff = true
			out, _ := ProcessAdaptiveFile(pcm, rate, p)
			return out
		}},
		{"gtcrn_w0.50", func(pcm []byte) []byte {
			p := AdaptiveDefaults()
			p.DenoiseMaxWet = 0.50
			out, _ := ProcessAdaptiveFile(pcm, rate, p)
			return out
		}},
		{"gtcrn_w0.65", func(pcm []byte) []byte {
			p := AdaptiveDefaults()
			p.DenoiseMaxWet = 0.65
			out, _ := ProcessAdaptiveFile(pcm, rate, p)
			return out
		}},
		{"gtcrn_w0.80", func(pcm []byte) []byte {
			p := AdaptiveDefaults()
			p.DenoiseMaxWet = 0.80
			out, _ := ProcessAdaptiveFile(pcm, rate, p)
			return out
		}},
		{"gtcrn_w1.00", func(pcm []byte) []byte {
			p := AdaptiveDefaults()
			p.DenoiseMaxWet = 1.00
			out, _ := ProcessAdaptiveFile(pcm, rate, p)
			return out
		}},
	}

	type job struct {
		ID     string `json:"id"`
		Locale string `json:"locale"`
		Path   string `json:"path"`
	}
	type jobOut struct {
		ID    string `json:"id"`
		Text  string `json:"text"`
		Error string `json:"error"`
	}

	var jobs []job
	refByJob := map[string]string{}
	for ci, cond := range conds {
		for i, cl := range clips {
			noisy, _, _ := cond.build(cl.samples, uint64(ci*100+i+1))
			rawPCM := toPCM(noisy)
			locale := "en-US"
			if cl.meta.Lang == "zh" {
				locale = "zh-CN"
			}
			for _, m := range modes {
				processed := m.run(rawPCM)
				jid := fmt.Sprintf("%s|%s|%s", cond.name, m.name, cl.meta.ID)
				wavPath := filepath.Join(tmp, fmt.Sprintf("%02d_%s_%s.wav", ci, m.name, cl.meta.ID))
				if err := os.WriteFile(wavPath, asr.WAV(processed, rate), 0o600); err != nil {
					t.Fatal(err)
				}
				jobs = append(jobs, job{ID: jid, Locale: locale, Path: wavPath})
				refByJob[jid] = cl.meta.Text
			}
		}
	}

	jobsFile := filepath.Join(tmp, "jobs.json")
	jb, _ := json.Marshal(jobs)
	if err := os.WriteFile(jobsFile, jb, 0o600); err != nil {
		t.Fatal(err)
	}

	cmd := exec.Command(binPath, jobsFile)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		t.Fatalf("run speech helper: %v\nstderr=%s", err, stderr.String())
	}

	var outs []jobOut
	if err := json.Unmarshal(stdout.Bytes(), &outs); err != nil {
		t.Fatalf("decode speech output: %v\nraw=%s", err, stdout.String())
	}
	hypByJob := make(map[string]string, len(outs))
	for _, o := range outs {
		hypByJob[o.ID] = o.Text
	}

	var tab strings.Builder
	fmt.Fprintf(&tab, "\n| condition | raw WER/CER | hpf+agc | gtcrn w=0.50 | gtcrn w=0.65 | gtcrn w=0.80 | gtcrn w=1.00 |\n")
	fmt.Fprintf(&tab, "|---|---:|---:|---:|---:|---:|---:|\n")

	for _, cond := range conds {
		fmt.Fprintf(&tab, "| %s |", cond.name)
		for _, m := range modes {
			var total eval.Score
			for _, cl := range clips {
				jid := fmt.Sprintf("%s|%s|%s", cond.name, m.name, cl.meta.ID)
				total = total.Add(eval.Compare(refByJob[jid], hypByJob[jid]))
			}
			fmt.Fprintf(&tab, " %.1f%% |", total.Rate()*100)
		}
		fmt.Fprintf(&tab, "\n")
	}
	t.Log(tab.String())
}

// TestAudioFrontEndSixAxisMatrixRegression enforces the permanent multi-profile
// acoustic contract across all 6 axes so future DSP/capture tuning cannot
// ping-pong between quiet whispers, stationary cabins, non-stationary music/
// chatter, AirPods HFP bass boom, and ambient meetings.
func TestAudioFrontEndSixAxisMatrixRegression(t *testing.T) {
	clips := loadRegressionClips(t)[:4]

	runBatch := func(profile string, build func(clean []float64, seed uint64) ([]float64, []float64, int)) (bypassed int, avgWet, avgGain, avgSISNRGain, maxPeak float64, avgLeadDrop float64) {
		p := AdaptiveParamsForProfile(profile)
		maxPeak = minDB
		for i, cl := range clips {
			noisy, ref, lead := build(cl.samples, uint64(500+i))
			rawPCM := toPCM(noisy)
			asrPCM, _, rep := ProcessAdaptiveSplitFile(rawPCM, rate, p)
			refHP := toFloat(NewHighPass(rate, p.HighPassHz).Process(toPCM(ref)))
			rawF := toFloat(rawPCM)
			asrF := toFloat(asrPCM)
			speechEnd := lead + len(cl.samples)
			leadStart := sec(0.15)
			leadEnd := max(lead-sec(0.1), sec(0.2))
			if rep.DenoiseBypassed {
				bypassed++
			}
			avgWet += rep.DenoiseWetMix
			avgGain += rep.GainDB
			avgSISNRGain += siSNR(refHP[lead:speechEnd], asrF[lead:speechEnd]) - siSNR(ref[lead:speechEnd], rawF[lead:speechEnd])
			avgLeadDrop += rmsDB(asrF[leadStart:leadEnd]) - rmsDB(rawF[leadStart:leadEnd])
			if pk := peakOf(asrF); pk > maxPeak {
				maxPeak = pk
			}
		}
		fn := float64(len(clips))
		return bypassed, avgWet / fn, avgGain / fn, avgSISNRGain / fn, maxPeak, avgLeadDrop / fn
	}

	// Axis 1: Clean speech bypasses GTCRN across all profiles.
	cleanBuild := func(clean []float64, seed uint64) ([]float64, []float64, int) {
		sp, lead := padWithLeadTail(clean, 0.8, 0.6)
		return add(sp, white(len(sp), -75, seed)), sp, lead
	}
	for _, prof := range []string{ProfileDefault, ProfileNoVPIOClose, ProfileAmbientMeeting} {
		bypassed, wet, _, _, _, _ := runBatch(prof, cleanBuild)
		if bypassed != len(clips) || wet > 0.001 {
			t.Errorf("axis 1 (clean, profile=%s): must bypass GTCRN, got bypass=%d/%d wet=%.3f", prof, bypassed, len(clips), wet)
		}
	}

	// Axis 1b: Dense continuous clean speech (~85% speech density with -43 dBFS
	// pause floor and -13 dBFS speech) must NOT trigger floor-only denoise.
	denseCleanBuild := func(clean []float64, seed uint64) ([]float64, []float64, int) {
		sp, lead := padWithLeadTail(scaleToRMS(clean, -13.0), 0.25, 0.25)
		return add(sp, white(len(sp), -43, seed+5)), sp, lead
	}
	for _, prof := range []string{ProfileDefault, ProfileNoVPIOClose} {
		bypassed, wet, _, _, _, _ := runBatch(prof, denseCleanBuild)
		if bypassed != len(clips) || wet > 0.001 {
			t.Errorf("axis 1b (dense clean speech, profile=%s): must bypass GTCRN, got bypass=%d/%d wet=%.3f", prof, bypassed, len(clips), wet)
		}
	}

	// Axis 2: Quiet whisper (-35 dBFS + 45 Hz rumble) stays 100% bypassed and boosted safely.
	whisperBuild := func(clean []float64, seed uint64) ([]float64, []float64, int) {
		sp, lead := padWithLeadTail(scaleToRMS(clean, -35.0), 0.8, 0.6)
		return add(add(sp, sine(len(sp), 45, -24, 0.2)), white(len(sp), -65, seed+11)), sp, lead
	}
	for _, prof := range []string{ProfileDefault, ProfileNoVPIOClose} {
		bypassed, _, gain, _, maxPk, _ := runBatch(prof, whisperBuild)
		if bypassed != len(clips) {
			t.Errorf("axis 2 (whisper, profile=%s): must bypass GTCRN, got %d/%d", prof, bypassed, len(clips))
		}
		if gain < 11.0 {
			t.Errorf("axis 2 (whisper, profile=%s): expected gain >= 11 dB, got %.2f dB", prof, gain)
		}
		if maxPk > -2.9 {
			t.Errorf("axis 2 (whisper, profile=%s): peak %.2f exceeds -2.9 dBFS", prof, maxPk)
		}
	}

	// Axis 3: Stationary cabin 0 dB — no_vpio_close achieves stronger lead attenuation & SI-SNR than default.
	cabinBuild := func(clean []float64, seed uint64) ([]float64, []float64, int) {
		sp, lead := padWithLeadTail(clean, 1.0, 0.8)
		return add(sp, scaleToRMS(synthCabinNoise(len(sp), seed+31), rmsDB(clean))), sp, lead
	}
	defBypass, defWet, defGain, defSNR, _, defLeadDrop := runBatch(ProfileDefault, cabinBuild)
	nvBypass, nvWet, nvGain, nvSNR, _, nvLeadDrop := runBatch(ProfileNoVPIOClose, cabinBuild)
	if defBypass != 0 || nvBypass != 0 {
		t.Errorf("axis 3 (cabin_0dB): expected 0 bypassed, got default=%d no_vpio_close=%d", defBypass, nvBypass)
	}
	if defGain > 0.01 || nvGain > 0.01 {
		t.Errorf("axis 3 (cabin_0dB): must not pump noise, got defaultGain=%.2f nvGain=%.2f", defGain, nvGain)
	}
	if nvWet <= defWet+0.15 || nvSNR <= defSNR || nvLeadDrop >= defLeadDrop {
		t.Errorf("axis 3 (cabin_0dB): no_vpio_close must outperform default (wet %.2f vs %.2f, dSI-SNR %.2f vs %.2f, leadDrop %.2f vs %.2f)",
			nvWet, defWet, nvSNR, defSNR, nvLeadDrop, defLeadDrop)
	}

	// Axis 4: Non-stationary airport/cafe music+chatter with a quiet gap that fools narrow SNR gates.
	nonStatBuild := func(clean []float64, seed uint64) ([]float64, []float64, int) {
		sp, lead := padWithLeadTail(scaleToRMS(clean, -26.0), 0.8, 0.6)
		noise := scaleToRMS(synthCafeNoise(len(sp), seed+77), -34.0)
		// Carve a 300 ms quiet intro gap to mimic real-world preFloorDB=-44 dB while noise bursts later.
		gap := sec(0.30)
		for i := 0; i < gap && i < len(noise); i++ {
			noise[i] *= 0.15
		}
		return add(sp, noise), sp, lead
	}
	nsBypass, nsWet, nsGain, nsSNR, _, _ := runBatch(ProfileNoVPIOClose, nonStatBuild)
	if nsBypass != 0 || nsWet < 0.25 {
		t.Errorf("axis 4 (nonstationary_music_gap, no_vpio_close): must engage GTCRN wet >= 0.25, got bypass=%d/%d wet=%.2f",
			nsBypass, len(clips), nsWet)
	}
	if nsSNR < 0.8 {
		t.Errorf("axis 4 (nonstationary_music_gap, no_vpio_close): expected dSI-SNR >= +0.8 dB, got %+.2f dB (gain=%.2f)", nsSNR, nsGain)
	}

	// Axis 5: AirPods HFP heavy bass boom (115 Hz + 190 Hz) + competing midband noise at ~-44 dB floor.
	hfpBuild := func(clean []float64, seed uint64) ([]float64, []float64, int) {
		sp, lead := padWithLeadTail(scaleToRMS(clean, -27.0), 0.7, 0.5)
		boom := add(sine(len(sp), 115, -24, 0.1), sine(len(sp), 190, -27, 0.5))
		mid := scaleToRMS(synthCafeNoise(len(sp), seed+91), -38.0)
		return add(add(sp, boom), mid), sp, lead
	}
	hfpBypass, hfpWet, hfpGain, hfpSNR, _, _ := runBatch(ProfileNoVPIOClose, hfpBuild)
	if hfpBypass != 0 || hfpWet < 0.20 || hfpGain > 2.0 {
		t.Errorf("axis 5 (airpods_hfp_bass_boom, no_vpio_close): expected engaged GTCRN without pumping, got bypass=%d wet=%.2f gain=%.2f",
			hfpBypass, hfpWet, hfpGain)
	}
	if hfpSNR < 1.5 {
		t.Errorf("axis 5 (airpods_hfp_bass_boom, no_vpio_close): expected strong dSI-SNR >= +1.5 dB, got %+.2f dB", hfpSNR)
	}
	if AdaptiveParamsForProfile(ProfileNoVPIOClose).HighPassHz != 140 {
		t.Errorf("axis 5: expected no_vpio_close HighPassHz=140, got %.1f", AdaptiveParamsForProfile(ProfileNoVPIOClose).HighPassHz)
	}

	// Axis 6: Ambient meeting far-field voice (-32 dBFS in -48 dBFS room) stays clean and boosted;
	// noisy meeting (-32 dBFS HVAC) engages moderate GTCRN (wet <= 0.45).
	meetQuietBuild := func(clean []float64, seed uint64) ([]float64, []float64, int) {
		sp, lead := padWithLeadTail(scaleToRMS(clean, -32.0), 0.8, 0.6)
		return add(sp, white(len(sp), -48, seed+101)), sp, lead
	}
	mqBypass, _, mqGain, _, _, _ := runBatch(ProfileAmbientMeeting, meetQuietBuild)
	if mqBypass != len(clips) || mqGain < 3.0 {
		t.Errorf("axis 6a (ambient_meeting quiet far-field): expected bypass and boost >= 3 dB, got bypass=%d/%d gain=%.2f",
			mqBypass, len(clips), mqGain)
	}
	meetNoisyBuild := func(clean []float64, seed uint64) ([]float64, []float64, int) {
		sp, lead := padWithLeadTail(scaleToRMS(clean, -28.0), 0.8, 0.6)
		return add(sp, scaleToRMS(synthCafeNoise(len(sp), seed+107), -30.0)), sp, lead
	}
	mnBypass, mnWet, _, _, _, _ := runBatch(ProfileAmbientMeeting, meetNoisyBuild)
	if mnBypass != 0 || mnWet <= 0.1 || mnWet > 0.46 {
		t.Errorf("axis 6b (ambient_meeting noisy HVAC): expected engaged wet in (0.1, 0.45], got bypass=%d wet=%.2f", mnBypass, mnWet)
	}
}
