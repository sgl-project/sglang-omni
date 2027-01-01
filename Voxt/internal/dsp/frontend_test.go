package dsp

import (
	"encoding/binary"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

// loadEvalWAV loads a 16 kHz mono PCM16 WAV from Voxt/testdata/eval/ as float64 [-1, 1].
func loadEvalWAV(t *testing.T, name string) []float64 {
	t.Helper()
	path := filepath.Join("..", "..", "testdata", "eval", name)
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read eval wav %s: %v", path, err)
	}
	off := 12
	for off+8 <= len(data) {
		id := string(data[off : off+4])
		sz := int(binary.LittleEndian.Uint32(data[off+4 : off+8]))
		off += 8
		if id == "data" {
			n := min(sz, len(data)-off) / 2
			out := make([]float64, n)
			for i := range n {
				out[i] = float64(int16(binary.LittleEndian.Uint16(data[off+i*2:]))) / fullScale
			}
			return out
		}
		off += sz + sz%2
	}
	t.Fatalf("no data chunk in %s", path)
	return nil
}

// floatsToPCM16 converts normalized [-1, 1] floats to little-endian PCM16 bytes.
func floatsToPCM16(x []float64) []byte {
	out := make([]byte, len(x)*2)
	for i, v := range x {
		s, _ := toInt16(v * fullScale)
		binary.LittleEndian.PutUint16(out[i*2:], uint16(s))
	}
	return out
}

func pcm16ToFloats(pcm []byte) []float64 {
	n := len(pcm) / 2
	out := make([]float64, n)
	for i := range n {
		out[i] = float64(int16(binary.LittleEndian.Uint16(pcm[i*2:]))) / fullScale
	}
	return out
}

func sliceRMS(x []float64) float64 {
	if len(x) == 0 {
		return 0
	}
	var sum float64
	for _, v := range x {
		sum += v * v
	}
	return math.Sqrt(sum / float64(len(x)))
}

func sliceRMSDB(x []float64) float64 {
	r := sliceRMS(x)
	if r <= 0 {
		return minDB
	}
	return max(20*math.Log10(r), minDB)
}

// siSNR computes Scale-Invariant Signal-to-Noise Ratio (dB) between clean
// reference s and estimate est.
func siSNR(ref, est []float64) float64 {
	n := min(len(ref), len(est))
	if n == 0 {
		return minDB
	}
	var dot, refPow float64
	for i := range n {
		dot += est[i] * ref[i]
		refPow += ref[i] * ref[i]
	}
	if refPow <= 0 {
		return minDB
	}
	alpha := dot / refPow
	var sigPow, errPow float64
	for i := range n {
		t := alpha * ref[i]
		e := est[i] - t
		sigPow += t * t
		errPow += e * e
	}
	if errPow <= 1e-18 {
		return 100
	}
	if sigPow <= 1e-18 {
		return minDB
	}
	return 10 * math.Log10(sigPow/errPow)
}

// makeCabinNoise synthesizes deterministic airplane/subway cabin noise:
// strong low-frequency engine rumble (55–180 Hz) plus stationary pink-ish
// cabin airflow hiss.
func makeCabinNoise(n int, seed uint64) []float64 {
	rng := rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
	out := make([]float64, n)
	var lp1, lp2 float64
	for i := range n {
		w := rng.NormFloat64()
		// 2-pole lowpass around ~180 Hz for broadband jet/cabin rumble.
		lp1 += 0.07 * (w - lp1)
		lp2 += 0.07 * (lp1 - lp2)
		t := float64(i) / float64(DefaultRate)
		engine := 0.55*math.Sin(2*math.Pi*62*t) + 0.35*math.Sin(2*math.Pi*124*t+0.7)
		out[i] = 2.4*lp2 + 0.30*engine + 0.08*w
	}
	return out
}

// makeWhisperedSpeech simulates quiet close-mic whispered speech: reduces low-
// frequency vocal-fold fundamental (<250 Hz), attenuates speech RMS to targetDB
// (e.g. -35 dBFS), adds quiet room/breath noise (-62 dBFS) and a 40 Hz
// close-mic handling bump.
func makeWhisperedSpeech(clean []float64, targetDB float64, seed uint64) []float64 {
	// Lightly high-pass clean speech at 220 Hz to approximate reduced F0 energy.
	hp := NewHighPass(DefaultRate, 220)
	breathy := pcm16ToFloats(hp.Process(floatsToPCM16(clean)))
	curDB := sliceRMSDB(breathy)
	scale := dbToGain(targetDB - curDB)

	rng := rand.New(rand.NewPCG(seed, 42))
	noiseScale := dbToGain(-62)
	out := make([]float64, len(breathy))
	for i, v := range breathy {
		t := float64(i) / float64(DefaultRate)
		plosive := 0.008 * math.Sin(2*math.Pi*38*t)
		out[i] = v*scale + rng.NormFloat64()*noiseScale + plosive
	}
	return out
}

// mixAtSNR pads speech with 1.0 s leading and 0.6 s trailing noise and mixes
// noise so speech-to-noise ratio equals snrDB.
func mixAtSNR(clean []float64, noise []float64, snrDB float64) (mixed, refAligned []float64) {
	lead := DefaultRate         // 1.0 s
	tail := DefaultRate * 3 / 5 // 0.6 s
	total := lead + len(clean) + tail
	refAligned = make([]float64, total)
	copy(refAligned[lead:], clean)

	if len(noise) < total {
		ext := make([]float64, total)
		for i := range total {
			ext[i] = noise[i%len(noise)]
		}
		noise = ext
	}
	speechRMS := sliceRMS(clean)
	noiseRMS := sliceRMS(noise[:total])
	gain := (speechRMS / max(noiseRMS, 1e-12)) * dbToGain(-snrDB)

	mixed = make([]float64, total)
	for i := range total {
		mixed[i] = refAligned[i] + noise[i]*gain
	}
	return mixed, refAligned
}

func TestAdaptiveFrontEndRescuesWhisperedSpeech(t *testing.T) {
	clean := loadEvalWAV(t, "en-2.wav")
	// Add 1.0 s quiet room lead + 0.5 s tail around whispered speech at -35 dBFS.
	whisper := makeWhisperedSpeech(clean, -35, 101)
	lead := DefaultRate
	tail := DefaultRate / 2
	rng := rand.New(rand.NewPCG(102, 7))
	buf := make([]float64, lead+len(whisper)+tail)
	roomScale := dbToGain(-62)
	for i := range buf {
		buf[i] = rng.NormFloat64() * roomScale
	}
	copy(buf[lead:], whisper)

	pcm := floatsToPCM16(buf)
	out, rep := ProcessAdaptiveFile(pcm, DefaultRate, AdaptiveParams{})

	inSpeechDB := sliceRMSDB(buf[lead : lead+len(whisper)])
	outFloats := pcm16ToFloats(out)
	outSpeechDB := sliceRMSDB(outFloats[lead : lead+len(whisper)])
	outPeakDB := peakDB(out)

	t.Logf("whisper -35 dBFS: in=%.1f dBFS -> out=%.1f dBFS (gain=%+.1f dB, floor=%.1f dBFS, peak=%.1f dBFS)",
		inSpeechDB, outSpeechDB, rep.GainDB, rep.FloorDB, outPeakDB)

	if rep.GainDB < 10.0 {
		t.Fatalf("expected whisper boost >= +10 dB, got %+.2f dB (rep=%+v)", rep.GainDB, rep)
	}
	if outSpeechDB < -24.0 || outSpeechDB > -15.0 {
		t.Fatalf("expected rescued whisper RMS in [-24, -15] dBFS, got %.1f dBFS", outSpeechDB)
	}
	if outPeakDB > -2.5 {
		t.Fatalf("expected peak limiter <= -2.5 dBFS, got %.1f dBFS", outPeakDB)
	}
	// Verify energy VAD reliably detects the rescued whisper.
	an := vad.Analyze(out, DefaultRate, vad.Params{})
	if !an.Speech {
		t.Fatalf("expected rescued whisper to be detected by VAD (floor=%.1f, peak=%.1f)", an.FloorDB, an.PeakDB)
	}
}

func TestAdaptiveFrontEndRejectsCabinRumbleWithoutNoisePumping(t *testing.T) {
	clean := loadEvalWAV(t, "en-2.wav")
	noise := makeCabinNoise(len(clean)+2*DefaultRate, 202)
	mixed, ref := mixAtSNR(clean, noise, 0.0) // 0 dB SNR heavy cabin rumble

	pcm := floatsToPCM16(mixed)
	out, rep := ProcessAdaptiveFile(pcm, DefaultRate, AdaptiveParams{})
	outFloats := pcm16ToFloats(out)

	// Measure SI-SNR against HPF'd clean reference (speech band >95 Hz).
	refHP := pcm16ToFloats(NewHighPass(DefaultRate, 95).Process(floatsToPCM16(ref)))
	lead := DefaultRate
	inSNR := siSNR(refHP[lead:lead+len(clean)], mixed[lead:lead+len(clean)])
	outSNR := siSNR(refHP[lead:lead+len(clean)], outFloats[lead:lead+len(clean)])
	leadNoiseBefore := sliceRMSDB(mixed[:lead])
	leadNoiseAfter := sliceRMSDB(outFloats[:lead])

	t.Logf("cabin 0 dB SNR: SI-SNR %.2f -> %.2f dB (delta=%+.2f dB) | lead noise %.1f -> %.1f dBFS (delta=%+.1f dB) | gain=%+.1f dB floor=%.1f dBFS",
		inSNR, outSNR, outSNR-inSNR, leadNoiseBefore, leadNoiseAfter, leadNoiseAfter-leadNoiseBefore, rep.GainDB, rep.FloorDB)

	if rep.GainDB > 0.5 {
		t.Fatalf("expected no upward noise pumping in loud cabin (floor=%.1f dBFS), got gain %+.2f dB", rep.FloorDB, rep.GainDB)
	}
	if outSNR-inSNR < 1.5 {
		t.Fatalf("expected HPF to improve SI-SNR on cabin rumble by >= +1.5 dB, got %+.2f dB", outSNR-inSNR)
	}
	if leadNoiseAfter > leadNoiseBefore-3.0 {
		t.Fatalf("expected >= 3 dB cabin rumble attenuation in silence, got %.1f -> %.1f dBFS", leadNoiseBefore, leadNoiseAfter)
	}
}

func TestAdaptiveFrontEndLeavesCleanModalSpeechIntact(t *testing.T) {
	clean := loadEvalWAV(t, "zh-plain-1.wav")
	pcm := floatsToPCM16(clean)
	out, rep := ProcessAdaptiveFile(pcm, DefaultRate, AdaptiveParams{})

	refHP := pcm16ToFloats(NewHighPass(DefaultRate, 95).Process(pcm))
	outFloats := pcm16ToFloats(out)
	fidelity := siSNR(refHP, outFloats)

	t.Logf("clean speech: floor=%.1f speech=%.1f gain=%+.1f dB fidelity SI-SNR=%.1f dB",
		rep.FloorDB, rep.SpeechDB, rep.GainDB, fidelity)

	if math.Abs(rep.GainDB) > 3.0 {
		t.Fatalf("expected minimal gain change on normal clean speech, got %+.1f dB", rep.GainDB)
	}
	if fidelity < 25.0 {
		t.Fatalf("expected high fidelity on clean speech (>= 25 dB SI-SNR), got %.1f dB", fidelity)
	}
}

func TestAdaptiveFrontEndStreamingMatchesFileBehavior(t *testing.T) {
	clean := loadEvalWAV(t, "en-2.wav")
	whisper := makeWhisperedSpeech(clean, -34, 303)
	lead := DefaultRate
	buf := make([]float64, lead+len(whisper))
	rng := rand.New(rand.NewPCG(304, 9))
	roomScale := dbToGain(-62)
	for i := range buf {
		buf[i] = rng.NormFloat64() * roomScale
	}
	copy(buf[lead:], whisper)
	pcm := floatsToPCM16(buf)

	fe := NewAdaptiveFrontEnd(DefaultRate, AdaptiveParams{})
	chunkBytes := DefaultRate / 5 * 2 // 200 ms chunks
	var streamed []byte
	for off := 0; off < len(pcm); off += chunkBytes {
		streamed = append(streamed, fe.Process(pcm[off:min(off+chunkBytes, len(pcm))])...)
	}
	rep := fe.Report()
	if len(streamed) != len(pcm) {
		t.Fatalf("length mismatch: %d vs %d", len(streamed), len(pcm))
	}
	if rep.GainDB < 8.0 {
		t.Fatalf("expected streaming front-end to boost whisper >= +8 dB, got %+.1f dB (rep=%+v)", rep.GainDB, rep)
	}
	if pk := peakDB(streamed); pk > -2.5 {
		t.Fatalf("expected streaming peak <= -2.5 dBFS, got %.1f dBFS", pk)
	}
}

func TestAdaptiveParamsGainCurve(t *testing.T) {
	p := AdaptiveDefaults()
	// Quiet room (-60 dBFS floor): full +18 dB budget available for -38 dBFS whisper.
	if g := p.GainFor(-38, -60, -24); math.Abs(g-18) > 1e-6 {
		t.Fatalf("quiet whisper gain = %.2f, want 18", g)
	}
	// Moderate office (-40.5 dBFS floor, halfway between -45 and -36): +9 dB budget
	// (fixes legacy -50 dBFS ceiling that dropped gain to 0).
	if g := p.GainFor(-35, -40.5, -20); math.Abs(g-9) > 1e-6 {
		t.Fatalf("moderate room gain = %.2f, want 9", g)
	}
	// Loud cabin (-30 dBFS floor): 0 dB upward gain (no noise pumping).
	if g := p.GainFor(-25, -30, -10); g != 0 {
		t.Fatalf("noisy cabin gain = %.2f, want 0", g)
	}
	// Overly loud close-mic (-6 dBFS): attenuated by -6 dB.
	if g := p.GainFor(-6, -55, -1); math.Abs(g+6) > 1e-6 {
		t.Fatalf("loud speech gain = %.2f, want -6", g)
	}
}

func TestAdaptiveFrontEndStreamingEngagesGTCRNOnNoisySpeechAndFlushesExactLength(t *testing.T) {
	clean := loadEvalWAV(t, "en-2.wav")
	speech := scaleToRMS(clean, -22)
	lead := DefaultRate
	total := lead + len(speech)
	cabin := scaleToRMS(makeCabinNoise(total, 505), -22) // 0 dB noisy cabin
	buf := make([]float64, total)
	copy(buf, cabin)
	for i, v := range speech {
		buf[lead+i] += v
	}
	pcm := floatsToPCM16(buf)

	fe := NewAdaptiveFrontEnd(DefaultRate, AdaptiveDefaults())
	defer fe.Close()
	chunkBytes := DefaultRate / 5 * 2 // 200 ms chunks
	var streamed []byte
	for off := 0; off < len(pcm); off += chunkBytes {
		streamed = append(streamed, fe.Process(pcm[off:min(off+chunkBytes, len(pcm))])...)
	}
	streamed = append(streamed, fe.Flush()...)
	rep := fe.Report()
	t.Logf("streaming noisy cabin: preFloor=%.1f postFloor=%.1f wet=%.2f trigger=%s gain=%+.1f cap=%s ms=%.1f rtf=%.3f",
		rep.PreFloorDB, rep.FloorDB, rep.DenoiseWetMix, rep.DenoiseTrigger, rep.GainDB, rep.GainCapReason, rep.ProcessMs, rep.RTF)

	if len(streamed) != len(pcm) {
		t.Fatalf("streaming + flush length mismatch: got %d bytes, want %d", len(streamed), len(pcm))
	}
	if !rep.Streaming {
		t.Fatalf("expected Streaming=true in report")
	}
	if rep.DenoiseBypassed || rep.DenoiseWetMix < 0.20 {
		t.Fatalf("expected streaming GTCRN to engage on 0 dB noisy cabin, got bypassed=%v wet=%.2f trigger=%q",
			rep.DenoiseBypassed, rep.DenoiseWetMix, rep.DenoiseTrigger)
	}
	if rep.FloorDB >= rep.PreFloorDB-1.5 {
		t.Fatalf("expected streaming GTCRN to lower ambient floor >= 1.5 dB: pre=%.1f post=%.1f", rep.PreFloorDB, rep.FloorDB)
	}
	if rep.AudioMs <= 0 || rep.ProcessMs <= 0 {
		t.Fatalf("expected positive AudioMs and ProcessMs, got audioMs=%d processMs=%.3f", rep.AudioMs, rep.ProcessMs)
	}
}

func TestAdaptiveFrontEndDoesNotPumpTrailingCompetingTalkerAfterForegroundSpeech(t *testing.T) {
	fgClean := loadEvalWAV(t, "zh-plain-1.wav")
	bgClean := loadEvalWAV(t, "en-2.wav")

	// 0.5 s quiet room lead + ~2.5 s foreground speech at -21 dBFS + 2.5 s trailing competing
	// background talker at -38 dBFS (simulating someone else speaking nearby after the user stops).
	lead := DefaultRate / 2
	fgLen := min(len(fgClean), 2*DefaultRate+DefaultRate/2)
	bgLen := min(len(bgClean), 2*DefaultRate+DefaultRate/2)
	fgScale := dbToGain(-21 - sliceRMSDB(fgClean[:fgLen]))
	bgScale := dbToGain(-38 - sliceRMSDB(bgClean[:bgLen]))

	total := lead + fgLen + bgLen
	buf := make([]float64, total)
	rng := rand.New(rand.NewPCG(707, 13))
	roomScale := dbToGain(-60)
	for i := range buf {
		buf[i] = rng.NormFloat64() * roomScale
	}
	for i := range fgLen {
		buf[lead+i] += fgClean[i] * fgScale
	}
	for i := range bgLen {
		buf[lead+fgLen+i] += bgClean[i] * bgScale
	}
	pcm := floatsToPCM16(buf)

	fe := NewAdaptiveFrontEnd(DefaultRate, AdaptiveDefaults())
	defer fe.Close()
	chunkBytes := DefaultRate / 5 * 2 // 200 ms chunks
	var streamed []byte
	for off := 0; off < len(pcm); off += chunkBytes {
		streamed = append(streamed, fe.Process(pcm[off:min(off+chunkBytes, len(pcm))])...)
	}
	streamed = append(streamed, fe.Flush()...)
	rep := fe.Report()

	outFloats := pcm16ToFloats(streamed)
	inBgDB := sliceRMSDB(buf[lead+fgLen:])
	outBgDB := sliceRMSDB(outFloats[lead+fgLen:])
	t.Logf("competing-talker tail: inBg=%.1f dBFS -> outBg=%.1f dBFS (delta=%+.1f dB) | end gain=%+.1f dB speech=%.1f floor=%.1f",
		inBgDB, outBgDB, outBgDB-inBgDB, rep.GainDB, rep.SpeechDB, rep.FloorDB)

	if rep.GainDB > 2.5 {
		t.Fatalf("expected speechAnchor to prevent trailing competing-talker AGC pump (<= +2.5 dB), got %+.2f dB", rep.GainDB)
	}
	if outBgDB > inBgDB+3.0 {
		t.Fatalf("expected trailing background talker not to be boosted > +3 dB: %.1f -> %.1f dBFS", inBgDB, outBgDB)
	}
}
