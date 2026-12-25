package gtcrn

import (
	"encoding/binary"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"
)

// TestGTCRNParityAgainstONNXRuntime verifies that our pure-Go GTCRN engine
// (with folded FP16 weights) matches onnxruntime on gtcrn_simple.onnx across
// 4 consecutive stateful streaming frames (exercising all conv/tra/inter caches).
func TestGTCRNParityAgainstONNXRuntime(t *testing.T) {
	eng, err := NewEngine()
	if err != nil {
		t.Fatalf("NewEngine: %v", err)
	}
	var inRe, inIm, outRe, outIm [FreqBins]float32
	for step := range 4 {
		for k := range FreqBins {
			inRe[k] = float32(0.25 * math.Sin(float64(step+1)*0.37*float64(k+1)))
			inIm[k] = float32(0.25 * math.Cos(float64(step+1)*0.23*float64(k+1)))
		}
		eng.StepSpectrum(&inRe, &inIm, &outRe, &outIm)
	}

	// Golden reference produced by onnxruntime on gtcrn_simple.onnx (frame 3).
	golden := []struct {
		bin          int
		wantR, wantI float32
	}{
		{0, 0.065019, 0.039652},
		{1, 0.008197, -0.011925},
		{10, -0.003499, -0.005223},
		{64, 0.002372, -0.002203},
		{65, -0.001173, -0.002385},
		{128, 0.001082, 0.001543},
		{200, 0.001302, -0.001089},
		{256, -0.000262, -0.001367},
	}
	const tol = 2e-3 // FP16 weight quantization tolerance
	for _, g := range golden {
		dr := math.Abs(float64(outRe[g.bin] - g.wantR))
		di := math.Abs(float64(outIm[g.bin] - g.wantI))
		if dr > tol || di > tol {
			t.Errorf("bin %d: got (%.6f, %.6f), want (%.6f, %.6f) [diff %.2e, %.2e]",
				g.bin, outRe[g.bin], outIm[g.bin], g.wantR, g.wantI, dr, di)
		}
	}
}

func loadEvalWAV(t *testing.T, name string) []float64 {
	t.Helper()
	path := filepath.Join("..", "..", "..", "testdata", "eval", name)
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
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
				out[i] = float64(int16(binary.LittleEndian.Uint16(data[off+i*2:]))) / 32768.0
			}
			return out
		}
		off += sz + sz%2
	}
	t.Fatalf("no data chunk in %s", path)
	return nil
}

func toPCM16(x []float64) []byte {
	out := make([]byte, len(x)*2)
	for i, v := range x {
		s := math.Round(v * 32768.0)
		s = max(math.MinInt16, min(math.MaxInt16, s))
		binary.LittleEndian.PutUint16(out[i*2:], uint16(int16(s)))
	}
	return out
}

func fromPCM16(pcm []byte) []float64 {
	n := len(pcm) / 2
	out := make([]float64, n)
	for i := range n {
		out[i] = float64(int16(binary.LittleEndian.Uint16(pcm[i*2:]))) / 32768.0
	}
	return out
}

func siSNR(ref, est []float64) float64 {
	n := min(len(ref), len(est))
	var dot, refPow float64
	for i := range n {
		dot += est[i] * ref[i]
		refPow += ref[i] * ref[i]
	}
	if refPow <= 0 {
		return -120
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
	return 10 * math.Log10(sigPow/errPow)
}

func rmsDB(x []float64) float64 {
	var sum float64
	for _, v := range x {
		sum += v * v
	}
	r := math.Sqrt(sum / float64(max(len(x), 1)))
	if r <= 0 {
		return -120
	}
	return max(20*math.Log10(r), -120)
}

func makeCabinNoise(n int, seed uint64) []float64 {
	rng := rand.New(rand.NewPCG(seed, seed^0x5a5a5a5a))
	out := make([]float64, n)
	var lp1, lp2 float64
	for i := range n {
		w := rng.NormFloat64()
		lp1 += 0.07 * (w - lp1)
		lp2 += 0.07 * (lp1 - lp2)
		t := float64(i) / float64(SampleRate)
		engine := 0.55*math.Sin(2*math.Pi*62*t) + 0.35*math.Sin(2*math.Pi*124*t+0.7)
		out[i] = 2.4*lp2 + 0.30*engine + 0.08*w
	}
	return out
}

func TestAdaptiveDenoiserAutoBypassesCleanAndWhisperSpeech(t *testing.T) {
	clean := loadEvalWAV(t, "en-2.wav")
	// Pad with 1.0 s quiet room floor (-62 dBFS) and simulate quiet whisper (-35 dBFS).
	rng := rand.New(rand.NewPCG(99, 1))
	n := SampleRate + len(clean)
	whisper := make([]float64, n)
	room := math.Pow(10, -62.0/20.0)
	for i := range n {
		whisper[i] = rng.NormFloat64() * room
	}
	scale := math.Pow(10, (-35.0-rmsDB(clean))/20.0)
	for i, v := range clean {
		whisper[SampleRate+i] += v * scale
	}

	pcm := toPCM16(whisper)
	out, rep, err := ProcessAdaptivePCM16(pcm, DefaultAdaptiveConfig())
	if err != nil {
		t.Fatalf("ProcessAdaptivePCM16: %v", err)
	}
	if !rep.Bypassed || rep.WetMix != 0 {
		t.Fatalf("expected GTCRN bypass on quiet whisper (floor=%.1f dBFS), got %+v", rep.FloorDB, rep)
	}
	if len(out) != len(pcm) {
		t.Fatalf("len mismatch")
	}
	for i := range pcm {
		if out[i] != pcm[i] {
			t.Fatalf("expected bit-identical bypass at byte %d", i)
		}
	}
}

func TestAdaptiveDenoiserSuppressesCabinNoiseAndProvidesSplitBusVAD(t *testing.T) {
	clean := loadEvalWAV(t, "en-2.wav")
	lead := SampleRate
	total := lead + len(clean)
	noise := makeCabinNoise(total, 202)
	ref := make([]float64, total)
	copy(ref[lead:], clean)

	// Mix at 0 dB SNR.
	cleanRMS := math.Pow(10, rmsDB(clean)/20.0)
	noiseRMS := math.Pow(10, rmsDB(noise)/20.0)
	gain := cleanRMS / noiseRMS
	mixed := make([]float64, total)
	for i := range total {
		mixed[i] = ref[i] + noise[i]*gain
	}
	pcm := toPCM16(mixed)

	asrPCM, vadPCM, rep, err := ProcessSplitPCM16(pcm, DefaultAdaptiveConfig())
	if err != nil {
		t.Fatalf("ProcessSplitPCM16: %v", err)
	}
	if rep.Bypassed || rep.WetMix < 0.20 || !rep.VADSidechain {
		t.Fatalf("expected active adaptive denoise + VAD sidechain in 0 dB cabin, got %+v", rep)
	}

	asrF := fromPCM16(asrPCM)
	vadF := fromPCM16(vadPCM)
	rawSNR := siSNR(ref[lead:], mixed[lead:])
	asrSNR := siSNR(ref[lead:], asrF[lead:])
	vadSNR := siSNR(ref[lead:], vadF[lead:])
	rawLead := rmsDB(mixed[:lead])
	asrLead := rmsDB(asrF[:lead])
	vadLead := rmsDB(vadF[:lead])

	t.Logf("0 dB cabin | raw SI-SNR=%.2f dB (lead=%.1f dBFS) | ASR(w=%.2f) SI-SNR=%.2f dB (lead=%.1f dBFS) | VAD(w=1.0) SI-SNR=%.2f dB (lead=%.1f dBFS)",
		rawSNR, rawLead, rep.WetMix, asrSNR, asrLead, vadSNR, vadLead)

	if asrSNR-rawSNR < 1.0 {
		t.Fatalf("expected ASR wet/dry SI-SNR gain >= +1.0 dB, got %+.2f dB", asrSNR-rawSNR)
	}
	if vadSNR-rawSNR < 6.0 {
		t.Fatalf("expected full GTCRN VAD sidechain SI-SNR gain >= +6.0 dB, got %+.2f dB", vadSNR-rawSNR)
	}
	if vadLead > rawLead-15.0 {
		t.Fatalf("expected >= 15 dB silence suppression on VAD sidechain, got %.1f -> %.1f dBFS", rawLead, vadLead)
	}
}

func BenchmarkGTCRNStepFrame(b *testing.B) {
	eng, err := NewEngine()
	if err != nil {
		b.Fatal(err)
	}
	var inRe, inIm, outRe, outIm [FreqBins]float32
	for k := range FreqBins {
		inRe[k] = float32(0.1 * math.Sin(float64(k)))
		inIm[k] = float32(0.1 * math.Cos(float64(k)))
	}
	b.ResetTimer()
	for range b.N {
		eng.StepSpectrum(&inRe, &inIm, &outRe, &outIm)
	}
}

func TestProcessFloat32NoPerHopAllocations(t *testing.T) {
	eng, err := NewEngine()
	if err != nil {
		t.Fatalf("NewEngine: %v", err)
	}
	// 10 hops = 2560 samples.
	samples := make([]float32, 10*HopSize)
	for i := range samples {
		samples[i] = float32(0.1 * math.Sin(float64(i)*0.05))
	}
	// Prime once so priming isn't counted.
	_ = eng.ProcessFloat32(samples[:HopSize])

	allocs := testing.AllocsPerRun(5, func() {
		out := eng.ProcessFloat32(samples)
		if len(out) != len(samples) {
			t.Fatalf("unexpected output len %d != %d", len(out), len(samples))
		}
	})
	// Expect only the single pre-allocated output slice (1 alloc), not 1 + 10 per-hop allocs.
	if allocs > 2 {
		t.Fatalf("ProcessFloat32 made %.1f allocs for 10 hops, want <= 2 (no per-hop make)", allocs)
	}
}

func TestAdaptiveDenoiserBypassesDenseContinuousCleanSpeech(t *testing.T) {
	// Construct 4 s of audio (200 frames of 20 ms): 85% active speech at -14 dBFS,
	// 15% quiet pauses at -45 dBFS. With p20 floor estimation, p20 lands inside
	// speech (~-14 dBFS) and falsely triggers floor-only denoising even though SNR ~30 dB.
	const total = SampleRate * 4
	const frame = SampleRate * 20 / 1000 // 320 samples (20 ms)
	rng := rand.New(rand.NewPCG(4242, 999))

	dense := make([]float64, total)
	quietAmp := math.Pow(10, -45.0/20.0)
	speechAmp := math.Pow(10, -14.0/20.0) * math.Sqrt2
	pauseFrames := total / frame * 15 / 100 // 30 frames = 15%
	for i := range total {
		frameIdx := i / frame
		dense[i] = rng.NormFloat64() * quietAmp
		if frameIdx >= pauseFrames {
			tt := float64(i) / float64(SampleRate)
			dense[i] += speechAmp * math.Sin(2*math.Pi*440*tt)
		}
	}

	noVPIOClose := AdaptiveConfig{
		BypassFloorDB:       -46.0,
		FullNoiseFloorDB:    -30.0,
		BypassSNRDB:         20.0,
		FullNoiseSNRDB:      10.0,
		MinSNRGateFloorDB:   -52.0,
		MaxWet:              0.60,
		VADSidechainFloorDB: -40.0,
	}
	densePCM := toPCM16(dense)
	for _, tc := range []struct {
		name string
		cfg  AdaptiveConfig
	}{
		{"default", DefaultAdaptiveConfig()},
		{"no_vpio_close", noVPIOClose},
	} {
		_, rep, err := ProcessAdaptivePCM16(densePCM, tc.cfg)
		if err != nil {
			t.Fatalf("%s: ProcessAdaptivePCM16: %v", tc.name, err)
		}
		if !rep.Bypassed || rep.WetMix != 0 {
			t.Errorf("%s: dense continuous clean speech must bypass GTCRN, got %+v", tc.name, rep)
		}
	}

	// Genuine steady -31 dBFS background noise with -11 dBFS speech (p10 ~ -31 dBFS)
	// must still engage GTCRN under both configs.
	noisy := make([]float64, total)
	bgAmp := math.Pow(10, -31.0/20.0)
	loudSpeechAmp := math.Pow(10, -11.0/20.0) * math.Sqrt2
	for i := range total {
		noisy[i] = rng.NormFloat64() * bgAmp
		if i/frame >= total/frame*35/100 {
			tt := float64(i) / float64(SampleRate)
			noisy[i] += loudSpeechAmp * math.Sin(2*math.Pi*440*tt)
		}
	}
	noisyPCM := toPCM16(noisy)
	for _, tc := range []struct {
		name string
		cfg  AdaptiveConfig
	}{
		{"default", DefaultAdaptiveConfig()},
		{"no_vpio_close", noVPIOClose},
	} {
		_, rep, err := ProcessAdaptivePCM16(noisyPCM, tc.cfg)
		if err != nil {
			t.Fatalf("%s noisy: ProcessAdaptivePCM16: %v", tc.name, err)
		}
		if rep.Bypassed || rep.WetMix < 0.15 {
			t.Errorf("%s: steady -31 dBFS noise must engage GTCRN wet >= 0.15, got %+v", tc.name, rep)
		}
	}
}
