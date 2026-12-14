package dsp

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

func TestProcessFileAdaptiveDenoiserBypassesQuietAndWhisper(t *testing.T) {
	// 1 s quiet room floor (-62 dBFS) + 1.5 s quiet whisper (-36 dBFS).
	x := white(sec(2.5), -62, 0x123456789abcdef)
	speech := sine(sec(1.5), 320, -36, 0)
	for i := range speech {
		x[sec(1)+i] += speech[i]
	}
	res := ProcessFile(toPCM(x), rate, Params{}, vad.Params{})
	if !res.Report.DenoiseBypassed {
		t.Fatalf("expected GTCRN bypass on quiet whisper, got wet=%.2f trigger=%q floor=%.1f",
			res.Report.DenoiseWetMix, res.Report.DenoiseTrigger, res.Report.PreFloorDB)
	}
	if res.Report.DenoiseWetMix != 0 {
		t.Fatalf("expected wet=0 on bypass, got %.3f", res.Report.DenoiseWetMix)
	}
	if res.Report.GainDB < 6 {
		t.Fatalf("expected soft AGC to still boost quiet whisper, got gain=%.1f dB", res.Report.GainDB)
	}
}

func TestProcessFileAdaptiveDenoiserEngagesOnHeavyNoiseAndRespectsOffFlag(t *testing.T) {
	// 1 s heavy cabin noise (-24 dBFS) + 1.5 s speech (-18 dBFS) -> noisy floor & low SNR.
	x := white(sec(2.5), -24, 0xfedcba987654321)
	speech := sine(sec(1.5), 360, -18, 0)
	for i := range speech {
		x[sec(1)+i] += speech[i]
	}
	pcm := toPCM(x)

	res := ProcessFile(pcm, rate, Params{}, vad.Params{})
	if res.Report.DenoiseBypassed {
		t.Fatalf("expected GTCRN to engage on -24 dBFS cabin noise, got bypassed (floor=%.1f snr=%.1f)",
			res.Report.PreFloorDB, res.Report.PreSNRDB)
	}
	if res.Report.DenoiseWetMix <= 0 || res.Report.DenoiseWetMix > 0.251 {
		t.Fatalf("expected calibrated wetMix in (0, 0.25], got %.3f", res.Report.DenoiseWetMix)
	}
	if !res.Report.VADSidechain {
		t.Fatalf("expected Split-Bus VAD sidechain on heavy noise")
	}
	if res.Report.NoiseDropDB <= 0 {
		t.Fatalf("expected positive noise floor reduction, got %.2f dB", res.Report.NoiseDropDB)
	}

	off := ProcessFile(pcm, rate, Params{DenoiseOff: true}, vad.Params{})
	if !off.Report.DenoiseBypassed || off.Report.DenoiseWetMix != 0 {
		t.Fatalf("expected DenoiseOff to bypass GTCRN completely, got %+v", off.Report)
	}
}
