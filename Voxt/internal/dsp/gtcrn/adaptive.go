package gtcrn

import (
	"encoding/binary"
	"math"
	"slices"
)

// AdaptiveConfig controls SNR-gated Observation Addition (wet/dry blending)
// on top of GTCRN:
//   - Quiet / high-SNR environments (FloorDB <= BypassFloorDB AND SNR >= BypassSNRDB):
//     wet = 0.0 (GTCRN is completely skipped — zero CPU, 100% whisper-safe).
//   - Noisy OR noisy-whisper environments (loud FloorDB OR low SNR relative to
//     quiet speech): wet ramps smoothly up to MaxWet, blending
//     y = (1 - wet)*raw + wet*gtcrn(raw) to suppress background noise without
//     introducing full-suppression ASR artifacts.
type AdaptiveConfig struct {
	// BypassFloorDB: absolute noise floor below which floor-only gating is 0 (default -45 dBFS).
	BypassFloorDB float64
	// FullNoiseFloorDB: absolute noise floor where floor gating reaches MaxWet (default -25 dBFS).
	FullNoiseFloorDB float64
	// BypassSNRDB: estimated SNR (P90 - P10) at or above which SNR gating is 0 (default 18 dB).
	BypassSNRDB float64
	// FullNoiseSNRDB: estimated SNR at or below which SNR gating reaches MaxWet (default 4 dB).
	// Catches quiet/whispered speech inside noisy backgrounds (e.g. -35 dBFS voice in -38 dBFS office/cabin).
	FullNoiseSNRDB float64
	// MinSNRGateFloorDB: minimum noise floor for SNR gating so near-silent rooms never trigger (default -58 dBFS).
	MinSNRGateFloorDB float64
	// MaxWet: upper bound on neural wet mix for ASR audio (default 0.50).
	MaxWet float64
	// VADSidechainFloorDB: noise floor above which Split-Bus VAD receives
	// full wet=1.0 denoised audio (default -42 dBFS).
	VADSidechainFloorDB float64
}

func DefaultAdaptiveConfig() AdaptiveConfig {
	return AdaptiveConfig{
		BypassFloorDB:       -43.0,
		FullNoiseFloorDB:    -29.0,
		BypassSNRDB:         15.0,
		FullNoiseSNRDB:      9.5,
		MinSNRGateFloorDB:   -47.0,
		MaxWet:              0.25,
		VADSidechainFloorDB: -42.0,
	}
}

func (c AdaptiveConfig) Resolved() AdaptiveConfig {
	d := DefaultAdaptiveConfig()
	if !(c.BypassFloorDB < 0 && c.BypassFloorDB >= -120) {
		c.BypassFloorDB = d.BypassFloorDB
	}
	if !(c.FullNoiseFloorDB < 0 && c.FullNoiseFloorDB >= -120) || c.FullNoiseFloorDB <= c.BypassFloorDB {
		c.FullNoiseFloorDB = max(c.BypassFloorDB+20, d.FullNoiseFloorDB)
		if c.FullNoiseFloorDB >= 0 {
			c.FullNoiseFloorDB = -10
		}
	}
	if !(c.BypassSNRDB > 0 && c.BypassSNRDB <= 60) {
		c.BypassSNRDB = d.BypassSNRDB
	}
	if !(c.FullNoiseSNRDB > 0 && c.FullNoiseSNRDB < c.BypassSNRDB) {
		c.FullNoiseSNRDB = min(d.FullNoiseSNRDB, c.BypassSNRDB-4)
	}
	if !(c.MinSNRGateFloorDB < 0 && c.MinSNRGateFloorDB >= -120) {
		c.MinSNRGateFloorDB = d.MinSNRGateFloorDB
	}
	if !(c.MaxWet > 0 && c.MaxWet <= 1.0) {
		c.MaxWet = d.MaxWet
	}
	if !(c.VADSidechainFloorDB < 0 && c.VADSidechainFloorDB >= -120) {
		c.VADSidechainFloorDB = d.VADSidechainFloorDB
	}
	return c
}

// WetForFloor returns the floor-based Observation Addition wet blend factor in [0, MaxWet].
func (c AdaptiveConfig) WetForFloor(floorDB float64) float64 {
	c = c.Resolved()
	if math.IsNaN(floorDB) || floorDB <= c.BypassFloorDB {
		return 0
	}
	if floorDB >= c.FullNoiseFloorDB {
		return c.MaxWet
	}
	t := (floorDB - c.BypassFloorDB) / (c.FullNoiseFloorDB - c.BypassFloorDB)
	return c.MaxWet * t
}

// WetForSignal combines absolute-floor gating with relative-SNR gating so that
// BOTH loud noisy cabins AND quiet/whispered speech in moderate-to-heavy
// background noise receive automatic GTCRN denoising, while clean speech and
// quiet-room whispers bypass GTCRN completely.
func (c AdaptiveConfig) WetForSignal(floorDB, snrDB float64) float64 {
	wet, _ := c.WetAndTrigger(floorDB, snrDB)
	return wet
}

// WetAndTrigger computes the Observation Addition wet blend factor in [0, MaxWet]
// along with a diagnostic trigger tag ("bypass", "floor", "snr", or "floor+snr").
func (c AdaptiveConfig) WetAndTrigger(floorDB, snrDB float64) (float64, string) {
	c = c.Resolved()
	wetFloor := c.WetForFloor(floorDB)
	// High-SNR protection: dense continuous clean speech (SNR >= 24 dB) should
	// never trigger floor-only denoise unless ambient floor is genuinely loud
	// (>= -33 dBFS).
	if !math.IsNaN(snrDB) && !math.IsNaN(floorDB) && snrDB > 20.0 && floorDB < -33.0 {
		scale := max(0.0, (24.0-snrDB)/4.0)
		wetFloor *= scale
	}
	var wetSNR float64
	// Use a wider SNR trigger window only when ambient floor is already elevated
	// (> BypassFloorDB, e.g. noisy office/cafe); in quiet indoor rooms (<= BypassFloorDB,
	// like real iPhone -44 dBFS floor / 14 dB SNR), require genuinely low SNR (< BypassSNRDB).
	snrCeiling := c.BypassSNRDB
	if floorDB > c.BypassFloorDB {
		snrCeiling = max(snrCeiling, 16.5)
	}
	if !math.IsNaN(floorDB) && !math.IsNaN(snrDB) && floorDB > c.MinSNRGateFloorDB && snrDB < snrCeiling {
		if snrDB <= c.FullNoiseSNRDB {
			wetSNR = c.MaxWet
		} else {
			t := (snrCeiling - snrDB) / (snrCeiling - c.FullNoiseSNRDB)
			wetSNR = c.MaxWet * t
		}
	}
	wet := max(wetFloor, wetSNR)
	switch {
	case wetFloor > 0 && wetSNR > 0:
		return wet, "floor+snr"
	case wetFloor > 0:
		return wet, "floor"
	case wetSNR > 0:
		return wet, "snr"
	default:
		return 0, "bypass"
	}
}

// AdaptiveReport records what the adaptive GTCRN stage decided and applied.
type AdaptiveReport struct {
	FloorDB      float64 `json:"floorDB"`
	SNRDB        float64 `json:"snrDB"`
	WetMix       float64 `json:"wetMix"`
	Bypassed     bool    `json:"bypassed"`
	Trigger      string  `json:"trigger,omitempty"`
	VADSidechain bool    `json:"vadSidechain"`
}

// EstimateFloorDB computes the 10th-percentile 20 ms frame RMS (dBFS) over
// 16 kHz mono PCM16 audio.
func EstimateFloorDB(pcm []byte) float64 {
	floor, _, _ := EstimateFloorAndSNRDB(pcm)
	return floor
}

// EstimateFloorAndSNRDB computes the 10th-percentile ambient noise floor,
// 90th-percentile active-speech proxy, and estimated SNR (P90 - P10, dB) over
// 20 ms frames of 16 kHz mono PCM16 audio.
func EstimateFloorAndSNRDB(pcm []byte) (floorDB, p90DB, snrDB float64) {
	const frameSamples = SampleRate * 20 / 1000 // 320 samples
	const fb = frameSamples * 2
	nFrames := len(pcm) / fb
	if nFrames == 0 {
		if len(pcm) < 2 {
			return -120, -120, 0
		}
		v := frameRMSDB(pcm)
		return v, v, 0
	}
	levels := make([]float64, 0, nFrames)
	for off := 0; off+fb <= len(pcm); off += fb {
		levels = append(levels, frameRMSDB(pcm[off:off+fb]))
	}
	slices.Sort(levels)
	p10 := levels[max(0, min(int(math.Round(float64(len(levels)-1)*0.10)), len(levels)-1))]
	p85 := levels[max(0, min(int(math.Round(float64(len(levels)-1)*0.85)), len(levels)-1))]
	return p10, p85, max(0, p85-p10)
}

func frameRMSDB(frame []byte) float64 {
	n := len(frame) / 2
	if n == 0 {
		return -120
	}
	var sum float64
	for i := range n {
		v := float64(int16(binary.LittleEndian.Uint16(frame[i*2:]))) / 32768.0
		sum += v * v
	}
	rms := math.Sqrt(sum / float64(n))
	if rms <= 0 {
		return -120
	}
	return max(20*math.Log10(rms), -120)
}

// ProcessAdaptivePCM16 applies SNR-gated Observation Addition over high-pass-
// filtered 16 kHz mono PCM16 audio. When FloorDB <= BypassFloorDB, it returns
// a copy of pcm without running GTCRN at all.
func ProcessAdaptivePCM16(pcm []byte, cfg AdaptiveConfig) ([]byte, AdaptiveReport, error) {
	asrPCM, _, rep, err := ProcessSplitPCM16(pcm, cfg)
	return asrPCM, rep, err
}

// ProcessSplitPCM16 runs the Split-Bus architecture:
//   - asrPCM: Observation Addition wet/dry blend (y = (1 - w)*pcm + w*gtcrn(pcm))
//     for ASR so recognition avoids full-suppression spectral artifacts.
//   - vadPCM: full w=1.0 GTCRN output when FloorDB > VADSidechainFloorDB so
//     continuous-mode VAD cleanly separates speech from heavy cabin/cafe noise.
//
// In quiet/whisper environments (FloorDB <= BypassFloorDB), GTCRN is skipped
// completely and both buses return untouched copies of pcm.
func ProcessSplitPCM16(pcm []byte, cfg AdaptiveConfig) (asrPCM, vadPCM []byte, rep AdaptiveReport, err error) {
	cfg = cfg.Resolved()
	floorDB, p90DB, snrDB := EstimateFloorAndSNRDB(pcm)
	// Pure silence / very quiet noise with no speech should not trigger SNR gating.
	effectiveSNR := snrDB
	if p90DB <= -55 {
		effectiveSNR = cfg.BypassSNRDB
	}
	wet, trigger := cfg.WetAndTrigger(floorDB, effectiveSNR)
	useVADSidechain := floorDB > cfg.VADSidechainFloorDB || wet >= 0.05
	rep = AdaptiveReport{
		FloorDB:      floorDB,
		SNRDB:        snrDB,
		WetMix:       wet,
		Bypassed:     wet == 0 && !useVADSidechain,
		Trigger:      trigger,
		VADSidechain: useVADSidechain,
	}
	if rep.Bypassed {
		cp := append([]byte(nil), pcm[:len(pcm)/2*2]...)
		return cp, cp, rep, nil
	}

	fullEnh, err := DenoisePCM16(pcm)
	if err != nil {
		return nil, nil, rep, err
	}
	if wet >= 0.999 {
		return fullEnh, fullEnh, rep, nil
	}

	n := min(len(pcm), len(fullEnh)) / 2
	asrOut := make([]byte, n*2)
	dry := 1.0 - wet
	for i := range n {
		x := float64(int16(binary.LittleEndian.Uint16(pcm[i*2:])))
		e := float64(int16(binary.LittleEndian.Uint16(fullEnh[i*2:])))
		v := math.Round(dry*x + wet*e)
		if v > math.MaxInt16 {
			v = math.MaxInt16
		} else if v < math.MinInt16 {
			v = math.MinInt16
		}
		binary.LittleEndian.PutUint16(asrOut[i*2:], uint16(int16(v)))
	}
	if useVADSidechain {
		return asrOut, fullEnh, rep, nil
	}
	return asrOut, asrOut, rep, nil
}
