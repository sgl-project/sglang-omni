package dsp

import (
	"encoding/binary"
	"math"
	"slices"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/dsp/gtcrn"
)

// AdaptiveParams configures the noise-floor-adaptive audio front-end shared by
// macOS and iOS: an always-on 4th-order high-pass filter, a sliding percentile
// noise-floor estimator, noise-floor-gated upward gain for quiet/whispered
// speech, and a peak limiter.
type AdaptiveParams struct {
	// HighPassHz is the 4th-order Butterworth high-pass corner (default 95 Hz):
	// cuts 50–250 Hz engine/traffic rumble and close-mic breath plosives while
	// leaving >300 Hz whisper formants untouched.
	HighPassHz float64
	// TargetDB is the speech RMS target for quiet/whispered voices (default -20 dBFS).
	TargetDB float64
	// MaxGainDB is the maximum upward boost in quiet rooms (default 18 dB).
	MaxGainDB float64
	// QuietFloorDB is the ambient noise floor below which full MaxGainDB is
	// allowed (default -45 dBFS).
	QuietFloorDB float64
	// NoisyFloorDB is the ambient noise floor at or above which upward gain
	// tapers to 0 dB so cabin/street rumble is never pumped (default -36 dBFS).
	NoisyFloorDB float64
	// LoudDB and MaxCutDB gently attenuate overly loud close-mic speech (-12, 6).
	LoudDB   float64
	MaxCutDB float64
	// CeilingDB is the peak limiter ceiling (default -3 dBFS) and LimitDB is the
	// peak headroom margin (default 6 dB).
	CeilingDB float64
	LimitDB   float64
	// FloorWindowMS is the sliding window for the 10th-percentile noise-floor
	// estimate (default 1500 ms).
	FloorWindowMS int
	// RiseMS, FallMS, ReleaseMS control streaming gain smoothing and limiter release.
	RiseMS, FallMS, ReleaseMS int
	// DenoiseOff disables the embedded neural denoiser (for A/B ablation tests;
	// default false = automatic SNR-gated denoising).
	DenoiseOff bool
	// DenoiseMaxWet caps the Observation Addition neural wet mix for ASR audio
	// in noisy environments (default 0.50).
	DenoiseMaxWet float64
	// DenoiseBypassFloorDB is the ambient floor at or below which neural
	// denoising is skipped completely (default -45 dBFS, whisper-safe).
	DenoiseBypassFloorDB float64
	// DenoiseFullFloorDB is the ambient floor at or above which neural wet mix
	// reaches DenoiseMaxWet (default -25 dBFS).
	DenoiseFullFloorDB float64
	// DenoiseBypassSNRDB, DenoiseFullSNRDB, and DenoiseMinSNRGateFloorDB
	// optionally override the relative-SNR gate thresholds (zero = gtcrn default).
	DenoiseBypassSNRDB       float64
	DenoiseFullSNRDB         float64
	DenoiseMinSNRGateFloorDB float64
}

// Route-aware DSP profile names shared across Go Core and iOS.
const (
	ProfileDefault        = "default"
	ProfileNoVPIOClose    = "no_vpio_close"
	ProfileAmbientMeeting = "ambient_meeting"
)

// AdaptiveParamsForProfile returns tuned DSP parameters for a specific capture
// route/intent without altering the default built-in-mic + VPIO baseline.
func AdaptiveParamsForProfile(profile string) AdaptiveParams {
	p := AdaptiveDefaults()
	switch profile {
	case ProfileNoVPIOClose:
		// Bluetooth HFP (e.g. AirPods Pro) or wired close mic without host VPIO:
		// strip heavy <140 Hz bass boom, widen SNR gating to catch non-stationary
		// music/chatter with short gaps, and raise max wet to the Apple Speech
		// verified sweet spot (0.60) while keeping quiet whispers 100% bypassed.
		p.HighPassHz = 140
		p.DenoiseMaxWet = 0.60
		p.DenoiseBypassFloorDB = -46.0
		p.DenoiseFullFloorDB = -30.0
		p.DenoiseBypassSNRDB = 22.0
		p.DenoiseFullSNRDB = 12.0
		p.DenoiseMinSNRGateFloorDB = -52.0
	case ProfileAmbientMeeting:
		// Far-field multi-speaker meeting capture: gentle 110 Hz rumble cut and
		// moderate GTCRN cap so distant voices are never over-suppressed.
		p.HighPassHz = 110
		p.DenoiseMaxWet = 0.45
		p.DenoiseBypassFloorDB = -41.0
		p.DenoiseFullFloorDB = -25.0
	}
	return p
}

// AdaptiveDefaults returns tuned defaults for both everyday noisy environments
// and quiet/whispered mobile speech without requiring any manual user switch.
func AdaptiveDefaults() AdaptiveParams {
	g := gtcrn.DefaultAdaptiveConfig()
	return AdaptiveParams{
		HighPassHz:           95,
		TargetDB:             -20,
		MaxGainDB:            18,
		QuietFloorDB:         -45,
		NoisyFloorDB:         -36,
		LoudDB:               -12,
		MaxCutDB:             6,
		CeilingDB:            -3,
		LimitDB:              6,
		FloorWindowMS:        1500,
		RiseMS:               250,
		FallMS:               80,
		ReleaseMS:            50,
		DenoiseMaxWet:        g.MaxWet,
		DenoiseBypassFloorDB: g.BypassFloorDB,
		DenoiseFullFloorDB:   g.FullNoiseFloorDB,
	}
}

// Resolved fills zero or out-of-range fields with AdaptiveDefaults().
func (p AdaptiveParams) Resolved() AdaptiveParams {
	d := AdaptiveDefaults()
	pos := func(v *float64, def, hi float64) {
		if !(*v > 0) || *v > hi {
			*v = def
		}
	}
	neg := func(v *float64, def float64) {
		if !(*v < 0) || *v < minDB {
			*v = def
		}
	}
	ms := func(v *int, def int) {
		if *v <= 0 {
			*v = def
		}
	}
	pos(&p.HighPassHz, d.HighPassHz, 1000)
	neg(&p.TargetDB, d.TargetDB)
	pos(&p.MaxGainDB, d.MaxGainDB, 30)
	neg(&p.QuietFloorDB, d.QuietFloorDB)
	neg(&p.NoisyFloorDB, d.NoisyFloorDB)
	if p.NoisyFloorDB <= p.QuietFloorDB {
		p.NoisyFloorDB = p.QuietFloorDB + 9
	}
	neg(&p.LoudDB, d.LoudDB)
	p.LoudDB = max(p.LoudDB, p.TargetDB)
	pos(&p.MaxCutDB, d.MaxCutDB, 24)
	neg(&p.CeilingDB, d.CeilingDB)
	pos(&p.LimitDB, d.LimitDB, 24)
	ms(&p.FloorWindowMS, d.FloorWindowMS)
	ms(&p.RiseMS, d.RiseMS)
	ms(&p.FallMS, d.FallMS)
	ms(&p.ReleaseMS, d.ReleaseMS)
	pos(&p.DenoiseMaxWet, d.DenoiseMaxWet, 1.0)
	neg(&p.DenoiseBypassFloorDB, d.DenoiseBypassFloorDB)
	neg(&p.DenoiseFullFloorDB, d.DenoiseFullFloorDB)
	if p.DenoiseFullFloorDB <= p.DenoiseBypassFloorDB {
		p.DenoiseFullFloorDB = min(p.DenoiseBypassFloorDB+20, -10)
	}
	gd := gtcrn.DefaultAdaptiveConfig()
	if !(p.DenoiseBypassSNRDB > 0 && p.DenoiseBypassSNRDB <= 60) {
		p.DenoiseBypassSNRDB = gd.BypassSNRDB
	}
	if !(p.DenoiseFullSNRDB > 0 && p.DenoiseFullSNRDB < p.DenoiseBypassSNRDB) {
		p.DenoiseFullSNRDB = gd.FullNoiseSNRDB
	}
	if !(p.DenoiseMinSNRGateFloorDB < 0 && p.DenoiseMinSNRGateFloorDB >= minDB) {
		p.DenoiseMinSNRGateFloorDB = gd.MinSNRGateFloorDB
	}
	return p
}

// MaxUpGainForFloor computes the maximum allowed upward boost (dB) for an
// estimated ambient noise floor: full MaxGainDB below QuietFloorDB, tapering
// smoothly to 0 dB at NoisyFloorDB so noisy backgrounds are never pumped.
func (p AdaptiveParams) MaxUpGainForFloor(floorDB float64) float64 {
	if math.IsNaN(floorDB) || floorDB >= p.NoisyFloorDB {
		return 0
	}
	if floorDB <= p.QuietFloorDB {
		return p.MaxGainDB
	}
	t := (p.NoisyFloorDB - floorDB) / (p.NoisyFloorDB - p.QuietFloorDB)
	return p.MaxGainDB * t
}

// GainFor returns the desired gain (dB) given estimated speech RMS, ambient
// noise floor, and 99th-percentile speech peak (all dBFS).
func (p AdaptiveParams) GainFor(speechDB, floorDB, peakDB float64) float64 {
	if speechDB <= minDB || math.IsNaN(speechDB) {
		return 0
	}
	var g float64
	switch {
	case speechDB < p.TargetDB:
		maxUp := p.MaxUpGainForFloor(floorDB)
		headroom := p.CeilingDB + p.LimitDB - peakDB
		g = min(p.TargetDB-speechDB, maxUp, headroom)
		g = max(g, 0)
	case speechDB > p.LoudDB:
		g = max(p.LoudDB-speechDB, -p.MaxCutDB)
	}
	if math.Abs(g) < minGainDB {
		return 0
	}
	return g
}

// AdaptiveReport summarizes what AdaptiveFrontEnd measured and applied.
type AdaptiveReport struct {
	HighPassHz        float64 `json:"highPassHz"`
	PreFloorDB        float64 `json:"preFloorDB"`
	PreSpeechDB       float64 `json:"preSpeechDB"`
	PreSNRDB          float64 `json:"preSNRDB"`
	FloorDB           float64 `json:"floorDB"`
	SpeechDB          float64 `json:"speechDB"`
	PostSNRDB         float64 `json:"postSNRDB"`
	PeakDB            float64 `json:"peakDB"`
	GainDB            float64 `json:"gainDB"`
	MaxUpGainDB       float64 `json:"maxUpGainDB"`
	GainCapReason     string  `json:"gainCapReason,omitempty"`
	Limited           int     `json:"limited"`
	Clipped           int     `json:"clipped"`
	DenoiseWetMix     float64 `json:"denoiseWetMix"`
	DenoiseBypassed   bool    `json:"denoiseBypassed"`
	DenoiseTrigger    string  `json:"denoiseTrigger,omitempty"`
	VADSidechain      bool    `json:"vadSidechain"`
	VADSuppressed     bool    `json:"vadSuppressed,omitempty"`
	ProcessMs         float64 `json:"processMs,omitempty"`
	AudioMs           int     `json:"audioMs,omitempty"`
	RTF               float64 `json:"rtf,omitempty"`
	ActiveSpeechRatio float64 `json:"activeSpeechRatio,omitempty"`
	Streaming         bool    `json:"streaming,omitempty"`
}

const (
	adaptiveFrameMS     = 20
	adaptiveFloorPct    = 0.10
	adaptiveSpeechPct   = 0.90
	adaptiveMinSpeechDB = -58.0
	adaptiveFloorMargin = 6.0
	adaptiveMinFrames   = 5 // >= 100 ms above floor so brief transients/clicks are not speech
)

func frameStatsPCM16(frame []byte) (rmsDB, peak float64) {
	n := len(frame) / 2
	if n == 0 {
		return minDB, minDB
	}
	var sumSq, maxAbs float64
	for i := range n {
		v := float64(int16(binary.LittleEndian.Uint16(frame[i*2:]))) / fullScale
		sumSq += v * v
		if a := math.Abs(v); a > maxAbs {
			maxAbs = a
		}
	}
	rms := math.Sqrt(sumSq / float64(n))
	if rms <= 0 {
		rmsDB = minDB
	} else {
		rmsDB = max(20*math.Log10(rms), minDB)
	}
	if maxAbs <= 0 {
		peak = minDB
	} else {
		peak = max(20*math.Log10(maxAbs), minDB)
	}
	return rmsDB, peak
}

func percentileSorted(sorted []float64, pct float64) float64 {
	if len(sorted) == 0 {
		return minDB
	}
	idx := int(math.Round(float64(len(sorted)-1) * pct))
	idx = max(0, min(idx, len(sorted)-1))
	return sorted[idx]
}

func estimateSpeechAndFloorWithRatio(hpPCM []byte, rate int) (floorDB, speechDB, peakDBVal, activeRatio float64) {
	frameSamples := max(rate*adaptiveFrameMS/1000, 1)
	fb := frameSamples * 2
	nFrames := len(hpPCM) / fb
	if nFrames == 0 {
		if len(hpPCM) < 2 {
			return minDB, minDB, minDB, 0
		}
		rms, pk := frameStatsPCM16(hpPCM)
		if rms <= adaptiveMinSpeechDB {
			return rms, minDB, minDB, 0
		}
		return rms, rms, pk, 1
	}

	levels := make([]float64, 0, nFrames)
	peaks := make([]float64, 0, nFrames)
	// Skip the initial 100 ms (5 frames) HPF settling transient on clips >= 400 ms
	// so pure low-frequency rumble cannot spoof a speech onset.
	startOff := 0
	if nFrames >= 20 {
		startOff = 5 * fb
	}
	for off := startOff; off+fb <= len(hpPCM); off += fb {
		rms, pk := frameStatsPCM16(hpPCM[off : off+fb])
		levels = append(levels, rms)
		peaks = append(peaks, pk)
	}

	sortedLevels := slices.Clone(levels)
	slices.Sort(sortedLevels)
	floorDB = percentileSorted(sortedLevels, adaptiveFloorPct)

	// Frames clearly above the floor count as speech; requiring +6 dB margin
	// and >= 100 ms active frames avoids boosting stationary fan/vacuum noise
	// while still rescuing quiet whispers (-44..-20 dBFS) and noisy whispers.
	thresh := max(floorDB+adaptiveFloorMargin, adaptiveMinSpeechDB)
	var speechPow float64
	var speechPeaks []float64
	for i, lv := range levels {
		if lv >= thresh {
			speechPow += math.Pow(10, lv/10)
			speechPeaks = append(speechPeaks, peaks[i])
		}
	}

	if len(levels) > 0 {
		activeRatio = float64(len(speechPeaks)) / float64(len(levels))
	}
	if len(speechPeaks) < adaptiveMinFrames {
		return floorDB, minDB, minDB, activeRatio
	}
	slices.Sort(speechPeaks)
	speechDB = powerDB(speechPow / float64(len(speechPeaks)))
	peakDBVal = percentileSorted(speechPeaks, speechPercentile)
	return floorDB, speechDB, peakDBVal, activeRatio
}

// estimateSpeechAndFloor analyzes 20 ms frames of HPF-filtered PCM16 and
// returns the ambient floor (10th percentile), active speech RMS, and 99th-
// percentile peak. Works reliably for both loud noisy cabins and very quiet
// whispered speech (-38..-22 dBFS).
func estimateSpeechAndFloor(hpPCM []byte, rate int) (floorDB, speechDB, peakDBVal float64) {
	floorDB, speechDB, peakDBVal, _ = estimateSpeechAndFloorWithRatio(hpPCM, rate)
	return floorDB, speechDB, peakDBVal
}

// ProcessAdaptiveFile applies the full noise-floor-adaptive front-end (95 Hz
// HPF -> automatic SNR-gated GTCRN Observation Addition -> quiet/whisper soft
// AGC -> peak limiter) to a whole PCM16 mono recording without mutating pcm.
func ProcessAdaptiveFile(pcm []byte, rate int, p AdaptiveParams) ([]byte, AdaptiveReport) {
	asrPCM, _, rep := ProcessAdaptiveSplitFile(pcm, rate, p)
	return asrPCM, rep
}

// ProcessAdaptiveSplitFile runs the shared adaptive front-end and returns both
// the ASR bus (Observation Addition wet/dry blend) and the VAD sidechain bus
// (full w=1.0 GTCRN when noisy, or the leveled signal when quiet/whispered).
func ProcessAdaptiveSplitFile(pcm []byte, rate int, p AdaptiveParams) (asrPCM, vadPCM []byte, rep AdaptiveReport) {
	started := time.Now()
	if rate <= 0 {
		rate = DefaultRate
	}
	p = p.Resolved()
	hp := NewHighPass(rate, p.HighPassHz)
	filtered := hp.Process(pcm)

	preFloorDB, preSpeechDB, prePkDB, activeRatio := estimateSpeechAndFloorWithRatio(filtered, rate)
	_, _, preSNRDB := gtcrn.EstimateFloorAndSNRDB(filtered)

	work := filtered
	vadBus := filtered
	denoiseBypassed := true
	denoiseWet := 0.0
	denoiseTrigger := "bypass"
	vadSidechain := false
	if p.DenoiseOff {
		denoiseTrigger = "disabled"
	} else if rate == gtcrn.SampleRate {
		cfg := gtcrn.AdaptiveConfig{
			BypassFloorDB:     p.DenoiseBypassFloorDB,
			FullNoiseFloorDB:  p.DenoiseFullFloorDB,
			BypassSNRDB:       p.DenoiseBypassSNRDB,
			FullNoiseSNRDB:    p.DenoiseFullSNRDB,
			MinSNRGateFloorDB: p.DenoiseMinSNRGateFloorDB,
			MaxWet:            p.DenoiseMaxWet,
		}
		if aOut, vOut, drep, err := gtcrn.ProcessSplitPCM16(filtered, cfg); err == nil {
			work = aOut
			vadBus = vOut
			denoiseWet = drep.WetMix
			denoiseBypassed = drep.Bypassed
			denoiseTrigger = drep.Trigger
			vadSidechain = drep.VADSidechain
		}
	}

	var postFloorDB, speechDB, pkDB float64
	if denoiseBypassed {
		postFloorDB, speechDB, pkDB = preFloorDB, preSpeechDB, prePkDB
	} else {
		var postActiveRatio float64
		postFloorDB, speechDB, pkDB, postActiveRatio = estimateSpeechAndFloorWithRatio(work, rate)
		if postActiveRatio > activeRatio {
			activeRatio = postActiveRatio
		}
	}
	vadSuppressed := false
	// When GTCRN ran on a noisy signal, cross-check the full w=1.0 VAD sidechain:
	// if the denoised speech bus contains no real speech (< -52 dBFS), treat the
	// clip as pure noise and apply 0 dB gain (never pump denoised cabin/fan noise).
	if !denoiseBypassed && vadSidechain {
		_, vadSpeechDB, _ := estimateSpeechAndFloor(vadBus, rate)
		if vadSpeechDB <= -52.0 {
			speechDB = minDB
			vadSuppressed = true
		}
	}
	// When GTCRN was active (including quiet/whispered speech in a noisy
	// background), gate upward AGC using the POST-denoise floor AND cap gain so
	// residual background noise never rises above NoisyFloorDB (-36 dBFS).
	// That rescues whispers in noisy cabins/offices after denoising while still
	// preventing noise pumping in loud cabins.
	gateFloorDB := postFloorDB
	if denoiseBypassed {
		gateFloorDB = max(preFloorDB, postFloorDB)
	}
	floorMaxUp := p.MaxUpGainForFloor(gateFloorDB)
	maxUp := floorMaxUp
	residualCapped := false
	if !denoiseBypassed {
		// Residual noise ceiling: never lift denoised floor above NoisyFloorDB - 2 dB (-38 dBFS).
		resCap := max(0, (p.NoisyFloorDB-2.0)-postFloorDB)
		if resCap < maxUp {
			maxUp = resCap
			residualCapped = true
		}
	}
	gainDB := p.GainFor(speechDB, gateFloorDB, pkDB)
	gainCapReason := "none"
	switch {
	case speechDB <= minDB || math.IsNaN(speechDB):
		gainCapReason = "noSpeech"
	case speechDB > p.LoudDB:
		gainCapReason = "loudCut"
	case speechDB < p.TargetDB:
		wanted := p.TargetDB - speechDB
		headroom := p.CeilingDB + p.LimitDB - pkDB
		if gainDB > maxUp {
			gainDB = maxUp
			if math.Abs(gainDB) < minGainDB {
				gainDB = 0
			}
			if residualCapped {
				gainCapReason = "residualNoiseCap"
			} else {
				gainCapReason = "floorCap"
			}
		} else if headroom < wanted && headroom <= floorMaxUp {
			gainCapReason = "headroom"
		} else if floorMaxUp < wanted {
			if residualCapped && maxUp <= floorMaxUp {
				gainCapReason = "residualNoiseCap"
			} else {
				gainCapReason = "floorCap"
			}
		}
	}

	g := dbToGain(gainDB)
	lim := newLimiter(rate, p.CeilingDB, p.ReleaseMS)
	n := len(work) / 2
	out := make([]byte, n*2)
	for i := range n {
		put(out, i, lim.do(sample(work, i)*g))
	}
	postSNRDB := preSNRDB
	if !denoiseBypassed || gainDB != 0 || lim.n > 0 {
		_, _, postSNRDB = gtcrn.EstimateFloorAndSNRDB(out)
	}
	audioMs := 0
	if rate > 0 {
		audioMs = n * 1000 / rate
	}
	processMs := float64(time.Since(started).Microseconds()) / 1000.0
	rtf := 0.0
	if audioMs > 0 {
		rtf = processMs / float64(audioMs)
	}

	rep = AdaptiveReport{
		HighPassHz:        p.HighPassHz,
		PreFloorDB:        preFloorDB,
		PreSpeechDB:       preSpeechDB,
		PreSNRDB:          preSNRDB,
		FloorDB:           postFloorDB,
		SpeechDB:          speechDB,
		PostSNRDB:         postSNRDB,
		PeakDB:            pkDB,
		GainDB:            gainDB,
		MaxUpGainDB:       maxUp,
		GainCapReason:     gainCapReason,
		Limited:           lim.n,
		Clipped:           hp.Clipped,
		DenoiseWetMix:     denoiseWet,
		DenoiseBypassed:   denoiseBypassed,
		DenoiseTrigger:    denoiseTrigger,
		VADSidechain:      vadSidechain,
		VADSuppressed:     vadSuppressed,
		ProcessMs:         processMs,
		AudioMs:           audioMs,
		RTF:               rtf,
		ActiveSpeechRatio: activeRatio,
	}
	if !vadSidechain {
		vadBus = out
	}
	return out, vadBus, rep
}
