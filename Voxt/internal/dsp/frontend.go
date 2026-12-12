package dsp

import (
	"encoding/binary"
	"math"
	"slices"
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
}

// AdaptiveDefaults returns tuned defaults for both everyday noisy environments
// and quiet/whispered mobile speech without requiring any manual user switch.
func AdaptiveDefaults() AdaptiveParams {
	return AdaptiveParams{
		HighPassHz:    95,
		TargetDB:      -20,
		MaxGainDB:     18,
		QuietFloorDB:  -45,
		NoisyFloorDB:  -36,
		LoudDB:        -12,
		MaxCutDB:      6,
		CeilingDB:     -3,
		LimitDB:       6,
		FloorWindowMS: 1500,
		RiseMS:        250,
		FallMS:        80,
		ReleaseMS:     50,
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
	HighPassHz  float64 `json:"highPassHz"`
	FloorDB     float64 `json:"floorDB"`
	SpeechDB    float64 `json:"speechDB"`
	PeakDB      float64 `json:"peakDB"`
	GainDB      float64 `json:"gainDB"`
	MaxUpGainDB float64 `json:"maxUpGainDB"`
	Limited     int     `json:"limited"`
	Clipped     int     `json:"clipped"`
}

const (
	adaptiveFrameMS     = 20
	adaptiveFloorPct    = 0.10
	adaptiveSpeechPct   = 0.90
	adaptiveMinSpeechDB = -58.0
	adaptiveFloorMargin = 4.0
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

// estimateSpeechAndFloor analyzes 20 ms frames of HPF-filtered PCM16 and
// returns the ambient floor (10th percentile), active speech RMS, and 99th-
// percentile peak. Works reliably for both loud noisy cabins and very quiet
// whispered speech (-38..-22 dBFS).
func estimateSpeechAndFloor(hpPCM []byte, rate int) (floorDB, speechDB, peakDBVal float64) {
	frameSamples := max(rate*adaptiveFrameMS/1000, 1)
	fb := frameSamples * 2
	nFrames := len(hpPCM) / fb
	if nFrames == 0 {
		if len(hpPCM) < 2 {
			return minDB, minDB, minDB
		}
		rms, pk := frameStatsPCM16(hpPCM)
		if rms <= adaptiveMinSpeechDB {
			return rms, minDB, minDB
		}
		return rms, rms, pk
	}

	levels := make([]float64, 0, nFrames)
	peaks := make([]float64, 0, nFrames)
	for off := 0; off+fb <= len(hpPCM); off += fb {
		rms, pk := frameStatsPCM16(hpPCM[off : off+fb])
		levels = append(levels, rms)
		peaks = append(peaks, pk)
	}

	sortedLevels := slices.Clone(levels)
	slices.Sort(sortedLevels)
	floorDB = percentileSorted(sortedLevels, adaptiveFloorPct)

	// Frames clearly above the floor count as speech; soft whispers in quiet
	// rooms only need +4 dB above floor (and > -58 dBFS) instead of +10 dB.
	thresh := max(floorDB+adaptiveFloorMargin, adaptiveMinSpeechDB)
	var speechPow float64
	var speechPeaks []float64
	for i, lv := range levels {
		if lv >= thresh {
			speechPow += math.Pow(10, lv/10)
			speechPeaks = append(speechPeaks, peaks[i])
		}
	}

	if len(speechPeaks) == 0 {
		// Check if there is steady whisper-level speech whose 90th percentile
		// sits above -55 dBFS with a very quiet floor (e.g. short clip filled
		// entirely by whispered speech with no leading silence).
		p90 := percentileSorted(sortedLevels, adaptiveSpeechPct)
		if p90 > -55 && p90-floorDB >= 2.0 {
			for i, lv := range levels {
				if lv >= p90-6.0 && lv > adaptiveMinSpeechDB {
					speechPow += math.Pow(10, lv/10)
					speechPeaks = append(speechPeaks, peaks[i])
				}
			}
		}
	}

	if len(speechPeaks) == 0 {
		return floorDB, minDB, minDB
	}
	slices.Sort(speechPeaks)
	speechDB = powerDB(speechPow / float64(len(speechPeaks)))
	peakDBVal = percentileSorted(speechPeaks, speechPercentile)
	return floorDB, speechDB, peakDBVal
}

// ProcessAdaptiveFile applies the full noise-floor-adaptive front-end to a
// whole PCM16 mono recording without mutating pcm.
func ProcessAdaptiveFile(pcm []byte, rate int, p AdaptiveParams) ([]byte, AdaptiveReport) {
	if rate <= 0 {
		rate = DefaultRate
	}
	p = p.Resolved()
	hp := NewHighPass(rate, p.HighPassHz)
	filtered := hp.Process(pcm)

	floorDB, speechDB, pkDB := estimateSpeechAndFloor(filtered, rate)
	maxUp := p.MaxUpGainForFloor(floorDB)
	gainDB := p.GainFor(speechDB, floorDB, pkDB)

	rep := AdaptiveReport{
		HighPassHz:  p.HighPassHz,
		FloorDB:     floorDB,
		SpeechDB:    speechDB,
		PeakDB:      pkDB,
		GainDB:      gainDB,
		MaxUpGainDB: maxUp,
		Clipped:     hp.Clipped,
	}

	g := dbToGain(gainDB)
	lim := newLimiter(rate, p.CeilingDB, p.ReleaseMS)
	n := len(filtered) / 2
	out := make([]byte, n*2)
	for i := range n {
		put(out, i, lim.do(sample(filtered, i)*g))
	}
	rep.Limited = lim.n
	return out, rep
}

// AdaptiveFrontEnd is the streaming counterpart of ProcessAdaptiveFile for
// real-time chunk-by-chunk audio capture. Not safe for concurrent use.
type AdaptiveFrontEnd struct {
	p          AdaptiveParams
	rate       int
	frameBytes int
	maxFrames  int
	hp         *HighPass
	lim        limiter
	pend       []byte
	winLevels  []float64
	winPeaks   []float64
	g          float64
	want       float64
	started    bool
	rise       float64
	fall       float64
	fast       float64
	rep        AdaptiveReport
}

// NewAdaptiveFrontEnd constructs a stateful streaming front-end for PCM16 mono.
func NewAdaptiveFrontEnd(rate int, p AdaptiveParams) *AdaptiveFrontEnd {
	if rate <= 0 {
		rate = DefaultRate
	}
	p = p.Resolved()
	frameSamples := max(rate*adaptiveFrameMS/1000, 1)
	maxFrames := max(p.FloorWindowMS/adaptiveFrameMS, 5)
	coef := func(ms float64) float64 { return 1 - math.Exp(-1000/(ms*float64(rate))) }
	return &AdaptiveFrontEnd{
		p:          p,
		rate:       rate,
		frameBytes: frameSamples * 2,
		maxFrames:  maxFrames,
		hp:         NewHighPass(rate, p.HighPassHz),
		lim:        newLimiter(rate, p.CeilingDB, p.ReleaseMS),
		rise:       coef(float64(p.RiseMS)),
		fall:       coef(float64(p.FallMS)),
		fast:       coef(15),
		rep: AdaptiveReport{
			HighPassHz: p.HighPassHz,
			FloorDB:    minDB,
			SpeechDB:   minDB,
			PeakDB:     minDB,
		},
	}
}

// Process filters chunk with the 4th-order HPF, updates the sliding noise-floor
// and speech estimators, smoothly applies noise-floor-gated gain, and peak-limits.
func (f *AdaptiveFrontEnd) Process(chunk []byte) []byte {
	filtered := f.hp.Process(chunk)
	f.rep.Clipped = f.hp.Clipped

	f.pend = append(f.pend, filtered...)
	off := 0
	for ; off+f.frameBytes <= len(f.pend); off += f.frameBytes {
		rms, pk := frameStatsPCM16(f.pend[off : off+f.frameBytes])
		f.winLevels = append(f.winLevels, rms)
		f.winPeaks = append(f.winPeaks, pk)
		if len(f.winLevels) > f.maxFrames {
			f.winLevels = f.winLevels[1:]
			f.winPeaks = f.winPeaks[1:]
		}
	}
	f.pend = f.pend[:copy(f.pend, f.pend[off:])]

	if len(f.winLevels) > 0 {
		sorted := slices.Clone(f.winLevels)
		slices.Sort(sorted)
		floorDB := percentileSorted(sorted, adaptiveFloorPct)
		thresh := max(floorDB+adaptiveFloorMargin, adaptiveMinSpeechDB)
		var speechPow float64
		var speechPeaks []float64
		for i, lv := range f.winLevels {
			if lv >= thresh {
				speechPow += math.Pow(10, lv/10)
				speechPeaks = append(speechPeaks, f.winPeaks[i])
			}
		}
		f.rep.FloorDB = floorDB
		f.rep.MaxUpGainDB = f.p.MaxUpGainForFloor(floorDB)
		if len(speechPeaks) >= 2 {
			slices.Sort(speechPeaks)
			f.rep.SpeechDB = powerDB(speechPow / float64(len(speechPeaks)))
			f.rep.PeakDB = percentileSorted(speechPeaks, speechPercentile)
			f.want = f.p.GainFor(f.rep.SpeechDB, floorDB, f.rep.PeakDB)
		} else {
			// Hold down upward gain if floor rises into noisy regime.
			f.want = min(f.want, f.rep.MaxUpGainDB)
		}
	}

	fast := !f.started && f.rep.SpeechDB > minDB
	if fast {
		f.started = true
	}

	n := len(filtered) / 2
	out := make([]byte, n*2)
	for i := range n {
		c := f.rise
		switch {
		case fast:
			c = f.fast
		case f.want < f.g:
			c = f.fall
		}
		f.g += (f.want - f.g) * c
		put(out, i, f.lim.do(sample(filtered, i)*dbToGain(f.g)))
	}
	f.rep.GainDB = f.g
	f.rep.Limited = f.lim.n
	return out
}

// Report returns the latest acoustic measurements and applied gain.
func (f *AdaptiveFrontEnd) Report() AdaptiveReport {
	return f.rep
}
