package dsp

import (
	"encoding/binary"
	"math"
	"slices"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/dsp/gtcrn"
)

// AdaptiveFrontEnd is the streaming counterpart of ProcessAdaptiveFile for
// real-time chunk-by-chunk audio capture. Includes lazy SNR-gated causal GTCRN
// denoising (zero CPU in quiet rooms) plus sliding floor-gated soft AGC and
// peak limiting. Not safe for concurrent use.
type AdaptiveFrontEnd struct {
	p            AdaptiveParams
	gtcrnCfg     gtcrn.AdaptiveConfig
	rate         int
	frameBytes   int
	maxFrames    int
	hp           *HighPass
	lim          limiter
	pendPre      []byte
	pendPost     []byte
	preLevels    []float64
	postLevels   []float64
	postPeaks    []float64
	eng          *gtcrn.Engine
	dryQueue     []float32
	engDiscarded int
	wet          float64
	targetWet    float64
	maxWetSeen   float64
	g            float64
	want         float64
	gainDB       float64
	gainLin      float64
	speechAnchor float64
	started      bool
	rise         float64
	fall         float64
	fast         float64
	processNs    int64
	totalSamples int
	activeFrames int
	totalFrames  int
	rep          AdaptiveReport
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
	cfg := gtcrn.AdaptiveConfig{
		BypassFloorDB:     p.DenoiseBypassFloorDB,
		FullNoiseFloorDB:  p.DenoiseFullFloorDB,
		BypassSNRDB:       p.DenoiseBypassSNRDB,
		FullNoiseSNRDB:    p.DenoiseFullSNRDB,
		MinSNRGateFloorDB: p.DenoiseMinSNRGateFloorDB,
		MaxWet:            p.DenoiseMaxWet,
	}.Resolved()
	trigger := "bypass"
	if p.DenoiseOff {
		trigger = "disabled"
	}
	return &AdaptiveFrontEnd{
		p:            p,
		gtcrnCfg:     cfg,
		rate:         rate,
		frameBytes:   frameSamples * 2,
		maxFrames:    maxFrames,
		hp:           NewHighPass(rate, p.HighPassHz),
		lim:          newLimiter(rate, p.CeilingDB, p.ReleaseMS),
		gainLin:      1,
		speechAnchor: minDB,
		rise:         coef(float64(p.RiseMS)),
		fall:         coef(float64(p.FallMS)),
		fast:         coef(15),
		rep: AdaptiveReport{
			HighPassHz:      p.HighPassHz,
			PreFloorDB:      minDB,
			PreSpeechDB:     minDB,
			FloorDB:         minDB,
			SpeechDB:        minDB,
			PeakDB:          minDB,
			DenoiseBypassed: true,
			DenoiseTrigger:  trigger,
			GainCapReason:   "none",
			Streaming:       true,
		},
	}
}

// Close releases any pooled streaming GTCRN engine held by the front-end.
func (f *AdaptiveFrontEnd) Close() {
	if f.eng != nil {
		gtcrn.ReleaseEngine(f.eng)
		f.eng = nil
	}
	f.dryQueue = nil
}

// Flush drains any remaining hop-aligned samples buffered in the causal GTCRN
// engine at the end of a streaming utterance. Safe to call when GTCRN was bypassed.
func (f *AdaptiveFrontEnd) Flush() []byte {
	if f.eng == nil || len(f.dryQueue) == 0 {
		return nil
	}
	started := time.Now()
	need := len(f.dryQueue) + max(0, gtcrn.HopSize-f.engDiscarded)
	flushed := f.eng.Flush(need)
	blended := f.blendAligned(flushed)
	out := f.applyPostAndGain(blended)
	f.processNs += time.Since(started).Nanoseconds()
	f.updateTimingReport()
	return out
}

// Process filters chunk with the 4th-order HPF, lazily engages causal GTCRN
// when ambient noise or low-SNR speech is detected, updates sliding floor and
// speech estimators, smoothly applies gated gain, and peak-limits.
func (f *AdaptiveFrontEnd) Process(chunk []byte) []byte {
	started := time.Now()
	filtered := f.hp.Process(chunk)
	f.rep.Clipped = f.hp.Clipped
	f.totalSamples += len(filtered) / 2

	// 1. Update pre-denoise sliding statistics (20 ms frames).
	f.pendPre = append(f.pendPre, filtered...)
	off := 0
	for ; off+f.frameBytes <= len(f.pendPre); off += f.frameBytes {
		rms, _ := frameStatsPCM16(f.pendPre[off : off+f.frameBytes])
		f.preLevels = append(f.preLevels, rms)
		if len(f.preLevels) > f.maxFrames {
			f.preLevels = f.preLevels[1:]
		}
	}
	f.pendPre = f.pendPre[:copy(f.pendPre, f.pendPre[off:])]

	if len(f.preLevels) > 0 {
		sorted := slices.Clone(f.preLevels)
		slices.Sort(sorted)
		preFloor := percentileSorted(sorted, adaptiveFloorPct)
		preP90 := percentileSorted(sorted, adaptiveSpeechPct)
		preSNR := max(0, preP90-preFloor)
		f.rep.PreFloorDB = preFloor
		f.rep.PreSNRDB = preSNR
		if preP90 > adaptiveMinSpeechDB {
			f.rep.PreSpeechDB = preP90
		}
		if !f.p.DenoiseOff && f.rate == gtcrn.SampleRate {
			effectiveSNR := preSNR
			// Wait for a stabilized window (>=400 ms) AND real speech activity above
			// the ambient floor before evaluating relative SNR so clean indoor rooms
			// never falsely engage GTCRN during lead-in silence or initial word onset.
			speechDetected := len(f.preLevels) >= 20 &&
				(f.rep.PreSpeechDB > minDB || preP90 >= max(preFloor+adaptiveFloorMargin, adaptiveMinSpeechDB))
			if !speechDetected || preP90 <= -55 {
				effectiveSNR = f.gtcrnCfg.BypassSNRDB
			}
			wet, trig := f.gtcrnCfg.WetAndTrigger(preFloor, effectiveSNR)
			f.targetWet = wet
			if wet > 0 {
				f.rep.DenoiseTrigger = trig
			}
			if wet > 0 && f.eng == nil {
				if eng, err := gtcrn.AcquireEngine(); err == nil {
					f.eng = eng
					f.engDiscarded = 0
					f.dryQueue = f.dryQueue[:0]
					f.rep.DenoiseBypassed = false
				}
			}
		}
	}

	// 2. Run lazy causal streaming GTCRN (or zero-latency bypass when clean).
	work := filtered
	if f.eng != nil {
		f.wet += (f.targetWet - f.wet) * 0.35
		if f.wet > f.maxWetSeen {
			f.maxWetSeen = f.wet
		}
		f.rep.DenoiseWetMix = f.maxWetSeen
		n := len(filtered) / 2
		inF32 := make([]float32, n)
		for i := range n {
			inF32[i] = float32(int16(binary.LittleEndian.Uint16(filtered[i*2:]))) / 32768.0
		}
		f.dryQueue = append(f.dryQueue, inF32...)
		enh := f.eng.ProcessFloat32(inF32)
		work = f.blendAligned(enh)
	}

	// 3. Update post-denoise floor/speech stats and apply gated AGC + limiter.
	out := f.applyPostAndGain(work)
	f.processNs += time.Since(started).Nanoseconds()
	f.updateTimingReport()
	return out
}

func (f *AdaptiveFrontEnd) blendAligned(enh []float32) []byte {
	if len(enh) == 0 {
		return nil
	}
	if f.engDiscarded < gtcrn.HopSize {
		skip := min(gtcrn.HopSize-f.engDiscarded, len(enh))
		f.engDiscarded += skip
		enh = enh[skip:]
	}
	n := min(len(enh), len(f.dryQueue))
	if n == 0 {
		return nil
	}
	out := make([]byte, n*2)
	w := f.wet
	dry := 1.0 - w
	for i := range n {
		v := math.Round((dry*float64(f.dryQueue[i]) + w*float64(enh[i])) * 32768.0)
		if v > math.MaxInt16 {
			v = math.MaxInt16
		} else if v < math.MinInt16 {
			v = math.MinInt16
		}
		binary.LittleEndian.PutUint16(out[i*2:], uint16(int16(v)))
	}
	f.dryQueue = f.dryQueue[:copy(f.dryQueue, f.dryQueue[n:])]
	return out
}

func (f *AdaptiveFrontEnd) applyPostAndGain(work []byte) []byte {
	if len(work) == 0 {
		return nil
	}
	f.pendPost = append(f.pendPost, work...)
	off := 0
	for ; off+f.frameBytes <= len(f.pendPost); off += f.frameBytes {
		rms, pk := frameStatsPCM16(f.pendPost[off : off+f.frameBytes])
		f.postLevels = append(f.postLevels, rms)
		f.postPeaks = append(f.postPeaks, pk)
		if len(f.postLevels) > f.maxFrames {
			f.postLevels = f.postLevels[1:]
			f.postPeaks = f.postPeaks[1:]
		}
		f.totalFrames++
		if rms >= max(f.rep.FloorDB+adaptiveFloorMargin, adaptiveMinSpeechDB) {
			f.activeFrames++
		}
	}
	f.pendPost = f.pendPost[:copy(f.pendPost, f.pendPost[off:])]

	if len(f.postLevels) > 0 {
		sorted := slices.Clone(f.postLevels)
		slices.Sort(sorted)
		floorDB := percentileSorted(sorted, adaptiveFloorPct)
		postP90 := percentileSorted(sorted, adaptiveSpeechPct)
		f.rep.PostSNRDB = max(0, postP90-floorDB)
		thresh := max(floorDB+adaptiveFloorMargin, adaptiveMinSpeechDB)
		var speechPow float64
		var speechPeaks []float64
		for i, lv := range f.postLevels {
			if lv >= thresh {
				speechPow += math.Pow(10, lv/10)
				speechPeaks = append(speechPeaks, f.postPeaks[i])
			}
		}
		f.rep.FloorDB = floorDB
		maxUp := f.p.MaxUpGainForFloor(floorDB)
		residualCapped := false
		if !f.rep.DenoiseBypassed {
			resCap := max(0, (f.p.NoisyFloorDB-2.0)-floorDB)
			if resCap < maxUp {
				maxUp = resCap
				residualCapped = true
			}
		}
		f.rep.MaxUpGainDB = maxUp
		if len(speechPeaks) >= 2 {
			slices.Sort(speechPeaks)
			windowSpeechDB := powerDB(speechPow / float64(len(speechPeaks)))
			// Hold the utterance's established foreground speaker level so that when
			// the user finishes or pauses, a quieter competing background talker inside
			// the 1.5 s sliding window never tricks AGC into pumping background voices.
			if windowSpeechDB > f.speechAnchor {
				f.speechAnchor = windowSpeechDB
			} else if f.speechAnchor > minDB {
				// Very gentle decay (~0.5 dB/sec) in case a speaker intentionally drops voice over long dictations.
				chunkSec := float64(len(work)/2) / float64(max(f.rate, 1))
				f.speechAnchor = max(windowSpeechDB, f.speechAnchor-0.5*chunkSec)
			}
			effectiveSpeechDB := max(windowSpeechDB, f.speechAnchor)
			f.rep.SpeechDB = effectiveSpeechDB
			f.rep.PeakDB = percentileSorted(speechPeaks, speechPercentile)
			want := f.p.GainFor(effectiveSpeechDB, floorDB, f.rep.PeakDB)
			if want > maxUp {
				want = maxUp
				if math.Abs(want) < minGainDB {
					want = 0
				}
				if residualCapped {
					f.rep.GainCapReason = "residualNoiseCap"
				} else {
					f.rep.GainCapReason = "floorCap"
				}
			} else if f.rep.SpeechDB > f.p.LoudDB {
				f.rep.GainCapReason = "loudCut"
			} else if f.rep.SpeechDB < f.p.TargetDB && f.p.CeilingDB+f.p.LimitDB-f.rep.PeakDB < f.p.TargetDB-f.rep.SpeechDB {
				f.rep.GainCapReason = "headroom"
			} else {
				f.rep.GainCapReason = "none"
			}
			f.want = want
		} else {
			f.want = min(f.want, maxUp)
			if f.rep.SpeechDB <= minDB {
				f.rep.GainCapReason = "noSpeech"
			}
		}
	}

	fast := !f.started && f.rep.SpeechDB > minDB
	if fast {
		f.started = true
	}

	n := len(work) / 2
	out := make([]byte, n*2)
	if math.Abs(f.want-f.g) <= 1e-6 {
		f.g = f.want
		if f.g != f.gainDB {
			f.gainDB = f.g
			f.gainLin = dbToGain(f.g)
		}
		gain := f.gainLin
		for i := range n {
			put(out, i, f.lim.do(sample(work, i)*gain))
		}
	} else {
		c := f.rise
		switch {
		case fast:
			c = f.fast
		case f.want < f.g:
			c = f.fall
		}
		const gainRecalcMask = 31 // re-anchor via dbToGain every 32 samples
		const dbToLn = math.Ln10 / 20.0
		var gain float64
		for i := range n {
			prev := f.g
			f.g += (f.want - f.g) * c
			if i&gainRecalcMask == 0 {
				gain = dbToGain(f.g)
			} else {
				x := (f.g - prev) * dbToLn
				gain *= 1 + x*(1+0.5*x)
			}
			put(out, i, f.lim.do(sample(work, i)*gain))
		}
		f.gainDB = f.g
		f.gainLin = dbToGain(f.g)
	}
	f.rep.GainDB = f.g
	f.rep.Limited = f.lim.n
	if f.totalFrames > 0 {
		f.rep.ActiveSpeechRatio = float64(f.activeFrames) / float64(f.totalFrames)
	}
	return out
}

func (f *AdaptiveFrontEnd) updateTimingReport() {
	if f.rate > 0 {
		f.rep.AudioMs = f.totalSamples * 1000 / f.rate
	}
	f.rep.ProcessMs = float64(f.processNs) / 1e6
	if f.rep.AudioMs > 0 {
		f.rep.RTF = f.rep.ProcessMs / float64(f.rep.AudioMs)
	}
}

// Report returns the latest acoustic measurements and applied gain.
func (f *AdaptiveFrontEnd) Report() AdaptiveReport {
	return f.rep
}
