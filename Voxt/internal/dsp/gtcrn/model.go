package gtcrn

import (
	"encoding/binary"
	"math"
	"sync"
)

var enginePool = sync.Pool{
	New: func() any {
		eng, err := NewEngine()
		if err != nil {
			return nil
		}
		return eng
	},
}

// Engine runs streaming frame-by-frame GTCRN speech enhancement over 16 kHz
// mono audio (512-sample STFT window, 256-sample / 16 ms hop). Not safe for
// concurrent use.
type Engine struct {
	w *modelWeights

	// Causal streaming caches matching gtcrn_simple.onnx:
	// convCache[0]=encoder, convCache[1]=decoder: 16 channels × 16 time slots × 33 freq bins
	convCache  [2][16][16][33]float32
	traCache   [2][3][16]float32
	interCache [2][33][16]float32

	// STFT / overlap-add streaming ring buffers
	inBuf  [FFTSize]float32
	inFill int
	olaBuf [FFTSize]float32
	primed bool

	// Reusable scratch buffers (zero heap allocations per frame)
	fftFrame [FFTSize]float32
	workRe   [FFTSize]float32
	workIm   [FFTSize]float32
	inRe     [FreqBins]float32
	inIm     [FreqBins]float32
	outRe    [FreqBins]float32
	outIm    [FreqBins]float32
	ifftOut  [FFTSize]float32
}

// NewEngine returns a fresh streaming GTCRN engine with zeroed caches.
func NewEngine() (*Engine, error) {
	w, err := loadWeights()
	if err != nil {
		return nil, err
	}
	return &Engine{w: w}, nil
}

// AcquireEngine returns a reset streaming GTCRN engine from the internal pool.
// Call ReleaseEngine when done so the engine can be reused across sessions.
func AcquireEngine() (*Engine, error) {
	if pooled, ok := enginePool.Get().(*Engine); ok && pooled != nil {
		pooled.Reset()
		return pooled, nil
	}
	return NewEngine()
}

// ReleaseEngine returns an engine acquired via AcquireEngine to the pool.
func ReleaseEngine(e *Engine) {
	if e != nil {
		enginePool.Put(e)
	}
}

// Reset zeroes all recurrent/convolutional caches and overlap-add state.
func (e *Engine) Reset() {
	e.convCache = [2][16][16][33]float32{}
	e.traCache = [2][3][16]float32{}
	e.interCache = [2][33][16]float32{}
	e.inBuf = [FFTSize]float32{}
	e.inFill = 0
	e.olaBuf = [FFTSize]float32{}
	e.primed = false
}

// StepSpectrum runs one 257-bin complex STFT frame through GTCRN, updating the
// internal streaming caches and writing the enhanced spectrum to outRe/outIm.
func (e *Engine) StepSpectrum(inRe, inIm *[FreqBins]float32, outRe, outIm *[FreqBins]float32) {
	w := e.w

	// 1. Build 3-channel input [mag, real, imag] and ERB-compress 257 -> 129.
	var feat [3][FreqBins]float32
	for k := range FreqBins {
		r, im := inRe[k], inIm[k]
		feat[0][k] = float32(math.Sqrt(float64(r*r+im*im) + 1e-12))
		feat[1][k] = r
		feat[2][k] = im
	}
	var erbIn [3][129]float32
	for c := range 3 {
		copy(erbIn[c][:65], feat[c][:65])
		for j := range 64 {
			var acc float32
			for i := range 192 {
				acc += feat[c][65+i] * w.erbBM[i*64+j]
			}
			erbIn[c][65+j] = acc
		}
	}

	// 2. SFE(k=3): [3, 129] -> [9, 129].
	var sfe0 [9][129]float32
	sfe3Into(3, 129, func(c, f int) float32 { return erbIn[c][f] }, func(c, f int, v float32) { sfe0[c][f] = v })

	// 3. Encoder Conv0 (9->16, k=5, s=2, p=2, g=1) + PRelu -> [16, 65].
	var e0 [16][65]float32
	for oc := range 16 {
		b := w.en0B[oc]
		for fo := range 65 {
			acc := b
			for ic := range 9 {
				base := (oc*9 + ic) * 5
				for k := range 5 {
					fi := fo*2 - 2 + k
					if fi >= 0 && fi < 129 {
						acc += sfe0[ic][fi] * w.en0W[base+k]
					}
				}
			}
			e0[oc][fo] = prelu(acc, w.en0P)
		}
	}

	// 4. Encoder Conv1 (16->16, k=5, s=2, p=2, g=2) + PRelu -> [16, 33].
	var e1 [16][33]float32
	for g := range 2 {
		for oc := range 8 {
			co := g*8 + oc
			b := w.en1B[co]
			for fo := range 33 {
				acc := b
				for ic := range 8 {
					ci := g*8 + ic
					base := (co*8 + ic) * 5
					for k := range 5 {
						fi := fo*2 - 2 + k
						if fi >= 0 && fi < 65 {
							acc += e0[ci][fi] * w.en1W[base+k]
						}
					}
				}
				e1[co][fo] = prelu(acc, w.en1P)
			}
		}
	}

	// 5. Encoder GTConvBlocks (dilations 1, 2, 5; cache slices 0:2, 2:6, 6:16).
	var e2, e3, e4 [16][33]float32
	e.gtBlock(&e1, &e2, 0, 0, 0, 2, 1, &w.enGT[0], false)
	e.gtBlock(&e2, &e3, 0, 1, 2, 6, 2, &w.enGT[1], false)
	e.gtBlock(&e3, &e4, 0, 2, 6, 16, 5, &w.enGT[2], false)

	// 6. Two DPGRNN bottleneck blocks on [16, 33].
	var h1, h2 [16][33]float32
	e.dpgrnn(&e4, &h1, 0, &w.dp[0])
	e.dpgrnn(&h1, &h2, 1, &w.dp[1])

	// 7. Decoder GTConvBlocks (dilations 5, 2, 1; cache slices 6:16, 2:6, 0:2) with skip adds.
	var dIn, d0, d1, d2 [16][33]float32
	add16x33(&h2, &e4, &dIn)
	e.gtBlock(&dIn, &d0, 1, 0, 6, 16, 5, &w.deGT[0], true)
	add16x33(&d0, &e3, &dIn)
	e.gtBlock(&dIn, &d1, 1, 1, 2, 6, 2, &w.deGT[1], true)
	add16x33(&d1, &e2, &dIn)
	e.gtBlock(&dIn, &d2, 1, 2, 0, 2, 1, &w.deGT[2], true)

	// 8. Decoder ConvTranspose3 (16->16, k=5, s=2, p=2, g=2) + PRelu -> [16, 65].
	add16x33(&d2, &e1, &dIn)
	var d3 [16][65]float32
	for co := range 16 {
		b := w.de3B[co]
		for fo := range 65 {
			d3[co][fo] = b
		}
	}
	for g := range 2 {
		for ic := range 8 {
			ci := g*8 + ic
			for oc := range 8 {
				co := g*8 + oc
				base := (ci*8 + oc) * 5
				for k := range 5 {
					wk := w.de3W[base+k]
					for fi := range 33 {
						fo := fi*2 + k - 2
						if fo >= 0 && fo < 65 {
							d3[co][fo] += dIn[ci][fi] * wk
						}
					}
				}
			}
		}
	}
	for co := range 16 {
		for fo := range 65 {
			d3[co][fo] = prelu(d3[co][fo], w.de3P) + e0[co][fo]
		}
	}

	// 9. Decoder ConvTranspose4 (16->2, k=5, s=2, p=2, g=1) + Tanh -> [2, 129].
	var mFeat [2][129]float32
	for co := range 2 {
		b := w.de4B[co]
		for fo := range 129 {
			mFeat[co][fo] = b
		}
	}
	for ci := range 16 {
		for co := range 2 {
			base := (ci*2 + co) * 5
			for k := range 5 {
				wk := w.de4W[base+k]
				for fi := range 65 {
					fo := fi*2 + k - 2
					if fo >= 0 && fo < 129 {
						mFeat[co][fo] += d3[ci][fi] * wk
					}
				}
			}
		}
	}
	for co := range 2 {
		for fo := range 129 {
			mFeat[co][fo] = float32(math.Tanh(float64(mFeat[co][fo])))
		}
	}

	// 10. ERB inverse (129 -> 257) + Complex Ratio Mask.
	var mask [2][FreqBins]float32
	for c := range 2 {
		copy(mask[c][:65], mFeat[c][:65])
		for j := range 192 {
			var acc float32
			for i := range 64 {
				acc += mFeat[c][65+i] * w.erbBS[i*192+j]
			}
			mask[c][65+j] = acc
		}
	}
	for k := range FreqBins {
		sr, si := inRe[k], inIm[k]
		mr, mi := mask[0][k], mask[1][k]
		outRe[k] = sr*mr - si*mi
		outIm[k] = si*mr + sr*mi
	}
}

// ProcessFloat32 streams normalized [-1, 1] 16 kHz samples through GTCRN,
// returning enhanced samples of the same length (with 1-hop = 16 ms algorithmic
// overlap-add latency aligned to input).
func (e *Engine) ProcessFloat32(samples []float32) []float32 {
	if len(samples) == 0 {
		return nil
	}
	if !e.primed {
		// Pre-pad one hop of zeros so overlap-add aligns output sample 0 cleanly.
		e.inFill = HopSize
		e.primed = true
	}
	total := e.inFill + len(samples)
	var hops int
	if total >= FFTSize {
		hops = 1 + (total-FFTSize)/HopSize
	}
	if hops == 0 {
		copy(e.inBuf[e.inFill:], samples)
		e.inFill += len(samples)
		return nil
	}
	out := make([]float32, hops*HopSize)
	outPos := 0
	idx := 0
	for idx < len(samples) {
		need := FFTSize - e.inFill
		take := min(need, len(samples)-idx)
		copy(e.inBuf[e.inFill:e.inFill+take], samples[idx:idx+take])
		e.inFill += take
		idx += take

		if e.inFill == FFTSize {
			e.processWindowInto(out[outPos : outPos+HopSize])
			outPos += HopSize
			copy(e.inBuf[:HopSize], e.inBuf[HopSize:])
			e.inFill = HopSize
		}
	}
	return out[:outPos]
}

// Flush drains the remaining buffered tail samples at the end of an utterance.
func (e *Engine) Flush(remaining int) []float32 {
	if remaining <= 0 {
		return nil
	}
	zeros := make([]float32, HopSize+FFTSize)
	tail := e.ProcessFloat32(zeros)
	if len(tail) > remaining {
		tail = tail[:remaining]
	}
	return tail
}

func (e *Engine) processWindowInto(dst []float32) {
	for i := range FFTSize {
		e.fftFrame[i] = e.inBuf[i] * sqrtHann[i]
	}
	rfft512(&e.fftFrame, &e.inRe, &e.inIm, &e.workRe, &e.workIm)
	e.StepSpectrum(&e.inRe, &e.inIm, &e.outRe, &e.outIm)
	irfft512(&e.outRe, &e.outIm, &e.ifftOut, &e.workRe, &e.workIm)
	for i := range FFTSize {
		e.olaBuf[i] += e.ifftOut[i] * sqrtHann[i]
	}
	copy(dst[:HopSize], e.olaBuf[:HopSize])
	copy(e.olaBuf[:HopSize], e.olaBuf[HopSize:])
	clear(e.olaBuf[HopSize:])
}

// DenoisePCM16 runs GTCRN over a complete 16 kHz mono little-endian PCM16 buffer
// with exact sample-for-sample length alignment.
func DenoisePCM16(pcm []byte) ([]byte, error) {
	var eng *Engine
	if pooled, ok := enginePool.Get().(*Engine); ok && pooled != nil {
		pooled.Reset()
		eng = pooled
	} else {
		var err error
		eng, err = NewEngine()
		if err != nil {
			return nil, err
		}
	}
	defer enginePool.Put(eng)
	n := len(pcm) / 2
	if n == 0 {
		return []byte{}, nil
	}
	in := make([]float32, n)
	for i := range n {
		in[i] = float32(int16(binary.LittleEndian.Uint16(pcm[i*2:]))) / 32768.0
	}
	// Pre-warm the causal GRU state on up to 64 ms (4 hops) of the clip's own
	// lead-in when the clip is >= 200 ms, eliminating the cold-start frame-0
	// noise burst that can otherwise cause false-positive VAD triggers in loud cabins.
	if n >= SampleRate/5 {
		warmLen := min(4*HopSize, n)
		_ = eng.ProcessFloat32(in[:warmLen])
		eng.inFill = HopSize
		clear(eng.inBuf[:])
		clear(eng.olaBuf[:])
	}
	// Run with 1-hop alignment: discard the first HopSize output samples (from pre-pad)
	// and flush the final HopSize samples so output aligns 1:1 with input.
	streamed := eng.ProcessFloat32(in)
	needFlush := (n + HopSize) - len(streamed)
	if needFlush > 0 {
		streamed = append(streamed, eng.Flush(needFlush)...)
	}
	aligned := streamed[HopSize : HopSize+n]
	out := make([]byte, n*2)
	for i, v := range aligned {
		s := math.Round(float64(v) * 32768.0)
		if s > math.MaxInt16 {
			s = math.MaxInt16
		} else if s < math.MinInt16 {
			s = math.MinInt16
		}
		binary.LittleEndian.PutUint16(out[i*2:], uint16(int16(s)))
	}
	return out, nil
}
