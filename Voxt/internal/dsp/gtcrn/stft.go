package gtcrn

import "math"

const (
	SampleRate = 16000
	FFTSize    = 512
	HopSize    = 256
	FreqBins   = FFTSize/2 + 1 // 257
)

var (
	sqrtHann [FFTSize]float32
	fftCos   [FFTSize / 2]float32
	fftSin   [FFTSize / 2]float32
	bitRev   [FFTSize]int
)

func init() {
	// Periodic Hann window matching numpy/torch hann_window(512, periodic=True).
	for i := range FFTSize {
		w := 0.5 * (1.0 - math.Cos(2.0*math.Pi*float64(i)/float64(FFTSize)))
		sqrtHann[i] = float32(math.Sqrt(w))
	}
	for k := range FFTSize / 2 {
		ang := -2.0 * math.Pi * float64(k) / float64(FFTSize)
		fftCos[k] = float32(math.Cos(ang))
		fftSin[k] = float32(math.Sin(ang))
	}
	const bits = 9 // log2(512)
	for i := range FFTSize {
		r := 0
		x := i
		for range bits {
			r = (r << 1) | (x & 1)
			x >>= 1
		}
		bitRev[i] = r
	}
}

// fft512 runs an in-place radix-2 Cooley-Tukey complex FFT (inverse=false) or
// unnormalized inverse FFT (inverse=true; caller divides by FFTSize).
func fft512(re, im *[FFTSize]float32, inverse bool) {
	for i := range FFTSize {
		j := bitRev[i]
		if i < j {
			re[i], re[j] = re[j], re[i]
			im[i], im[j] = im[j], im[i]
		}
	}
	sign := float32(1)
	if inverse {
		sign = -1
	}
	for size := 2; size <= FFTSize; size <<= 1 {
		half := size >> 1
		step := FFTSize / size
		for start := 0; start < FFTSize; start += size {
			for k := range half {
				tw := k * step
				wr := fftCos[tw]
				wi := sign * fftSin[tw]
				i0 := start + k
				i1 := i0 + half
				tr := wr*re[i1] - wi*im[i1]
				ti := wr*im[i1] + wi*re[i1]
				re[i1] = re[i0] - tr
				im[i1] = im[i0] - ti
				re[i0] += tr
				im[i0] += ti
			}
		}
	}
	if inverse {
		const invN = float32(1.0 / FFTSize)
		for i := range FFTSize {
			re[i] *= invN
			im[i] *= invN
		}
	}
}

// rfft512 computes the 257-bin positive spectrum of a real 512-sample frame.
func rfft512(frame *[FFTSize]float32, outRe, outIm *[FreqBins]float32, workRe, workIm *[FFTSize]float32) {
	for i := range FFTSize {
		workRe[i] = frame[i]
		workIm[i] = 0
	}
	fft512(workRe, workIm, false)
	for k := range FreqBins {
		outRe[k] = workRe[k]
		outIm[k] = workIm[k]
	}
}

// irfft512 reconstructs a 512-sample real frame from its 257-bin Hermitian spectrum.
func irfft512(inRe, inIm *[FreqBins]float32, out *[FFTSize]float32, workRe, workIm *[FFTSize]float32) {
	workRe[0] = inRe[0]
	workIm[0] = 0
	workRe[FFTSize/2] = inRe[FFTSize/2]
	workIm[FFTSize/2] = 0
	for k := 1; k < FFTSize/2; k++ {
		workRe[k] = inRe[k]
		workIm[k] = inIm[k]
		workRe[FFTSize-k] = inRe[k]
		workIm[FFTSize-k] = -inIm[k]
	}
	fft512(workRe, workIm, true)
	for i := range FFTSize {
		out[i] = workRe[i]
	}
}
