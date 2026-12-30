package gtcrn

import (
	"bytes"
	"compress/gzip"
	_ "embed"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"sync"
)

//go:embed weights.f16.gz
var embeddedWeightsGZ []byte

type gruWeights struct {
	w []float32 // [dirs, 3*H, I]
	r []float32 // [dirs, 3*H, H]
	b []float32 // [dirs, 6*H]
}

type gtBlockWeights struct {
	pc1W, pc1B []float32
	p1         float32
	dcW, dcB   []float32
	p2         float32
	pc2W, pc2B []float32
	gru        gruWeights
	fcW, fcB   []float32
}

type dpgrnnWeights struct {
	intraG0, intraG1   gruWeights
	intraFCW, intraFCB []float32
	intraLNW, intraLNB []float32
	interG0, interG1   gruWeights
	interFCW, interFCB []float32
	interLNW, interLNB []float32
}

type modelWeights struct {
	erbBM []float32 // [192, 64]
	erbBS []float32 // [64, 192]

	en0W, en0B []float32
	en0P       float32
	en1W, en1B []float32
	en1P       float32

	enGT [3]gtBlockWeights
	dp   [2]dpgrnnWeights
	deGT [3]gtBlockWeights

	de3W, de3B []float32
	de3P       float32
	de4W, de4B []float32
}

var (
	weightsOnce sync.Once
	sharedW     *modelWeights
	weightsErr  error
)

func loadWeights() (*modelWeights, error) {
	weightsOnce.Do(func() {
		sharedW, weightsErr = decodeWeightsGZ(embeddedWeightsGZ)
	})
	return sharedW, weightsErr
}

func decodeWeightsGZ(gz []byte) (*modelWeights, error) {
	r, err := gzip.NewReader(bytes.NewReader(gz))
	if err != nil {
		return nil, fmt.Errorf("gtcrn: open weights: %w", err)
	}
	defer r.Close()
	raw, err := io.ReadAll(r)
	if err != nil {
		return nil, fmt.Errorf("gtcrn: read weights: %w", err)
	}
	if len(raw) < 10 || string(raw[:6]) != "GTCRN1" {
		return nil, fmt.Errorf("gtcrn: invalid weight header")
	}
	count := int(binary.LittleEndian.Uint32(raw[6:10]))
	if len(raw) != 10+count*2 {
		return nil, fmt.Errorf("gtcrn: truncated weights (%d != %d)", len(raw), 10+count*2)
	}
	vals := make([]float32, count)
	for i := range count {
		bits := binary.LittleEndian.Uint16(raw[10+i*2:])
		vals[i] = float16ToFloat32(bits)
	}

	pos := 0
	take := func(n int) []float32 {
		s := vals[pos : pos+n]
		pos += n
		return s
	}
	take1 := func() float32 {
		v := vals[pos]
		pos++
		return v
	}

	w := &modelWeights{}
	w.erbBM = take(192 * 64)
	w.erbBS = take(64 * 192)

	w.en0W, w.en0B, w.en0P = take(16*9*1*5), take(16), take1()
	w.en1W, w.en1B, w.en1P = take(16*8*1*5), take(16), take1()

	for i := range 3 {
		b := &w.enGT[i]
		b.pc1W, b.pc1B, b.p1 = take(16*24), take(16), take1()
		b.dcW, b.dcB, b.p2 = take(16*1*3*3), take(16), take1()
		b.pc2W, b.pc2B = take(8*16), take(8)
		b.gru = gruWeights{w: take(48 * 8), r: take(48 * 16), b: take(96)}
		b.fcW, b.fcB = take(16*8), take(8)
	}

	for i := range 2 {
		d := &w.dp[i]
		// Intra Bi-GRU: 2 dirs, H=4, I=8 -> W[2,12,8], R[2,12,4], B[2,24]
		d.intraG0 = gruWeights{w: take(2 * 12 * 8), r: take(2 * 12 * 4), b: take(2 * 24)}
		d.intraG1 = gruWeights{w: take(2 * 12 * 8), r: take(2 * 12 * 4), b: take(2 * 24)}
		d.intraFCW, d.intraFCB = take(16*16), take(16)
		d.intraLNW, d.intraLNB = take(33*16), take(33*16)

		// Inter Uni-GRU: 1 dir, H=8, I=8 -> W[1,24,8], R[1,24,8], B[1,48]
		d.interG0 = gruWeights{w: take(24 * 8), r: take(24 * 8), b: take(48)}
		d.interG1 = gruWeights{w: take(24 * 8), r: take(24 * 8), b: take(48)}
		d.interFCW, d.interFCB = take(16*16), take(16)
		d.interLNW, d.interLNB = take(33*16), take(33*16)
	}

	for i := range 3 {
		b := &w.deGT[i]
		// Decoder ConvTranspose weights: pc1 [24,16], dc [16,1,3,3], pc2 [16,8]
		b.pc1W, b.pc1B, b.p1 = take(24*16), take(16), take1()
		b.dcW, b.dcB, b.p2 = take(16*1*3*3), take(16), take1()
		b.pc2W, b.pc2B = take(16*8), take(8)
		b.gru = gruWeights{w: take(48 * 8), r: take(48 * 16), b: take(96)}
		b.fcW, b.fcB = take(16*8), take(8)
	}

	// de3: ConvTranspose [16, 8, 1, 5] groups=2; de4: ConvTranspose [16, 2, 1, 5] groups=1
	w.de3W, w.de3B, w.de3P = take(16*8*1*5), take(16), take1()
	w.de4W, w.de4B = take(16*2*1*5), take(2)

	if pos != count {
		return nil, fmt.Errorf("gtcrn: weight cursor mismatch (%d != %d)", pos, count)
	}
	return w, nil
}

// float16ToFloat32 converts an IEEE-754 binary16 bit pattern to float32.
func float16ToFloat32(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := uint32((h >> 10) & 0x1F)
	mant := uint32(h & 0x3FF)
	switch exp {
	case 0:
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		// Subnormal
		f := float32(mant) * float32(1.0/(1<<24))
		if sign != 0 {
			return -f
		}
		return f
	case 31:
		return math.Float32frombits(sign | 0x7F800000 | (mant << 13))
	default:
		return math.Float32frombits(sign | ((exp + 112) << 23) | (mant << 13))
	}
}
