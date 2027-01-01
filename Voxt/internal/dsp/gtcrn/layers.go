package gtcrn

import "math"

func (e *Engine) gtBlock(
	in, out *[16][33]float32,
	side, traIdx, cStart, cEnd, dilation int,
	bw *gtBlockWeights,
	isDecoder bool,
) {
	// SFE(k=3) on x1 = in[0:8] -> [24, 33].
	var sfe [24][33]float32
	sfe3Into(8, 33, func(c, f int) float32 { return in[c][f] }, func(c, f int, v float32) { sfe[c][f] = v })

	// Pointwise conv1 (24 -> 16) + PRelu.
	var h1 [16][33]float32
	for co := range 16 {
		b := bw.pc1B[co]
		for f := range 33 {
			acc := b
			if isDecoder {
				for ci := range 24 {
					acc += sfe[ci][f] * bw.pc1W[ci*16+co]
				}
			} else {
				base := co * 24
				for ci := range 24 {
					acc += sfe[ci][f] * bw.pc1W[base+ci]
				}
			}
			h1[co][f] = prelu(acc, bw.p1)
		}
	}

	// Depthwise causal conv (16ch, k=3×3, dilation=(d,1)) over [cache(2d) | h1(1)].
	cacheLen := cEnd - cStart // 2 * dilation
	var h2 [16][33]float32
	for c := range 16 {
		b := bw.dcB[c]
		for f := range 33 {
			h2[c][f] = b
		}
		wBase := c * 9
		for kt := range 3 {
			tIn := kt * dilation
			wkT := kt
			if isDecoder {
				wkT = 2 - kt
			}
			for kf := range 3 {
				wkF := kf
				if isDecoder {
					wkF = 2 - kf
				}
				weight := bw.dcW[wBase+wkT*3+wkF]
				for f := range 33 {
					fi := f + kf - 1
					if fi >= 0 && fi < 33 {
						var v float32
						if tIn < cacheLen {
							v = e.convCache[side][c][cStart+tIn][fi]
						} else {
							v = h1[c][fi]
						}
						h2[c][f] += v * weight
					}
				}
			}
		}
		// Shift cache left by 1 and store h1 at the newest slot.
		for t := 0; t < cacheLen-1; t++ {
			e.convCache[side][c][cStart+t] = e.convCache[side][c][cStart+t+1]
		}
		e.convCache[side][c][cEnd-1] = h1[c]
		for f := range 33 {
			h2[c][f] = prelu(h2[c][f], bw.p2)
		}
	}

	// Pointwise conv2 (16 -> 8).
	var h3 [8][33]float32
	for co := range 8 {
		b := bw.pc2B[co]
		for f := range 33 {
			acc := b
			if isDecoder {
				for ci := range 16 {
					acc += h2[ci][f] * bw.pc2W[ci*8+co]
				}
			} else {
				base := co * 16
				for ci := range 16 {
					acc += h2[ci][f] * bw.pc2W[base+ci]
				}
			}
			h3[co][f] = acc
		}
	}

	// TRA: mean(h3^2, axis=freq) -> GRU(8->16) -> FC(16->8) -> Sigmoid -> scale.
	var zt [8]float32
	for c := range 8 {
		var sum float32
		for f := range 33 {
			v := h3[c][f]
			sum += v * v
		}
		zt[c] = sum / 33.0
	}
	var newH [16]float32
	gruStep(zt[:], e.traCache[side][traIdx][:], newH[:], bw.gru.w, bw.gru.r, bw.gru.b, 8, 16)
	e.traCache[side][traIdx] = newH

	var att [8]float32
	for o := range 8 {
		acc := bw.fcB[o]
		for i := range 16 {
			acc += newH[i] * bw.fcW[i*8+o]
		}
		att[o] = sigmoid(acc)
	}

	// Channel shuffle: interleave scaled h3 with x2 = in[8:16].
	for c := range 8 {
		a := att[c]
		for f := range 33 {
			out[c*2][f] = h3[c][f] * a
			out[c*2+1][f] = in[8+c][f]
		}
	}
}

func (e *Engine) dpgrnn(in, out *[16][33]float32, idx int, dw *dpgrnnWeights) {
	// Transpose [16, 33] -> xt [33, 16].
	var xt [33][16]float32
	for c := range 16 {
		for f := range 33 {
			xt[f][c] = in[c][f]
		}
	}

	// Intra-RNN: 2 groups of Bi-GRU (I=8, H=4 -> 2*4=8 per group, 16 total).
	var intraCat [33][16]float32
	runBiGRU(&xt, 0, &intraCat, 0, &dw.intraG0)
	runBiGRU(&xt, 8, &intraCat, 8, &dw.intraG1)

	var intraFC [33][16]float32
	for f := range 33 {
		for o := range 16 {
			acc := dw.intraFCB[o]
			for i := range 16 {
				acc += intraCat[f][i] * dw.intraFCW[i*16+o]
			}
			intraFC[f][o] = acc
		}
	}
	var intraOut [33][16]float32
	layerNorm2DAdd(&xt, &intraFC, dw.intraLNW, dw.intraLNB, &intraOut)

	// Inter-RNN: 2 groups of Uni-GRU (I=8, H=8) across time for each of 33 freq bins.
	for f := range 33 {
		var h0, h1 [8]float32
		gruStep(intraOut[f][:8], e.interCache[idx][f][:8], h0[:], dw.interG0.w, dw.interG0.r, dw.interG0.b, 8, 8)
		gruStep(intraOut[f][8:], e.interCache[idx][f][8:], h1[:], dw.interG1.w, dw.interG1.r, dw.interG1.b, 8, 8)
		copy(e.interCache[idx][f][:8], h0[:])
		copy(e.interCache[idx][f][8:], h1[:])
	}

	var interFC [33][16]float32
	for f := range 33 {
		for o := range 16 {
			acc := dw.interFCB[o]
			for i := range 16 {
				acc += e.interCache[idx][f][i] * dw.interFCW[i*16+o]
			}
			interFC[f][o] = acc
		}
	}
	var interOut [33][16]float32
	layerNorm2DAdd(&intraOut, &interFC, dw.interLNW, dw.interLNB, &interOut)

	for c := range 16 {
		for f := range 33 {
			out[c][f] = interOut[f][c]
		}
	}
}

func runBiGRU(xt *[33][16]float32, inOff int, dst *[33][16]float32, outOff int, gw *gruWeights) {
	const (
		I = 8
		H = 4
	)
	wStride := 3 * H * I
	rStride := 3 * H * H
	bStride := 6 * H
	// Forward direction (dir 0)
	var hf, next [H]float32
	for f := range 33 {
		gruStep(xt[f][inOff:inOff+I], hf[:], next[:], gw.w[:wStride], gw.r[:rStride], gw.b[:bStride], I, H)
		hf = next
		copy(dst[f][outOff:outOff+H], hf[:])
	}
	// Backward direction (dir 1)
	var hb [H]float32
	for f := 32; f >= 0; f-- {
		gruStep(xt[f][inOff:inOff+I], hb[:], next[:], gw.w[wStride:], gw.r[rStride:], gw.b[bStride:], I, H)
		hb = next
		copy(dst[f][outOff+H:outOff+2*H], hb[:])
	}
}

func gruStep(x, hPrev, hOut, W, R, B []float32, inSize, hiddenSize int) {
	// ONNX GRU with linear_before_reset=1; gate order [z, r, n].
	var wx, rh [48]float32 // max 3*H = 48 (H <= 16)
	gates := 3 * hiddenSize
	for g := range gates {
		acc := B[g]
		wRow := W[g*inSize : (g+1)*inSize]
		for i := range inSize {
			acc += wRow[i] * x[i]
		}
		wx[g] = acc

		accR := B[gates+g]
		rRow := R[g*hiddenSize : (g+1)*hiddenSize]
		for j := range hiddenSize {
			accR += rRow[j] * hPrev[j]
		}
		rh[g] = accR
	}
	for j := range hiddenSize {
		z := sigmoid(wx[j] + rh[j])
		r := sigmoid(wx[hiddenSize+j] + rh[hiddenSize+j])
		n := float32(math.Tanh(float64(wx[2*hiddenSize+j] + r*rh[2*hiddenSize+j])))
		hOut[j] = (1-z)*n + z*hPrev[j]
	}
}

func layerNorm2DAdd(res, x *[33][16]float32, lnW, lnB []float32, dst *[33][16]float32) {
	const count = 33 * 16
	var sum float64
	for f := range 33 {
		for c := range 16 {
			sum += float64(x[f][c])
		}
	}
	mean := sum / count
	var varSum float64
	for f := range 33 {
		for c := range 16 {
			d := float64(x[f][c]) - mean
			varSum += d * d
		}
	}
	invStd := float32(1.0 / math.Sqrt(varSum/count+1e-8))
	m32 := float32(mean)
	for f := range 33 {
		base := f * 16
		for c := range 16 {
			norm := (x[f][c] - m32) * invStd
			dst[f][c] = res[f][c] + norm*lnW[base+c] + lnB[base+c]
		}
	}
}

func sfe3Into(ch, freq int, get func(c, f int) float32, set func(c, f int, v float32)) {
	for c := range ch {
		for f := range freq {
			var left, right float32
			if f > 0 {
				left = get(c, f-1)
			}
			if f+1 < freq {
				right = get(c, f+1)
			}
			set(c*3+0, f, left)
			set(c*3+1, f, get(c, f))
			set(c*3+2, f, right)
		}
	}
}

func add16x33(a, b, dst *[16][33]float32) {
	for c := range 16 {
		for f := range 33 {
			dst[c][f] = a[c][f] + b[c][f]
		}
	}
}

func prelu(x, a float32) float32 {
	if x >= 0 {
		return x
	}
	return x * a
}

func sigmoid(x float32) float32 {
	if x > 60 {
		return 1
	}
	if x < -60 {
		return 0
	}
	return float32(1.0 / (1.0 + math.Exp(float64(-x))))
}
