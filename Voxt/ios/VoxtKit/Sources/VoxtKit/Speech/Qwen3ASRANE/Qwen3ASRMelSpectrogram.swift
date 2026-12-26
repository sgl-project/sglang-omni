import Accelerate
import Foundation

/// Pure-Swift + Accelerate 128-bin Whisper / Qwen3-ASR log-mel spectrogram extractor.
/// Matches Hugging Face `WhisperFeatureExtractor` (`n_fft=400`, `hop_length=160`, `n_mels=128`,
/// `sample_rate=16000`, Slaney mel scale) and Qwen3-ASR's fixed 8-second (800-frame) encoder window.
public enum Qwen3ASRMelSpectrogram {
    public static let sampleRate = 16_000
    public static let nFFT = 400
    public static let hopLength = 160
    public static let nMels = 128
    public static let nFreqs = nFFT / 2 + 1 // 201
    public static let windowFrames = 800    // 8.0 seconds at 100 fps
    public static let maxAudioTokensPerWindow = 104

    public struct WindowResult: Sendable {
        /// Row-major `[128, 800]` log-mel spectrogram (zero-padded beyond `validFrames`).
        public let mel: [Float]
        /// Number of real acoustic frames (`0...800`).
        public let validFrames: Int
        /// Number of valid output embeddings from the 3× stride-2 conv stem (`0...104`).
        public let validAudioTokens: Int
    }

    /// Precomputed periodic Hann window (`length = 400`), DFT basis (`201 × 400`),
    /// and Slaney-normalized mel filterbank (`128 × 201`).
    private final class Tables: @unchecked Sendable {
        let hann: [Float]
        let cosTable: [Float] // [nFreqs * nFFT]
        let sinTable: [Float] // [nFreqs * nFFT]
        let melBank: [Float]  // [nMels * nFreqs]

        static let shared = Tables()

        private init() {
            var h = [Float](repeating: 0, count: nFFT)
            for n in 0..<nFFT {
                h[n] = 0.5 * (1.0 - cos(2.0 * Float.pi * Float(n) / Float(nFFT)))
            }
            self.hann = h

            var c = [Float](repeating: 0, count: nFreqs * nFFT)
            var s = [Float](repeating: 0, count: nFreqs * nFFT)
            for k in 0..<nFreqs {
                let omega = 2.0 * Double.pi * Double(k) / Double(nFFT)
                let base = k * nFFT
                for n in 0..<nFFT {
                    let angle = omega * Double(n)
                    c[base + n] = Float(cos(angle))
                    s[base + n] = Float(-sin(angle))
                }
            }
            self.cosTable = c
            self.sinTable = s
            self.melBank = Self.buildSlaneyMelFilterbank()
        }

        private static func hzToMelSlaney(_ hz: Double) -> Double {
            let fMin = 0.0
            let fSp = 200.0 / 3.0
            let minLogHz = 1000.0
            let minLogMel = (minLogHz - fMin) / fSp
            let logStep = log(6.4) / 27.0
            if hz >= minLogHz {
                return minLogMel + log(hz / minLogHz) / logStep
            }
            return (hz - fMin) / fSp
        }

        private static func melToHzSlaney(_ mel: Double) -> Double {
            let fMin = 0.0
            let fSp = 200.0 / 3.0
            let minLogHz = 1000.0
            let minLogMel = (minLogHz - fMin) / fSp
            let logStep = log(6.4) / 27.0
            if mel >= minLogMel {
                return minLogHz * exp(logStep * (mel - minLogMel))
            }
            return fMin + fSp * mel
        }

        private static func buildSlaneyMelFilterbank() -> [Float] {
            let nyquist = Double(sampleRate) / 2.0
            let melMin = hzToMelSlaney(0.0)
            let melMax = hzToMelSlaney(nyquist)

            var melPoints = [Double](repeating: 0, count: nMels + 2)
            for i in 0..<(nMels + 2) {
                let frac = Double(i) / Double(nMels + 1)
                melPoints[i] = melToHzSlaney(melMin + frac * (melMax - melMin))
            }

            var fftFreqs = [Double](repeating: 0, count: nFreqs)
            for k in 0..<nFreqs {
                fftFreqs[k] = nyquist * Double(k) / Double(nFreqs - 1)
            }

            var bank = [Float](repeating: 0, count: nMels * nFreqs)
            for m in 0..<nMels {
                let left = melPoints[m]
                let center = melPoints[m + 1]
                let right = melPoints[m + 2]
                let enorm = 2.0 / max(1e-12, right - left)
                let rowOffset = m * nFreqs
                for k in 0..<nFreqs {
                    let f = fftFreqs[k]
                    let lower = (f - left) / max(1e-12, center - left)
                    let upper = (right - f) / max(1e-12, right - center)
                    let w = max(0.0, min(lower, upper)) * enorm
                    bank[rowOffset + k] = Float(w)
                }
            }
            return bank
        }
    }

    /// Qwen3-ASR audio conv stem downsamples each 100-frame chunk via three stride-2 convolutions:
    /// `f1 = (f - 1)/2 + 1`, `f2 = (f1 - 1)/2 + 1`, `f3 = (f2 - 1)/2 + 1`.
    /// 100 frames → 13 tokens; 800 frames → 104 tokens.
    public static func audioTokenCount(forFrames frames: Int) -> Int {
        guard frames > 0 else { return 0 }
        let fullChunks = frames / 100
        let rem = frames % 100
        var tokens = fullChunks * 13
        if rem > 0 {
            let c1 = (rem - 1) / 2 + 1
            let c2 = (c1 - 1) / 2 + 1
            let c3 = (c2 - 1) / 2 + 1
            tokens += c3
        }
        return tokens
    }

    /// Extracts one fixed 8-second (`[128, 800]`) log-mel window from 16 kHz mono Float32 PCM.
    /// Audio longer than 8.0 seconds is truncated to the first 8.0 seconds; call across 8 s
    /// slices for multi-window audio.
    public static func extractWindow(samples: [Float]) -> WindowResult {
        extractWindow(samples: samples[...])
    }

    public static func extractWindow(samples: ArraySlice<Float>) -> WindowResult {
        let tables = Tables.shared
        let maxSamples = windowFrames * hopLength // 128,000 samples (8.0 s)
        let clippedCount = min(samples.count, maxSamples)
        guard clippedCount > 0 else {
            return WindowResult(
                mel: [Float](repeating: 0, count: nMels * windowFrames),
                validFrames: 0,
                validAudioTokens: 0
            )
        }

        // Match HuggingFace WhisperFeatureExtractor: center-pad by nFFT/2 (reflect) and drop trailing frame.
        let pad = nFFT / 2 // 200
        let rawFrames = min(windowFrames, clippedCount / hopLength)
        let validFrames = max(1, rawFrames)

        var padded = [Float](repeating: 0, count: clippedCount + 2 * pad)
        let srcStart = samples.startIndex
        for i in 0..<clippedCount {
            padded[pad + i] = samples[srcStart + i]
        }
        // Reflect padding at edges (matches torch.stft(..., center=True, pad_mode='reflect'))
        if clippedCount > 1 {
            for i in 0..<pad {
                let leftIdx = min(clippedCount - 1, pad - i)
                padded[i] = padded[pad + leftIdx]
                let rightIdx = max(0, clippedCount - 2 - i)
                padded[pad + clippedCount + i] = padded[pad + rightIdx]
            }
        }

        // Frame matrix: [validFrames, nFFT] windowed
        var framesMat = [Float](repeating: 0, count: validFrames * nFFT)
        for t in 0..<validFrames {
            let offset = t * hopLength
            let dst = t * nFFT
            padded.withUnsafeBufferPointer { pBuf in
                tables.hann.withUnsafeBufferPointer { hBuf in
                    framesMat.withUnsafeMutableBufferPointer { outBuf in
                        vDSP_vmul(
                            pBuf.baseAddress!.advanced(by: offset), 1,
                            hBuf.baseAddress!, 1,
                            outBuf.baseAddress!.advanced(by: dst), 1,
                            vDSP_Length(nFFT)
                        )
                    }
                }
            }
        }

        // Real & imaginary DFT via BLAS sgemm:
        // Re = framesMat [validFrames, nFFT] * cosTable^T [nFFT, nFreqs] -> [validFrames, nFreqs]
        // Im = framesMat [validFrames, nFFT] * sinTable^T [nFFT, nFreqs] -> [validFrames, nFreqs]
        var realSpec = [Float](repeating: 0, count: validFrames * nFreqs)
        var imagSpec = [Float](repeating: 0, count: validFrames * nFreqs)

        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasTrans,
            Int32(validFrames), Int32(nFreqs), Int32(nFFT),
            1.0,
            framesMat, Int32(nFFT),
            tables.cosTable, Int32(nFFT),
            0.0,
            &realSpec, Int32(nFreqs)
        )
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasTrans,
            Int32(validFrames), Int32(nFreqs), Int32(nFFT),
            1.0,
            framesMat, Int32(nFFT),
            tables.sinTable, Int32(nFFT),
            0.0,
            &imagSpec, Int32(nFreqs)
        )

        // Power spectrum = Re^2 + Im^2 -> [validFrames, nFreqs]
        var powerSpec = [Float](repeating: 0, count: validFrames * nFreqs)
        vDSP_vsq(realSpec, 1, &realSpec, 1, vDSP_Length(realSpec.count))
        vDSP_vsq(imagSpec, 1, &imagSpec, 1, vDSP_Length(imagSpec.count))
        vDSP_vadd(realSpec, 1, imagSpec, 1, &powerSpec, 1, vDSP_Length(powerSpec.count))

        // Mel energies: melValid [nMels, validFrames] = melBank [nMels, nFreqs] * powerSpec^T [nFreqs, validFrames]
        var melValid = [Float](repeating: 0, count: nMels * validFrames)
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasTrans,
            Int32(nMels), Int32(validFrames), Int32(nFreqs),
            1.0,
            tables.melBank, Int32(nFreqs),
            powerSpec, Int32(nFreqs),
            0.0,
            &melValid, Int32(validFrames)
        )

        // log10(max(x, 1e-10)) + global dynamic-range clamp (max - 8.0) + Whisper (x + 4) / 4
        let count = melValid.count
        var maxLog: Float = -.greatestFiniteMagnitude
        melValid.withUnsafeMutableBufferPointer { buf in
            guard let base = buf.baseAddress, count > 0 else { return }
            var minFloor: Float = 1e-10
            vDSP_vthr(base, 1, &minFloor, base, 1, vDSP_Length(count))
            var n = Int32(count)
            vvlog10f(base, base, &n)
            vDSP_maxv(base, 1, &maxLog, vDSP_Length(count))
            var floorLog = maxLog - 8.0
            vDSP_vthr(base, 1, &floorLog, base, 1, vDSP_Length(count))
            var addFour: Float = 4.0
            vDSP_vsadd(base, 1, &addFour, base, 1, vDSP_Length(count))
            var mulQuarter: Float = 0.25
            vDSP_vsmul(base, 1, &mulQuarter, base, 1, vDSP_Length(count))
        }

        let paddedMel: [Float]
        if validFrames == windowFrames {
            paddedMel = melValid
        } else {
            var padded = [Float](repeating: 0, count: nMels * windowFrames)
            let rowBytes = validFrames * MemoryLayout<Float>.size
            melValid.withUnsafeBufferPointer { srcBuf in
                padded.withUnsafeMutableBufferPointer { dstBuf in
                    guard let srcBase = srcBuf.baseAddress, let dstBase = dstBuf.baseAddress else { return }
                    for m in 0..<nMels {
                        _ = memcpy(dstBase.advanced(by: m * windowFrames), srcBase.advanced(by: m * validFrames), rowBytes)
                    }
                }
            }
            paddedMel = padded
        }

        let validTokens = min(maxAudioTokensPerWindow, audioTokenCount(forFrames: validFrames))
        return WindowResult(
            mel: paddedMel,
            validFrames: validFrames,
            validAudioTokens: validTokens
        )
    }
}
