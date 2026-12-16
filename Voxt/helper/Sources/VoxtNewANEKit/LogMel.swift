import Accelerate
import Foundation

/// Cohere Transcribe 2's input features, as transformers' CohereAsrFeatureExtractor
/// makes them without dither: pre-emphasis 0.97, a 512-point STFT of 400-sample
/// symmetric Hann windows every 160 samples (centred, zero padded), the power
/// through 128 Slaney mel filters, log(x + 2^-24), then each mel bin normalised
/// over the valid frames (mean 0, standard deviation 1 with ddof 1).
public struct LogMel: Sendable {
    public static let bins = 128
    public static let hop = 160
    static let nFFT = 512
    static let win = 400
    static let preemphasis: Float = 0.97
    static let logGuard: Float = 5.960_464_5e-08
    static let epsilon: Float = 1e-5

    /// The window, zero padded to nFFT around its centre (torch.stft).
    let window: [Float]
    /// Row-major [bins][nFFT/2+1].
    let filters: [Float]

    public init() {
        var w = [Float](repeating: 0, count: Self.nFFT)
        let left = (Self.nFFT - Self.win) / 2
        for n in 0..<Self.win {
            w[left + n] = 0.5 * (1 - cos(2 * .pi * Float(n) / Float(Self.win - 1)))
        }
        window = w
        filters = Self.slaneyFilters(sampleRate: 16000, nFFT: Self.nFFT, bins: Self.bins)
    }

    /// Features of 16 kHz mono audio: time-major [frames][bins] and how many
    /// frames are valid (the rest, past the audio, are zero).
    public func features(_ audio: [Float]) -> (values: [Float], frames: Int, valid: Int) {
        let valid = audio.count / Self.hop
        let frames = audio.count / Self.hop + 1
        let half = Self.nFFT / 2
        var padded = [Float](repeating: 0, count: audio.count + Self.nFFT)
        if !audio.isEmpty {
            padded[half] = audio[0]
            for i in 1..<audio.count { padded[half + i] = audio[i] - Self.preemphasis * audio[i - 1] }
        }
        let nBins = half + 1
        var power = [Float](repeating: 0, count: nBins * frames) // [nBins][frames]
        guard let fft = vDSP.FFT(log2n: vDSP_Length(log2(Double(Self.nFFT))), radix: .radix2, ofType: DSPSplitComplex.self) else {
            return ([Float](repeating: 0, count: frames * Self.bins), frames, valid)
        }
        var windowed = [Float](repeating: 0, count: Self.nFFT)
        var re = [Float](repeating: 0, count: half), im = [Float](repeating: 0, count: half)
        re.withUnsafeMutableBufferPointer { rp in
            im.withUnsafeMutableBufferPointer { ip in
                var split = DSPSplitComplex(realp: rp.baseAddress!, imagp: ip.baseAddress!)
                for f in 0..<frames {
                    padded.withUnsafeBufferPointer { p in
                        vDSP_vmul(p.baseAddress! + f * Self.hop, 1, window, 1, &windowed, 1, vDSP_Length(Self.nFFT))
                    }
                    windowed.withUnsafeBytes { b in
                        vDSP_ctoz(b.bindMemory(to: DSPComplex.self).baseAddress!, 2, &split, 1, vDSP_Length(half))
                    }
                    fft.forward(input: split, output: &split)
                    // vDSP's real FFT is twice numpy's; DC and Nyquist share element 0.
                    let dc = rp[0] / 2, ny = ip[0] / 2
                    power[f] = dc * dc
                    power[half * frames + f] = ny * ny
                    for k in 1..<half {
                        let r = rp[k] / 2, i = ip[k] / 2
                        power[k * frames + f] = r * r + i * i
                    }
                }
            }
        }
        var mel = [Float](repeating: 0, count: Self.bins * frames) // [bins][frames]
        vDSP_mmul(filters, 1, power, 1, &mel, 1, vDSP_Length(Self.bins), vDSP_Length(frames), vDSP_Length(nBins))
        var guardValue = Self.logGuard
        var count = Int32(mel.count)
        mel.withUnsafeMutableBufferPointer { m in
            vDSP_vsadd(m.baseAddress!, 1, &guardValue, m.baseAddress!, 1, vDSP_Length(m.count))
            vvlogf(m.baseAddress!, m.baseAddress!, &count)
        }
        var out = [Float](repeating: 0, count: frames * Self.bins)
        for b in 0..<Self.bins {
            let row = b * frames
            var mean: Float = 0, std: Float = 0
            if valid > 1 {
                for f in 0..<valid { mean += mel[row + f] }
                mean /= Float(valid)
                var ss: Float = 0
                for f in 0..<valid { let d = mel[row + f] - mean; ss += d * d }
                std = (ss / Float(valid - 1)).squareRoot()
            }
            for f in 0..<valid { out[f * Self.bins + b] = (mel[row + f] - mean) / (std + Self.epsilon) }
        }
        return (out, frames, valid)
    }

    /// librosa's Slaney mel filters with Slaney area normalisation, row-major [bins][nFFT/2+1].
    static func slaneyFilters(sampleRate: Int, nFFT: Int, bins: Int) -> [Float] {
        func mel(_ hz: Double) -> Double {
            hz < 1000 ? hz * 3 / 200 : 15 + log(hz / 1000) / (log(6.4) / 27)
        }
        func hz(_ m: Double) -> Double {
            m < 15 ? m * 200 / 3 : 1000 * exp((log(6.4) / 27) * (m - 15))
        }
        let nBins = nFFT / 2 + 1
        let top = mel(Double(sampleRate) / 2)
        let points = (0..<(bins + 2)).map { hz(top * Double($0) / Double(bins + 1)) }
        var out = [Float](repeating: 0, count: bins * nBins)
        for b in 0..<bins {
            let lo = points[b], mid = points[b + 1], hi = points[b + 2]
            let norm = 2 / (hi - lo)
            for k in 0..<nBins {
                let f = Double(sampleRate) * Double(k) / Double(nFFT)
                let w = max(0, min((f - lo) / (mid - lo), (hi - f) / (hi - mid)))
                out[b * nBins + k] = Float(w * norm)
            }
        }
        return out
    }
}
