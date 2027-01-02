import Foundation

/// Lightweight, unconditionally stable 1st-order RC high-pass filter for 16 kHz mono PCM16.
///
/// Strips DC offset and low-frequency vehicle/AC/wind rumble (0–100 Hz, e.g. bus/subway cabin
/// noise) while preserving >95% of speech energy (300–8000 Hz) with zero ringing or latency.
/// Can be used both statefully across consecutive streaming chunks (zero boundary clicks)
/// and one-shot across a complete PCM16 buffer.
public struct PCM16HighPassFilter: Sendable {
    private let alpha: Double
    private var prevX: Double = 0
    private var prevY: Double = 0
    private var hasState: Bool = false

    public init(sampleRate: Double = 16_000, cutoffHz: Double = 100) {
        let sr = max(sampleRate, 1)
        let fc = max(cutoffHz, 1)
        let rc = 1.0 / (2.0 * Double.pi * fc)
        let dt = 1.0 / sr
        self.alpha = rc / (rc + dt)
    }

    public mutating func reset() {
        prevX = 0
        prevY = 0
        hasState = false
    }

    /// Filters little-endian signed 16-bit mono PCM samples in place while carrying filter
    /// state forward so chunked streaming produces bit-identical output to single-pass filtering.
    public mutating func process(_ pcm16: Data) -> Data {
        let sampleCount = pcm16.count / 2
        guard sampleCount > 0 else { return pcm16 }
        var out = Data(count: sampleCount * 2)
        let a = alpha
        var px = prevX
        var py = prevY
        var initialized = hasState

        pcm16.withUnsafeBytes { rawIn in
            out.withUnsafeMutableBytes { rawOut in
                let src = rawIn.bindMemory(to: Int16.self)
                let dst = rawOut.bindMemory(to: Int16.self)
                for i in 0..<sampleCount {
                    let x = Double(Int16(littleEndian: src[i]))
                    let y: Double
                    if !initialized {
                        y = 0
                        initialized = true
                    } else {
                        y = a * (py + x - px)
                    }
                    px = x
                    py = y
                    let clamped = max(-32768.0, min(32767.0, y.rounded()))
                    dst[i] = Int16(clamped).littleEndian
                }
            }
        }

        prevX = px
        prevY = py
        hasState = initialized
        return out
    }

    /// One-shot convenience helper for filtering a complete 16 kHz mono PCM16 buffer.
    public static func filter(_ pcm16: Data, sampleRate: Double = 16_000, cutoffHz: Double = 100) -> Data {
        var f = PCM16HighPassFilter(sampleRate: sampleRate, cutoffHz: cutoffHz)
        return f.process(pcm16)
    }
}

/// Fourth-order Butterworth high-pass filter (−24 dB/octave, two cascaded transposed
/// direct-form II biquad sections) matching `Voxt/internal/dsp/highpass.go`.
///
/// Aggressively strips heavy 0–140 Hz cabin/AC/handling rumble while leaving speech
/// formants (300–8000 Hz) intact. Chunked streaming is bit-identical to single-pass
/// filtering once the first chunk contains at least 20 ms of audio.
public struct PCM16ButterworthHPF: Sendable {
    private struct Biquad: Sendable {
        let b0: Double
        let b1: Double
        let b2: Double
        let a1: Double
        let a2: Double
        var s1: Double = 0
        var s2: Double = 0

        init(sampleRate: Double, cutoffHz: Double, q: Double) {
            let w = 2.0 * Double.pi * cutoffHz / sampleRate
            let cw = cos(w)
            let alpha = sin(w) / (2.0 * q)
            let a0 = 1.0 + alpha
            self.b0 = ((1.0 + cw) / 2.0) / a0
            self.b1 = -(1.0 + cw) / a0
            self.b2 = ((1.0 + cw) / 2.0) / a0
            self.a1 = (-2.0 * cw) / a0
            self.a2 = (1.0 - alpha) / a0
        }

        mutating func step(_ x: Double) -> Double {
            let y = b0 * x + s1
            s1 = b1 * x - a1 * y + s2
            s2 = b2 * x - a2 * y
            return y
        }

        mutating func settle(_ x0: Double) {
            s2 = b2 * x0
            s1 = b1 * x0 + s2
        }

        mutating func reset() {
            s1 = 0
            s2 = 0
        }
    }

    private static let butterworthQ: (Double, Double) = (0.5411961001461970, 1.3065629648763766)
    private static let primeSamples = 320 // 20 ms @ 16 kHz

    private var s0: Biquad
    private var s1: Biquad
    private var primed = false

    public init(sampleRate: Double = 16_000, cutoffHz: Double = 140) {
        let sr = max(sampleRate, 1)
        let fc = min(max(cutoffHz, 1), sr / 5.0)
        self.s0 = Biquad(sampleRate: sr, cutoffHz: fc, q: Self.butterworthQ.0)
        self.s1 = Biquad(sampleRate: sr, cutoffHz: fc, q: Self.butterworthQ.1)
    }

    public mutating func reset() {
        s0.reset()
        s1.reset()
        primed = false
    }

    public mutating func process(_ pcm16: Data) -> Data {
        let count = pcm16.count / 2
        guard count > 0 else { return Data() }
        var out = Data(count: count * 2)
        var sec0 = s0
        var sec1 = s1
        var isPrimed = primed

        pcm16.withUnsafeBytes { rawIn in
            out.withUnsafeMutableBytes { rawOut in
                let src = rawIn.bindMemory(to: Int16.self)
                let dst = rawOut.bindMemory(to: Int16.self)
                if !isPrimed {
                    isPrimed = true
                    let k = min(count, Self.primeSamples)
                    var sum = 0.0
                    for i in 0..<k {
                        sum += Double(Int16(littleEndian: src[i]))
                    }
                    sec0.settle(sum / Double(k))
                }
                for i in 0..<count {
                    let x = Double(Int16(littleEndian: src[i]))
                    let y = sec1.step(sec0.step(x))
                    let rounded = y.isNaN ? 0.0 : y.rounded()
                    let clamped = max(-32768.0, min(32767.0, rounded))
                    dst[i] = Int16(clamped).littleEndian
                }
            }
        }

        s0 = sec0
        s1 = sec1
        primed = isPrimed
        return out
    }

    public static func filter(_ pcm16: Data, sampleRate: Double = 16_000, cutoffHz: Double = 140) -> Data {
        var f = PCM16ButterworthHPF(sampleRate: sampleRate, cutoffHz: cutoffHz)
        return f.process(pcm16)
    }
}

/// Causal sliding speech-gated soft AGC and −3 dBFS peak limiter for 16 kHz mono PCM16.
///
/// Tracks 20 ms frame RMS over a 1.5 s sliding window (p10 floor, p90 speech) so silence
/// pauses and loud noise floors are never pumped upward, while quiet mobile speech is
/// lifted smoothly toward −20 dBFS and loud close-mic speech is gently attenuated.
public struct StreamingSoftAGC: Sendable {
    private let sampleRate: Int
    private let frameSamples: Int
    private let maxFrames: Int
    private let ceilingLinear: Double
    private let limiterRelease: Double

    private var levelsDB: [Double] = []
    private var currentGainDB: Double = 0
    private var limiterGain: Double = 1.0
    private var activeGainSumDB: Double = 0
    private var activeGainCount: Int = 0
    private var speechAnchorDB: Double = -120.0
    private var hasSnappedInitialGain = false

    public private(set) var lastAppliedGainDB: Double = 0
    public private(set) var floorEstimateDB: Double = -62.0
    public private(set) var speechEstimateDB: Double = -32.0

    public var meanAppliedGainDB: Double {
        activeGainCount > 0 ? activeGainSumDB / Double(activeGainCount) : 0
    }

    public init(sampleRate: Int = 16_000) {
        let sr = max(sampleRate, 1_000)
        self.sampleRate = sr
        self.frameSamples = max(sr / 50, 1) // 20 ms
        self.maxFrames = 75 // 1.5 s sliding window
        self.ceilingLinear = pow(10.0, -3.0 / 20.0)
        self.limiterRelease = 1.0 - exp(-1000.0 / (50.0 * Double(sr)))
    }

    public mutating func reset() {
        levelsDB.removeAll(keepingCapacity: true)
        currentGainDB = 0
        limiterGain = 1.0
        activeGainSumDB = 0
        activeGainCount = 0
        speechAnchorDB = -120.0
        hasSnappedInitialGain = false
        lastAppliedGainDB = 0
        floorEstimateDB = -62.0
        speechEstimateDB = -32.0
    }

    /// Processes a chunk of little-endian 16-bit mono PCM and returns `(leveledPCM, chunkRMSDB)`.
    public mutating func processWithLevel(_ pcm16: Data) -> (Data, Double) {
        let count = pcm16.count / 2
        guard count > 0 else { return (pcm16, -100.0) }

        var sumSqAll = 0.0
        var maxAbsAll = 0.0
        pcm16.withUnsafeBytes { raw in
            let ptr = raw.bindMemory(to: Int16.self)
            var idx = 0
            while idx < count {
                let end = min(idx + frameSamples, count)
                var frameSq = 0.0
                for j in idx..<end {
                    let v = Double(Int16(littleEndian: ptr[j])) / 32768.0
                    let s = v * v
                    frameSq += s
                    sumSqAll += s
                    let a = abs(v)
                    if a > maxAbsAll { maxAbsAll = a }
                }
                let frameLen = end - idx
                if frameLen >= max(frameSamples / 2, 1) {
                    let rms = sqrt(frameSq / Double(frameLen))
                    let db = max(20.0 * log10(max(rms, 1e-6)), -120.0)
                    levelsDB.append(db)
                    if levelsDB.count > maxFrames {
                        levelsDB.removeFirst(levelsDB.count - maxFrames)
                    }
                }
                idx = end
            }
        }
        guard maxAbsAll > 1e-6 else {
            lastAppliedGainDB = 0
            return (pcm16, -100.0)
        }
        let chunkRMSDB = max(20.0 * log10(sqrt(sumSqAll / Double(count))), -100.0)

        let sorted = levelsDB.sorted()
        let p10 = sorted.isEmpty ? -60.0 : sorted[Int(0.10 * Double(sorted.count - 1))]
        let p90 = sorted.isEmpty ? -60.0 : sorted[Int(0.90 * Double(sorted.count - 1))]
        floorEstimateDB = p10

        let hasContrastSpeech = p90 > -55.0 && (p90 - p10) >= 4.0
        let hasImmediateQuietSpeech = levelsDB.count <= 30 && p90 > -50.0 && p90 < -22.0 && p10 <= -36.0
        let speechActive = hasContrastSpeech || hasImmediateQuietSpeech

        let effectiveSpeech: Double
        if speechActive {
            let chunkSec = Double(count) / Double(sampleRate)
            if p90 > speechAnchorDB {
                speechAnchorDB = p90
            } else if speechAnchorDB > -120.0 {
                speechAnchorDB = max(p90, speechAnchorDB - 0.5 * chunkSec)
            }
            effectiveSpeech = max(p90, speechAnchorDB)
        } else {
            effectiveSpeech = p90
        }
        speechEstimateDB = effectiveSpeech

        let targetGainDB: Double
        if !speechActive {
            targetGainDB = 0.0
        } else if effectiveSpeech > -12.0 {
            targetGainDB = max(-6.0, -12.0 - effectiveSpeech)
        } else if p10 >= -36.0 {
            targetGainDB = 0.0
        } else {
            let maxUpDB: Double
            if p10 <= -45.0 {
                maxUpDB = 18.0
            } else {
                let t = (p10 - (-45.0)) / (-36.0 - (-45.0))
                maxUpDB = 18.0 * max(0.0, 1.0 - t)
            }
            let desired = -20.0 - effectiveSpeech
            targetGainDB = desired > 0 ? min(maxUpDB, desired) : 0.0
        }

        let alpha: Double
        if !hasSnappedInitialGain && speechActive {
            hasSnappedInitialGain = true
            alpha = 0.85
        } else {
            alpha = targetGainDB < currentGainDB ? 0.55 : 0.35
        }
        currentGainDB = currentGainDB * (1.0 - alpha) + targetGainDB * alpha
        lastAppliedGainDB = currentGainDB
        if speechActive {
            activeGainSumDB += currentGainDB
            activeGainCount += 1
        }

        let linear = pow(10.0, currentGainDB / 20.0)
        let ceil = ceilingLinear
        let rel = limiterRelease
        var lim = limiterGain
        var out = Data(count: count * 2)
        pcm16.withUnsafeBytes { rawIn in
            out.withUnsafeMutableBytes { rawOut in
                let src = rawIn.bindMemory(to: Int16.self)
                let dst = rawOut.bindMemory(to: Int16.self)
                for i in 0..<count {
                    let v = (Double(Int16(littleEndian: src[i])) / 32768.0) * linear
                    let a = abs(v)
                    let needed = a > ceil ? (ceil / a) : 1.0
                    if needed < lim {
                        lim = needed
                    } else {
                        lim += (needed - lim) * rel
                    }
                    let scaled = (v * lim * 32768.0).rounded()
                    let clamped = max(-32768.0, min(32767.0, scaled))
                    dst[i] = Int16(clamped).littleEndian
                }
            }
        }
        limiterGain = lim
        return (out, chunkRMSDB)
    }

    public mutating func process(_ pcm16: Data) -> Data {
        processWithLevel(pcm16).0
    }
}
