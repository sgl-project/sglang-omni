import Accelerate
import Foundation

/// One Nemotron 3 encoder step. Input: at most `length` 512-dim embeddings (80 ms each).
/// Output: speaker logits every 10 ms (8 per input frame), 8 speakers each.
public protocol DiarStep: AnyObject {
    var length: Int { get }
    func logits(_ frames: [[Float]]) throws -> [[Float]]
}

/// Streaming speaker diarization with Nemotron 3 in low-latency mode.
/// Each step scores 9 encoder frames (0.72 s) plus 4 frames of look-ahead.
/// Output: the probability of each of 8 speakers every 10 ms; speakers are numbered by first arrival.
/// The mel (unnormalised log), the embedder and the speaker cache run on the CPU; the encoder runs in `step`.
public final class Diarization {
    public static let chunk = 9, ahead = 4, stack = 8, hop = 160
    /// The most frames a step takes.
    public static let window = SpeakerCache.cacheLength + SpeakerCache.fifoLength + chunk + ahead
    let step: DiarStep
    let embedder: [Float] // [512][1024]
    let silence: [Float]  // [512]
    let mel = MelStream()
    var cache = SpeakerCache()
    var melFrames: [[Float]] = [] // not yet stacked
    var embeds: [[Float]] = []    // from encoder frame `firstEmbed` on
    var firstEmbed = 0
    var scored = 0                // encoder frames scored
    /// Speaker probabilities every 10 ms, from 10 ms frame `probsBase` of the stream on.
    public private(set) var probs: [[Float]] = []
    public private(set) var probsBase = 0
    public private(set) var busy = 0.0
    /// The second of the stream its first audio is at (begin).
    public private(set) var origin = 0.0

    public init(step: DiarStep, embedder: [Float], silence: [Float]) {
        self.step = step
        self.embedder = embedder
        self.silence = silence
    }

    /// Adds 16 kHz audio and runs the steps it completes.
    public func append(_ samples: [Float]) throws {
        melFrames += mel.push(samples)
        stackFrames()
        while embeds.count - (scored - firstEmbed) >= Self.chunk + Self.ahead {
            try run(chunk: Self.chunk, ahead: Self.ahead)
        }
    }

    /// Scores what is left, without look-ahead.
    public func finish() throws {
        melFrames += mel.finish()
        // feature stacking zero-pads the last group
        melFrames += [[Float]](repeating: [Float](repeating: 0, count: 128), count: (Self.stack - melFrames.count % Self.stack) % Self.stack)
        stackFrames()
        while scored - firstEmbed < embeds.count {
            try run(chunk: min(Self.chunk, embeds.count - (scored - firstEmbed)), ahead: 0)
        }
    }

    func stackFrames() {
        while melFrames.count >= Self.stack {
            let x = Array(melFrames[0..<Self.stack].joined())
            melFrames.removeFirst(Self.stack)
            var y = [Float](repeating: 0, count: 512)
            vDSP_mmul(embedder, 1, x, 1, &y, 1, 512, 1, 1024)
            embeds.append(y)
        }
    }

    func run(chunk: Int, ahead: Int) throws {
        let from = scored - firstEmbed
        let input = cache.embeds + embeds[from..<(from + chunk + ahead)]
        let t0 = Date()
        // The process has no run loop, so without a pool Core ML's outputs would stay until it exits.
        let lg = try autoreleasepool { try step.logits(input) }
        busy += Date().timeIntervalSince(t0)
        let sig = lg.map { $0.map { 1 / (1 + exp(-$0)) } }
        let pooled = (0..<input.count).map { f -> [Float] in
            let start = f * Self.stack
            return (0..<SpeakerCache.speakers).map { k in
                var sum: Float = 0
                for i in 0..<Self.stack {
                    sum += sig[start + i][k]
                }
                return sum / Float(Self.stack)
            }
        }
        let first = (input.count - chunk - ahead) * Self.stack
        probs += sig[first..<(first + chunk * Self.stack)]
        cache.update(input: input, probs: pooled, chunk: chunk, silence: silence)
        scored += chunk
        // the look-ahead frames open the next step; older ones are done
        let done = scored - firstEmbed
        embeds.removeFirst(done)
        firstEmbed += done
    }

    /// Places the first audio at second sec of the stream, before any is added.
    public func begin(at sec: Double) {
        guard probs.isEmpty, scored == 0 else { return }
        probsBase = Int((sec * 100).rounded())
        origin = sec
    }

    /// The probabilities of 10 ms frame f of the stream (from probsBase on).
    public func prob(_ f: Int) -> [Float] { probs[f - probsBase] }

    /// Forgets the probabilities before sec: the open sentence starts there.
    public func drop(before sec: Double) {
        let n = min(probs.count, Int(sec * 100) - probsBase)
        guard n > 0 else { return }
        probs.removeFirst(n)
        probsBase += n
    }

    /// The speaker heard most over [from, to) seconds (an index by arrival), nil for none over 0.5.
    public func speaker(_ from: Double, _ to: Double) -> Int? {
        let a = max(probsBase, Int(from * 100)), b = min(probsBase + probs.count, Int(to * 100))
        guard a < b else { return nil }
        var sum = [Float](repeating: 0, count: SpeakerCache.speakers)
        for f in a..<b { for k in 0..<SpeakerCache.speakers where prob(f)[k] > 0.5 { sum[k] += 1 } }
        guard let best = sum.indices.max(by: { sum[$0] < sum[$1] }), sum[best] > 0 else { return nil }
        return best
    }

    /// Seconds of the stream scored so far.
    public var seconds: Double { Double(probsBase + probs.count) / 100 }
}

/// Nemotron's log-mel, frame by frame as audio arrives: centred 512-point frames every 160 samples (the
/// first padded with zeros before the start), pre-emphasis 0.97, symmetric Hann window of 400, 128 Slaney
/// mel filters on the power, log(x + 2^-24), no normalisation.
public final class MelStream {
    let logMel = LogMel()
    let fft = vDSP.FFT(log2n: 9, radix: .radix2, ofType: DSPSplitComplex.self)!
    var signal: [Float] = [] // pre-emphasised, from sample `base` on
    var base = -LogMel.nFFT / 2
    var last: Float = 0
    var started = false
    var next = 0 // the next frame

    public init() {
        signal = [Float](repeating: 0, count: LogMel.nFFT / 2)
    }

    /// The frames the new samples complete.
    public func push(_ samples: [Float]) -> [[Float]] {
        for s in samples {
            signal.append(started ? s - LogMel.preemphasis * last : s)
            last = s
            started = true
        }
        return frames(limit: base + signal.count)
    }

    /// The remaining frames, with zeros padded after the end.
    public func finish() -> [[Float]] {
        signal += [Float](repeating: 0, count: LogMel.nFFT / 2)
        return frames(limit: base + signal.count)
    }

    /// The log-mel of the 512 samples at p.
    func frame(_ p: UnsafePointer<Float>) -> [Float] {
        let n = LogMel.nFFT, half = n / 2
        var windowed = [Float](repeating: 0, count: n)
        vDSP_vmul(p, 1, logMel.window, 1, &windowed, 1, vDSP_Length(n))
        var re = [Float](repeating: 0, count: half), im = [Float](repeating: 0, count: half)
        var power = [Float](repeating: 0, count: half + 1)
        re.withUnsafeMutableBufferPointer { rp in
            im.withUnsafeMutableBufferPointer { ip in
                var split = DSPSplitComplex(realp: rp.baseAddress!, imagp: ip.baseAddress!)
                windowed.withUnsafeBytes { vDSP_ctoz($0.bindMemory(to: DSPComplex.self).baseAddress!, 2, &split, 1, vDSP_Length(half)) }
                fft.forward(input: split, output: &split)
                // vDSP's real FFT is twice numpy's; DC and Nyquist share element 0
                power[0] = (rp[0] / 2) * (rp[0] / 2)
                power[half] = (ip[0] / 2) * (ip[0] / 2)
                for k in 1..<half { power[k] = (rp[k] / 2) * (rp[k] / 2) + (ip[k] / 2) * (ip[k] / 2) }
            }
        }
        var mel = [Float](repeating: 0, count: LogMel.bins)
        vDSP_mmul(logMel.filters, 1, power, 1, &mel, 1, vDSP_Length(LogMel.bins), 1, vDSP_Length(half + 1))
        return mel.map { log($0 + 5.960_464_5e-08) }
    }

    func frames(limit: Int) -> [[Float]] {
        var out: [[Float]] = []
        while next * LogMel.hop + LogMel.nFFT / 2 <= limit {
            let start = next * LogMel.hop - LogMel.nFFT / 2 - base
            out.append(signal.withUnsafeBufferPointer { frame($0.baseAddress! + start) })
            next += 1
        }
        let keep = next * LogMel.hop - LogMel.nFFT / 2 - base
        if keep > 0 {
            signal.removeFirst(keep)
            base += keep
        }
        return out
    }
}
