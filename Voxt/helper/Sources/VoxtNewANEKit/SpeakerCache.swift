import Foundation

/// Streaming state of Nemotron 3 diarization in low-latency mode (Nemotron3DiarizationSpeakerCache in transformers).
/// It holds the Arrival-Order Speaker Cache and a FIFO of recent encoder frames (80 ms each).
/// Each step attends to both before its chunk. Per encoder frame: a 512-float embedding and 8 speaker probabilities.
public struct SpeakerCache: Sendable {
    public static let speakers = 8, cacheLength = 264, fifoLength = 264
    static let updatePeriod = 222, silenceFrames = 1
    static let threshold: Float = 0.25, latestBoost: Float = 0.05
    // budget = 264 / 8 - 1 = 32 frames a speaker
    static let minPositive = 16, strongBoosted = 24, weakBoosted = 48

    public private(set) var cache: [[Float]] = []
    var cacheProbs: [[Float]] = []
    public private(set) var fifo: [[Float]] = []
    var compressed = false

    public init() {}

    /// The frames a step attends to before its chunk.
    public var embeds: [[Float]] { cache + fifo }

    /// Appends the step's chunk to the FIFO. When the FIFO overflows, moves its oldest frames to the cache.
    /// input: all frames of the step (cache, FIFO, chunk, look-ahead).
    /// probs: their speaker probabilities (the 10 ms sigmoids averaged per encoder frame).
    public mutating func update(input: [[Float]], probs: [[Float]], chunk: Int, silence: [Float]) {
        let nc = cache.count, nf = fifo.count, start = nc + nf
        var f = fifo + input[start..<(start + chunk)]
        let popped = f.count <= Self.fifoLength ? 0 : min(max(Self.updatePeriod, f.count - Self.fifoLength), f.count)
        if popped > 0 {
            let fifoProbs = Array(probs[nc..<(nc + nf)]) + probs[start..<(start + chunk)]
            let stored = compressed ? cacheProbs : Array(probs[0..<nc])
            var e = cache + f[0..<popped], p = stored + fifoProbs[0..<popped]
            f = Array(f[popped...])
            if e.count > Self.cacheLength {
                (e, p) = Self.compress(e, p, silence)
                compressed = true
            }
            cache = e
            cacheProbs = p
        }
        fifo = f
    }

    /// Per-frame, per-speaker scores used to pick cache frames; -inf where the speaker is not confident.
    static func scores(_ probs: [[Float]]) -> [[Float]] {
        let lg = Float(log(0.5))
        var s = probs.map { p -> [Float] in
            let lc = p.map { log(max(1 - $0, threshold)) }
            let sum = lc.reduce(0, +)
            return (0..<speakers).map { k in p[k] > 0.5 ? log(max(p[k], threshold)) - lc[k] + sum - lg : -.infinity }
        }
        for k in 0..<speakers {
            let positive = s.reduce(0) { $0 + ($1[k] > 0 ? 1 : 0) }
            guard positive >= minPositive else { continue }
            for n in s.indices where !(s[n][k] > 0) && probs[n][k] > 0.5 { s[n][k] = -.infinity }
        }
        return s
    }

    /// Adds boost to each speaker's top `count` scores.
    static func boost(_ s: inout [[Float]], _ count: Int, _ boost: Float) {
        for k in 0..<speakers {
            let top = s.indices.sorted { s[$0][k] > s[$1][k] }.prefix(count)
            for n in top { s[n][k] += boost }
        }
    }

    /// Keeps the cacheLength highest-scoring frames, grouped by speaker in arrival order,
    /// plus silenceFrames silence slots per speaker.
    static func compress(_ embeds: [[Float]], _ probs: [[Float]], _ silence: [Float]) -> ([[Float]], [[Float]]) {
        let n = embeds.count
        var s = scores(probs)
        for i in cacheLength..<n { for k in 0..<speakers { s[i][k] += latestBoost } }
        boost(&s, strongBoosted, Float(-2 * log(0.5)))
        boost(&s, weakBoosted, Float(-log(0.5)))
        s.append([Float](repeating: .infinity, count: speakers)) // the silence slot
        let scored = n + silenceFrames, sentinel = scored * speakers
        var flat: [(Float, Int)] = []
        flat.reserveCapacity(sentinel)
        for k in 0..<speakers { for i in 0..<scored { flat.append((s[i][k], k * scored + i)) } }
        let top = flat.sorted { $0.0 > $1.0 }.prefix(cacheLength)
        let picked = top.map { $0.0 == -.infinity ? sentinel : $0.1 }.sorted()
        let e = embeds + [silence], p = probs + [[Float](repeating: 0, count: speakers)]
        let frames = picked.map { $0 == sentinel ? n : min($0 % scored, n) }
        return (frames.map { e[$0] }, frames.map { p[$0] })
    }
}
