import Foundation

/// Cuts 16 kHz mono float audio into fixed frames of little-endian PCM16
/// (capture.pcm) and meters it (capture.level). Pure, so tests cover it.
public struct PCMFramer: Sendable {
    public let sampleRate: Int
    public let frameSamples: Int
    public let levelSamples: Int

    private var pending: [Int16] = []
    private var seq = 0
    private var total = 0
    private var meter: LevelMeter

    public struct Frame: Sendable, Equatable {
        public var seq: Int
        /// Sample offset of the frame's first sample since the start.
        public var offset: Int
        public var pcm: Data
    }

    public struct Level: Sendable, Equatable {
        /// Seconds since the start, at the end of the window.
        public var seconds: Double
        /// RMS and peak in dBFS (-120 for silence).
        public var rms: Double
        public var peak: Double
    }

    public init(sampleRate: Int = 16000, frameMs: Int = 100, levelHz: Int = 20) {
        self.sampleRate = sampleRate
        frameSamples = max(1, sampleRate * frameMs / 1000)
        levelSamples = max(1, sampleRate / max(1, levelHz))
        meter = LevelMeter(sampleRate: sampleRate, windowSamples: levelSamples)
        pending.reserveCapacity(frameSamples * 2)
    }

    /// Adds samples; returns the frames and levels they complete.
    public mutating func push(_ samples: UnsafeBufferPointer<Float>) -> (frames: [Frame], levels: [Level]) {
        var frames: [Frame] = []
        var levels: [Level] = []
        for v in samples {
            let c = max(-1, min(1, v))
            pending.append(Int16(c * 32767))
            total += 1
            if let l = meter.add(c) { levels.append(l) }
            if pending.count >= frameSamples {
                frames.append(makeFrame(count: frameSamples))
            }
        }
        return (frames, levels)
    }

    public mutating func push(_ samples: [Float]) -> (frames: [Frame], levels: [Level]) {
        samples.withUnsafeBufferPointer { push($0) }
    }

    /// The partial last frame, if any (at stop).
    public mutating func flush() -> Frame? {
        pending.isEmpty ? nil : makeFrame(count: pending.count)
    }

    public var samplesSeen: Int { total }

    private mutating func makeFrame(count: Int) -> Frame {
        let chunk = pending.prefix(count)
        var data = Data(capacity: count * 2)
        for s in chunk {
            let le = s.littleEndian
            withUnsafeBytes(of: le) { data.append(contentsOf: $0) }
        }
        let f = Frame(seq: seq, offset: total - pending.count, pcm: data)
        pending.removeFirst(count)
        seq += 1
        return f
    }

    static func db(_ x: Double) -> Double {
        x <= 1e-6 ? -120 : max(-120, (20 * log10(x) * 10).rounded() / 10)
    }
}

/// capture.level's meter: RMS and peak over every windowSamples samples.
public struct LevelMeter: Sendable {
    public let sampleRate: Int
    public let windowSamples: Int
    private var n = 0
    private var sum: Double = 0
    private var peak: Float = 0
    private var total = 0

    public init(sampleRate: Int, windowSamples: Int) {
        self.sampleRate = sampleRate
        self.windowSamples = max(1, windowSamples)
    }

    /// One sample in [-1, 1]; the level of the window it completes.
    public mutating func add(_ c: Float) -> PCMFramer.Level? {
        sum += Double(c * c)
        peak = max(peak, abs(c))
        n += 1
        total += 1
        guard n >= windowSamples else { return nil }
        defer { (n, sum, peak) = (0, 0, 0) }
        return PCMFramer.Level(seconds: Double(total) / Double(sampleRate),
                               rms: PCMFramer.db(sqrt(sum / Double(n))), peak: PCMFramer.db(Double(peak)))
    }

    /// The levels of PCM16 LE samples.
    public mutating func add(pcm: Data) -> [PCMFramer.Level] {
        var out: [PCMFramer.Level] = []
        pcm.withUnsafeBytes { raw in
            for i in 0..<(raw.count / 2) {
                if let l = add(Float(Int16(littleEndian: raw.loadUnaligned(fromByteOffset: 2 * i, as: Int16.self))) / 32767) { out.append(l) }
            }
        }
        return out
    }
}
