import Foundation

/// The system's sound by host time, for the microphone's echo canceller.
/// capture.system writes each converted buffer as soon as it has it (well
/// before the microphone hears it: its output's latency is ahead of the
/// speakers); the microphone reads the stretch each of its frames needs
/// (EchoFeed). Gaps read as silence. Thread-safe.
///
/// Samples are kept on the host clock (ms × rate / 1000), and each buffer
/// goes on right after the one before unless its time stamp is further
/// than HostAnchor.breakMs from there (a restart, a dropout): the stamps
/// jitter by a few samples, and a reference with a few samples missed or
/// doubled every 10 ms is one the canceller's filter cannot follow.
public final class EchoReference: @unchecked Sendable {
    /// How much of the past it keeps, in ms.
    public static let keepMs = 3000

    private let lock = NSLock()
    /// The writer's rate; nil while no capture.system runs.
    private var rate: Int?
    /// Runs of samples, oldest first, by their first sample's index.
    private var runs: [(start: Int, samples: [Float])] = []
    /// Where the next buffer goes when its stamp agrees.
    private var next: Int?

    public init() {}

    /// A capture.system started at sampleRate.
    public func open(sampleRate: Int) {
        lock.withLock {
            rate = sampleRate
            runs = []
            next = nil
        }
    }

    /// It ended: the microphone records without a reference again.
    public func close() {
        lock.withLock {
            rate = nil
            runs = []
            next = nil
        }
    }

    /// samples, the first in the air at host time ms.
    public func write(_ samples: UnsafeBufferPointer<Float>, hostMs ms: Double) {
        lock.withLock {
            guard let rate, !samples.isEmpty else { return }
            let start = Self.follow(next, Self.index(ms, rate), rate)
            if let last = runs.last, last.start + last.samples.count == start {
                runs[runs.count - 1].samples.append(contentsOf: samples)
            } else {
                runs.append((start, Array(samples)))
            }
            next = start + samples.count
            let oldest = start + samples.count - Self.keepMs * rate / 1000
            runs.removeAll { $0.start + $0.samples.count < oldest }
            if let first = runs.first, first.start < oldest {
                runs[0] = (oldest, Array(first.samples[(oldest - first.start)...]))
            }
        }
    }

    /// count samples from index start, silence where none was written; nil
    /// while no capture.system runs at sampleRate.
    func read(from start: Int, count: Int, sampleRate: Int) -> [Float]? {
        lock.withLock {
            guard let rate, rate == sampleRate else { return nil }
            var out = [Float](repeating: 0, count: count)
            for r in runs {
                let lo = max(start, r.start), hi = min(start + count, r.start + r.samples.count)
                if lo < hi {
                    out.replaceSubrange((lo - start)..<(hi - start), with: r.samples[(lo - r.start)..<(hi - r.start)])
                }
            }
            return out
        }
    }

    static func index(_ ms: Double, _ rate: Int) -> Int {
        Int((ms * Double(rate) / 1000).rounded())
    }

    /// stamped, unless it is within HostAnchor.breakMs of expected.
    static func follow(_ expected: Int?, _ stamped: Int, _ rate: Int) -> Int {
        guard let expected, abs(stamped - expected) <= Int(HostAnchor.breakMs) * rate / 1000 else { return stamped }
        return expected
    }
}

/// Runs a microphone recording's frames through an echo canceller, 10 ms
/// at a time, each block after the reference from leadMs later than it,
/// the reference read on from where the last frame's ended (as
/// EchoReference writes it). The canceller must have the sound before its
/// echo (AEC3 finds an echo later than its reference, not an earlier one):
/// the tracks are aligned to within the speakers-to-microphone lag (1.7 ms
/// on a MacBook Pro), which a device's latency reported a little high
/// would undo, so each block goes with the system's sound from leadMs
/// ahead of it, and AEC3 finds the rest of the delay itself. That sound is
/// there already: capture.system has it before the speakers play it.
public struct EchoFeed {
    public static let leadMs = 20.0

    /// The reference index of the next microphone sample.
    private var next: Int?

    public init() {}

    /// The frame (PCM16 LE, its first sample in the air at hostMs) with
    /// the echo cancelled, or nil when there is no reference (no
    /// capture.system running): the frame goes out as it is. process
    /// takes a block's reference and cancels its echo in the block.
    public mutating func cancel(_ pcm: Data, hostMs: Double, sampleRate: Int, reference: EchoReference,
                                process: (UnsafePointer<Float>, UnsafeMutablePointer<Float>) -> Void) -> Data? {
        let block = sampleRate / 100
        let count = pcm.count / 2
        let blocks = (count + block - 1) / block
        let start = EchoReference.follow(next, EchoReference.index(hostMs + Self.leadMs, sampleRate), sampleRate)
        guard count > 0, var ref = reference.read(from: start, count: blocks * block, sampleRate: sampleRate) else {
            next = nil
            return nil
        }
        next = start + count
        // A frame cut short (at a stop, before a break) ends in a padded block.
        var mic = [Float](repeating: 0, count: blocks * block)
        pcm.withUnsafeBytes { raw in
            for i in 0..<count { mic[i] = Float(Int16(littleEndian: raw.loadUnaligned(fromByteOffset: 2 * i, as: Int16.self))) / 32767 }
        }
        ref.withUnsafeMutableBufferPointer { r in
            mic.withUnsafeMutableBufferPointer { m in
                for b in 0..<blocks { process(r.baseAddress! + b * block, m.baseAddress! + b * block) }
            }
        }
        var out = Data(count: 2 * count)
        out.withUnsafeMutableBytes { raw in
            for i in 0..<count {
                raw.storeBytes(of: Int16(max(-1, min(1, mic[i])) * 32767).littleEndian, toByteOffset: 2 * i, as: Int16.self)
            }
        }
        return out
    }
}
