import Foundation

/// The system's sound by host time, for the microphone's echo canceller.
/// capture.system writes each converted buffer as soon as it has it (well
/// before the microphone hears it: its output's latency is ahead of the
/// speakers); the microphone reads the stretch each of its frames needs
/// (EchoFeed). Gaps read as silence. Thread-safe.
///
/// Samples are kept on the host clock (ms × rate / 1000) in a ring of the
/// last keepMs, each buffer right after the one before (StreamFollower):
/// the stamps jitter by a few samples, and a reference with a few samples
/// missed or doubled every 10 ms is one the canceller's filter cannot
/// follow. A buffer stamped before the end of what is kept (the output
/// moved to a device of less latency) replaces what was kept from there on.
public final class EchoReference: @unchecked Sendable {
    /// How much of the past it keeps, in ms.
    public static let keepMs = 3000

    private let lock = NSLock()
    /// The writer's rate; nil while no capture.system runs.
    private var rate: Int?
    private var ring: [Float] = []
    /// One past the index of the last sample written, and how many before
    /// it the ring holds.
    private var end = 0
    private var filled = 0
    private var place = StreamFollower()

    public init() {}

    /// A capture.system started at sampleRate.
    public func open(sampleRate: Int) {
        lock.withLock {
            rate = sampleRate
            ring = [Float](repeating: 0, count: Self.keepMs * sampleRate / 1000)
            (end, filled, place) = (0, 0, StreamFollower())
        }
    }

    /// It ended: the microphone records without a reference again.
    public func close() {
        lock.withLock {
            rate = nil
            ring = []
            (end, filled, place) = (0, 0, StreamFollower())
        }
    }

    /// samples, the first in the air at host time ms.
    public func write(_ samples: UnsafeBufferPointer<Float>, hostMs ms: Double) {
        lock.withLock {
            guard let rate, !samples.isEmpty, !ring.isEmpty else { return }
            let start = place.place(stamped: Self.index(ms, rate), count: samples.count, rate: rate)
            let n = ring.count
            ring.withUnsafeMutableBufferPointer { ring in
                if filled == 0 || start < end - filled || start > end + n {
                    filled = 0 // nothing kept touches it
                } else if start < end {
                    filled -= end - start // back in time: what was kept from start on goes
                } else {
                    for i in end..<start { ring[i % n] = 0 } // a gap: silence
                    filled += start - end
                }
                var at = start % n
                for v in samples {
                    ring[at] = v
                    at = at + 1 == n ? 0 : at + 1
                }
            }
            end = start + samples.count
            filled = min(ring.count, filled + samples.count)
        }
    }

    /// count samples from index start, silence where none was written, and
    /// whether what was written ends inside them (the reference is late);
    /// nil while no capture.system runs at sampleRate.
    func read(from start: Int, count: Int, sampleRate: Int) -> (samples: [Float], late: Bool)? {
        lock.withLock {
            guard let rate, rate == sampleRate else { return nil }
            var out = [Float](repeating: 0, count: count)
            let lo = max(start, end - filled), hi = min(start + count, end)
            if lo < hi {
                ring.withUnsafeBufferPointer { ring in
                    for i in lo..<hi { out[i - start] = ring[i % ring.count] }
                }
            }
            return (out, filled > 0 && end > start && end < start + count)
        }
    }

    static func index(_ ms: Double, _ rate: Int) -> Int {
        Int((ms * Double(rate) / 1000).rounded())
    }
}

/// Where each buffer of a stream goes on the host clock (as a sample
/// index): right after the one before, as the time stamps jitter by a
/// fraction of a millisecond, unless a stamp is further than
/// HostAnchor.breakMs from there (a restart, a dropout). The device's clock
/// and the host's drift apart (a USB microphone's by up to about 100 ppm:
/// 20 ms in 3 minutes), so when the stamps stay off by more than a
/// millisecond, the place moves toward them a sample at a time, a drift
/// the canceller follows, before the drift could use up EchoFeed.leadMs.
public struct StreamFollower: Sendable {
    /// Where the next buffer goes when its stamp agrees.
    public private(set) var next: Int?
    /// The stamps' offset from next, smoothed, in samples.
    private var offset = 0.0

    public init() {}

    public mutating func place(stamped: Int, count: Int, rate: Int) -> Int {
        var start = stamped
        if let next, abs(stamped - next) <= Int(HostAnchor.breakMs) * rate / 1000 {
            offset += (Double(stamped - next) - offset) * 0.05
            let limit = Double(rate) / 1000 // 1 ms
            let step = offset > limit ? 1 : offset < -limit ? -1 : 0
            start = next + step
            offset -= Double(step)
        } else {
            offset = 0
        }
        next = start + count
        return start
    }
}

/// Runs a microphone recording's frames through an echo canceller, 10 ms
/// at a time, each block after the reference from leadMs later than it,
/// the reference read on from where the last frame's ended (as
/// EchoReference writes it, StreamFollower). The canceller must have the
/// sound before its echo (AEC3 finds an echo later than its reference, not
/// an earlier one): the tracks are aligned to within the
/// speakers-to-microphone lag (1.7 ms on a MacBook Pro), which a device's
/// latency reported a little high would undo, so each block goes with the
/// system's sound from leadMs ahead of it, and AEC3 finds the rest of the
/// delay itself. That sound is there already: capture.system has it
/// before the speakers play it (130 ms before it is needed on a MacBook
/// Pro; lateFrames counts the frames it was not).
///
/// The canceller's output is its input from latency samples before (AEC3
/// works in blocks of its own), so every frame goes through it, with
/// silence for a reference where there is none, and goes out that much
/// later in time: a frame with no reference as heard, held back as much.
/// The microphone's recording stays in line with the system's. After a
/// break the canceller first takes silence, so the audio before the break
/// does not come out after it.
///
/// Frames are whole 10 ms blocks but for the one cut short at a break or a
/// stop (padded with silence), which a break follows.
public struct EchoFeed {
    public static let leadMs = 20.0

    /// How late the canceller's output is, in samples.
    public let latency: Int
    /// Frames whose reference ended inside them, and breaks.
    public private(set) var lateFrames = 0
    public private(set) var breaks = 0
    private var place = StreamFollower()
    private var hadReference = false
    /// The microphone's last latency samples, and where the next frame
    /// starts when it follows on.
    private var held: [Int16]
    private var heldUntilMs: Double?

    public init(latency: Int = 0) {
        self.latency = max(0, latency)
        held = Array(repeating: 0, count: self.latency)
    }

    /// A frame out of the canceller: data, the frame as heard (both from
    /// latency samples before the frame in), their first sample's time,
    /// and whether data has the echo cancelled (there was a reference).
    public struct Frame {
        public var data: Data
        public var heard: Data
        public var hostMs: Double
        public var cancelled: Bool
    }

    /// A new canceller (the microphone changed) goes on from the audio
    /// before it: its first latency samples out are the last ones heard.
    public func prime(_ process: (UnsafePointer<Float>, UnsafeMutablePointer<Float>) -> Void, sampleRate: Int) {
        let block = sampleRate / 100, blocks = (latency + block - 1) / block
        guard blocks > 0 else { return }
        var mic = [Float](repeating: 0, count: blocks * block - latency) + held.map { Float($0) / 32767 }
        var silence = [Float](repeating: 0, count: blocks * block)
        silence.withUnsafeMutableBufferPointer { r in
            mic.withUnsafeMutableBufferPointer { m in
                for b in 0..<blocks { process(r.baseAddress! + b * block, m.baseAddress! + b * block) }
            }
        }
    }

    /// The frame (PCM16 LE, its first sample in the air at hostMs) through
    /// the canceller: process takes a block's reference and cancels its
    /// echo in the block.
    public mutating func cancel(_ pcm: Data, hostMs: Double, sampleRate: Int, reference: EchoReference,
                                process: (UnsafePointer<Float>, UnsafeMutablePointer<Float>) -> Void) -> Frame {
        let block = sampleRate / 100
        let count = pcm.count / 2
        let blocks = (count + block - 1) / block
        let outMs = hostMs - Double(latency) * 1000 / Double(sampleRate)
        guard count > 0 else { return Frame(data: pcm, heard: pcm, hostMs: outMs, cancelled: false) }
        var input = [Int16](repeating: 0, count: count)
        pcm.withUnsafeBytes { raw in
            for i in 0..<count { input[i] = Int16(littleEndian: raw.loadUnaligned(fromByteOffset: 2 * i, as: Int16.self)) }
        }
        if let until = heldUntilMs, abs(hostMs - until) > HostAnchor.breakMs {
            // A break: neither the heard copy nor the canceller goes on from the audio before it.
            breaks += 1
            held = Array(repeating: 0, count: latency)
            var silence = [Float](repeating: 0, count: block), quiet = [Float](repeating: 0, count: block)
            for _ in 0..<((latency + block - 1) / block) { process(&silence, &quiet) }
        }
        let joined = held + input
        held = Array(joined.suffix(latency))
        heldUntilMs = hostMs + Double(count) * 1000 / Double(sampleRate)

        let stamped = EchoReference.index(hostMs + Self.leadMs, sampleRate)
        if !hadReference { place = StreamFollower() } // the system's capture (re)started
        let start = place.place(stamped: stamped, count: count, rate: sampleRate)
        let found = reference.read(from: start, count: blocks * block, sampleRate: sampleRate)
        hadReference = found != nil
        if found?.late == true { lateFrames += 1 }
        var ref = found?.samples ?? [Float](repeating: 0, count: blocks * block)
        var mic = [Float](repeating: 0, count: blocks * block)
        for i in 0..<count { mic[i] = Float(input[i]) / 32767 }
        ref.withUnsafeMutableBufferPointer { r in
            mic.withUnsafeMutableBufferPointer { m in
                for b in 0..<blocks { process(r.baseAddress! + b * block, m.baseAddress! + b * block) }
            }
        }
        let heard = Self.pcm(joined[..<count])
        guard found != nil else { return Frame(data: heard, heard: heard, hostMs: outMs, cancelled: false) }
        return Frame(data: Self.pcm(mic[..<count].map { Int16((max(-1, min(1, $0)) * 32767).rounded()) }), heard: heard, hostMs: outMs, cancelled: true)
    }

    private static func pcm<S: Collection>(_ samples: S) -> Data where S.Element == Int16 {
        var out = Data(count: 2 * samples.count)
        out.withUnsafeMutableBytes { raw in
            for (i, v) in samples.enumerated() { raw.storeBytes(of: v.littleEndian, toByteOffset: 2 * i, as: Int16.self) }
        }
        return out
    }
}
