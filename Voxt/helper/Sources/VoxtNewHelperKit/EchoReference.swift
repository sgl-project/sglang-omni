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
    /// Counts opens; a stale capture.system's late write or close is ignored.
    private var session = 0

    public init() {}

    /// A capture.system started at sampleRate; returns its session for write and close.
    @discardableResult
    public func open(sampleRate: Int) -> Int {
        lock.withLock {
            session += 1
            rate = sampleRate
            ring = [Float](repeating: 0, count: Self.keepMs * sampleRate / 1000)
            (end, filled, place) = (0, 0, StreamFollower())
            return session
        }
    }

    /// It ended: the microphone records without a reference again.
    public func close(session s: Int) {
        lock.withLock {
            guard s == session else { return }
            rate = nil
            ring = []
            (end, filled, place) = (0, 0, StreamFollower())
        }
    }

    /// samples, the first in the air at host time ms.
    public func write(_ samples: UnsafeBufferPointer<Float>, hostMs ms: Double, session s: Int) {
        lock.withLock {
            guard s == session, let rate, !samples.isEmpty, !ring.isEmpty else { return }
            let start = place.place(stamped: Self.index(ms, rate), count: samples.count, rate: rate)
            let n = ring.count
            ring.withUnsafeMutableBufferPointer { ring in
                if filled == 0 || start < end - filled || start > end + n {
                    filled = 0 // disjoint from what is kept: start over
                } else if start < end {
                    filled -= end - start // stamp moved back: drop what was kept from start on
                } else {
                    // A gap is silence, but a one-sample gap is StreamFollower's drift step: repeat the last sample, a zero would click.
                    let fill = start - end == 1 ? ring[(end - 1) % n] : 0
                    for i in end..<start { ring[i % n] = fill }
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

/// Places each buffer of a stream on the host clock (as a sample index).
/// A buffer goes right after the previous one, since stamps jitter by a
/// fraction of a millisecond; a stamp more than HostAnchor.breakMs off is a
/// restart or dropout and re-anchors. Device and host clocks drift apart
/// (a USB microphone by up to ~100 ppm, 20 ms in 3 minutes), so once the
/// smoothed offset exceeds 1 ms the place steps one sample toward the
/// stamps: slow enough for the canceller to follow, fast enough that drift
/// never uses up EchoFeed.leadMs.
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

/// Runs microphone frames through an echo canceller in 10 ms blocks.
///
/// Mic audio at hostMs is paired with the reference at hostMs + leadMs,
/// read on contiguously from the previous frame (StreamFollower). AEC3 only
/// cancels an echo that comes after its reference; the tracks are aligned
/// to within the speaker-to-mic lag (1.7 ms on a MacBook Pro), and leadMs
/// is margin in case a device reports its latency a little high. AEC3 finds
/// the rest of the delay itself. capture.system has the sound before the
/// speakers play it (130 ms early on a MacBook Pro); lateFrames counts
/// frames whose reference ran short.
///
/// AEC3 outputs its input from latency samples earlier (128 = 8 ms at
/// 16 kHz), so each output frame is stamped hostMs - latency. Every frame
/// goes through it, with a silent reference when there is none, and the
/// raw copy (heard) is delayed the same, so mic.wav, mic.raw.wav and
/// system.wav stay aligned. A break flushes AEC3 with silence so audio
/// from before it does not come out after it.
///
/// Only a frame flushed at a break or a stop can be shorter than whole
/// blocks; it is padded with silence.
public struct EchoFeed {
    public static let leadMs = 20.0

    /// How late the canceller's output is, in samples.
    public let latency: Int
    /// Frames whose reference ended inside them, and breaks.
    public private(set) var lateFrames = 0
    public private(set) var breaks = 0
    private var place = StreamFollower()
    private var hadReference = false
    /// The last latency samples in, and the host time the next frame
    /// starts at if no break comes between.
    private var held: [Int16]
    private var heldUntilMs: Double?

    public init(latency: Int = 0) {
        self.latency = max(0, latency)
        held = Array(repeating: 0, count: self.latency)
    }

    /// A frame out: data (cancelled) and heard (raw), both latency samples
    /// behind the frame in; hostMs of their first sample; cancelled is
    /// whether there was a reference.
    public struct Frame {
        public var data: Data
        public var heard: Data
        public var hostMs: Double
        public var cancelled: Bool
    }

    /// Fills a new canceller (the microphone changed) with the held samples,
    /// so its first latency samples out continue the previous output.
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

    /// Cancels a frame (PCM16 LE, first sample at hostMs); process takes a
    /// block's reference and cancels its echo in the mic block in place.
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
            // Re-anchor the reference with the microphone, or a jump near breakMs splits the two.
            place = StreamFollower()
            var silence = [Float](repeating: 0, count: block)
            for _ in 0..<((latency + block - 1) / block) {
                var quiet = [Float](repeating: 0, count: block) // process overwrites it with its output
                process(&silence, &quiet)
            }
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
