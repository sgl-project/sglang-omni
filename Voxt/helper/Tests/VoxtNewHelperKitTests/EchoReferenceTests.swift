import Foundation
import VoxtNewHelperKit
import XCTest

final class EchoReferenceTests: XCTestCase {
    private let rate = 16000, block = 160

    /// The reference index each block went with, by the system's sample i
    /// written as i + 1.
    private func indices(_ got: [Float]) -> [Int] { stride(from: 0, to: got.count, by: block).map { Int(got[$0]) - 1 } }

    /// A microphone clock 300 ppm slow against the host (USB ones reach
    /// ~100 ppm), for 200 s: each frame's reference stays within 2 ms of
    /// hostMs + leadMs and never jumps, though the total drift (60 ms) is
    /// three times HostAnchor.breakMs. Before StreamFollower it used up the
    /// 20 ms lead, then jumped 20 ms.
    func testReferenceFollowsAClockDrift() {
        let ref = EchoReference()
        let session = ref.open(sampleRate: rate)
        var written = 0 // system buffers, 10 ms each, on the host clock
        func writeSystem(until ms: Double) {
            while 1000 + Double(written) * 10 < ms {
                let samples = (0..<block).map { Float(written * block + $0 + 1) }
                samples.withUnsafeBufferPointer { ref.write($0, hostMs: 1000 + Double(written) * 10, session: session) }
                written += 1
            }
        }
        var feed = EchoFeed()
        let frameMs = 100 * (1 + 300e-6) // 1600 microphone samples take longer on the host clock
        var last: Int?
        for f in 0..<2000 {
            let hostMs = 1500 + Double(f) * frameMs
            writeSystem(until: hostMs + 500)
            var got: [Float] = []
            _ = feed.cancel(Data(count: 2 * 10 * block), hostMs: hostMs, sampleRate: rate, reference: ref) { r, _ in
                got.append(contentsOf: UnsafeBufferPointer(start: r, count: block))
            }
            let start = indices(got)[0], ideal = Int(((hostMs + EchoFeed.leadMs - 1000) * Double(rate) / 1000).rounded())
            XCTAssertLessThanOrEqual(abs(start - ideal), rate / 500, "frame \(f): \(start - ideal) samples off its lead")
            XCTAssertEqual(indices(got), (0..<10).map { start + $0 * block }, "frame \(f) not continuous")
            if let last { XCTAssertLessThanOrEqual(abs(start - (last + 10 * block)), 1, "frame \(f) jumped") }
            last = start
            if abs(start - ideal) > rate / 500 { return }
        }
    }

    /// The output moves to a device of less latency: capture.system's stamps
    /// go back half a second, and what the old device's stamps had placed
    /// from there on is gone, not read as the new device's sound.
    func testAStampBackInTimeReplacesWhatFollows() {
        let ref = EchoReference()
        let session = ref.open(sampleRate: rate)
        for b in 0..<100 { // 1 s of 1s
            [Float](repeating: 1, count: block).withUnsafeBufferPointer { ref.write($0, hostMs: 1000 + Double(b) * 10, session: session) }
        }
        for b in 0..<10 { // 100 ms of 2s from 1500 ms
            [Float](repeating: 2, count: block).withUnsafeBufferPointer { ref.write($0, hostMs: 1500 + Double(b) * 10, session: session) }
        }
        var got: [Float] = []
        var feed = EchoFeed()
        _ = feed.cancel(Data(count: 2 * 20 * block), hostMs: 1500 - EchoFeed.leadMs, sampleRate: rate, reference: ref) { r, _ in
            got.append(contentsOf: UnsafeBufferPointer(start: r, count: block))
        }
        XCTAssertEqual(Array(got[..<(10 * block)]), [Float](repeating: 2, count: 10 * block))
        XCTAssertEqual(Array(got[(10 * block)...]), [Float](repeating: 0, count: 10 * block))
    }

    /// LevelMeter on the cancelled PCM16 meters like PCMFramer on floats.
    func testLevelMeterOnPCMMetersAsTheFramer() {
        let samples = (0..<4800).map { Float(sin(Double($0) / 7)) * 0.3 }
        var framer = PCMFramer(sampleRate: rate, frameMs: 100, levelHz: 20)
        let (frames, levels) = framer.push(samples)
        var meter = LevelMeter(sampleRate: rate, windowSamples: framer.levelSamples)
        let clean = frames.flatMap { meter.add(pcm: $0.pcm) }
        XCTAssertEqual(clean.count, levels.count)
        for (a, b) in zip(clean, levels) { // PCM16 rounds a little differently
            XCTAssertEqual(a.rms, b.rms, accuracy: 0.2)
            XCTAssertEqual(a.peak, b.peak, accuracy: 0.2)
        }
    }

    /// Following a drift, the reference steps a sample at a time: the
    /// sample it skips repeats the last one, not a zero (a click).
    func testADriftStepRepeatsTheLastSample() {
        let ref = EchoReference()
        let session = ref.open(sampleRate: rate)
        for b in 0..<40 { // stamps 2 ms late from the second buffer on
            [Float](repeating: 0.5, count: block).withUnsafeBufferPointer { ref.write($0, hostMs: 1000 + Double(b) * 10 + (b > 0 ? 2 : 0), session: session) }
        }
        var got: [Float] = []
        var feed = EchoFeed()
        _ = feed.cancel(Data(count: 2 * 20 * block), hostMs: 1050 - EchoFeed.leadMs, sampleRate: rate, reference: ref) { r, _ in
            got.append(contentsOf: UnsafeBufferPointer(start: r, count: block))
        }
        XCTAssertEqual(got, [Float](repeating: 0.5, count: 20 * block))
    }

    /// A capture.system that ended late writes and closes nothing in the
    /// next one's reference.
    func testAnOldSessionNeitherWritesNorCloses() {
        let ref = EchoReference()
        let old = ref.open(sampleRate: rate)
        let session = ref.open(sampleRate: rate)
        [Float](repeating: 1, count: 10 * block).withUnsafeBufferPointer { ref.write($0, hostMs: 1000, session: old) }
        ref.close(session: old)
        var got: [Float] = []
        var feed = EchoFeed()
        let out = feed.cancel(Data(count: 2 * 5 * block), hostMs: 1000 - EchoFeed.leadMs, sampleRate: rate, reference: ref) { r, _ in
            got.append(contentsOf: UnsafeBufferPointer(start: r, count: block))
        }
        XCTAssertTrue(out.cancelled)
        XCTAssertEqual(got, [Float](repeating: 0, count: 5 * block))
        _ = session
    }
}
