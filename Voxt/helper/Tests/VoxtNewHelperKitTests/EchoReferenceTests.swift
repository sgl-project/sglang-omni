import Foundation
import VoxtNewHelperKit
import XCTest

final class EchoReferenceTests: XCTestCase {
    private let rate = 16000, block = 160

    /// The reference index each block went with, by the system's sample i
    /// written as i + 1.
    private func indices(_ got: [Float]) -> [Int] { stride(from: 0, to: got.count, by: block).map { Int(got[$0]) - 1 } }

    /// A microphone's clock 300 ppm slow against the host's (a USB one's is
    /// up to about 100): for 200 s each frame still goes with the system's
    /// sound from leadMs ahead (within 2 ms), and the reference never jumps,
    /// though the drift (60 ms) is three times HostAnchor.breakMs (it once
    /// ran 20 ms short of its lead, then jumped 20 ms).
    func testReferenceFollowsAClockDrift() {
        let ref = EchoReference()
        ref.open(sampleRate: rate)
        var written = 0 // system buffers, 10 ms each, on the host clock
        func writeSystem(until ms: Double) {
            while 1000 + Double(written) * 10 < ms {
                let samples = (0..<block).map { Float(written * block + $0 + 1) }
                samples.withUnsafeBufferPointer { ref.write($0, hostMs: 1000 + Double(written) * 10) }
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
        ref.open(sampleRate: rate)
        for b in 0..<100 { // 1 s of 1s
            [Float](repeating: 1, count: block).withUnsafeBufferPointer { ref.write($0, hostMs: 1000 + Double(b) * 10) }
        }
        for b in 0..<10 { // 100 ms of 2s from 1500 ms
            [Float](repeating: 2, count: block).withUnsafeBufferPointer { ref.write($0, hostMs: 1500 + Double(b) * 10) }
        }
        var got: [Float] = []
        var feed = EchoFeed()
        _ = feed.cancel(Data(count: 2 * 20 * block), hostMs: 1500 - EchoFeed.leadMs, sampleRate: rate, reference: ref) { r, _ in
            got.append(contentsOf: UnsafeBufferPointer(start: r, count: block))
        }
        XCTAssertEqual(Array(got[..<(10 * block)]), [Float](repeating: 2, count: 10 * block))
        XCTAssertEqual(Array(got[(10 * block)...]), [Float](repeating: 0, count: 10 * block))
    }

    /// capture.level after the canceller meters as before it.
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
}
