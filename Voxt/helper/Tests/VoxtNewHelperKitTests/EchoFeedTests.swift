import Foundation
import VoxtNewHelperKit
import XCTest

final class EchoFeedTests: XCTestCase {
    /// The canceller gets the system's sound from leadMs after each block
    /// (ahead of its echo: a reference later than its echo, 18 ms on a Mac,
    /// left the echo at -30 dB against -59 dB), sample for sample, although every buffer's and frame's time stamp is
    /// off by up to half a millisecond (a reference missing or doubling a
    /// few samples every 10 ms is one AEC3 cannot follow: on a Mac, 26% of
    /// the microphone's energy echo became 10%, against 0.8% offline). A
    /// stamp further off than 20 ms is a break, and both follow it.
    func testReferenceStaysContinuousThroughJitterAndFollowsABreak() {
        let rate = 16000, block = rate / 100
        let ref = EchoReference()
        ref.open(sampleRate: rate)
        // The system's sample i is i + 1, the first one in the air at 1000 ms.
        let jitter: [Double] = [0, 0.4, -0.3, 0.5, -0.5, 0.2]
        func writeSystem(buffers: Range<Int>, shiftMs: Double = 0) {
            for b in buffers {
                let samples = (0..<block).map { Float(b * block + $0 + 1) }
                samples.withUnsafeBufferPointer { ref.write($0, hostMs: 1000 + shiftMs + Double(b) * 10 + jitter[b % jitter.count]) }
            }
        }
        var feed = EchoFeed()
        var got: [Float] = []
        func micFrame(_ f: Int, shiftMs: Double = 0) {
            let pcm = Data(count: 2 * 10 * block) // 100 ms
            let out = feed.cancel(pcm, hostMs: 1000 + shiftMs - EchoFeed.leadMs + Double(f) * 100 + jitter[f % jitter.count], sampleRate: rate,
                                  reference: ref) { r, _ in got.append(contentsOf: UnsafeBufferPointer(start: r, count: block)) }
            XCTAssertTrue(out.cancelled)
        }
        writeSystem(buffers: 0..<60)
        for f in 0..<5 { micFrame(f) }
        XCTAssertEqual(got, (0..<(5 * 10 * block)).map { Float($0 + 1) })

        // A restart 300 ms later: both go on from the new stamps.
        got = []
        writeSystem(buffers: 60..<120, shiftMs: 300)
        for f in 6..<10 { micFrame(f, shiftMs: 300) }
        XCTAssertEqual(got, (60 * block..<(100 * block)).map { Float($0 + 1) })

        // Without a capture.system: through the canceller still, with silence for a reference.
        ref.close()
        got = []
        let out = feed.cancel(Data(count: 2 * block), hostMs: 2000, sampleRate: rate, reference: ref) { r, _ in
            got.append(contentsOf: UnsafeBufferPointer(start: r, count: block))
        }
        XCTAssertFalse(out.cancelled)
        XCTAssertEqual(got, [Float](repeating: 0, count: block))
    }

    /// AEC3's output is its input from 128 samples before (its blocks): the
    /// frames go out 8 ms later in time, sample for sample, the audio as
    /// heard held back as much, also once there is no reference (else
    /// mic.wav runs 8 ms behind system.wav), and after a break they start
    /// on silence, not on the end of the audio before it.
    func testOutputIsHeldBackByTheCancellersLatency() {
        let rate = 16000, block = rate / 100, latency = 128
        let ref = EchoReference()
        ref.open(sampleRate: rate)
        Data(count: 4 * 3 * rate).withUnsafeBytes { raw in
            ref.write(raw.bindMemory(to: Float.self), hostMs: 900) // silence, 3 s
        }
        // A canceller that only delays, as AEC3 does with no echo.
        var line = [Float](repeating: 0, count: latency)
        let delay: (UnsafePointer<Float>, UnsafeMutablePointer<Float>) -> Void = { _, m in
            let input = Array(UnsafeBufferPointer(start: m, count: block))
            let all = line + input
            for i in 0..<block { m[i] = all[i] }
            line = Array(all.suffix(latency))
        }
        var feed = EchoFeed(latency: latency)
        func frame(_ f: Int) -> [Int16] { (0..<(10 * block)).map { Int16(f * 10 * block + $0 + 1) } }
        func pcm(_ s: [Int16]) -> Data { s.withUnsafeBytes { Data($0) } }
        func samples(_ d: Data) -> [Int16] { d.withUnsafeBytes { Array($0.bindMemory(to: Int16.self)) } }
        var data: [Int16] = [], heard: [Int16] = [], input: [Int16] = []
        for f in 0..<6 {
            if f == 3 { ref.close() } // the system's capture ends: no reference from here on
            let hostMs = 1000 + Double(f) * 100
            let out = feed.cancel(pcm(frame(f)), hostMs: hostMs, sampleRate: rate, reference: ref, process: delay)
            XCTAssertEqual(out.hostMs, hostMs - 8, "frame \(f)")
            XCTAssertEqual(out.cancelled, f < 3, "frame \(f)")
            data += samples(out.data)
            heard += samples(out.heard)
            input += frame(f)
        }
        let late = [Int16](repeating: 0, count: latency) + input.dropLast(latency)
        XCTAssertEqual(heard, late)
        XCTAssertEqual(data, late)

        // 300 ms on: a break.
        let out = feed.cancel(pcm(frame(9)), hostMs: 1900, sampleRate: rate, reference: ref, process: delay)
        XCTAssertEqual(Array(samples(out.heard).prefix(latency)), [Int16](repeating: 0, count: latency))
        XCTAssertEqual(Array(samples(out.heard).dropFirst(latency)), Array(frame(9).dropLast(latency)))
    }

    /// After a break with the system's capture on, the cancelled audio does
    /// not start with the canceller's last 8 ms from before it (the audio
    /// from before the break came out after it); and a canceller for another
    /// microphone goes on from the audio before, not from 8 ms of silence.
    func testABreakAndANewCancellerGoOnFromTheRightAudio() {
        let rate = 16000, block = rate / 100, latency = 128
        let ref = EchoReference()
        ref.open(sampleRate: rate)
        Data(count: 4 * 3 * rate).withUnsafeBytes { raw in
            ref.write(raw.bindMemory(to: Float.self), hostMs: 900)
        }
        final class Delay { // a canceller that only delays, as AEC3 does with no echo
            var line: [Float]
            init(_ n: Int) { line = [Float](repeating: 0, count: n) }
            func process(_: UnsafePointer<Float>, _ m: UnsafeMutablePointer<Float>) {
                let all = line + Array(UnsafeBufferPointer(start: m, count: 160))
                for i in 0..<160 { m[i] = all[i] }
                line = Array(all.suffix(line.count))
            }
        }
        var canceller = Delay(latency)
        var feed = EchoFeed(latency: latency)
        func frame(_ f: Int) -> [Int16] { (0..<(10 * block)).map { Int16(f * 10 * block + $0 + 1) } }
        func pcm(_ s: [Int16]) -> Data { s.withUnsafeBytes { Data($0) } }
        func samples(_ d: Data) -> [Int16] { d.withUnsafeBytes { Array($0.bindMemory(to: Int16.self)) } }
        for f in 0..<2 { _ = feed.cancel(pcm(frame(f)), hostMs: 1000 + Double(f) * 100, sampleRate: rate, reference: ref, process: canceller.process) }
        // Another microphone: a new canceller.
        canceller = Delay(latency)
        feed.prime(canceller.process, sampleRate: rate)
        var out = feed.cancel(pcm(frame(2)), hostMs: 1200, sampleRate: rate, reference: ref, process: canceller.process)
        XCTAssertTrue(out.cancelled)
        XCTAssertEqual(samples(out.data), Array((frame(1).suffix(latency) + frame(2)).prefix(10 * block)))
        // 300 ms on: a break.
        out = feed.cancel(pcm(frame(6)), hostMs: 1600, sampleRate: rate, reference: ref, process: canceller.process)
        XCTAssertTrue(out.cancelled)
        XCTAssertEqual(samples(out.data), [Int16](repeating: 0, count: latency) + frame(6).dropLast(latency))
        XCTAssertEqual(feed.breaks, 1)
    }
}
