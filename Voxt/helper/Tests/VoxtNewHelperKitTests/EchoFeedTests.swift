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
            XCTAssertNotNil(out)
        }
        writeSystem(buffers: 0..<60)
        for f in 0..<5 { micFrame(f) }
        XCTAssertEqual(got, (0..<(5 * 10 * block)).map { Float($0 + 1) })

        // A restart 300 ms later: both go on from the new stamps.
        got = []
        writeSystem(buffers: 60..<120, shiftMs: 300)
        for f in 6..<10 { micFrame(f, shiftMs: 300) }
        XCTAssertEqual(got, (60 * block..<(100 * block)).map { Float($0 + 1) })

        ref.close()
        XCTAssertNil(feed.cancel(Data(count: 2 * block), hostMs: 2000, sampleRate: rate, reference: ref) { _, _ in })
    }
}
