@preconcurrency import AVFoundation
@testable import VoxtNewANEKit
import XCTest

/// Silero against the official silero-vad 6.2.1 package, chunk by chunk, on a
/// clip; it needs the installed weights (VOXTNEW_SILERO_DIR, vad.silero's
/// snapshot) and the reference (VOXTNEW_SILERO_REF, JSON {"wav", "probs"}).
final class SileroTests: XCTestCase {
    func testMatchesTheOfficialModel() throws {
        let env = ProcessInfo.processInfo.environment
        guard let dir = env["VOXTNEW_SILERO_DIR"], let refPath = env["VOXTNEW_SILERO_REF"] else {
            throw XCTSkip("set VOXTNEW_SILERO_DIR and VOXTNEW_SILERO_REF")
        }
        let ref = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: refPath))) as! [String: Any]
        let want = ref["probs"] as! [Double]
        let f = try AVAudioFile(forReading: URL(fileURLWithPath: ref["wav"] as! String), commonFormat: .pcmFormatFloat32, interleaved: false)
        let buf = AVAudioPCMBuffer(pcmFormat: f.processingFormat, frameCapacity: AVAudioFrameCount(f.length))!
        try f.read(into: buf)
        let x = Array(UnsafeBufferPointer(start: buf.floatChannelData![0], count: Int(buf.frameLength)))
        let model = try Silero(dir: URL(fileURLWithPath: dir))
        var st = Silero.State()
        var worst: Double = 0, flips = 0
        let t0 = Date()
        for (i, p) in want.enumerated() {
            let got = Double(model.probability(x[(i * 512)..<((i + 1) * 512)], &st))
            worst = max(worst, abs(got - p))
            if (got > 0.5) != (p > 0.5) { flips += 1 }
        }
        print("silero: \(want.count) chunks, max |Δp| = \(worst), decisions differing = \(flips), \(Date().timeIntervalSince(t0) * 1000 / Double(want.count)) ms/chunk")
        XCTAssertLessThan(worst, 1e-3)
        XCTAssertEqual(flips, 0)
    }
}
