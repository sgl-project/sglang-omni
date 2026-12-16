@preconcurrency import AVFoundation
@testable import VoxtNewANEKit
import XCTest

/// Compares LogMel with CohereAsrFeatureExtractor from transformers (dither 0).
/// Input: Fixtures/ane/ane-mel-16k.wav, a 0.8 s voice-like signal. Expected output: Fixtures/ane/ane-mel-16k.f32.
/// Fixtures/ane/mel_fixture.py writes both files.
final class LogMelTests: XCTestCase {
    static let dir = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        .appendingPathComponent("Fixtures/ane")

    func testMatchesTransformers() throws {
        let f = try AVAudioFile(forReading: Self.dir.appendingPathComponent("ane-mel-16k.wav"), commonFormat: .pcmFormatFloat32, interleaved: false)
        let buf = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: f.processingFormat, frameCapacity: AVAudioFrameCount(f.length)))
        try f.read(into: buf)
        let audio = Array(UnsafeBufferPointer(start: buf.floatChannelData![0], count: Int(buf.frameLength)))
        let want = try Data(contentsOf: Self.dir.appendingPathComponent("ane-mel-16k.f32")).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }

        let got = LogMel().features(audio)
        XCTAssertEqual(got.frames, 81)
        XCTAssertEqual(got.valid, 80)
        XCTAssertEqual(got.values.count, want.count)
        var worst: Float = 0
        for i in 0..<min(got.values.count, want.count) { worst = max(worst, abs(got.values[i] - want[i])) }
        XCTAssertLessThan(worst, 2e-3, "largest difference from transformers")
    }

    func testSilenceStaysFinite() {
        let got = LogMel().features([Float](repeating: 0, count: 1605))
        XCTAssertEqual(got.frames, 11)
        XCTAssertEqual(got.valid, 10)
        XCTAssertTrue(got.values.allSatisfy(\.isFinite))
        XCTAssertTrue(got.values[(10 * LogMel.bins)...].allSatisfy { $0 == 0 }, "the frame past the audio is zero")
    }
}
