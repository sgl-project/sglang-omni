#if canImport(VoxtLocal)
import Foundation
import Testing
@testable import VoxtKit
@testable import VoxtLocal

// NIGHT-1217 M2: does one 4B call between two recognitions of the same audio change the recognition? Runs only with
// VOXT_M2_DIVERGE=<json {asr, clean, vocab, wav, seconds, out}>; the report holds counts and positions, no text.
struct FirstDivergenceTests {
    struct Config: Codable { var asr, clean, vocab, wav, out: String; var seconds: Double? }

    /// Index of the first element that differs, the shorter length when one is a prefix of the other, nil when equal.
    static func firstDiff<T: Equatable>(_ a: [T], _ b: [T]) -> Int? {
        if let i = (0..<min(a.count, b.count)).first(where: { a[$0] != b[$0] }) { return i }
        return a.count == b.count ? nil : min(a.count, b.count)
    }

    static func maxAbs(_ a: [[Float16]], _ b: [[Float16]]) -> Float {
        zip(a, b).map { zip($0, $1).map { abs(Float($0) - Float($1)) }.max() ?? 0 }.max() ?? 0
    }

    @Test func firstDiffFindsThePosition() {
        #expect(Self.firstDiff([1, 2, 3], [1, 2, 3]) == nil)
        #expect(Self.firstDiff([1, 2, 3], [1, 9, 3]) == 1)
        #expect(Self.firstDiff([1, 2], [1, 2, 3]) == 2)
    }

    @Test(.enabled(if: ProcessInfo.processInfo.environment["VOXT_M2_DIVERGE"] != nil))
    func oneCleanupBetweenTwoRecognitions() throws {
        let c = try JSONDecoder().decode(Config.self, from: Data(contentsOf: URL(fileURLWithPath: ProcessInfo.processInfo.environment["VOXT_M2_DIVERGE"]!)))
        let all = try FileAudioRecorder.loadPCM16MonoWAV(from: URL(fileURLWithPath: c.wav))
        let x = Array(all.prefix(Int((c.seconds ?? 18) * 16_000)))
        let asrURL = URL(fileURLWithPath: c.asr)
        let asr = try QwenASR(models: asrURL, assets: asrURL)
        func take() throws -> (ids: [Int], eos: Bool, mel: [Float], enc: [[Float16]]) {
            let r = try asr.transcribe(x)
            let (m, frames) = asr.mel(x)
            return (r.ids, r.hitEOS, m, try asr.encode(m, frames: frames))
        }
        let a = try take(), b = try take()
        let cleaner = try CoreMLClean(models: URL(fileURLWithPath: c.clean), gguf: c.vocab, reusePrefix: true, mode: .prefillOnly)
        let cl = try cleaner.clean(system: "Rewrite the text.", user: String(repeating: "a b c ", count: 40), maxTokens: 32)
        let d = try take()
        func row(_ o: (ids: [Int], eos: Bool, mel: [Float], enc: [[Float16]])) -> [String: Any] {
            ["tokens": o.ids.count, "eos": o.eos, "first_diff_from_first": Self.firstDiff(a.ids, o.ids) as Any? ?? NSNull(),
             "mel_max_abs": zip(a.mel, o.mel).map { abs($0 - $1) }.max() ?? 0, "encoder_max_abs": Self.maxAbs(a.enc, o.enc)]
        }
        let report: [String: Any] = ["seconds": Double(x.count) / 16_000, "first": ["tokens": a.ids.count, "eos": a.eos],
                                     "asr_then_asr": row(b), "after_one_4b_call": row(d), "cleanup_tokens": cl.outTokens]
        try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys]).write(to: URL(fileURLWithPath: c.out))
    }
}
#endif
