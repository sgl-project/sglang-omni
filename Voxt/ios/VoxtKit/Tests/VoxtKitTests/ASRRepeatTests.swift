#if canImport(VoxtLocal)
import Foundation
import Testing
import CryptoKit
@testable import VoxtLocal

/// Transcribes the same samples several times, outside the live path, and writes how many different transcripts came
/// back (hashes only). Skipped unless VOXT_ASR_REPEAT names a JSON file: {"asr": dir, "wav": file, "seconds": [20],
/// "repeats": 8, "fresh": false, "out": file}. "fresh" loads the model again for every call. "clean" and "vocab" (the
/// Core ML 4B folder and its GGUF) run one 4B clean-up of the last transcript between ASR calls, as the live path does.
@Suite struct ASRRepeatTests {
    struct Config: Decodable { var asr, wav, out: String; var seconds: [Double]; var repeats: Int; var fresh: Bool?; var clean: String?; var vocab: String? }

    @Test(.enabled(if: ProcessInfo.processInfo.environment["VOXT_ASR_REPEAT"] != nil))
    func sameSamplesSameTranscript() throws {
        let c = try JSONDecoder().decode(Config.self, from: Data(contentsOf: URL(fileURLWithPath: ProcessInfo.processInfo.environment["VOXT_ASR_REPEAT"]!)))
        let x = try WavDecoder.load(URL(fileURLWithPath: c.wav)), url = URL(fileURLWithPath: c.asr)
        var asr = try QwenASR(models: url, assets: url)
        let cleaner = try c.clean.map { try CoreMLClean(models: URL(fileURLWithPath: $0), gguf: c.vocab!, reusePrefix: true, mode: .prefillOnly) }
        var report: [[String: Any]] = []
        for s in c.seconds {
            let p = Array(x[..<min(x.count, Int(s * 16000))])
            var hashes: [String] = []
            for _ in 0..<c.repeats {
                if c.fresh ?? false { asr = try QwenASR(models: url, assets: url) }
                let r = try asr.transcribe(p)
                if let cleaner { _ = try cleaner.clean(system: "Fix punctuation only.", user: r.text, maxTokens: 64, cancelled: { false }) }
                hashes.append(String(SHA256.hash(data: Data(r.text.utf8)).map { String(format: "%02x", $0) }.joined().prefix(12)))
            }
            report.append(["seconds": s, "samples": p.count, "hashes": hashes, "distinct": Set(hashes).count])
        }
        try JSONSerialization.data(withJSONObject: ["fresh": c.fresh ?? false, "clean_between": c.clean != nil, "runs": report], options: .prettyPrinted).write(to: URL(fileURLWithPath: c.out))
    }
}
#endif
