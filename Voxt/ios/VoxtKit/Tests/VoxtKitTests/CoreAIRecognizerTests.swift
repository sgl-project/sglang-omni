#if canImport(VoxtLocal)
import AVFoundation
import Foundation
import Testing
@testable import VoxtLocal

/// Recognition on Core AI. Fixtures/tiny-asr/enc.aimodel has no weights: row t, column c = 2 * mel[c][t] + mean(mask) / 1e4.
/// The decoder is Fixtures/tiny-coreai.
@Suite struct CoreAIRecognizerTests {
    /// A whole recognition folder: the two fixtures and small stand-ins for the assets.
    private static func folder() throws -> URL {
        let fm = FileManager.default, tiny = CoreAIDecoderTests.folder
        let to = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString).appendingPathComponent("qasr-tiny")
        try fm.createDirectory(at: to, withIntermediateDirectories: true)
        for n in ["chunk_00-00.aimodel", "chunk_01-01.aimodel", "head.aimodel", "embed.f16"] {
            try fm.copyItem(at: tiny.appendingPathComponent(n), to: to.appendingPathComponent(n))
        }
        try fm.copyItem(at: tiny.deletingLastPathComponent().appendingPathComponent("tiny-asr/enc.aimodel"), to: to.appendingPathComponent("enc.aimodel"))
        try [Float](repeating: 0.01, count: QwenASR.bins * QwenASR.nMel).withUnsafeBytes { try Data($0).write(to: to.appendingPathComponent("mel_filters.f32")) }
        let count = 96
        try ([UInt32(count)] + (0...count).map(UInt32.init)).withUnsafeBytes { Data($0) + Data(repeating: 65, count: count) }.write(to: to.appendingPathComponent("vocab.bin"))
        try Data(#"{"prefix": [1, 2], "suffix": [3], "eos": [], "asr_text": 95}"#.utf8).write(to: to.appendingPathComponent("prompt.json"))
        return to
    }

    @Test func aFolderMissingAFileIsNotReady() throws {
        let at = try Self.folder()
        defer { try? FileManager.default.removeItem(at: at.deletingLastPathComponent()) }
        #expect(LocalInstall.check(at) == "ready")
        try FileManager.default.removeItem(at: at.appendingPathComponent("vocab.bin"))
        #expect(LocalInstall.check(at) == "incomplete")
    }

    #if canImport(CoreAI)
    @Test(.enabled(if: CoreAIDecoderTests.hasNeuralEngine, "Neural Engine is unavailable on this runner")) func theEncoderReadsEachWindowAndMasksThePadding() throws {
        guard #available(iOS 27.0, macOS 27.0, *) else { return }
        let at = try Self.folder()
        defer { try? FileManager.default.removeItem(at: at.deletingLastPathComponent()) }
        CoreAIDecoderTests.loading.lock()
        defer { CoreAIDecoderTests.loading.unlock() }
        let asr = try QwenASR(models: at, assets: at)
        #expect(asr.hidden == 64)
        let frames = 1000, mel = (0..<QwenASR.nMel * frames).map { Float($0 % 97) / 97 }
        let rows = try asr.encode(mel, frames: frames)
        #expect(rows.count == 104 + 26)
        for (r, row) in rows.enumerated() {
            let t = r < 104 ? r : 800 + r - 104, pad: Float = r < 104 ? 0 : -78 / 104
            #expect(row.indices.allSatisfy { abs(Float(row[$0]) - (2 * mel[$0 * frames + t] + pad)) < 0.01 }, "row \(r)")
        }
    }

    @Test(.enabled(if: CoreAIDecoderTests.hasNeuralEngine, "Neural Engine is unavailable on this runner")) func theLogitsAreThoseAfterTheLastRow() throws {
        guard #available(iOS 27.0, macOS 27.0, *) else { return }
        CoreAIDecoderTests.loading.lock()
        defer { CoreAIDecoderTests.loading.unlock() }
        let d = try CoreAIDecoder(models: CoreAIDecoderTests.folder, theta: 5_000_000)
        #expect(d.lastLogits([0]) == nil)
        let rows = (0..<5).map { r in (0..<64).map { Float16(($0 * (r + 3)) % 11) / 11 - 0.5 } }
        let next = try d.verify(rows[...], start: 0)
        let all = try #require(d.lastLogits(Array(0..<96)))
        #expect(all.indices.max { all[$0] < all[$1] } == next[4])
        #expect(d.lastLogits([7, 3]) == [all[7], all[3]])
    }

    /// The real models against the converter's own run: VOXT_ASR_COREAI is the model folder, VOXT_ASR_CLIPS a JSON list of
    /// {"wav", "text"}.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["VOXT_ASR_COREAI"] != nil))
    func theRealModelTranscribesLikeTheConvertersRun() throws {
        struct Clip: Decodable { let wav: String, text: String }
        let env = ProcessInfo.processInfo.environment, at = URL(fileURLWithPath: env["VOXT_ASR_COREAI"]!)
        let clips = try JSONDecoder().decode([Clip].self, from: Data(contentsOf: URL(fileURLWithPath: env["VOXT_ASR_CLIPS"]!)))
        CoreAIDecoderTests.loading.lock()
        defer { CoreAIDecoderTests.loading.unlock() }
        let asr = try QwenASR(models: at, assets: at)
        var same = 0, drafted = 0
        for c in clips {
            let file = try AVAudioFile(forReading: URL(fileURLWithPath: c.wav))
            let pcm = try #require(AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length)))
            try file.read(into: pcm)
            let x = Array(UnsafeBufferPointer(start: pcm.floatChannelData![0], count: Int(pcm.frameLength)))
            let r = try asr.transcribe(x)
            asr.earlyDraft = r.ids
            let again = try asr.transcribe(x)
            drafted += again.text == r.text ? 1 : 0
            asr.earlyDraft = []
            same += r.text == c.text ? 1 : 0
            print("ASR", r.text == c.text, Int(r.encS * 1000), Int(r.prefillS * 1000), r.tokens, Int(r.decodeS * 1000), "draft", asr.steps, Int(again.decodeS * 1000))
            if again.text != r.text { print("  plain", r.text, "\n  draft", again.text) }
            if r.text != c.text { print("  got ", r.text, "\n  want", c.text) }
        }
        print("ASR same", same, "with a draft", drafted, "of", clips.count)
        #expect(same * 10 >= clips.count * 9)
    }
    #endif
}
#endif
