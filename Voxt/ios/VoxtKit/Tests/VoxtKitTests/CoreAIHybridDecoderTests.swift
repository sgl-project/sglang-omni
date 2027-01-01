#if canImport(VoxtLocal)
import Foundation
import Testing
@testable import VoxtLocal

/// Fixtures/tiny-hybrid: a four-layer model with random weights in the 0.8B's format (three recurrent layers, one attention
/// layer; calls of 2 and 8 rows, 24 for the prompt, 64 positions), and Hugging Face's greedy token after each of 45 rows.
@Suite struct CoreAIHybridDecoderTests {
    static let folder = CoreAIDecoderTests.folder.deletingLastPathComponent().appendingPathComponent("tiny-hybrid")

    #if canImport(CoreAI)
    @Test(.enabled(if: CoreAIDecoderTests.hasNeuralEngine, "Neural Engine is unavailable on this runner")) func theTokensAreHuggingFacesAfterRejectedDraftsAndStepsBack() throws {
        guard #available(iOS 27.0, macOS 27.0, *) else { return }
        CoreAIDecoderTests.loading.lock()
        defer { CoreAIDecoderTests.loading.unlock() }
        let want = try JSONDecoder().decode(CoreAIDecoderTests.Expected.self, from: Data(contentsOf: Self.folder.appendingPathComponent("expected.json")))
        let embed = try Data(contentsOf: Self.folder.appendingPathComponent("embed.f16"))
        let d = try CoreAIHybridDecoder(models: Self.folder)
        #expect((d.maxLen, d.hidden, d.q) == (64, 64, 8))
        let rows = want.ids.map { id in embed.withUnsafeBytes { Array($0.bindMemory(to: Float16.self)[id * 64..<(id + 1) * 64]) } }
        let sure = Set(want.margin.indices.filter { want.margin[$0] > 0.25 })
        #expect(sure.count > 35)
        func check(_ got: [Int], at start: Int, _ what: Comment) {
            #expect(got.indices.allSatisfy { !sure.contains(start + $0) || got[$0] == want.next[start + $0] }, what)
        }

        check([try d.prefill(rows[..<40], start: 0)], at: 39, "24 rows, then 16 in calls of 8")
        check(try d.verify(rows[40..<45], start: 40), at: 40, "a chain")
        check(try d.verify(rows[20..<28], start: 20), at: 20, "a step back to row 20")
        // three right drafts, then wrong ones: the state must hold the right ones only
        _ = try d.verify((rows[28..<32] + rows[0..<4])[...], start: 28)
        check(try d.verify(rows[32..<36], start: 32), at: 32, "after four rejected drafts")
        for i in 36..<45 { check([try d.decode(rows[i], pos: i)], at: i, "one row at a time") }
        check(try d.verify(rows[20..<28], start: 20), at: 20, "back to the kept state")
        d.reset()
        check(try d.verify(rows[0..<8], start: 0), at: 0, "after a reset")
        #expect(throws: (any Error).self) { try d.verify(rows[0..<9], start: 0) }
        #expect(throws: (any Error).self) { try d.decode(rows[0], pos: 20) }
    }
    #endif

    @Test func a08BFolderIsReadyOnlyWhenWhole() throws {
        let fm = FileManager.default
        #expect(CoreMLClean.isSmall(Self.folder) && !CoreMLClean.isSmall(CoreAIDecoderTests.folder))
        for gone in [nil, "chunk_L00-01.aimodel", "head.aimodel/main.mlirb"] as [String?] {
            let copy = scratchDirectory().appendingPathComponent("small")
            try fm.createDirectory(at: copy.deletingLastPathComponent(), withIntermediateDirectories: true)
            try fm.copyItem(at: Self.folder, to: copy)
            if let gone { try fm.removeItem(at: copy.appendingPathComponent(gone)) }
            #expect(LocalInstall.check(copy) == (gone == nil ? "ready" : "incomplete"), "\(gone ?? "whole")")
        }
    }

    @Test func thePromptFollowsTheTranscriptsLanguage() {
        let en = LinePrompt.make("<input>\num send it\nto Anna\n</input>"), zh = LinePrompt.make("<input>\n嗯明天开会\n</input>")
        #expect(en.transcript == "um send it to Anna" && en.last.contains("um send it to Anna"))
        #expect(zh.transcript == "嗯明天开会" && zh.last.contains("嗯明天开会"))
        #expect(en.fixed != zh.fixed)
        #expect(LinePrompt.limit(40) < 80)
    }
}
#endif
