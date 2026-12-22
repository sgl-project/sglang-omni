#if canImport(VoxtLocal)
import Foundation
import Testing
@testable import VoxtLocal

/// Fixtures/tiny-coreai: a two-layer model with random weights in the format CoreAIDecoder reads (sizes 8, 24 and 40,
/// tokens from the first two, 64 positions), and PyTorch's greedy token after each of 45 rows. `margin` is how far each
/// token leads the second: rows closer than the int8 rounding are not compared.
@Suite struct CoreAIDecoderTests {
    static let folder = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("Fixtures/tiny-coreai")

    struct Expected: Decodable { let ids: [Int], next: [Int], margin: [Double] }

    #if canImport(CoreAI)
    @Test func theTokensArePyTorchsHoweverTheRowsAreSplit() throws {
        guard #available(iOS 27.0, macOS 27.0, *) else { return }
        let want = try JSONDecoder().decode(Expected.self, from: Data(contentsOf: Self.folder.appendingPathComponent("expected.json")))
        let embed = try Data(contentsOf: Self.folder.appendingPathComponent("embed.f16"))
        let d = try CoreAIDecoder(models: Self.folder, theta: 5_000_000)
        #expect((d.maxLen, d.hidden, d.q) == (64, 64, 24))
        let rows = want.ids.map { id in embed.withUnsafeBytes { Array($0.bindMemory(to: Float16.self)[id * 64..<(id + 1) * 64]) } }
        let sure = want.margin.indices.filter { want.margin[$0] > 0.1 }
        #expect(sure.count > 25)

        #expect(try d.prefill(rows[...], start: 0) == want.next[44])  // 40 rows, then 5
        var got = try d.verify(rows[0..<24], start: 0) + d.verify(rows[24..<45], start: 24)
        #expect(sure.allSatisfy { got[$0] == want.next[$0] })
        // rejected drafts: wrong rows after row 20 are written over, as CoreMLClean does
        _ = try d.verify((rows[0..<20] + rows[0..<4])[...], start: 0)
        got = Array(got[..<20])
        for i in 20..<45 { got.append(try d.decode(rows[i], pos: i)) }
        #expect(sure.allSatisfy { got[$0] == want.next[$0] })
        #expect(throws: (any Error).self) { try d.verify(rows[0..<25], start: 0) }
        #expect(throws: (any Error).self) { try d.prefill(rows[...], start: 20) }
    }

    @Test(arguments: [(1, [1]), (24, [24]), (25, [24, 1]), (65, [64, 1]), (89, [64, 24, 1]), (152, [64, 64, 24])])
    func theLastCallAlwaysReturnsTokens(rows: Int, calls: [Int]) {
        guard #available(iOS 27.0, macOS 27.0, *) else { return }
        #expect(CoreAIDecoder.split(rows, sizes: [8, 24, 64], q: 24) == calls)
    }
    #endif

    @Test func aCoreAIFolderIsReadyOnlyWhenWhole() throws {
        let fm = FileManager.default
        for gone in [nil, "head.aimodel/main.hash", "chunk_00-00.aimodel", "chunk_01-01.aimodel/main.mlirb", "embed.f16"] as [String?] {
            let copy = scratchDirectory().appendingPathComponent("coreml-4b-am")
            try fm.createDirectory(at: copy.deletingLastPathComponent(), withIntermediateDirectories: true)
            try fm.copyItem(at: Self.folder, to: copy)
            if let gone { try fm.removeItem(at: copy.appendingPathComponent(gone)) }
            #expect(LocalInstall.check(copy) == (gone == nil ? "ready" : "incomplete"), "\(gone ?? "whole")")
        }
    }
}
#endif
