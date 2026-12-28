#if canImport(VoxtLocal)
#if canImport(CoreAI)
import CoreAI
#endif
import Foundation
import Testing
@testable import VoxtKit
@testable import VoxtLocal

/// Fixtures/tiny-coreai: a two-layer model with random weights in the format CoreAIDecoder reads (sizes 8, 24 and 40,
/// tokens from the first two, 64 positions, or the first 32 of them), and PyTorch's greedy token after each of 45 rows. `margin` is how far each
/// token leads the second: rows closer than the int8 rounding are not compared.
@Suite struct CoreAIDecoderTests {
    static let folder = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("Fixtures/tiny-coreai")

    /// Held by each test that loads `folder`: a cache entry in use cannot be deleted.
    static let loading = NSLock()

    static var hasNeuralEngine: Bool {
        #if canImport(CoreAI)
        guard #available(iOS 27.0, macOS 27.0, *) else { return false }
        return ComputeUnitKind.availableKinds.contains(.neuralEngine)
        #else
        return false
        #endif
    }

    struct Expected: Decodable { let ids: [Int], next: [Int], margin: [Double] }

    #if canImport(CoreAI)
    @Test(.enabled(if: CoreAIDecoderTests.hasNeuralEngine, "Neural Engine is unavailable on this runner")) func theTokensArePyTorchsHoweverTheRowsAreSplit() throws {
        guard #available(iOS 27.0, macOS 27.0, *) else { return }
        Self.loading.lock()
        defer { Self.loading.unlock() }
        let want = try JSONDecoder().decode(Expected.self, from: Data(contentsOf: Self.folder.appendingPathComponent("expected.json")))
        let embed = try Data(contentsOf: Self.folder.appendingPathComponent("embed.f16"))
        var shares: [Double] = []
        let d = try CoreAIDecoder(models: Self.folder, theta: 5_000_000) { shares.append($0) }
        #expect(shares == [1.0 / 3, 2.0 / 3, 1])
        #expect((d.maxLen, d.hidden, d.q) == (64, 64, 24))
        let rows = want.ids.map { id in embed.withUnsafeBytes { Array($0.bindMemory(to: Float16.self)[id * 64..<(id + 1) * 64]) } }
        let sure = want.margin.indices.filter { want.margin[$0] > 0.1 }
        #expect(sure.count > 25)

        #expect(try d.prefill(rows[...], start: 0) == want.next[44])  // 40 rows, then 5
        for i in sure where (24..<40).contains(i) {  // one call that is too large for the head
            #expect(try d.prefill(rows[...i], start: 0) == want.next[i])
            let all = try #require(d.lastLogits(Array(0..<96)))
            #expect(all.indices.max { all[$0] < all[$1] } == want.next[i])
        }
        var got = try d.verify(rows[0..<24], start: 0) + d.verify(rows[24..<45], start: 24)
        #expect(sure.allSatisfy { got[$0] == want.next[$0] })
        // rejected drafts: wrong rows after row 20 are written over, as CoreMLClean does
        _ = try d.verify((rows[0..<20] + rows[0..<4])[...], start: 0)
        got = Array(got[..<20])
        for i in 20..<45 { got.append(try d.decode(rows[i], pos: i)) }
        #expect(sure.allSatisfy { got[$0] == want.next[$0] })
        // Other rows in the long history, then the right ones in the short one, up to its last position and over it.
        _ = try d.prefill((rows[5..<45] + rows[0..<5])[...], start: 0)
        #expect(d.positions == 64)
        got = Array(try d.verify(rows[0..<24], start: 0)) + (try d.verify(rows[24..<32], start: 24))
        #expect(d.positions == 32)
        got += try d.verify(rows[32..<45], start: 32)
        #expect(d.positions == 64)
        #expect(sure.allSatisfy { got[$0] == want.next[$0] })
        #expect(throws: (any Error).self) { try d.verify(rows[0..<25], start: 0) }
        #expect(throws: (any Error).self) { try d.prefill(rows[...], start: 20) }
    }

    @Test(.enabled(if: CoreAIDecoderTests.hasNeuralEngine, "Neural Engine is unavailable on this runner")) func theCompiledModelStaysOutOfBackups() throws {
        guard #available(iOS 27.0, macOS 27.0, *) else { return }
        Self.loading.lock()
        defer { Self.loading.unlock() }
        _ = try CoreAIDecoder(models: Self.folder, theta: 5_000_000)
        var cache = try FileManager.default.url(for: .applicationSupportDirectory, in: .userDomainMask, appropriateFor: nil, create: false).appendingPathComponent("coreai-cache")
        var values = URLResourceValues()
        values.isExcludedFromBackup = false
        try cache.setResourceValues(values)
        _ = try CoreAIDecoder(models: Self.folder, theta: 5_000_000)
        cache.removeAllCachedResourceValues()
        #expect(try cache.resourceValues(forKeys: [.isExcludedFromBackupKey]).isExcludedFromBackup == true)
    }

    /// iOS can drop a compiled model and keep its cache entry. An emptied entry stands in for that.
    @Test(.enabled(if: CoreAIDecoderTests.hasNeuralEngine, "Neural Engine is unavailable on this runner")) func aBrokenCacheEntryIsCompiledAgain() throws {
        guard #available(iOS 27.0, macOS 27.0, *) else { return }
        Self.loading.lock()
        defer { Self.loading.unlock() }
        let fm = FileManager.default
        // Core AI's own folder, not an API: if its layout changes, the #require below says so.
        let cache = try fm.url(for: .applicationSupportDirectory, in: .userDomainMask, appropriateFor: nil, create: false).appendingPathComponent("coreai-cache")
        func compiled() -> Set<URL> {
            Set((fm.enumerator(at: cache, includingPropertiesForKeys: nil)?.compactMap { $0 as? URL } ?? [])
                .filter { $0.lastPathComponent == "main-this.odix" && $0.path.contains("/\(ProcessInfo.processInfo.processName)/") })
        }
        for p in try fm.contentsOfDirectory(at: Self.folder, includingPropertiesForKeys: nil) where p.pathExtension == "aimodel" {
            try AIModelCache.default.deleteEntries(for: p)
        }
        let before = compiled()
        _ = try CoreAIDecoder(models: Self.folder, theta: 5_000_000)
        let mine = compiled().subtracting(before)
        try #require(mine.count == 3, "Core AI keeps its compiled models somewhere else now: \(mine.map(\.path))")
        for f in mine { try Data().write(to: f) }
        let d = try CoreAIDecoder(models: Self.folder, theta: 5_000_000)
        #expect(try mine.allSatisfy { try !Data(contentsOf: $0).isEmpty })
        #expect(try d.decode([Float16](repeating: 0, count: 64), pos: 0) >= 0)
    }

    @Test(arguments: [(1, [1]), (24, [24]), (25, [25]), (64, [64]), (65, [64, 1]), (184, [64, 64, 56])])
    func aPromptTakesTheFewestCalls(rows: Int, calls: [Int]) {
        guard #available(iOS 27.0, macOS 27.0, *) else { return }
        #expect(CoreAIDecoder.split(rows, most: 64) == calls)
    }
    #endif

    /// Answers each row with the token the self-check wants, except the first `wrong` compared ones.
    final class Scripted: CleanDecoder {
        let maxLen = 2048, hidden = 1, canVerify = true, q: Int
        var wrong: Int, badDecode: Bool, calls: [String] = []
        init(q: Int, wrong: Int, badDecode: Bool = false) { (self.q, self.wrong, self.badDecode) = (q, wrong, badDecode) }
        func next(_ row: Int) -> Int {
            let want = CoreMLClean.checkNext[row - 63]
            guard want >= 0, wrong > 0 else { return want >= 0 ? want : 7 }
            wrong -= 1; return want + 1
        }
        func prefill(_ rows: ArraySlice<[Float16]>, start: Int) throws -> Int { calls.append("prefill \(rows.count)"); return next(start + rows.count - 1) }
        func verify(_ rows: ArraySlice<[Float16]>, start: Int) throws -> [Int] { calls.append("verify \(rows.count)"); return (start..<start + rows.count).map(next) }
        func decode(_ row: [Float16], pos: Int) throws -> Int { calls.append("decode"); return badDecode ? 7 : next(pos) }
        func reset() {}
    }

    @Test(arguments: [(24, ["prefill 64", "verify 24", "verify 24"]), (64, ["prefill 64", "verify 48"])])
    func theSelfCheckRefusesAModelThatAnswersWrong(q: Int, calls: [String]) throws {
        let rows = [[Float16]](repeating: [0], count: 113), good = Scripted(q: q, wrong: 8)
        try CoreMLClean.selfCheck(good, rows)
        #expect(good.calls == calls + [String](repeating: "decode", count: 6))
        #expect(throws: (any Error).self) { try CoreMLClean.selfCheck(Scripted(q: q, wrong: 9), rows) }
        #expect(throws: (any Error).self) { try CoreMLClean.selfCheck(Scripted(q: q, wrong: 0, badDecode: true), rows) }
        #expect(throws: (any Error).self) { try CoreMLClean.selfCheck(Scripted(q: q, wrong: 0), Array(rows.dropLast())) }
    }

    /// Counts the rows it is given, by position.
    final class Rows: CleanDecoder {
        let maxLen = 2048, q = 24, hidden = 1, canVerify = true
        var got: [Float16] = []
        func prefill(_ rows: ArraySlice<[Float16]>, start: Int) throws -> Int { #expect(start == got.count); got += rows.map { $0[0] }; return 0 }
        func verify(_ rows: ArraySlice<[Float16]>, start: Int) throws -> [Int] { [] }
        func decode(_ row: [Float16], pos: Int) throws -> Int { 0 }
        func reset() {}
    }

    @Test func theFixedPromptRunsAheadAndGoesOnWhereItStopped() throws {
        let fixed = (0..<150).map(Int32.init), d = Rows()
        var cached: [Int32] = [], polls = 0
        func warm(_ stop: () -> Bool) throws { try CoreMLClean.warm(d, fixed, cached: &cached, row: { [Float16($0)] }, cancelled: stop) }
        try warm { polls += 1; return polls > 1 }  // the recording ends after one call
        #expect(cached == Array(fixed[..<64]) && d.got.count == 64)
        try warm { false }
        #expect(cached == fixed && d.got == fixed.map { Float16($0) })
        cached = [7, 8]  // another prompt is in use: it stays
        try warm { false }
        #expect(cached == [7, 8] && d.got.count == 150)
    }

    /// A decoder whose KV is one tensor of two heads.
    final class Kept: CleanDecoder {
        let maxLen = 8, q = 4, hidden = 1, canVerify = true
        var heads = [[UInt8]](repeating: .init(repeating: 0, count: 8), count: 2)
        func prefill(_ rows: ArraySlice<[Float16]>, start: Int) throws -> Int { 0 }
        func verify(_ rows: ArraySlice<[Float16]>, start: Int) throws -> [Int] { [] }
        func decode(_ row: [Float16], pos: Int) throws -> Int { 0 }
        func reset() {}
        func history(_ n: Int, filling: Bool, _ body: (UnsafeMutableRawBufferPointer) throws -> Void) throws -> Bool {
            for h in heads.indices { try heads[h].withUnsafeMutableBytes { try body(.init(rebasing: $0[..<n])) } }
            return true
        }
    }

    @Test func aStoredPromptComesBackOnlyWholeAndForItsOwnModel() throws {
        let fm = FileManager.default, root = scratchDirectory(), models = root.appendingPathComponent("m"), folder = root.appendingPathComponent("kv")
        try fm.createDirectory(at: models, withIntermediateDirectories: true)
        let weights = models.appendingPathComponent("w")
        try Data([1]).write(to: weights)
        let store = PromptStore(folder: folder, models: models), full = Kept(), prompt: [Int32] = [5, 6, 7]
        full.heads = [[1, 2, 3, 4, 5, 6, 7, 8], [11, 12, 13, 14, 15, 16, 17, 18]]
        #expect(!store.read(prompt, into: Kept()))
        store.write(prompt, from: full)
        let back = Kept()
        #expect(store.read(prompt, into: back))
        #expect(back.heads == [[1, 2, 3, 0, 0, 0, 0, 0], [11, 12, 13, 0, 0, 0, 0, 0]])
        #expect(!store.read([5, 6, 8], into: Kept()))  // another prompt
        try Data([1, 2]).write(to: weights)
        #expect(!PromptStore(folder: folder, models: models).read(prompt, into: Kept()))  // the model was replaced
        // A file cut short is not used, and goes.
        let file = try #require(try fm.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil).first)
        try Data([1, 2, 3, 11]).write(to: file)
        #expect(!store.read(prompt, into: Kept()) && !store.has(prompt))
        for last in 1...4 as ClosedRange<Int32> { store.write([last], from: full) }
        #expect(try fm.contentsOfDirectory(atPath: folder.path).count == PromptStore.kept)
    }

    @Test func aCoreAIFolderIsReadyOnlyWhenWhole() throws {
        let fm = FileManager.default
        for gone in [nil, "head.aimodel/main.hash", "chunk_00-00.aimodel", "chunk_01-01.aimodel/main.mlirb", "embed.f16"] as [String?] {
            let copy = scratchDirectory().appendingPathComponent("coreml-4b-am")
            try fm.createDirectory(at: copy.deletingLastPathComponent(), withIntermediateDirectories: true)
            try fm.copyItem(at: Self.folder, to: copy)
            if let gone { try fm.removeItem(at: copy.appendingPathComponent(gone)) }
            CoreMLClean.$coreAI4B.withValue(true) {
                #expect(LocalInstall.check(copy) == (gone == nil ? "ready" : "incomplete"), "\(gone ?? "whole")")
            }
            // the app never takes the 4B on Core AI, however whole its folder is
            #expect(LocalInstall.check(copy) == "incomplete" && !CoreMLClean.isCoreAI(copy), "\(gone ?? "whole")")
        }
    }
}

#if canImport(CoreAI)
extension LocalEnginesTests {
    /// The loader's own path reports the share: the packages load, then the missing tokenizer ends this load.
    @Test(.enabled(if: CoreAIDecoderTests.hasNeuralEngine, "Neural Engine is unavailable on this runner")) func loadingThe4BReportsItsShare() {
        guard #available(iOS 27.0, macOS 27.0, *) else { return }
        CoreAIDecoderTests.loading.lock()
        defer { CoreAIDecoderTests.loading.unlock() }
        let before = LocalEngines.readiness
        defer { LocalEngines.update { $0 = before } }
        LocalEngines.update { $0.cleanup = .installing(nil) }
        LocalEngines.update { $0.cleanup = .loading }
        CoreMLClean.$coreAI4B.withValue(true) {
            #expect(throws: (any Error).self) { try LocalModels.cleanup(CoreAIDecoderTests.folder, vocab: "/none.gguf") }
        }
        #expect(LocalEngines.readiness.cleanupLoaded == 1)
    }
}
#endif
#endif
