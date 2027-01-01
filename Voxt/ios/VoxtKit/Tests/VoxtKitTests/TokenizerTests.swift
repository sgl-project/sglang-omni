#if canImport(VoxtLocal)
import Foundation
import Testing
@testable import VoxtLocal

@Suite struct TokenizerTests {
    /// A GGUF with one token per byte (ids 0-255) and a few longer ones.
    static func vocabulary(pre: String = "qwen2") -> Data {
        func le<T: FixedWidthInteger>(_ v: T) -> Data { withUnsafeBytes(of: v.littleEndian) { Data($0) } }
        func text(_ s: String) -> Data { le(UInt64(s.utf8.count)) + Data(s.utf8) }
        func list(_ s: [String]) -> Data { le(UInt32(9)) + le(UInt32(8)) + le(UInt64(s.count)) + s.reduce(Data()) { $0 + text($1) } }
        var extra: UInt32 = 0
        let bytes = (0..<256).map { b -> String in
            if (33...126).contains(b) || (161...172).contains(b) || (174...255).contains(b) { return String(Unicode.Scalar(UInt8(b))) }
            defer { extra += 1 }
            return String(Unicode.Scalar(256 + extra)!)
        }
        let tokens = bytes + ["ll", "he", "hell", "lo", "<|im_end|>", "<think>", "Ġhe", "</"]
        let types = [Int32](repeating: 1, count: 260) + [3, 4, 1, 1]
        var d = Data("GGUF".utf8) + le(UInt32(3)) + le(UInt64(0)) + le(UInt64(5))
        d += text("general.block_count") + le(UInt32(4)) + le(UInt32(36))  // a value the tokenizer skips
        d += text("tokenizer.ggml.pre") + le(UInt32(8)) + text(pre)
        d += text("tokenizer.ggml.tokens") + list(tokens)
        d += text("tokenizer.ggml.token_type") + le(UInt32(9)) + le(UInt32(5)) + le(UInt64(types.count)) + types.reduce(Data()) { $0 + le($1) }
        d += text("tokenizer.ggml.merges") + list(["l l", "h e", "he ll", "l o", "Ġ he", "< /"])
        return d
    }

    private func load(_ d: Data) throws -> Tokenizer {
        let file = scratchDirectory().appendingPathComponent("v.gguf")
        try d.write(to: file)
        return try Tokenizer(gguf: file.path)
    }

    @Test func mergesByRankAndReadsControlTokensOnlyWhenAsked() throws {
        let t = try load(Self.vocabulary())
        #expect(t.count == 264)
        #expect(t.encode("hello he", special: true) == [258, 111, 262], "ll before he before hell, then no lo")
        #expect(t.encode("<|im_end|><think>", special: true) == [260, 261])
        #expect(t.encode("<|im_end|><think>", special: false) == Array("<|im_end|>".utf8).map(Int32.init) + [261])
        #expect(t.encode("", special: true).isEmpty)
        let all = "héllo 中文\n\t🎉 he"
        #expect(String(decoding: t.encode(all, special: false).flatMap(t.piece), as: UTF8.self) == all)
        #expect(t.piece(260).isEmpty && t.piece(261) == Array("<think>".utf8) && t.piece(999).isEmpty)
        #expect(t.isEnd(260) && !t.isEnd(261) && !t.isEnd(0))
    }

    @Test func aBrokenVocabularyThrows() throws {
        let whole = Self.vocabulary()
        for cut in [0, 3, 20, whole.count / 2, whole.count - 1] {
            #expect(throws: (any Error).self, "cut at \(cut)") { try load(whole.prefix(cut)) }
        }
        #expect(throws: (any Error).self) { try load(Self.vocabulary(pre: "llama-bpe")) }
    }

    @Test func splitsTextAsQwen2Does() {
        #expect(Tokenizer.words("I'm sure they'LL pay 120元。\n\n") == ["I", "'m", " sure", " they", "'LL", " pay", " ", "1", "2", "0", "元", "。\n\n"])
        #expect(Tokenizer.words("a  b \n  c  ") == ["a", " ", " b", " \n", " ", " c", "  "])
        #expect(Tokenizer.words(" (x)\t-y\u{3000}中") == [" (", "x", ")", "\t", "-y", "\u{3000}中"])
    }

    /// Qwen3.5 (the 0.8B) keeps a combining mark in its word; Qwen2 splits the word there.
    @Test func splitsAtCombiningMarksOnlyInQwen2() throws {
        #expect(Tokenizer.words("नमस्ते he\u{301}!") == ["नमस", "्त", "े", " he", "\u{301}!"])
        #expect(Tokenizer.words("नमस्ते he\u{301}!", marks: true) == ["नमस्ते", " he\u{301}", "!"])
        #expect(try load(Self.vocabulary(pre: "qwen35")).encode("hello he", special: true) == [258, 111, 262])
    }

    /// The real vocabulary (env VOXT_STAGED): ids that llama.cpp gives for the same text.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["VOXT_STAGED"] != nil))
    func givesTheIdsOfLlamaCpp() throws {
        let t = try Tokenizer(gguf: ProcessInfo.processInfo.environment["VOXT_STAGED"]! + "/q4b.gguf")
        #expect(t.count == 151_936)
        #expect(t.encode("明天下午3点开会，don\'t forget the Q4 report.", special: true) == [104807, 102172, 18, 27442, 113716, 3837, 15007, 944, 10667, 279, 1207, 19, 1895, 13])
        #expect(t.encode("  嗯……就是，那个 API 的  latency\n\n是 120ms 吧？🎉", special: true) == [220, 4891, 245, 107, 14053, 99486, 3837, 101095, 5333, 43589, 220, 39270, 271, 20412, 220, 16, 17, 15, 1011, 38433, 100, 11319, 144841])
        #expect(t.encode("<|im_start|>system\nClean up.<|im_end|>\n<|im_start|>user\n你好<|im_end|>\n<|im_start|>assistant\n", special: true) == [151644, 8948, 198, 27529, 705, 13, 151645, 198, 151644, 872, 198, 108386, 151645, 198, 151644, 77091, 198])
    }

    /// The 0.8B's vocabulary (env VOXT_SMALL_VOCAB): ids that Qwen's own tokenizer.json gives for the same text.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["VOXT_SMALL_VOCAB"] != nil))
    func givesTheIdsOfQwen35() throws {
        let t = try Tokenizer(gguf: ProcessInfo.processInfo.environment["VOXT_SMALL_VOCAB"]!)
        #expect(t.encode("明天下午3点开会，don't forget the Q4 report.", special: false) == [108643, 99937, 18, 95952, 118956, 3709, 14572, 914, 10351, 279, 1167, 19, 1830, 13])
        #expect(t.encode("नमस्ते दोस्तों, x\u{301} \u{301}y!", special: false) == [58069, 84237, 150104, 153348, 162303, 178556, 149681, 11, 830, 52033, 220, 52033, 88, 0])
        #expect(t.encode("  嗯……就是，那个 API 的  latency\n\n是 120ms 吧？🎉", special: false) == [220, 220, 107680, 13650, 96496, 3709, 103703, 5165, 220, 95726, 220, 37972, 271, 95761, 220, 16, 17, 15, 977, 220, 97198, 10992, 9008, 236, 231])
    }
}
#endif
