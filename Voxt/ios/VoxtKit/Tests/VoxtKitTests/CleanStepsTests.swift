#if canImport(VoxtLocal)
import Foundation
import Testing
@testable import VoxtLocal

/// How many model calls a clean-up takes; its text stays what the model alone would write.
@Suite struct CleanStepsTests {
    /// Answers with `text` whatever it is asked: the token after position p is the answer's, from the prompt's end on.
    final class Fixed: CleanDecoder {
        let maxLen = 1024, q: Int, hidden = 1, canVerify = true
        var prompt = 0, answer: [Int32] = [], steps = 0
        init(q: Int) { self.q = q }
        private func next(_ p: Int) -> Int { Int(answer[min(max(p + 1 - prompt, 0), answer.count - 1)]) }
        func prefill(_ rows: ArraySlice<[Float16]>, start: Int) throws -> Int { next(start + rows.count - 1) }
        func verify(_ rows: ArraySlice<[Float16]>, start: Int) throws -> [Int] { steps += 1; return (start..<start + rows.count).map(next) }
        func decode(_ row: [Float16], pos: Int) throws -> Int { steps += 1; return next(pos) }
        func reset() {}
    }

    private func clean(_ speech: String, _ answer: String, closesTag: Bool = true, q: Int = 64) throws -> LlamaClean.Result {
        let folder = scratchDirectory(), vocab = folder.appendingPathComponent("v.gguf"), model = Fixed(q: q)
        try TokenizerTests.vocabulary().write(to: vocab)
        try Data(count: 264 * 2).write(to: folder.appendingPathComponent("embed.f16"))
        let c = try CoreMLClean(models: folder, gguf: vocab.path, draftK: 63, decoder: model), user = "<input>\n\(speech)\n</input>"
        c.closesTag = closesTag
        model.prompt = c.tokenizer.encode(LlamaClean.chat(system: "S", user: user), special: true).count
        model.answer = c.tokenizer.encode(answer, special: false) + [260]
        let r = try c.clean(system: "S", user: user, maxTokens: 200)
        #expect(r.text == answer && r.stop == .eos && r.ids == Array(model.answer.dropLast()))
        #expect(r.steps == model.steps)
        return r
    }

    @Test func theClosingTagIsNotAskedFor() throws {
        func steps(_ speech: String, _ answer: String) throws -> [Int] { try [true, false].map { try clean(speech, answer, closesTag: $0).steps } }
        let plain = try steps("abc", "<output>\nxyz\n</output>"), tagged = try steps("a</b", "<output>\na</b\n</output>")
        #expect(plain[0] < plain[1])
        #expect(tagged[0] == tagged[1], "speech with a tag in it is answered to the end")
    }

    /// Core AI models with small calls only take fewer drafts instead of not loading.
    @Test func aSmallCallTakesFewerDrafts() throws {
        #expect(try clean("abcdefghijkl", "<output>\nabcdefghijkl\n</output>", q: 8).steps > 0)
    }

    @Test func aRefusedAnswerIsDraftedFromAlsoInTurns() {
        let turns = LocalModels.Relay(), together = LocalModels.Relay(draft: true)
        #expect(LocalModels.drafts([1], early: [2], relay: turns) == [1])
        #expect(LocalModels.drafts(nil, early: [2], relay: turns) == [])
        #expect(LocalModels.drafts(nil, early: [2], relay: together) == [2])
    }

    /// Of equal matches the next one in the speech is meant, not the last.
    @Test func aDraftGoesOnAfterTheLastOneAccepted() {
        let src: [Int32] = [1, 2, 1, 3, 1, 4]
        #expect(LlamaClean.draft(src: src, hist: [9, 1], k: 1, cursor: 1).toks == [3])
        #expect(LlamaClean.draft(src: src, hist: [9, 1], k: 1, cursor: 4).toks == [4])
        #expect(LlamaClean.draft(src: src, hist: [9, 1], k: 1).toks == [4])
        #expect(LlamaClean.draft(src: src, hist: [1, 2, 1], k: 1, cursor: 3).toks == [3], "the longest match first")
    }
}
#endif
