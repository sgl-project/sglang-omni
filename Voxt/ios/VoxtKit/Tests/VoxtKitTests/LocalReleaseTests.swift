#if canImport(VoxtLocal)
import Foundation
import Testing
@testable import VoxtKit
@testable import VoxtLocal

/// J3 without weights: the Go core's real parts, a fixed 4B answer, the release rules in between.
@Suite struct LocalReleaseTests {
    func run(_ speech: String, answer: String, keepMeaning: Bool) async throws -> ProcessResult {
        let core = VoxtCore()
        let req = ProcessRequest(task: "transcribe", text: speech, mainLanguage: "zh", feature: CoreFeature(cleanup: true), provider: CoreProvider(preset: "custom"))
        let prep = try await core.prepare(req)
        let parts = try #require(prep.parts)
        let answers = parts.map { LocalCleanupModel.release(LocalAnswer(text: answer, finishReason: "stop"), user: $0[1].content, keepMeaning: keepMeaning) }
        return try await core.finalize(FinalizeRequest(request: req, digest: prep.digest!, answers: answers))
    }

    // The old path inserts the model's pick between two options; with keepMeaning the part is kept as recognised.
    @Test func aDroppedQuestionKeepsThePart() async throws {
        let speech = "哎，对了，这家店在共和路还是南京路哈？我想想啊，是在岔口那边三层吧。"
        let picked = "<output>这家店在南京路，岔口那边三层。</output>"
        let old = try await run(speech, answer: picked, keepMeaning: false)
        #expect(old.text == "这家店在南京路，岔口那边三层。" && old.degraded != true)
        let new = try await run(speech, answer: picked, keepMeaning: true)
        #expect(new.text == speech && new.degraded == true && (new.warning ?? "").contains("question dropped"))
    }

    // A filler question the answer rightly drops must not fall back.
    @Test func aDroppedFillerQuestionIsKept() async throws {
        let speech = "我觉得预算得再加一点，怎么说呢？增加十个百分点吧。"
        let new = try await run(speech, answer: "<output>我觉得预算得再加一点，增加十个百分点。</output>", keepMeaning: true)
        #expect(new.text == "我觉得预算得再加一点，增加十个百分点。" && new.degraded != true)
    }

    // The mark the rules put back is in the text the user gets, with the answer in tags or not.
    @Test(arguments: ["<output>这个今天能上线吗。我等你消息。</output>", "这个今天能上线吗。我等你消息。"])
    func aRestoredQuestionMarkReachesTheUser(answer: String) async throws {
        let new = try await run("嗯，这个今天能上线吗？我等你消息。", answer: answer, keepMeaning: true)
        #expect(new.text == "这个今天能上线吗？我等你消息。" && new.degraded != true, "\(new)")
    }

    // The release rules run with keepMeaning off too: a changed card number keeps its part.
    @Test func changedDigitsKeepThePart() async throws {
        let speech = "卡号是六二二九七四六幺零三五。"
        let new = try await run(speech, answer: "<output>卡号是6229746103。</output>", keepMeaning: false)
        #expect(new.text == speech && new.degraded == true)
    }

    /// MEAS-05 through the real Go core: an answer of the same length with one digit changed is refused and reads as
    /// rejected; the same answer with the digits kept reads as adopted. Length alone never decides.
    @Test func aSameLengthAnswerWithOtherDigitsIsNotAdopted() async throws {
        struct Released: LocalLanguageModel {
            let text: String
            func answer(_ m: [CoreMessage]) async throws -> LocalAnswer {
                LocalCleanupModel.release(LocalAnswer(text: text, finishReason: "stop"), user: m[1].content, keepMeaning: true)
            }
        }
        let speech = "卡号是6229746103。"
        let req = ProcessRequest(task: "transcribe", text: speech, mainLanguage: "zh", feature: CoreFeature(cleanup: true), provider: CoreProvider(preset: "custom"))
        let changed = "<output>卡号是6229746104。</output>", kept = "<output>卡号是6229746103。</output>"
        #expect(changed.count == kept.count)
        let bad = try await LocalProcessCore(base: VoxtCore(), model: Released(text: changed)).process(req)
        let good = try await LocalProcessCore(base: VoxtCore(), model: Released(text: kept)).process(req)
        #expect(bad.local?.source == "rejected" && bad.text == speech, "\(bad)")
        #expect(good.local?.source == "adopted", "\(good)")
    }

    /// A long take that ends in "Oh." after a pause: that part goes and the rest stays cleaned. "Oh." alone keeps its
    /// word. A refused part names its rule, not the word the rule names.
    @Test func aPartOfOnlyFillersMayGo() async throws {
        struct Model: LocalLanguageModel {
            func answer(_ messages: [CoreMessage]) async throws -> LocalAnswer {
                let user = messages.last!.content, speech = LocalCleanupModel.input(user)
                let said = speech == "Oh." ? "" : speech.replacingOccurrences(of: " 不是 put", with: "")
                return LocalCleanupModel.release(LocalAnswer(text: "<output>\(said)</output>", finishReason: "stop"), user: user, keepMeaning: true)
            }
        }
        func run(_ text: String) async throws -> ProcessResult {
            try await LocalProcessCore(base: VoxtCore(), model: Model()).process(ProcessRequest(task: "transcribe", text: text, mainLanguage: "zh", feature: CoreFeature(cleanup: true), provider: CoreProvider(preset: "custom")))
        }
        let long = String(repeating: "投票箱必须是透明的，这样选民和观察员才能看到投票开始时箱内没有信封。", count: 2)
        let both = try await run(long + "Oh.")
        #expect(both.text == long && both.local?.source == "adopted" && both.local?.why == nil)
        let alone = try await run("Oh.")
        #expect(alone.text == "Oh." && alone.local?.why == "empty answer")
        #expect(try await run("先别发，改成 post 不是 put，可以吗？").local?.why == "exclusion dropped")
    }


    /// The 4B drops 不是 put from "改成 post 不是 put" unless asked again to keep it; the word itself is not named.
    @Test func aDroppedExclusionIsAskedForAgain() {
        #expect(LocalCleanupModel.reminder("refused: exclusion dropped: put", chinese: true)?.contains("排除") == true)
        #expect(LocalCleanupModel.reminder("refused: exclusion dropped: put", chinese: false)?.contains("put") == false)
    }
}
#endif
