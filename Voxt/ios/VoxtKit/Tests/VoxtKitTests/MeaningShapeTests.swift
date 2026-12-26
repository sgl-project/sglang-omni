#if canImport(VoxtLocal)
import Testing
@testable import VoxtKit
@testable import VoxtLocal

/// F3 (QUAL-01/03): with keepMeaning the release refuses a clean-up that turns a question or request into a statement,
/// drops every hedge, drops an opening "don't", or loses much of a long part or its last sentence. The part is then
/// typed as recognised. Ordinary clean-up (fillers, repeats, corrections, numerals) still goes through.
struct MeaningShapeTests {
    static func why(_ input: String, _ answer: String) -> String? {
        let (text, why) = Dictation.insertText("<output>\(answer)</output>", input: input, keepMeaning: true)
        #expect((text == nil) == (why != nil))
        return why
    }

    static let long = "下周一上午十点开产品评审会，地点在三楼的大会议室，请大家提前把需求文档看一遍。"
        + "这次主要讨论支付模块的改版方案，还有新用户引导页的交互细节。"
        + "会后每个小组要在周三之前提交排期，有问题直接在群里说。"

    @Test(arguments: [
        // North star: the 4B drops 可以吗 (and 先别发).
        ("先别发，改成 POST，不是 PUT，可以吗？", "改成POST，不是PUT。", "question dropped"),
        ("先别发，改成 POST，不是 PUT，可以吗。", "先别发，改成POST，不是PUT。", "question dropped"),
        ("先别发，改成 POST，不是 PUT，可以吗。", "改成POST，不是PUT，可以吗？", "negation dropped"),
        ("先别发，改成 POST，不是 PUT，可以吗？", "先别发，改成PUT，不是POST，可以吗？", "correction reversed: wrote PUT, said POST"),
        // North star: the last correction holds; the hour taken back must not come back, nor be turned into "not changed".
        ("明天下午三点，不，改成四点，会议室 B。", "明天下午3点，会议室B。", "correction reversed: wrote 3, said 4"),
        ("明天下午三点，不，改成四点，会议室 B。", "明天下午3点不改成4点，会议室B。", "negation added"),
        // TEXT 3: an alternative the speaker rules out must stay ruled out, whatever the term.
        ("先别发，改成 POST，不是 PUT，可以吗？", "先别发，改成POST，可以吗？", "exclusion dropped: put"),
        ("这次部署到 K8S，不是 ECS。", "这次部署到K8S。", "exclusion dropped: ecs"),
        ("接口走 gRPC，不是 REST。", "接口走gRPC。", "exclusion dropped: rest"),
        ("这个不是 API 的问题，是网络的问题。", "这是网络的问题。", "exclusion dropped: api"),
        ("预算定八十万，不是六十万。", "预算定80万。", "exclusion dropped: 600000"),
        ("Use Postgres for the cache, not Redis.", "Use Postgres for the cache.", "exclusion dropped: redis"),
        ("Ship it on v3 instead of v2.", "Ship it on v3.", "exclusion dropped: v2"),
        // A letter or digit that names a place is a value: not swapped, not dropped.
        ("明天下午三点，不，改成四点，会议室 B。", "明天下午4点，会议室C。", "value changed: C"),
        ("明天下午三点，不，改成四点，会议室 B。", "明天下午4点。", "designator dropped: B"),
        ("在 B 座三楼开会。", "在三楼开会。", "designator dropped: B"),
        ("Meet me at Gate B after lunch.", "Meet me at Gate D after lunch.", "value changed: D"),
        ("Meet me at Gate 5 after lunch.", "Meet me after lunch.", "designator dropped: 5"),
        // A cue that corrects the hour does not take the room back.
        ("会议室 B，三点，不，四点开会。", "四点开会。", "designator dropped: B"),
        // A room number counts whole; a wrong one the number rule lets through is still a changed value.
        ("明天在会议室12开会。", "明天开会。", "designator dropped: 12"),
        ("Meet me in Room 12 at noon.", "Meet me at noon.", "designator dropped: 12"),
        ("Meet me in Room 305 at noon.", "Meet me at noon.", "digits changed: 305"),  // 3+ digits stay the digit rule's
        ("一楼会议室12，下午3点开会。", "一楼会议室13，下午3点开会。", "value changed: 13"),
        ("明天在会议室12开会。", "明天在会议室13开会。", "number nobody said: 13"),
        // 不用 run into the value excludes it: the roles swapped in the answer's own words.
        ("先别发，改成 POST，不是 PUT，可以吗？", "先别发，用PUT不用POST，可以吗？", "correction reversed: wrote PUT, said POST"),
        ("能不能把会议改到周四。", "把会议改到周四。", "question dropped"),
        ("这个接口是不是已经废弃了。", "这个接口已经废弃了。", "question dropped"),
        ("can you send me the file by Friday.", "Send the file by Friday.", "question dropped"),
        // The count of negations stays the same, but the opening order not to was flipped.
        ("先别上线，测试还没跑完。", "上线吧，测试还没跑完，不能等了。", "negation dropped"),
        ("Don't merge it yet, the tests are not green.", "Merge it now, the tests are not green, nobody cares.", "negation dropped"),
        ("我觉得这个方案太复杂了。", "这个方案太复杂了。", "hedge dropped"),
        ("也许明天会下雨，大概要带伞。", "明天会下雨，要带伞。", "hedge dropped"),
        (long, "下周一上午10点开产品评审会。", "answer too short"),
        (long, "下周一上午10点开产品评审会，地点在三楼的大会议室，请大家提前把需求文档看一遍。这次主要讨论支付模块的改版方案，还有新用户引导页的交互细节。",
         "last sentence dropped"),
    ])
    func refused(_ input: String, _ answer: String, _ reason: String) {
        #expect(Self.why(input, answer) == reason)
    }

    @Test(arguments: [
        ("先别发，改成 POST，不是 PUT，可以吗？", "先别发，改成POST，不是PUT，可以吗？"),
        ("先别发，改成 POST，不是 PUT，可以吗。", "先别发，改成 POST，不是 PUT，可以吗？"),
        ("明天下午三点，不，改成四点，会议室 B。", "明天下午4点，会议室B。"),
        ("明天下午三点不改成四点了，还是三点。", "明天下午3点不改成4点了，还是3点。"),
        // The 1.7B writes a question mark before the correction.
        ("明天下午三点？不，改成四点。会议室B。", "明天下午四点，会议室B。"),
        ("先别发，改成 POST，不是 PUT，可以吗？", "先别发，改成POST而非PUT，可以吗？"),
        ("先别发，改成 POST，不是 PUT，可以吗？", "先别发，改成POST，PUT不行，可以吗？"),
        ("先别发，改成 POST，不是 PUT，可以吗？", "先别发，改成POST，不要PUT，可以吗？"),
        ("先别发，改成 POST，不是 PUT，可以吗？", "先别发，用POST不用PUT，可以吗？"),
        // A value taken back is no exclusion; neither is either-or, nor a plain word after "not".
        ("明天下午三点，不对，不是三点，是四点，会议室 B。", "明天下午4点，会议室B。"),
        ("不是 PUT 就是 POST，你定。", "PUT或POST，你定。"),
        ("Let's do it now, not later.", "Let's do it now."),
        // A place letter the speaker took back may go.
        ("会议室 B，不对，会议室 C，下午开会。", "会议室C，下午开会。"),
        ("会议室B，不对，C，下午开会。", "会议室C，下午开会。"),
        ("会议室12，不对，13，下午开会。", "会议室13，下午开会。"),
        ("明天在会议室12开会。", "明天在会议室十二开会。"),
        ("订单号四零七二九五一六三八四零，今天到。", "订单号407295163840，今天到。"),
        ("能不能帮我把会议改到周四。", "请帮我把会议改到周四。"),
        ("那个怎么说呢，这个方案有点复杂。", "这个方案有点复杂。"),
        ("嗯那个就是我们这个版本呢先不发吧，然后周五的时候再看一下。", "这个版本先不发，周五再看一下。"),
        ("Could you check the logs", "Could you check the logs?"),
        // 特别 and 别人 are not negations.
        ("特别感谢大家，这周辛苦了。", "非常感谢大家，这周辛苦了。"),
        ("不要紧，明天再说。", "没关系，明天再说。"),
        ("先别删，我再看看。", "先不要删，我再看看。"),
        // One hedge left is enough.
        ("我觉得也许可以，大概周五吧。", "我觉得周五可以。"),
        (long, "下周一上午10点开产品评审会，地点在三楼大会议室，请提前看需求文档。这次讨论支付模块改版方案和新用户引导页的交互细节。会后各小组周三前提交排期，有问题在群里说。"),
        // Fillers and repeats go; a closing correction folds into an earlier sentence.
        ("嗯，那个，就是说，我们这个这个合同的签约日期呢，定在下周二，地点在客户公司那边。然后呃材料由小王准备。不对，改成小李准备。",
         "合同的签约日期定在下周二，地点在客户公司。材料由小李准备。"),
        ("Um so the release, the release is on Monday. Uh we still need the design review. The demo is on Friday afternoon.",
         "The release is on Monday. We still need the design review. The demo is on Friday afternoon."),
    ])
    func kept(_ input: String, _ answer: String) {
        #expect(Self.why(input, answer) == nil)
    }

    /// 不要 / 不用 run into a value rules it out; set off by a comma it is still a correction cue.
    @Test func dontRunIntoAValueExcludesIt() {
        #expect(Correction.choices("用POST不用PUT").map(\.0) == ["POST"])
        #expect(Correction.choices("八十，不要，八十五").map(\.0) == ["85"])
        #expect(Correction.choices("三点，不，改成四点").map(\.0) == ["4"])
    }

    @Test func onlyAPlaceLetterIsADesignator() {
        #expect(Meaning.designators("I booked a room, a desk and Room a in the 5G 区.").isEmpty)
        #expect(Meaning.designators("会议室 B，B 座，Gate 3").map(\.0) == ["B", "B", "3"])
        // A number with a unit or time after the place word is no room: "号12点", "区2023年".
        #expect(Meaning.designators("会议室12，Room 305，五号12点，三区2023年").map(\.0) == ["12", "305"])
    }

    /// A lower-case word after "instead of" is a term only when the glossary or the take writes it as one.
    @Test(arguments: [
        ("Ship it with Postgres instead of mysql.", "Ship it with Postgres.", "术语表：\n- MySQL\n", "exclusion dropped: mysql"),
        ("Use Postgres instead of redis, Redis costs too much.", "Use Postgres, Redis costs too much.", "", "exclusion dropped: redis"),
        ("Ship it now instead of waiting.", "Ship it now.", "术语表：\n- MySQL\n", nil),
    ])
    func lowerCaseTermsAfterInsteadOf(_ input: String, _ answer: String, _ known: String, _ reason: String?) {
        #expect(Dictation.insertText("<output>\(answer)</output>", input: input, keepMeaning: true, known: known).1 == reason)
    }
}
#endif
