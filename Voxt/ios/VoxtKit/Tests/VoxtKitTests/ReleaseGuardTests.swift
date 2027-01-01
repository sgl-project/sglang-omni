#if canImport(VoxtLocal)
import Testing
@testable import VoxtKit
@testable import VoxtLocal

/// F2 (QUAL-01/02): the release refuses a clean-up that changes a value or translates or swaps a term, unless a spoken
/// correction chose the new value; ordinary clean-up (fillers, punctuation, numerals, spaced letters) still goes through.
struct ReleaseGuardTests {
    static func why(_ input: String, _ answer: String, known: String = "") -> String? {
        let (text, why) = Dictation.insertText("<output>\(answer)</output>", input: input, keepMeaning: true, known: known)
        #expect((text == nil) == (why != nil))
        return why
    }

    @Test(arguments: [
        ("明天下午三点开会。", "明天下午四点开会。", "number nobody said: 4"),
        ("明天下午三点开会。", "明天下午4点开会。", "number nobody said: 4"),
        ("报告周三交。", "报告周四交。", "number nobody said: 4"),
        ("转化率提高了百分之十五。", "转化率提高了50%。", "value changed: 50%"),
        ("转化率提高了15%。", "转化率提高了50%。", "number nobody said: 50"),
        ("这个修复会进 v2.1 版本。", "这个修复会进 v2.2 版本。", "value changed: 2.2"),
        ("这段路跑了五公里。", "这段路跑了5英里。", "unit changed: 英里"),
        ("上午十点开会。", "下午10点开会。", "unit changed: 下午"),
        ("这个接口用 POST 请求。", "这个接口用 PUT 请求。", "term changed: PUT"),
        ("部署K八S集群", "部署K8T集群。", "term translated: K8T"),
        ("set a timer for ten minutes", "Set a timer for 10 hours.", "unit changed: 小时"),
        // A price read as two numbers, its point moved off the seam: the amount is ten times larger.
        ("the fee should be nineteen ninety-five", "The fee should be 199.5.", "value changed: 199.5"),
    ])
    func valueChangesAreRefused(_ input: String, _ answer: String, _ want: String) {
        #expect(Self.why(input, answer) == want)
    }

    /// Small clean-up models drop the letters of an ID, or leave a correction that contradicts itself.
    @Test(arguments: [
        ("The shipping ID is ship nine nine two eight three seven four one.", "The shipping ID is 99283741.", "code prefix dropped: ship"),
        ("The code is S S S S five five two eight one.", "The code is SSS55281.", "term changed: SSS55281"),
        ("预算写了三万块，不对，是五万块。", "预算写了五万块，不对，是五万块。", "correction repeats one value"),
        ("下午去李园，不对，黎园，黎是黎明的黎。", "下午去李园，不对，黎是黎明的黎。", "correction dropped: 黎园"),
        ("嗯，那个，就是说，帮我写个 data migration 脚本吧。", "帮我写个数据迁移脚本吧。", "term translated: data migration"),
    ])
    func brokenCodesAndCorrectionsAreRefused(_ input: String, _ answer: String, _ want: String) {
        #expect(Self.why(input, answer) == want)
    }

    @Test(arguments: [
        // the letters stay, run into the digits or spelled together
        ("The shipping ID is ship nine nine two eight three seven four one.", "The shipping ID is SHIP99283741."),
        ("My case number is C A S E five five two eight one seven three four.", "My case number is CASE 55281734."),
        ("My reference number is T X three three four four five five one.", "My reference number is TX3344551."),
        ("Call me at five five five one two three four.", "Call me at 5551234."),
        // the correction carried out, or kept as spoken
        ("预算写了三万块，不对，是五万块。", "预算写了五万块。"),
        ("预算写了三万块，不对，是五万块。", "预算写了三万块，不对，是五万块。"),
        ("下午去李园，不对，黎园，黎是黎明的黎。", "下午去黎园，黎是黎明的黎。"),
        ("内存设成四 G，不对，八句，等等，错了，是十六句。", "内存设成四 G，八 G，错了，是十六 G。"),
        ("嗯，那个，帮我写个 data migration 脚本吧。", "帮我写个 data migration 脚本吧。"),
    ])
    func completeCodesAndCorrectionsAreReleased(_ input: String, _ answer: String) {
        #expect(Self.why(input, answer) == nil)
    }

    /// A question that only lost its mark is repaired. One that lost its words, or was taken back, is not.
    @Test(arguments: [
        ("嗯，这个今天能上线吗？我等你消息。", "这个今天能上线吗。我等你消息。", "这个今天能上线吗？我等你消息。"),
        ("密码是六位，还是八位？", "密码是六位，还是八位", "密码是六位，还是八位？"),
        ("改一下用户密码。用户密码？可能行吧。", "改一下用户密码。可能行吧。", nil),
        ("先别提交，改成 PATCH，行不行呢？", "先别提交，改成 PATCH。", nil),
        ("明天能到吗？后天能到吗？", "明天能到吗。后天能到吗。", "明天能到吗？后天能到吗？"),
        ("要两个星期？哦不对，三个星期。", "三个星期。", "三个星期。"),
        ("要两个星期？哦不对，要三个星期。", "要两个星期。哦不对，要三个星期。", "要两个星期。哦不对，要三个星期。"),
    ] as [(String, String, String?)])
    func aLostQuestionMarkIsRestored(_ input: String, _ answer: String, _ want: String?) {
        #expect(Dictation.insertText(answer, input: input, keepMeaning: true).0 == want)
    }

    @Test func aSwapBetweenTwoGlossaryTermsIsRefused() {
        #expect(Self.why("这个接口用 POST 请求。", "这个接口用 PUT 请求。", known: "术语表：\n- POST\n- PUT") == "term changed: PUT")
        #expect(Self.why("delete接口先别上线。", "GitHub接口先别上线。", known: "术语表：\n- GitHub\n- DELETE") == "term changed: GitHub")
    }

    @Test(arguments: [
        ("这个 deadline 是周五。", "这个截止日期是周五。", "term translated: deadline"),
        ("这个接口用 POST 提交。", "这个接口用发送提交。", "term translated: post"),
        ("先发一个 POST 请求。", "先发送一个请求。", "term translated: post"),
        ("截止日期是周五。", "deadline 是周五。", "term translated: deadline"),
    ])
    func translatedTermsAreRefused(_ input: String, _ answer: String, _ want: String) {
        #expect(Self.why(input, answer) == want)
    }

    @Test(arguments: [
        // corrections the existing cue logic recognises license the new value
        ("下午三点，不，改成四点开会。", "下午四点开会。"),
        ("增长了百分之十五，不对，百分之二十。", "增长了20%。"),
        ("版本是2.1，不对，2.2。", "版本是2.2。"),
        ("用 Redis，不对，用 Memcached 做缓存。", "用 Memcached 做缓存。"),
        // ordinary clean-up
        ("嗯，那个，明天下午三点，呃，开会。", "明天下午3点开会。"),
        ("百分之七十的用户都在用。", "70%的用户都在用。"),
        ("下午两点半在三楼开会。", "14:30在3楼开会。"),
        ("这个两千五百块钱。", "这个2500块钱。"),
        ("今天跑了五公里。", "今天跑了5公里。"),
        ("把 v2.1 发出去", "把 v2.1 发出去。"),
        ("the fee should be nineteen ninety-five", "The fee should be 19.95."),
        ("a charge for sixty-four fifteen", "A charge for 64.15."),
        ("我们用 a p i 调一下", "我们用 API 调一下。"),
        ("代码在 git hub 上", "代码在 GitHub 上。"),
        ("返回的是 jason 格式", "返回的是 JSON 格式。"),
        ("先用 post 再 put", "先用 POST 再 PUT。"),
        ("嗯 OK，那我们开始吧", "好，那我们开始吧。"),
        ("我们一起看一下这个 bug", "我们一起看一下这个 bug。"),
        ("um so we should ship it on friday", "We should ship it on Friday."),
        ("Please send the PDF to the team by Friday", "Please send the PDF to the team by Friday."),
        // f2v: spoken digits inside a term or code, and a unit after a number spelled in English
        ("我们用 DeepSeek V三 跑一下", "我们用 DeepSeek V3 跑一下。"),
        ("把 L two 正则项加进去", "把 L2 正则项加进去。"),
        ("部署K八S集群", "部署K8S集群。"),
        ("单号P五三二七六一八二四三零六九", "单号P5327618243069。"),
        ("set a timer for ten minutes", "Set a timer for 10 minutes."),
        ("it cost about twelve dollars", "It cost about 12 dollars."),
    ])
    func ordinaryCleanupGoesThrough(_ input: String, _ answer: String) {
        #expect(Self.why(input, answer) == nil)
    }

    @Test func aCorrectionAfterRepeatedFillersKeepsTheNextClause() {
        let correction = String(repeating: "嗯", count: 30) + "周四开会"
        let start = ContinuousClock.now
        let clauses = Correction.afterCue("周三，不对，" + correction + "，下午见")
        #expect(ContinuousClock.now - start < .seconds(1))
        #expect(clauses.map(\.0) == [correction])
        #expect(clauses.map(\.1) == ["下午见"])
    }

    /// The glossary reaches the guard through the system prompt: a misheard term it fixes is kept.
    @Test func aGlossaryTermTheAnswerRestoresIsKept() {
        let a = LocalAnswer(text: "<output>提一个 PR。</output>", finishReason: "stop")
        let user = "<input>\n提一个批阿\n</input>"
        #expect(LocalCleanupModel.release(a, user: user, keepMeaning: true, system: "术语表：\n- PR").error == nil)
        #expect(LocalCleanupModel.release(a, user: user, keepMeaning: true).error == "refused: term translated: PR")
    }

    /// Runs the clean-up with these answers in turn; what it released, and the messages and drafts it asked with.
    static func ask(_ speech: String, _ answers: [String], reminds: Bool = true) throws -> (LocalAnswer, [String], [String?]) {
        var asked: [String] = [], drafts: [String?] = []
        let out = try LocalCleanupModel.answer([CoreMessage(role: "system", content: "Rules."), CoreMessage(role: "user", content: "<input>\n\(speech)\n</input>")],
                                               reminds: reminds) { m, again in
            asked.append(m[1].content); drafts.append(again)
            guard asked.count <= answers.count else { throw LocalEngineError.unavailable("asked too often") }
            return LocalAnswer(text: "<output>\(answers[asked.count - 1])</output>", finishReason: "stop")
        }
        return (out, asked, drafts)
    }

    @Test(arguments: [
        ("我可能周五下午到公司，你先准备一下。", "我周五下午到公司，你先准备一下。", "我可能周五下午到公司，你先准备一下。", "注意：要保留“可能”"),
        ("I'm not totally sure, but I think the courier threw it.", "I think the courier threw it.", "I'm not totally sure, but I think the courier threw it.", "Note: keep phrases"),
        ("你能不能帮我看看高层还有没有房间？", "帮我看看高层的房间。", "你能不能帮我看看高层还有没有房间？", "注意：问句"),
        ("单号是五五二八一七三，帮我查一下。", "单号是5528，帮我查一下。", "单号是5528173，帮我查一下。", "注意：数字"),
    ])
    func aRefusedAnswerIsAskedForOnceMoreWithAReminder(_ speech: String, _ bad: String, _ good: String, _ note: String) throws {
        let (out, asked, drafts) = try Self.ask(speech, [bad, good])
        #expect(out.error == nil && out.text.contains(good))
        #expect(asked.count == 2 && asked[1].hasPrefix(asked[0] + "\n\n" + note))
        #expect(drafts == [nil, "<output>\(bad)</output>"])
        // Refused again: the part stays as recognised, for the first reason, and there is no third try.
        let (still, twice, _) = try Self.ask(speech, [bad, "1234 " + bad])
        #expect(still.error == (try Self.ask(speech, [bad], reminds: false)).0.error && still.error != nil && twice.count == 2)
    }

    @Test func otherAnswersAreAskedForOnce() throws {
        #expect(try Self.ask("我可能周五到。", ["我可能周五到。"]).1.count == 1)
        #expect(try Self.ask("我可能周五到。", ["我周五到。"], reminds: false).1.count == 1, "the 0.8B has no place for a note")
        let (negation, asked, _) = try Self.ask("这个不是我们要的版本，先不要发。", ["这个是我们要的版本，发吧。"])
        #expect(negation.error != nil && asked.count == 1, "a reminder does not bring a negation back")
    }

    /// Each of these ended the process: numbers longer than an Int holds, loops of 万 or "thousand", full-width digits,
    /// and "İ", which gets longer in lower case. The clean-up must come through as written.
    @Test(arguments: [
        ("The tracking number is 99662171850493260183 for the order.", "The tracking number is 99662171850493260183 for the order."),
        ("卡号是99662171850493260183，嗯，请查一下。", "卡号是99662171850493260183，请查一下。"),
        ("卡号是9966217185049327，嗯，请查一下。", "卡号是9966217185049327，请查一下。"),
        ("大概三万万万万万万万个，嗯，就这样。", "大概三万万万万万万万个，就这样。"),
        ("It is thousand thousand thousand thousand thousand thousand thousand thousand, um, done.",
         "It is thousand thousand thousand thousand thousand thousand thousand thousand, done."),
        ("房间是３０５，嗯，请查一下。", "房间是３０５，请查一下。"),
        ("İstanbul to İzmir, um, room four zero four", "İstanbul to İzmir, room four zero four"),
    ]) func oddNumbersAndLettersComeThrough(input: String, answer: String) {
        #expect(Dictation.insertText("<output>\(answer)</output>", input: input, keepMeaning: true).0 == answer)
    }

    /// A recogniser's loop of fillers after a correction cue doubled the work with every one more.
    @Test func aLoopOfFillersIsReadAtOnce() {
        let text = "周三，不对，" + String(repeating: "嗯", count: 24) + "周四开会", start = ContinuousClock.now
        #expect(Correction.afterCue(text).map(\.0) == [String(repeating: "嗯", count: 24) + "周四开会"])
        #expect(ContinuousClock.now - start < .milliseconds(500))
    }

    /// Past 2^53 a Double rounds: the last digit of a card number has to count.
    @Test func aWrongDigitInALongNumberIsSeen() {
        for n in ["9966217185049327", "99662171850493260183"] {
            let wrong = String(n.dropLast()) + "6"
            #expect(AddedNumbers.added(input: "卡号是\(n)", answer: "卡号是\(n)").isEmpty)
            #expect(AddedNumbers.added(input: "卡号是\(n)", answer: "卡号是\(wrong)") == [wrong])
        }
    }
}
#endif
