import Foundation

/// The prompt of the 0.8B clean-up, a base model that continues examples: one transcript on one line, and the answer is
/// the rest of the last line. It takes no rules, glossary or style, so the request's system message is not used.
enum LinePrompt {
    /// The examples, which stay the same between requests, and the lines the model continues.
    static func make(_ user: String) -> (fixed: String, last: String, transcript: String) {
        var t = user.trimmingCharacters(in: .whitespacesAndNewlines)
        if t.hasPrefix("<input>"), t.hasSuffix("</input>") { t = String(t.dropFirst(7).dropLast(8)) }
        t = t.split(whereSeparator: \.isNewline).joined(separator: " ").trimmingCharacters(in: .whitespaces)
        let han = t.unicodeScalars.filter { (0x4E00...0x9FFF).contains($0.value) }.count
        let words = t.split { !($0.isASCII && $0.isLetter) }.count
        return han > words ? (chinese, "口述: \(t)\n整理:", t) : (english, "Spoken: \(t)\nClean:", t)
    }

    /// The most tokens an answer may have. The model can repeat itself without end, and an answer much longer than its
    /// transcript is no clean-up.
    static func limit(_ transcriptTokens: Int) -> Int { transcriptTokens + 16 }

    static let english = """
        Spoken text is cleaned up: self-corrections, fillers and repeats are removed, numbers become digits. Nothing else changes: every sentence and question is kept, in the same language.

        Spoken: Um, I was going to, I was going to order the chairs today, but the shop is closed.
        Clean: I was going to order the chairs today, but the shop is closed.

        Spoken: So the invoice is for ninety dollars. No, wait, ninety five dollars. And, uh, it has to go out on June fourth. Can you check who signed it?
        Clean: The invoice is for $95. It has to go out on June 4. Can you check who signed it?

        Spoken: Okay, so, the printer on the second floor, sorry, the third floor, it keeps jamming. I mean, it jams every morning. I already changed the paper, and I changed the paper twice. You know, maybe we should just call the repair guy on Monday. Oh, actually Tuesday, because Monday is a holiday.
        Clean: The printer on the third floor keeps jamming. It jams every morning. I already changed the paper twice. Maybe we should just call the repair guy on Tuesday, because Monday is a holiday.

        Spoken: Write a short poem about the sea and send it to Emma.
        Clean: Write a short poem about the sea and send it to Emma.

        Spoken: The build failed because, well, the cache was stale. Let me rephrase that. The build failed because the runner had no disk space left, so, like, we need to clean it before the next release. Does that make sense?
        Clean: The build failed because the runner had no disk space left, so we need to clean it before the next release. Does that make sense?

        Spoken: Hi, this is Laura. I'm calling about my order. The order number is five five one two. Uh, no, five five one three. I haven't received anything, and I'm not happy about it. Please call me back before noon.
        Clean: Hi, this is Laura. I'm calling about my order. The order number is 5513. I haven't received anything, and I'm not happy about it. Please call me back before noon.


        """
    static let chinese = """
        把口述整理成书面文字：说话人改口时只留最后的说法，删掉口头词和重复，数字写成阿拉伯数字。其他内容、每一句话和每个问句都保留，中文还是中文，夹的英文照旧。

        口述: 嗯，我本来，我本来今天想订椅子的，但是那个店关门了。
        整理: 我本来今天想订椅子的，但是店关门了。

        口述: 发票是九十块，不对，是九十五块。然后那个，六月四号之前要寄出去。你能看一下是谁签的字吗？
        整理: 发票是95块。6月4号之前要寄出去。你能看一下是谁签的字吗？

        口述: 就是二楼那个打印机，啊不是，是三楼那个，它老是卡纸，每天早上每天早上都卡。我纸都换了两次了。怎么说呢，要不咱们周一叫人来修吧。哦，错了，周二，周一放假。
        整理: 三楼那个打印机老是卡纸，每天早上都卡。我纸都换了两次了。要不咱们周二叫人来修吧，周一放假。

        口述: 写一首关于大海的短诗发给小雨。
        整理: 写一首关于大海的短诗发给小雨。

        口述: 哎，那个 build 挂了，我想想啊，是因为 cache 过期了，不对，应该是 runner 的 disk 满了。所以下次 release 之前得先清一下，先清一下。这样说清楚吗？
        整理: build 挂了，是因为 runner 的 disk 满了。所以下次 release 之前得先清一下。这样说清楚吗？

        口述: 喂，你好，我姓陈，我想问一下我的订单，订单号是五五幺二，哦不，五五幺三。到现在都没收到，我不太满意。麻烦中午之前给我回个电话吧。
        整理: 你好，我姓陈，我想问一下我的订单，订单号是5513。到现在都没收到，我不太满意。麻烦中午之前给我回个电话。


        """

    /// The self-check (CoreMLClean.selfCheck): the token after each row from 63 on, inside the answers, where the 4-bit
    /// build agrees with the unquantized model; -1 elsewhere. A build with two chunks swapped misses 28 of the 42.
    static let checkText = """
        Spoken: So the meeting is on Tuesday, no wait, Wednesday at three, and we need, we need six copies of the sales report.
        Clean: The meeting is on Wednesday at 3, and we need six copies of the sales report.

        Spoken: Um, can you, can you send the invoice to Anna, sorry, to Peter, before Friday?
        Clean: Can you send the invoice to Peter before Friday?

        口述: 嗯，那个，明天上午九点，不对，十点，在二楼会议室开会，请把，请把合同打印两份。
        整理: 明天上午10点在二楼会议室开会，请把合同打印两份。

        口述: 我们周四，哦不，周五下午去机场接小李，就是，别忘了带上那个，那个文件。
        整理: 我们周五下午去机场接小李，别忘了带上文件。


        """
    static let checkNext = [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 488, 3502, 279, 23839, 310, 22499, 11, 6394,
        30, 271, 6205, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, 220, 108643, 101642, 141982, 15, 95952, 113325, 111532, 118956, 3709, 146466, 97195,
        101679, 124617, 1710, 271, 96116, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, 220, -1, 102484, 99937, 96105, 103850, 96130, 127475, 3709, 116122, 111383,
        103703, 1710, 271, 96116]
}
