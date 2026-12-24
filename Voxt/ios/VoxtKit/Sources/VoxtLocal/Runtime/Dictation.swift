import Foundation

/// The release rules for a clean-up answer: what of it may go into the user's text.
enum Dictation {
    /// Speech with nothing to keep ("嗯。", "Oh."): its empty answer is a clean-up, not a failure.
    static let onlyFiller = try! NSRegularExpression(pattern: #"^(?:[嗯呃啊哦噢欸诶唔]|\b(?:um+|uh+|er+|ah+|oh+|hm+)\b|[^\p{L}\p{N}])+$"#, options: [.caseInsensitive])
    /// The model's answer as Voxt inserts it (compose.CleanOutput): the content of the <output> tags the prompt asks for;
    /// if the transcript itself has the tags, only one outermost pair wrapping the whole answer goes. Returns nil and the
    /// reason when the answer has no closing tag, nothing left, lost a digit string the speaker read out (DigitRuns) or
    /// wrote a number nobody said (AddedNumbers).
    /// `known` is the prompt outside the speech (rules and glossary): a Latin word it holds may appear in the answer.
    /// shortcut: skips Voxt's quote and control-markup tidy, port it before this text reaches the keyboard.
    static func insertText(_ raw: String, input: String, keepMeaning: Bool = false, known: String = "") -> (String?, String?) {
        let open = "<output>", close = "</output>"
        var s = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if input.contains(open) {
            if s.hasPrefix(open) && s.hasSuffix(close) && s.count >= open.count + close.count {
                let mid = String(s.dropFirst(open.count).dropLast(close.count))
                if !wrapsEarly(mid, open, close) { s = mid }
            }
        } else if let i = s.range(of: open) {
            let rest = s[i.upperBound...]
            guard let j = rest.range(of: close) else { return (nil, "no \(close)") }
            s = String(rest[..<j.lowerBound])
        }
        s = s.trimmingCharacters(in: .whitespacesAndNewlines)
        if s.hasPrefix("<input>") && s.hasSuffix("</input>") { s = String(s.dropFirst(7).dropLast(8)).trimmingCharacters(in: .whitespacesAndNewlines) }
        // Markdown line breaks ("  " before a newline) from the 4B would be typed into the field as spaces.
        s = s.split(separator: "\n", omittingEmptySubsequences: false)
            .map { line in String(line.reversed().drop { $0 == " " || $0 == "\t" }.reversed()) }.joined(separator: "\n")
        if s.isEmpty { return (nil, Meaning.has(onlyFiller, input) ? "empty answer: filler" : "empty answer") }
        s = Meaning.restoringQuestionMark(input: input, answer: s)
        let lost = DigitRuns.changed(input: input, answer: s)
        if !lost.isEmpty { return (nil, "digits changed: \(lost.joined(separator: ","))") }
        let extra = AddedNumbers.added(input: input, answer: s)
        if !extra.isEmpty { return (nil, "number nobody said: \(extra.joined(separator: ","))") }
        if let why = Correction.swapped(input: input, answer: s) { return (nil, why) }
        if let x = Meaning.designators(s).first(where: { !Meaning.says(input, $0.0) }) { return (nil, "value changed: \(x.0)") }
        // QUAL-01: a translation is refused whatever keepMeaning says; the part is then kept as recognised.
        if let why = Meaning.translation(input: input, answer: s) { return (nil, why) }
        if let why = Meaning.termChanged(input: input, answer: s, known: known) { return (nil, why) }
        if let name = Meaning.droppedName(input: input, answer: s) { return (nil, "name dropped: \(name)") }
        if Meaning.personFlipped(input: input, answer: s) { return (nil, "person flipped") }
        if Meaning.keptTakenBack(input: input, answer: s) { return (nil, "taken-back words kept") }
        if let why = Correction.broken(input: input, answer: s) { return (nil, why) }
        if let p = DigitRuns.prefixDropped(input: input, answer: s) { return (nil, "code prefix dropped: \(p)") }
        if keepMeaning, let why = Meaning.lost(input: input, answer: s, known: known) { return (nil, why) }
        return (s, nil)
    }

    /// True when a closing tag in `mid` closes the outer pair before the end: then the pair is the user's own text.
    private static func wrapsEarly(_ mid: String, _ open: String, _ close: String) -> Bool {
        var depth = 1, rest = Substring(mid)
        while true {
            let o = rest.range(of: open), c = rest.range(of: close)
            guard let cc = c else { return false }
            if let oo = o, oo.lowerBound < cc.lowerBound { depth += 1; rest = rest[oo.upperBound...]; continue }
            depth -= 1
            if depth == 0 { return true }
            rest = rest[cc.upperBound...]
        }
    }
}

/// J3: two meaning checks, off unless the keepMeaning setting is on. A question the speaker asks must stay
/// a question: fillers ("怎么说呢？", "you know?") and a question the speaker corrects at once ("Two weeks? Oh no, three")
/// do not count. "Not sure" must stay. The answer is refused, so the part is kept as recognised.
enum Meaning {
    static let firstPerson = try! NSRegularExpression(pattern: #"\b(?:i|i'm|i've|i'd|i'll|me|my|mine|we|our|us)\b|我"#, options: [.caseInsensitive])
    static let secondPerson = try! NSRegularExpression(pattern: #"\b(?:you|your|you're|you've|yours)\b|你"#, options: [.caseInsensitive])
    /// QUAL-03: the answer retold the speaker's words to them ("my lead told me" became "your lead told you"): two or
    /// more first-person words fewer and two or more second-person words more (a kept "help me" must not hide it).
    /// QUAL-03: the answer kept what the speaker took back ("约了徐子涵去深夜食堂，哦不是，是去喝下午茶") but dropped the cue,
    /// so it states both: the 8 characters before a Chinese correction cue run straight into the correction in the answer
    /// and no cue shows anywhere in it. Kept alone they are fine: "三点，地点在三楼的大会议室。不对，改成四点" corrects 三点,
    /// not the clause. English "wait", "I mean" mostly rephrase and are not used (8 flags on 398 answers, 7 real).
    static let retractCue = try! NSRegularExpression(pattern: #"(?:哦|噢)?不对|(?:哦|噢)?不是[，,]|错了|说错了|我是说"#)
    static let answerCue = try! NSRegularExpression(pattern: #"不对|不是|错了|我是说|应该是|\b(?:oh no|wait|i mean|no|sorry|actually)\b"#, options: [.caseInsensitive])
    static func keptTakenBack(input: String, answer: String) -> Bool {
        func flat(_ s: String) -> String { String(s.lowercased().filter { $0.isLetter || $0.isNumber }) }
        if has(answerCue, answer) { return false }
        let a = flat(answer), ns = input as NSString
        for m in retractCue.matches(in: input, range: NSRange(location: 0, length: ns.length)) {
            let before = String(flat(ns.substring(to: m.range.location)).suffix(8))
            let tail = ns.substring(from: NSMaxRange(m.range)).drop { !$0.isLetter && !$0.isNumber }
            let fix = flat(String(tail.prefix { !"。！？!?\n".contains($0) }))  // the correction, to its sentence end
            guard before.count >= 6 else { continue }
            var rest = Substring(a)
            while let r = rest.range(of: before) {
                rest = rest[r.upperBound...]
                if rest.count >= 2 && fix.contains(rest.prefix(2)) { return true }
            }
        }
        return false
    }
    static let clausePerson = try! NSRegularExpression(pattern: #"(?:^|[，。！？；、,.!?;\s])(我|你|您)们?([\u4e00-\u9fff]{2})"#)
    static let fillerPerson = try! NSRegularExpression(pattern: #"(?:然后|那个|那|就是|嗯|呃|所以|其实|反正|但是|不过)(我|你|您)们?([\u4e00-\u9fff]{2})"#)
    static func personFlipped(input: String, answer: String) -> Bool {
        // "您在实验里" written "我在实验里": the same words open a clause, said of the other person.
        func opened(_ s: String, _ r: NSRegularExpression = clausePerson) -> [(me: Bool, words: String)] {
            let ns = s as NSString
            return r.matches(in: s, range: NSRange(location: 0, length: ns.length))
                .map { (ns.substring(with: $0.range(at: 1)) == "我", ns.substring(with: $0.range(at: 2))) }
        }
        let said = opened(input)
        // "然后我觉得" written "我觉得": the speaker said it too, after a filler.
        let own = said + opened(input, fillerPerson)
        if opened(answer).contains(where: { a in said.contains { $0.words == a.words && $0.me != a.me } && !own.contains { $0 == a } }) { return true }
        func n(_ r: NSRegularExpression, _ s: String) -> Int { r.numberOfMatches(in: s, range: NSRange(s.startIndex..., in: s)) }
        return n(firstPerson, input) - n(firstPerson, answer) >= 2 && n(secondPerson, answer) - n(secondPerson, input) >= 2
    }
    static let filler = try! NSRegularExpression(pattern: #"(那个)?怎么说(呢)?[？?]|是吧[？?]|对吧[？?]|\bhow (should|do) I (put|say) (it|this)\?|\byou know\?|\bright\?|\bhuh\?|\byeah\?|\bwhat'?s it called\?"#, options: [.caseInsensitive])
    static let corrected = try! NSRegularExpression(pattern: #"^[?？]\s*[,，。.]?\s*(哦|oh|嗯|呃|啊)?[,，]?\s*(不对|不是|不[，,]|错了|等等|说错|我是说|no\b|wait\b|not\b|sorry\b|actually\b|I mean\b|oh no\b)"#, options: [.caseInsensitive])
    static let unsure = try! NSRegularExpression(pattern: #"\bnot (totally |really |quite |entirely |a hundred percent |100% )?sure\b|\bunsure\b|不确定|不太确定|拿不准|说不准|不敢肯定"#, options: [.caseInsensitive])

    /// The questions in s that count (each `?` or `？`).
    static func questions(_ s: String) -> Int {
        let ns = filler.stringByReplacingMatches(in: s, range: NSRange(s.startIndex..., in: s), withTemplate: "") as NSString
        var n = 0
        for i in 0..<ns.length where ns.character(at: i) == 0x3F || ns.character(at: i) == 0xFF1F {
            let rest = ns.substring(from: i)
            if corrected.firstMatch(in: rest, range: NSRange(location: 0, length: (rest as NSString).length)) == nil { n += 1 }
        }
        return n
    }
    /// The answer kept the words of a question but closed it with "。": put the mark back instead of refusing.
    /// Only when the answer has no question mark, and the end of the question stands in it once.
    static func restoringQuestionMark(input: String, answer: String) -> String {
        guard questions(input) > 0, !answer.contains("?"), !answer.contains("？") else { return answer }
        var s = answer
        for m in askedEnd.matches(in: input, range: NSRange(input.startIndex..., in: input)) {
            guard let r = Range(m.range, in: input), let t = Range(m.range(at: 1), in: input),
                  questions(String(input[t.lowerBound..<r.upperBound]) + input[r.upperBound...].prefix { $0 != "?" && $0 != "？" }) > 0 else { continue }
            let ends = try! NSRegularExpression(pattern: "(?<=" + NSRegularExpression.escapedPattern(for: String(input[t])) + #")(?:。|(?=\s|$))"#)
            let found = ends.matches(in: s, range: NSRange(s.startIndex..., in: s))
            if found.count == 1, let at = Range(found[0].range, in: s) { s.replaceSubrange(at, with: String(input[r].last!)) }
        }
        return s
    }
    /// The last 3 to 6 Chinese characters before a question mark, with a question word in them: a bare "用户密码？" may
    /// stand in the answer as a statement. shortcut: Chinese only, add English when answers are seen to lose its mark.
    static let askedEnd = try! NSRegularExpression(pattern: #"((?=\p{Han}*(?:吗|呢|什么|怎么|如何|多少|几|谁|哪|还是|能不能|可不可以|是不是|要不要|行不行|好不好)\p{Han}*[?？])\p{Han}{3,6})[?？]"#)
    static func has(_ r: NSRegularExpression, _ s: String) -> Bool { r.firstMatch(in: s, range: NSRange(s.startIndex..., in: s)) != nil }

    /// QUAL-03 lane C: a negated change ("不改成六点，就五点") keeps the old value, so it counts; "不变" in the answer keeps it.
    /// B2 (round 5): negations the speaker says must stay. Not counted: correction cues ("不对", "不是，", "wait, not"),
    /// the rejected alternative after a comma ("三号，不是五号", "prices, not dinners": dropping it loses a detail, it does
    /// not flip what was said), the question particle 没？, an A-not-A question (能不能, 是不是), and bare 不 (不过, 不少,
    /// 不同, 不错). shortcut: "一般，不是很好" losing its tail is missed too; split the comma case by what follows if real
    /// answers show it.
    static let negation = try! NSRegularExpression(pattern: #"不改|不换|不变|不需要|不要|不用|不能|不会|不该|不必|不准|不许|不可以|不想|不知道|不清楚|不行|不太|不是|"# + bie + #"|没有|没|未|禁止|\b(?:not|never|no longer|cannot|without|nobody|nothing|none)\b|n't\b"#, options: [.caseInsensitive])
    static let notNegation = try! NSRegularExpression(pattern: #"(?<ab>\p{Han})不\k<ab>|[，,]\s*(?:而)?不是|[,，]\s*not\b|\b(?:wait|no|sorry|oops)[,.]?\s+not\b|没有?[？?]|没有[，,]?没有|不是[，,]?不是|不对|错了|说错了?|不是吧[？?]?|不是[，,。.\s]|\bno,? wait\b|(?:而)?不是\s*(?-i:"# + Correction.value.pattern + #")|\b(?:not|rather than|instead of)\s+(?-i:"# + Correction.value.pattern + #")"#, options: [.caseInsensitive])
    /// A hedge the speaker uses must stay: dropping it states as fact what was said as a guess. 应该 is left out (a correction cue).
    static let han = try! NSRegularExpression(pattern: #"\p{Han}"#)
    static let englishWord = try! NSRegularExpression(pattern: #"[A-Za-z]+(?![^<>]*>)"#)  // not tag names such as <output>
    /// The answer wrote the speaker's words in the other language. Chinese to English: under 60% of the input's Han
    /// characters are left while the English words grew (inputs with under 20 Han characters are not judged: fillers
    /// swing the share). English to Chinese (QUAL-01: a fixed Chinese main language turned an English request into
    /// Chinese): the input has 5+ English words, under 60% of them are left and 4+ Han characters were added.
    static func translation(input: String, answer: String) -> String? {
        let h = count(han, input), e = count(englishWord, input)
        let ha = count(han, answer), ea = count(englishWord, answer)
        if h >= 20 && ha * 10 < h * 6 && ea > e { return "Chinese translated" }
        if e >= 5 && ea * 10 < e * 6 && ha >= h + 4 { return "English translated" }
        return nil
    }
    static func translated(input: String, answer: String) -> Bool { translation(input: input, answer: answer) != nil }

    /// F2 (QUAL-01/02): one Latin word translated or swapped, below translation's volume. Refused: a word the speaker
    /// said is gone and Han characters were added ("deadline" -> "截止日期", "POST" -> "发送"); or the answer writes
    /// a word nobody said, in Chinese speech or in capitals ("截止日期" -> "deadline", "POST" -> "PUT"). A new word may
    /// stand when it is the speaker's spelled or spaced word ("A P I", "Git Hub"), a spelling fix of a dropped word
    /// ("jason" -> "json"), or a glossary word in `known` that replaced no other glossary word ("delete" -> "GitHub" is refused).
    static let fillerWord: Set<String> = ["um", "uh", "er", "ah", "oh", "hmm", "like", "so", "well", "ok", "okay", "yeah", "you", "know", "basically", "actually"]
    static func termChanged(input: String, answer: String, known: String) -> String? {
        let ins = joins(input).union(joins(spokenDigits(input))), outs = joins(answer), kn = joins(known), ns = input as NSString
        func near(_ w: String, _ set: Set<String>) -> Bool { set.contains(w) || set.contains { $0.count > w.count && ($0.hasPrefix(w) || $0.hasSuffix(w)) } }
        let dropped = latinWord.matches(in: input, range: NSRange(location: 0, length: ns.length)).compactMap { m -> String? in
            let w = ns.substring(with: m.range).lowercased()
            let after = NSRange(location: NSMaxRange(m.range), length: min(50, ns.length - NSMaxRange(m.range)))
            return w.count < 2 || fillerWord.contains(w) || near(w, outs) || takenBack.firstMatch(in: input, range: after) != nil ? nil : w
        }
        let h = han.numberOfMatches(in: input, range: NSRange(location: 0, length: ns.length))
        let ha = han.numberOfMatches(in: answer, range: NSRange(answer.startIndex..., in: answer))
        if let d = dropped.first, ha > h { return "term translated: \(d)" }
        if let d = replacedByHan(input: input, answer: answer, dropped: Set(dropped)) { return "term translated: \(d)" }
        let codes = AddedNumbers.all(code, DigitRuns.written(input)).map { $0.lowercased().filter { $0.isLetter || $0.isNumber } }
        let chinese = h > 0 && h >= 2 * AddedNumbers.all(latinWord, input).count
        for w in AddedNumbers.all(latinWord, answer) where w.count >= 2 && (chinese || w == w.uppercased() && w.first!.isLetter) {
            let l = w.lowercased()
            if near(l, ins) || codes.contains(l) || dropped.contains(where: { $0.count >= 4 && l.count >= 4 && edits($0, l) <= max(1, $0.count / 4) }) { continue }
            if kn.contains(l) && !dropped.contains(where: kn.contains) { continue }
            return dropped.isEmpty ? "term translated: \(w)" : "term changed: \(w)"
        }
        return nil
    }
    /// A code read out whole: a word or every spelled letter, then its digits ("ship 99283741", "T X 3344551").
    static let code = AddedNumbers.re(#"(?<![A-Za-z0-9])(?:(?:[A-Za-z][ -]+)+|[A-Za-z]{1,6}[ -]*)\d{3,}"#)
    /// A dropped Latin phrase whose place, between the same two Han characters on each side, now holds Han characters
    /// ("写个 data migration 脚本" -> "写个数据迁移脚本"). The Han count alone misses it when fillers were removed elsewhere.
    static let latinPhrase = AddedNumbers.re(#"(\p{Han}{2})\s*([A-Za-z][A-Za-z0-9]*(?:[ -]+[A-Za-z][A-Za-z0-9]*)*)\s*(\p{Han}{2})"#)
    static func replacedByHan(input: String, answer: String, dropped: Set<String>) -> String? {
        let ns = input as NSString
        for m in latinPhrase.matches(in: input, range: NSRange(location: 0, length: ns.length)) {
            let phrase = ns.substring(with: m.range(at: 2))
            guard phrase.lowercased().split(whereSeparator: { " -".contains($0) }).allSatisfy({ dropped.contains(String($0)) }) else { continue }
            if AddedNumbers.has(ns.substring(with: m.range(at: 1)) + #"\s*\p{Han}{2,8}\s*"# + ns.substring(with: m.range(at: 3)), answer) { return phrase }
        }
        return nil
    }
    /// The speech with each spoken digit written as a numeral, so "V三", "L two", "K八S", "P五三二…" count as said V3, L2, K8S, P532….
    static func spokenDigits(_ s: String) -> String {
        let out = NSMutableString(string: s.lowercased())
        for m in DigitRuns.tok.matches(in: out as String, range: NSRange(location: 0, length: out.length)).reversed() {
            if let d = DigitRuns.word[out.substring(with: m.range)] { out.replaceCharacters(in: m.range, with: String(d)) }
        }
        return out as String
    }
    static let latinWord = try! NSRegularExpression(pattern: #"[A-Za-z][A-Za-z0-9]*(?![^<>]*>)"#)
    /// Every Latin word of s in lower case, and each run of 2 to 4 words joined ("a p i" -> "api", "Git Hub" -> "github").
    static func joins(_ s: String) -> Set<String> {
        var out = Set<String>()
        for run in AddedNumbers.all(AddedNumbers.re(#"[A-Za-z0-9]+(?:[ .\-]+[A-Za-z0-9]+)*"#), s) {
            let w = run.lowercased().split(whereSeparator: { " .-".contains($0) }).map(String.init)
            for i in w.indices { for j in i..<min(w.count, i + 4) { out.insert(w[i...j].joined()) } }
        }
        return out
    }
    static func edits(_ a: String, _ b: String) -> Int {
        let a = Array(a), b = Array(b)
        var row = Array(0...b.count)
        for i in a.indices {
            var prev = row[0]; row[0] = i + 1
            for j in b.indices.map({ $0 + 1 }) {
                let cur = row[j]
                row[j] = min(row[j] + 1, row[j - 1] + 1, prev + (a[i] == b[j - 1] ? 0 : 1))
                prev = cur
            }
        }
        return row[b.count]
    }

    /// QUAL-01: two or more capitalised words in a row (a name, an address, an expansion such as "Direct Preference
    /// Optimization") that the answer left out entirely: not even with its spacing changed ("Dynamo DB" -> "DynamoDB")
    /// and with fewer than half its words still there.
    static let name = try! NSRegularExpression(pattern: #"(?<![A-Za-z0-9])[A-Z][A-Za-z0-9]*(?:[ -][A-Z][A-Za-z0-9]*)+(?![A-Za-z0-9])"#)
    /// A correction cue soon after a name means the speaker took it back, so leaving it out is the clean-up working
    /// (QUAL-03: "DJI Mini 四 Pro，不对，我想找…", "…Tesla Model 三效果怎么样？哦不是…", "…North Tryon Street… Wait, address is…").
    /// shortcut: a cue that corrects something else within 50 characters also excuses the name; narrow it if answers show it.
    static let takenBack = try! NSRegularExpression(pattern: #"不对|不是|错了|等等|说错|我是说|\b(?:wait|no|oh no|I mean|actually|sorry)\b"#, options: [.caseInsensitive])
    static func droppedName(input: String, answer: String) -> String? {
        func norm(_ t: String) -> String { t.lowercased().filter { !" -'’".contains($0) } }
        let a = answer.lowercased(), na = norm(answer), ns = input as NSString
        for m in name.matches(in: input, range: NSRange(input.startIndex..., in: input)) {
            let after = NSRange(location: m.range.upperBound, length: min(50, ns.length - m.range.upperBound))
            if takenBack.firstMatch(in: input, range: after) != nil { continue }
            let n = String(input[Range(m.range, in: input)!]), words = n.split(whereSeparator: { $0 == " " || $0 == "-" })
            if !na.contains(norm(n)) && words.filter({ a.contains($0.lowercased()) }).count * 2 < words.count { return n }
        }
        return nil
    }

    static let hedge = try! NSRegularExpression(pattern: #"可能|大概|也许|估计|好像|似乎|我觉得|\b(?:maybe|probably|perhaps|might|i think|i guess)\b"#, options: [.caseInsensitive])

    static func count(_ r: NSRegularExpression, _ s: String) -> Int {
        let t = notNegation.stringByReplacingMatches(in: s, range: NSRange(s.startIndex..., in: s), withTemplate: " ")
        return r.numberOfMatches(in: t, range: NSRange(t.startIndex..., in: t))
    }

    static func lost(input: String, answer: String, known: String = "") -> String? {
        if let why = translation(input: input, answer: answer) { return why }
        if questions(input) > 0 && !answer.contains("?") && !answer.contains("？") { return "question dropped" }
        if has(unsure, input) && !has(unsure, answer) { return "uncertainty dropped" }
        if asked(input) && !asked(answer) && !has(request, answer) { return "question dropped" }
        if count(negation, answer) < count(negation, input) { return "negation dropped" }
        if has(dontFirst, input) && !has(dont, answer) { return "negation dropped" }
        // The mirror of C6: "三点，不，改成四点" written "3点不改成4点" keeps the hour the speaker dropped.
        if count(negatedChange, answer) > count(negatedChange, input) { return "negation added" }
        if has(hedge, input) && !has(hedge, answer) { return "hedge dropped" }
        if let r = Correction.reversed(input: input, answer: answer) { return r }
        if let x = excluded(input, terms: terms(input, known: known)).subtracting(ruledOut(answer)).first { return "exclusion dropped: \(x)" }
        if let x = designators(input).first(where: { !$0.1 && !says(answer, $0.0) }) { return "designator dropped: \(x.0)" }
        return cut(input: input, answer: answer)
    }

    /// TEXT 3: an alternative the speaker rules out ("改成 POST，不是 PUT", "部署到 K8S，不是 ECS", "use Postgres, not Redis",
    /// "instead of v2") must stay ruled out: "改成POST" alone leaves PUT open. A dropped "不要 X" is mostly caught as a
    /// negation already; this also covers the values and capitals that count skips. Not counted: a value the speaker said
    /// before the cue and now takes back ("三点，不对，不是三点，是四点"), a bare cue ("三点，不，改成四点"), an A-not-A
    /// question (是不是 X), either-or (不是 X 就是 Y). After an English cue only a value or a word with a capital or
    /// digit counts ("not sure" is no term).
    /// A lower-case word after "instead of" / "rather than" counts only when it is a term: in the glossary or written
    /// with a capital elsewhere in the take ("Redis … instead of redis"), not "instead of waiting".
    static let exclusion = AddedNumbers.re(#"(?<![是要])(?:不是|不要|不用|而非)\s*(?:用|选|走)?\s*((?:"# + Correction.value.pattern
        + #")|[A-Za-z][A-Za-z0-9]*)(?![A-Za-z0-9])(?!\s*[就便])|\b(?:not|instead of|rather than)\s+((?-i:"# + Correction.value.pattern
        + #"|[A-Z][a-z]+[A-Za-z0-9]*|[a-z]+[A-Z0-9][A-Za-z0-9]*))(?![A-Za-z0-9])|\b(?:instead of|rather than)\s+((?-i:[a-z][a-z0-9]*))(?![A-Za-z0-9])"#, [.caseInsensitive])
    /// The values and terms s rules out, each as Correction.norm writes it, lower-cased; one also said before its cue is
    /// taken back, not ruled out. A lower-case word after "instead of" counts when `terms` holds it (nil: always).
    static func excluded(_ s: String, terms: Set<String>? = nil) -> Set<String> {
        let ns = s as NSString
        var out = Set<String>()
        for m in exclusion.matches(in: s, range: NSRange(location: 0, length: ns.length)) {
            guard let r = (1...3).map({ m.range(at: $0) }).first(where: { $0.location != NSNotFound }) else { continue }
            if r == m.range(at: 3), let t = terms, !t.contains(ns.substring(with: r)) { continue }
            let x = Correction.norm(ns.substring(with: r)).lowercased(), before = ns.substring(to: m.range.location)
            let said = AddedNumbers.all(Correction.value, before) + AddedNumbers.all(latinWord, before)
            if !said.contains(where: { Correction.norm($0).lowercased() == x }) { out.insert(x) }
        }
        return out
    }
    /// Glossary entries (the "- GitHub" lines of `known`) and the words the take writes with a capital, lower-cased.
    static func terms(_ input: String, known: String) -> Set<String> {
        let glossary = AddedNumbers.all(AddedNumbers.re(#"(?m)^-[ \t]*[A-Za-z][A-Za-z0-9.+#-]*[ \t]*$"#), known)
        return Set((glossary.map { String($0.dropFirst()) } + AddedNumbers.all(latinWord, input).filter { $0 != $0.lowercased() })
            .map { $0.trimmingCharacters(in: .whitespaces).lowercased() })
    }

    /// TEXT 3, sentence 2: a single letter or digit that names a place ("会议室 B", "B 座", "Gate 3") is a value. The
    /// answer may not write one nobody said (insertText) nor, with keepMeaning, drop one the speaker did not take back:
    /// it is taken back when a correction cue within Correction.gap characters after it is followed, within as many
    /// again, by another designator or a bare letter (or number) like it ("会议室B，不对，C"); a cue that corrects
    /// something else ("会议室 B，三点，不，四点") does not. A number after a place word counts whole ("会议室12",
    /// "Room 305"), unless a unit or time follows ("号12点"). Not counted: a letter with no place word ("a", "I"), a
    /// letter run into a number ("5G 区", "单号P五三二…"), a lower-case letter after an English word.
    static let designator = AddedNumbers.re(#"(?:会议室|房间|楼|门|号|区|座|栋|单元|厅|室|登机口)\s*([A-Za-z]|\d|"# + multiDigit + #")(?![A-Za-z0-9零一二两三四五六七八九十幺])|(?<![A-Za-z0-9])([A-Za-z])\s*(?:座|栋|区|楼|门|口|厅|单元|号)|\b(?:Gate|Room|Building|Terminal|Hall|Block|Zone|Wing|Door|Floor|Level|Platform|Section)\s+([A-Z]|\d|"# + multiDigit + #")(?![A-Za-z0-9])"#)
    static let multiDigit = #"\d{2,}(?!\s*(?:[点时分秒年月日号万千百个块元人多岁度%％:：]|\.\d))"#
    /// Each designator of s, upper-cased, and whether the speaker takes it back.
    static func designators(_ s: String) -> [(String, Bool)] {
        let ns = s as NSString
        func window(_ from: Int) -> NSRange { NSRange(location: from, length: min(Correction.gap, ns.length - from)) }
        return designator.matches(in: s, range: NSRange(location: 0, length: ns.length)).compactMap { m in
            guard let r = (1...3).map({ m.range(at: $0) }).first(where: { $0.location != NSNotFound }) else { return nil }
            let bare = AddedNumbers.re(ns.substring(with: r).first!.isNumber ? #"(?<![A-Za-z0-9])\d+(?![A-Za-z0-9\p{Han}])"# : #"(?<![A-Za-z0-9])[A-HJ-Za-z](?![A-Za-z0-9\p{Han}])"#)
            let back = Correction.forward.firstMatch(in: s, range: window(NSMaxRange(r))).map { c in
                [designator, bare].contains { $0.firstMatch(in: s, range: window(NSMaxRange(c.range))) != nil }
            } ?? false
            return (ns.substring(with: r).uppercased(), back)
        }
    }
    /// s holds the letter or number x on its own (a number also spoken, "三号门", or read out digit by digit, "订单号四零七…").
    static func says(_ s: String, _ x: String) -> Bool {
        [s, DigitRuns.written(s)].contains { AddedNumbers.has(#"(?<![A-Za-z0-9])"# + x + #"(?![A-Za-z0-9])"#, $0) }
            || Int(x).map { AddedNumbers.values(s).contains($0) } == true
    }

    /// The answer may rule a value out in its own words ("PUT不行", "不要PUT", "而非PUT"): any value or term in a clause
    /// that holds a negation or an exclusion.
    static func ruledOut(_ answer: String) -> Set<String> {
        var out = Set<String>()
        for clause in answer.split(whereSeparator: { "，,。！!？?；;\n".contains($0) }).map(String.init)
        where has(negation, clause) || !excluded(clause).isEmpty {
            for t in AddedNumbers.all(Correction.value, clause) + AddedNumbers.all(latinWord, clause) { out.insert(Correction.norm(t).lowercased()) }
        }
        return out
    }

    /// F3: a question or request said without "？" (the ASR often ends it with "。"): a closing 吗/呢, an A-not-A
    /// question, "can you". 呢 before a comma is a topic marker ("日期呢，定在"), not a question. The answer must still
    /// ask: a "？", one of these, or a request word (请, 帮我, please).
    /// shortcut: a declarative closing 呢 ("还在开会呢") counts as a question; split it out if answers drop it often.
    static let asks = try! NSRegularExpression(pattern: #"吗(?=\s*(?:[，,。.！!？?；;…~]|$))|呢(?=\s*(?:[。.！!？?；;…~]|$))|能不能|可不可以|是不是|要不要|行不行|好不好|\b(?:can|could|would|will) you\b"#, options: [.caseInsensitive])
    static let askFiller = try! NSRegularExpression(pattern: #"(?:那个)?怎么说呢|你知道吗"#)
    static let request = try! NSRegularExpression(pattern: #"[?？]|请|麻烦|帮我|帮忙|\bplease\b"#, options: [.caseInsensitive])
    static func asked(_ s: String) -> Bool {
        has(asks, askFiller.stringByReplacingMatches(in: s, range: NSRange(s.startIndex..., in: s), withTemplate: ""))
    }
    /// F3: an order not to do something that opens a sentence ("先别发", "don't merge") must stay an order not to.
    /// The count above misses it when the answer gains a negation elsewhere. "别，改成" (a cue) and 不要紧 are not orders.
    static let negatedChange = try! NSRegularExpression(pattern: #"不(?:改成|换成|改为|改到)"#)
    static let bie = #"(?<![特区分告类级性派识差辨鉴])别(?![人的墅针致扭])"#
    static let dontFirst = try! NSRegularExpression(pattern: #"(?:^|[，,。.！!？?；;\n])\s*(?:(?:嗯|呃|那个|哎)[，,\s]*)?(?:先|千万|可)?(?:别|不要)(?=[\p{Han}A-Za-z])(?!紧)|(?:^|[,.!?;\n])\s*(?:please\s+)?(?:don't|do not)\b"#, options: [.caseInsensitive])
    static let dont = try! NSRegularExpression(pattern: bie + #"|不要(?!紧)|先不|暂不|暂时不|不用|\b(?:don't|do not|never)\b"#, options: [.caseInsensitive])

    /// F3 (QUAL-03, long parts): the answer lost a large share of what was said, or the last sentence. Fillers and
    /// numbers are not counted (the cleaner drops fillers, and "一千二百" becomes "1200"). Calibrated on the 731
    /// released recorded answers: with 40+ content characters the shortest kept 51% (refuse under 40%); a last sentence
    /// of 4+ units kept at least 40% of its Han bigrams and Latin words (refuse under 1/3). A last sentence with a
    /// correction cue may be merged into an earlier one, so it is not checked.
    static let spokenFiller = try! NSRegularExpression(pattern: #"嗯+|呃+|啊+|哦+|额+|那个|就是说|\b(?:um+|uh+|er+|ah+|hmm+|you know|i mean)\b"#, options: [.caseInsensitive])
    static let numeral = try! NSRegularExpression(pattern: #"[0-9零一二两三四五六七八九十百千万幺点]|\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\w+teen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|point)\b"#, options: [.caseInsensitive])
    static let lastCue = try! NSRegularExpression(pattern: takenBack.pattern + #"|应该是|改成|改到|换成|算了|还是|\b(?:scratch that|make (?:that|it))\b"#, options: [.caseInsensitive])
    static let sentenceEnd = try! NSRegularExpression(pattern: #"[。！？!?；;\n]|\.(?=\s|$)"#)
    static func words(_ s: String) -> String {
        let r = NSRange(s.startIndex..., in: s)
        let t = spokenFiller.stringByReplacingMatches(in: s, range: r, withTemplate: " ")
        return numeral.stringByReplacingMatches(in: t, range: NSRange(t.startIndex..., in: t), withTemplate: " ").lowercased()
    }
    static func content(_ s: String) -> Int { words(s).filter { ($0.isASCII && $0.isLetter) || $0.unicodeScalars.first!.properties.isIdeographic }.count }
    /// Han bigrams and Latin words.
    static func units(_ s: String) -> [String] {
        var u: [String] = []
        for run in AddedNumbers.all(AddedNumbers.re(#"\p{Han}+|[a-z]+"#), words(s)) {
            if run.first!.isASCII { u.append(run); continue }
            let c = Array(run)
            u += c.count < 2 ? [run] : (0..<c.count - 1).map { String(c[$0...$0 + 1]) }
        }
        return u
    }
    static func cut(input: String, answer: String) -> String? {
        let n = content(input)
        if n >= 40 && content(answer) * 5 < n * 2 { return "answer too short" }
        let ns = input as NSString
        var parts: [String] = [], from = 0
        for m in sentenceEnd.matches(in: input, range: NSRange(location: 0, length: ns.length)) {
            parts.append(ns.substring(with: NSRange(location: from, length: m.range.location - from))); from = NSMaxRange(m.range)
        }
        parts.append(ns.substring(from: from))
        parts = parts.filter { !units($0).isEmpty }
        guard parts.count >= 2, let last = parts.last, !has(lastCue, last) else { return nil }
        let u = units(last)
        guard u.count >= 4 else { return nil }
        let a = answer.lowercased(), flat = a.filter { !$0.isWhitespace }
        let latin = Set(AddedNumbers.all(AddedNumbers.re("[a-z]+"), a))
        let hit = u.filter { $0.first!.isASCII ? latin.contains($0) : flat.contains($0) }.count
        return hit * 3 < u.count ? "last sentence dropped" : nil
    }
}

/// B (round 5): a spoken correction between two values must keep the value the speaker chose. Forward: "八十，不，八十五",
/// "82, no wait, 85", "POST, I mean PUT" -> the last value of the chain. Reverse: "八十五，不是八十", "POST, not PUT" (the cue
/// runs straight into the value) -> the value before the cue. "80 或 85" has no cue and is left alone. Only numbers and
/// upper-case identifiers count; the answer is refused when it writes a rejected value and not the chosen one.
enum Correction {
    static let cn = "零一二两三四五六七八九十百千万"
    /// A lone numeral counts before 点 (an hour: "三点，不，改成四点"); 一点 is mostly "a bit".
    static let value = AddedNumbers.re(#"\d+(?:\.\d+)?|(?:百分之)?["# + cn + #"]{2,}|百分之["# + cn + #"]|(?:十[一二]?|[二两三四五六七八九])(?=点)|(?<![A-Za-z0-9_])[A-Z][A-Z0-9_]{1,}(?![A-Za-z0-9_])"#)  // \b treats CJK as word characters
    static let forward = AddedNumbers.re(#"不对|错了|说错了?|我是说|应该是|更正|(?<![不别没])改成|不是[，,。.\s]|(?<!没有|还)不(?![到止少多超够过是对错改换变])|\bno\b|\bwait\b|\bsorry\b|\bactually\b|\bI mean\b|\bmake (?:that|it)\b|\bscratch that\b"#, [.caseInsensitive])
    /// 不要 / 不用 run straight into the value excludes it too ("用POST不用PUT"), not a cue: "八十，不要，八十五" stays forward.
    static let reverse = AddedNumbers.re(#"(?:而)?不是$|(?<![要])不(?:要|用)\s*(?:用|选|走)?$|\bnot$|\brather than$|\binstead of$"#, [.caseInsensitive])
    static let gap = 16

    /// The value a token stands for: an Int for numbers, the identifier itself otherwise.
    static func norm(_ t: String) -> String {
        if t.first!.isLetter && t.first!.isASCII { return t }
        let n = t.hasPrefix("百分之") ? String(t.dropFirst(3)) : t
        if n.contains(".") { return n }  // a version or a decimal is compared as written
        if let d = Int(n) { return String(d) }  // more digits than an Int holds stay as written
        return AddedNumbers.cn(n).map(String.init) ?? n
    }

    /// (chosen, rejected) for each correction in the transcript.
    static func choices(_ input: String) -> [(String, [String])] {
        let ns = input as NSString
        let ms = value.matches(in: input, range: NSRange(location: 0, length: ns.length))
        var out: [(String, [String])] = [], chain: [String] = []
        func close() { if chain.count > 1 { out.append((chain.last!, Array(Set(chain.dropLast()).subtracting([chain.last!])))) }; chain = [] }
        for (i, m) in ms.enumerated() {
            let v = norm(ns.substring(with: m.range))
            guard i > 0 else { chain = [v]; continue }
            let prev = ms[i - 1], between = ns.substring(with: NSRange(location: NSMaxRange(prev.range), length: m.range.location - NSMaxRange(prev.range)))
            let b = between.trimmingCharacters(in: .whitespaces)
            let pv0 = norm(ns.substring(with: prev.range))
            if (Int(pv0) == nil) != (Int(v) == nil) { close(); chain = [v]; continue }  // a number never corrects a word
            if between.count <= gap, AddedNumbers.has(reverse.pattern, b) {
                close()
                let pv = norm(ns.substring(with: prev.range))
                if pv != v { out.append((pv, [v])) }
                continue
            }
            if between.count <= gap, forward.firstMatch(in: between, range: NSRange(location: 0, length: (between as NSString).length)) != nil {
                if chain.isEmpty { chain = [norm(ns.substring(with: prev.range))] }
                chain.append(v)
            } else { close(); chain = [v] }
        }
        close()
        return out
    }

    static func says(_ s: String, _ v: String) -> Bool {
        if let n = Int(v) { return AddedNumbers.values(s).contains(n) }
        return AddedNumbers.has(#"(?<![A-Za-z0-9_.])"# + NSRegularExpression.escapedPattern(for: v) + #"(?![A-Za-z0-9_]|\.\d)"#, s)
    }

    /// F2 (QUAL-01): a percentage, a decimal or version, a unit or a time of day the answer writes must be one the
    /// speaker said or chose in a correction (`choices`): "15%" -> "50%", "v2.1" -> "v2.2", "5公里" -> "5英里", "上午" ->
    /// "下午". Percentages and decimals are judged only when the speech writes one; plain numbers are AddedNumbers'.
    /// shortcut: spoken decimals ("二点一") are not read, so "版本二点一" -> "v2.2" passes; read them if answers show it.
    /// Without a written decimal, only a point moved off the seam of two spoken numbers is caught (movedPoint).
    static let percent = AddedNumbers.re(#"百分之[零一二两三四五六七八九十百千万]+|\d+(?:\.\d+)?\s*[%％]|(?:\d+(?:\.\d+)?|(?:[a-z]+[\s-]+){1,4})\s*per\s?cent\b"#, [.caseInsensitive])
    static let decimal = AddedNumbers.re(#"\d+(?:\.\d+)+"#)
    /// Synonyms share a row. Single letters (m, g, s, h) are left out: "5G", "3s" are rarely units.
    static let units: [[String]] = [["公里", "千米", "km"], ["英里", "mile", "miles"], ["米", "meters"], ["厘米", "cm"], ["毫米", "mm"],
        ["公斤", "千克", "kg"], ["斤"], ["克", "grams"], ["磅", "lb", "lbs"], ["元", "块", "rmb"], ["美元", "美金", "刀", "usd", "dollar", "dollars"],
        ["欧元", "eur", "euros"], ["小时", "hours", "hour"], ["分钟", "min", "minutes"], ["秒", "seconds"], ["天", "days"], ["周", "星期", "weeks"],
        ["tb"], ["gb"], ["mb"], ["kb"]]
    static let dayParts: [[String]] = [["上午", "早上", "早晨", "清晨", "凌晨", "am", "a.m."], ["下午", "晚上", "傍晚", "夜里", "pm", "p.m."]]
    /// Rows of `table` s writes. A unit, and any Latin word, counts after a number; `loose` also counts a Chinese word anywhere.
    static func rows(_ s: String, _ table: [[String]], unit: Bool, loose: Bool) -> Set<Int> {
        let l = s.lowercased()
        return Set(table.indices.filter { i in table[i].contains { w in
            let latin = w.first!.isASCII
            if loose && !latin && l.contains(w) { return true }
            // The speech may spell the number in English ("ten minutes" -> "10 minutes").
            let spelled = loose ? #"|\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|[a-z]+teen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|half|a|an|few|several)"# : ""
            let lead = unit || latin ? #"(?:\d|[零一二两三四五六七八九十百千万半几]"# + spelled + #")\s*个?\s*"# : ""
            return AddedNumbers.has(lead + NSRegularExpression.escapedPattern(for: w) + (latin ? #"(?![a-z])"# : ""), l)
        } })
    }
    static func swapped(input: String, answer: String) -> String? {
        let chosen = choices(input).map(\.0)
        func pcts(_ s: String) -> Set<Int> { Set(AddedNumbers.all(percent, s).flatMap { AddedNumbers.values($0) }) }
        let said = pcts(input)
        if !said.isEmpty, let v = pcts(answer).subtracting(said).subtracting(chosen.compactMap { Int($0) }).first { return "value changed: \(v)%" }
        let dec = Set(AddedNumbers.all(decimal, input) + chosen.filter { $0.contains(".") })
        if !dec.isEmpty, let v = AddedNumbers.all(decimal, answer).first(where: { !dec.contains($0) }) { return "value changed: \(v)" }
        if dec.isEmpty, let v = AddedNumbers.all(decimal, answer).first(where: { movedPoint($0, heard: Set(AddedNumbers.heard(input))) }) {
            return "value changed: \(v)"
        }
        for (table, unit) in [(units, true), (dayParts, false)] {
            if let r = rows(answer, table, unit: unit, loose: false).subtracting(rows(input, table, unit: unit, loose: true)).first {
                return "unit changed: \(table[r][0])"
            }
        }
        return nil
    }

    /// A decimal the answer built from two spoken numbers with its point between neither: "nineteen ninety-five" written
    /// "199.5" (AddedNumbers passes it, its digits are 19 and 95). "64.15" from "sixty-four fifteen" keeps the point between.
    static func movedPoint(_ d: String, heard: Set<String>) -> Bool {
        let p = d.split(separator: ".").map(String.init)
        guard p.count == 2 else { return false }
        let digits = Array(p[0] + p[1])
        func split(_ k: Int) -> Bool {
            let a = String(digits[..<k]), b = String(digits[k...])
            return a.first != "0" && b.first != "0" && heard.contains(a) && heard.contains(b)
        }
        return !split(p[0].count) && (1..<digits.count).contains(where: split)
    }

    /// The answer kept a correction cue but broke what it corrects. Both leave a sentence that contradicts itself:
    /// the same value on both sides ("三万，不对，是五万" -> "五万，不对，是五万"), or the correction gone and the next
    /// clause run into the cue ("李园，不对，黎园，黎是黎明的黎" -> "李园，不对，黎是黎明的黎").
    static func broken(input: String, answer: String) -> String? {
        if echoes(answer) > echoes(input) { return "correction repeats one value" }
        let said = afterCue(input), wrote = afterCue(answer)
        for (fix, next) in said where fix.count >= 2 && next.count >= 2 && !next.hasPrefix(fix.prefix(2)) {
            if wrote.contains(where: { $0.0.hasPrefix(next.prefix(2)) }) && !wrote.contains(where: { $0.0.hasPrefix(fix.prefix(2)) }) {
                return "correction dropped: \(fix)"
            }
        }
        return nil
    }
    /// How often s has one value, a cue within `gap` characters, and the same value again.
    static func echoes(_ s: String) -> Int {
        let ns = s as NSString, ms = value.matches(in: s, range: NSRange(location: 0, length: ns.length))
        return zip(ms, ms.dropFirst()).filter { a, b in
            let from = NSMaxRange(a.range), n = b.range.location - from
            return n <= gap && norm(ns.substring(with: a.range)) == norm(ns.substring(with: b.range))
                && spokenCue.firstMatch(in: s, range: NSRange(location: from, length: n)) != nil
        }.count
    }
    static let spokenCue = AddedNumbers.re(#"不对|错了|说错了?|(?:哦|噢)不是|\boh no\b|\bno,? wait\b|\bI mean\b"#, [.caseInsensitive])
    /// The two clauses after each Chinese cue, letters and digits only. Fillers and cues before the first are skipped;
    /// a cue right after it takes it back too ("八句，等等，错了，是十六句"), so then there is no second clause.
    static func afterCue(_ s: String) -> [(String, String)] {
        let ns = s as NSString
        // One character at a time: with "嗯+" inside the outer "+", a loop of 30 嗯 never finished.
        func empty(_ c: String) -> Bool { AddedNumbers.has(#"^(?:嗯|呃|啊|哦|哎|那个|就是|等等|等一下|我想想|不对|不是|错了|说错了?)+$"#, c) }
        return AddedNumbers.re(#"不对|错了|说错了?"#).matches(in: s, range: NSRange(location: 0, length: ns.length)).compactMap { m in
            let c = ns.substring(from: NSMaxRange(m.range)).split(whereSeparator: { "，,。.！!？?；;、\n".contains($0) }).prefix(5)
                .map { $0.lowercased().filter { $0.isLetter || $0.isNumber } }
                .filter { !$0.isEmpty }.drop { empty($0) }
            return c.first.map { fix in (fix, c.dropFirst().first.flatMap { empty($0) ? nil : $0 } ?? "") }
        }
    }

    static func reversed(input: String, answer: String) -> String? {
        let wrote = choices(answer)
        for (chosen, rejected) in choices(input) {
            if !says(answer, chosen), let r = rejected.first(where: { says(answer, $0) }) { return "correction reversed: wrote \(r), said \(chosen)" }
            // Both values kept, roles swapped: "POST，不是 PUT" written "PUT，不是 POST".
            if let w = wrote.first(where: { rejected.contains($0.0) && $0.1.contains(chosen) }) { return "correction reversed: wrote \(w.0), said \(chosen)" }
        }
        return nil
    }
}

/// Q2 v4: a run of 3+ digits read out one by one (an address, a code, a card number) must come back
/// as the same digit string. A run the speaker corrects within 80 characters is skipped, since the answer may rightly change it.
enum DigitRuns {
    static let word: [String: Character] = ["zero": "0", "oh": "0", "o": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
        "six": "6", "seven": "7", "eight": "8", "nine": "9", "零": "0", "〇": "0", "一": "1", "幺": "1", "二": "2", "两": "2", "三": "3",
        "四": "4", "五": "5", "六": "6", "七": "7", "八": "8", "九": "9"]
    static let tok = try! NSRegularExpression(pattern: #"[A-Za-z]+|[\x{4e00}-\x{9fff}]|\d"#)
    static let cue = try! NSRegularExpression(pattern: #"不对|不是|错了|等等|说错|我是说|\bno\b|\bwait\b|\bnot\b|\bsorry\b|\bactually\b|\bI mean\b"#, options: [.caseInsensitive])
    private static func tokens(_ s: String) -> [(String, Int, Int)] {
        let ns = s as NSString  // matched before lowercasing: "İ" gets longer, and the ranges cut the original
        return tok.matches(in: s, range: NSRange(location: 0, length: ns.length)).map { (ns.substring(with: $0.range).lowercased(), $0.range.location, NSMaxRange($0.range)) }
    }
    static func isDigit(_ t: String) -> Bool { t.count == 1 && t.first!.isASCII && t.first!.isNumber }
    static func runs(_ a: String, skipCorrected: Bool = false) -> [String] {
        let ns = a as NSString
        var out: [String] = [], cur = "", end = 0
        func close() {
            let w = NSRange(location: end, length: min(80, ns.length - end))
            if cur.count >= 3 && !(skipCorrected && cue.firstMatch(in: a, range: w) != nil) { out.append(cur) }
            cur = ""
        }
        for (t, s, e) in tokens(a) + [(".", ns.length, ns.length)] {
            // punctuation between digits ('250.40', '19.95') ends the run
            if !cur.isEmpty && !ns.substring(with: NSRange(location: end, length: s - end)).trimmingCharacters(in: CharacterSet(charactersIn: " -")).isEmpty { close() }
            if let d = word[t], !(t == "o" && cur.isEmpty) { cur.append(d); end = e }
            else if isDigit(t) { cur += t; end = e }
            else { close() }
        }
        return out
    }
    /// Every digit the answer writes, spoken digit words included ('o' only right after a digit), in order.
    static func digits(_ o: String) -> String {
        var out = "", prev = false
        for (t, _, _) in tokens(o) {
            if t == "o" { if prev && !out.isEmpty { out += "0" } } else if let d = word[t] { out.append(d) } else if isDigit(t) { out += t }
            prev = word[t] != nil || isDigit(t)
        }
        return out
    }
    /// The text with every run of 3+ digits read out one by one ('four zero four zero', '一六幺八') written as numerals.
    static func written(_ t: String) -> String {
        let ns = t as NSString
        var out = "", last = 0, run: [(String, Int, Int)] = []
        func flush() {
            if run.count >= 3 && run.contains(where: { !isDigit($0.0) }) {
                out += ns.substring(with: NSRange(location: last, length: run[0].1 - last)) + String(run.map { word[$0.0] ?? $0.0.first! })
                last = run.last!.2
            }
            run = []
        }
        for (w, s, e) in tokens(t) {
            let gapOK = run.isEmpty || ns.substring(with: NSRange(location: run.last!.2, length: s - run.last!.2)).trimmingCharacters(in: CharacterSet(charactersIn: " -")).isEmpty
            if !gapOK { flush() }
            if (word[w] != nil && !(w == "o" && run.isEmpty)) || isDigit(w) { run.append((w, s, e)) } else { flush() }
        }
        flush()
        return out + ns.substring(from: last)
    }
    /// The letters read out right before a run of 5+ digits belong to the code ("ship nine nine two…" is SHIP992…): the
    /// first such word the answer left out while it kept the digits. Words that only introduce a number are not letters of it,
    /// and a lone letter after another word is not judged ("CAS e five five two…").
    static let prefixed = try! NSRegularExpression(pattern: #"(?<![a-z0-9])([a-z]{2,6}|(?<![a-z][ -])[a-z])[ -]*((?:\d[ -]*){5,})"#)
    static let introduces: Set<String> = ["is", "s", "it", "its", "at", "on", "to", "of", "for", "was", "be", "the", "a", "an", "and", "or", "no",
        "not", "um", "uh", "er", "ah", "oh", "hmm", "like", "so", "well", "ok", "okay", "yeah", "that", "this", "with", "as", "from", "are",
        "number", "code", "call", "dial", "say", "says", "know", "mean", "wait", "sorry", "just", "then", "digits", "in", "by", "my", "your"]
    static func prefixDropped(input: String, answer: String) -> String? {
        let t = Meaning.spokenDigits(input), ns = t as NSString, got = digits(answer), a = Meaning.spokenDigits(answer)
        for m in prefixed.matches(in: t, range: NSRange(location: 0, length: ns.length)) {
            let p = ns.substring(with: m.range(at: 1)), run = ns.substring(with: m.range(at: 2)).filter(\.isNumber)
            if introduces.contains(p) || !got.contains(run.prefix(5)) { continue }
            if !AddedNumbers.has(p + "(?![a-z])", a) { return p }
        }
        return nil
    }
    /// Digit runs of the transcript missing from the answer.
    static func changed(input a: String, answer o: String) -> [String] {
        let got = digits(o)
        return runs(a, skipCorrected: true).filter { !got.contains($0) }
    }
}

/// Q2 v3: a written number in the answer whose digits cannot be built from the numbers
/// the transcript holds, spoken or written. Digits are removed greedily by every value heard, longest first; any non-zero digit
/// left means the model wrote a number nobody said.
enum AddedNumbers {
    static let en: [String: Int] = ["zero": 0, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
        "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
        "eight": 8, "nine": 9, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90]
    static let cnDigit: [Character: Int] = ["零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9]
    static func re(_ p: String, _ o: NSRegularExpression.Options = []) -> NSRegularExpression { try! NSRegularExpression(pattern: p, options: o) }
    static let enRun = re(#"(?:\b(?:"# + en.keys.joined(separator: "|") + #"|one|hundred|thousand)\b[\s-]*)+"#, [.caseInsensitive])
    static func all(_ r: NSRegularExpression, _ s: String) -> [String] {
        let ns = s as NSString
        return r.matches(in: s, range: NSRange(location: 0, length: ns.length)).map { ns.substring(with: $0.range) }
    }
    static func has(_ p: String, _ s: String) -> Bool { re(p, [.caseInsensitive]).firstMatch(in: s, range: NSRange(location: 0, length: (s as NSString).length)) != nil }
    static func cn(_ s: String) -> Int? {
        if s == "十" { return 10 }
        var total = 0, cur = 0
        for ch in s {
            if let d = cnDigit[ch] { cur = d }
            else if ch == "十" { total += (cur == 0 ? 1 : cur) * 10; cur = 0 }
            else if ch == "百" { total += cur * 100; cur = 0 }
            else if ch == "千" { total += cur * 1000; cur = 0 }
            else if ch == "万" { total = (total + cur) * 10000; cur = 0 }
            else { return nil }
            if total > limit { return nil }
        }
        return total + cur
    }
    /// Past this a number is a recogniser's loop ("万万万万万"), and the next step up could overflow.
    static let limit = 1_000_000_000_000
    /// the numbers said, as whole numbers (fractions dropped).
    static func values(_ t: String) -> Set<Int> {
        var v = Set<Int>()
        for d in all(re(#"\d+(?:\.\d+)?"#), t.replacingOccurrences(of: ",", with: "")) { if let n = Int(d.prefix { $0 != "." }) { v.insert(n) } }
        for m in all(enRun, t) {
            var nums: [Int] = [], total = 0, cur: Int? = nil, last = ""
            for w in all(re("[a-z]+"), m.lowercased()) {
                if max(total, cur ?? 0) > limit { break }
                if w == "thousand" { total = (total + (cur ?? 1)) * 1000; cur = nil; last = "k"; continue }
                if w == "hundred" { cur = (cur ?? 1) * 100; last = "h"; continue }
                if w == "one" && !["h", "k", "tens"].contains(last) { continue }  // 'one' alone is mostly a pronoun
                let n = w == "one" ? 1 : en[w]!
                let joins = cur == nil || last == "h" || last == "k" || (last == "tens" && n < 10)
                if !joins { nums.append(total + cur!); total = 0; cur = nil }
                cur = joins && cur != nil && last != "k" ? cur! + n : n
                last = n >= 20 && n % 10 == 0 ? "tens" : "unit"
            }
            if cur != nil || total != 0 { nums.append(total + (cur ?? 0)) }
            v.formUnion(nums)
        }
        for m in all(re("[零一二两三四五六七八九十百千万]+"), t) where m != "一" { if let n = cn(m) { v.insert(n) } }
        return v
    }
    static let ordinal = ["first": "one", "second": "two", "third": "three", "fifth": "five", "eighth": "eight", "ninth": "nine", "twelfth": "twelve"]
    /// 'October fourteenth' -> 'October fourteen', 'twenty fifth' -> 'twenty five', 'thirtieth' -> 'thirty'.
    static func cardinal(_ a: String) -> String {
        let ns = a as NSString, r = re(#"\b[a-z]+(?:th|st|nd|rd)\b"#, [.caseInsensitive])
        var out = "", last = 0
        for m in r.matches(in: a, range: NSRange(location: 0, length: ns.length)) {
            let w = ns.substring(with: m.range).lowercased()
            out += ns.substring(with: NSRange(location: last, length: m.range.location - last))
            out += ordinal[w] ?? (w.hasSuffix("ieth") ? String(w.dropLast(4)) + "y" : w.hasSuffix("th") ? String(w.dropLast(2)) : w)
            last = NSMaxRange(m.range)
        }
        return out + ns.substring(from: last)
    }
    /// added.heard: every value the speaker said, as digit strings, longest first.
    static func heard(_ a: String) -> [String] {
        var vs = values(a).union(values(cardinal(a))).union(all(re(#"\d+"#), a).compactMap { Int($0) })
        if has(#"\bone\b"#, a) { vs.insert(1) }
        for ch in a { if let d = cnDigit[ch] { vs.insert(d) } }
        if a.contains("幺") { vs.insert(1) }
        for (w, n) in [("first", 1), ("second", 2), ("third", 3), ("fourth", 4), ("fifth", 5), ("tenth", 10), ("eleventh", 11), ("twelfth", 12),
                       ("twentieth", 20), ("thirtieth", 30)] where has(#"\b"# + w + #"\b"#, a) { vs.insert(n) }
        if a.contains("半") || has(#"\bhalf\b"#, a) { vs.insert(30) }
        vs.formUnion(vs.filter { (1...11).contains($0) }.map { $0 + 12 })  // 2 pm -> 14:00
        let long = Set(all(re(#"\d+"#), a).filter { Int($0) == nil })  // a card or tracking number longer than an Int holds
        return (vs.filter { $0 != 0 }.map(String.init) + long).sorted { $0.count != $1.count ? $0.count > $1.count : $0 < $1 }
    }
    /// Numbers written in the answer that nobody said.
    static func added(input a: String, answer o: String) -> [String] {
        let vs = heard(a)
        let cue = has(#"不对|不是|错了|说错|我是说|\bno\b|\bwait\b|\bnot\b|\bsorry\b|\bactually\b|\bI mean\b"#, a)
        // F2: Chinese numerals the answer writes count too ("三点" -> "四点", "周三" -> "周四"); a lone 一 is mostly a word (一下, 一起).
        let chinese = all(re("[零一二两三四五六七八九十百千万]+"), o).filter { $0 != "一" }.compactMap { cn($0).map(String.init) }
        return (all(re(#"\d[\d.,:]*\d|\d"#), o) + chinese).filter { g in
            var d = g.filter(\.isNumber)
            // '99283741. Oh wait, not 41, it is 42' -> 99283742: a heard number with its tail replaced by a heard correction
            if cue && vs.contains(where: { v in vs.contains { w in w.count < v.count && vs.contains { x in
                x.count == w.count && x != w && v.hasSuffix(x) && d == String(v.dropLast(x.count)) + w } } }) { return false }
            for v in vs { d = d.replacingOccurrences(of: v, with: "") }
            return d.contains { $0 != "0" }
        }
    }
}
