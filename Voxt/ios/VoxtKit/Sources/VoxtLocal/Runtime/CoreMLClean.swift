import CoreML
import Foundation

// Cleanup with Qwen3-4B-Instruct-2507 on Core ML (CPU+ANE). The tokenizer comes from the GGUF's vocabulary;
// all compute runs in the Core ML chunks. Greedy, with optional
// reuse of the previous request's KV from the first differing token, `cancelled` polled before every model call, and a
// thrown request leaves no reusable cache. With draftK > 0 (needs a `tokens` head, x4b_argmax.sh), each step verifies
// up to draftK tokens copied from the user text in one call; the output stays plain greedy.
// Directory: dec_<a>-<b>.mlmodelc (x4b.sh, compiled) and the embeddings (EmbedTable).
final class CoreMLClean {
    let decoder: any CleanDecoder
    let tokenizer: Tokenizer
    let line: Bool  // the 0.8B: its own prompt (LinePrompt), and the answer is one line
    /// Its prompt has a place for a note after the speech.
    var takesReminders: Bool { !line }
    let embed: EmbedTable
    let reusePrefix: Bool
    let draftK: Int
    /// Where the fixed prompt's KV is kept between loads; nil: nowhere.
    var prompts: PromptStore?
    private var cached: [Int32] = []  // tokens whose KV the decoder states hold, in order
    /// Set by the caller only between two cleanups of the same recording: then the KV of the earlier prompt is kept up
    /// to the first token that differs, not only the fixed prompt. Off for any other pair of requests.
    var sameRecording = false
    /// Tokens tried as drafts before the transcript, for example an earlier cleanup of the same recording so far.
    /// Every draft is still checked token by token, so the output does not change.
    var earlyDraft: [Int32] = []
    /// Fills the empty rows of the last prefill call with drafts, checked in that same call: 1 the answer's opening
    /// tag, 2 the tag and then the start of the transcript. 0 is off. The output does not change.
    var tailDraft = 0
    /// The answer ends at its closing tag, whose last tokens are known: asking the model for them takes 1 to 3 more calls.
    var closesTag = true

    private static let tokenizerCacheLock = NSLock()
    nonisolated(unsafe) private static var tokenizerCache: [String: (size: UInt64, mtime: TimeInterval, tokenizer: Tokenizer)] = [:]

    private static func cachedTokenizer(gguf: String) throws -> Tokenizer {
        let attrs = try? FileManager.default.attributesOfItem(atPath: gguf)
        let size = (attrs?[.size] as? NSNumber)?.uint64Value ?? 0
        let mtime = (attrs?[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0
        if size > 0, let hit = tokenizerCacheLock.withLock({ tokenizerCache[gguf] }),
           hit.size == size, hit.mtime == mtime {
            return hit.tokenizer
        }
        let built = try Tokenizer(gguf: gguf)
        if size > 0 {
            tokenizerCacheLock.withLock {
                tokenizerCache[gguf] = (size: size, mtime: mtime, tokenizer: built)
            }
        }
        return built
    }

    init(models: URL, gguf: String, reusePrefix: Bool = false, mode: CoreMLDecoder.Load = .both, draftK: Int = 0,
         decoder given: (any CleanDecoder)? = nil, loaded: @escaping (Double) -> Void = { _ in }) throws {
        decoder = try given ?? Self.decoder(models, mode: mode, loaded: loaded)
        line = Self.isSmall(models)
        guard draftK == 0 || decoder.canVerify else { throw LlamaClean.fail("draftK \(draftK) needs a tokens head") }
        self.draftK = min(draftK, decoder.q - 1)  // a call also reads the token before the drafts
        embed = try EmbedTable(models, hidden: decoder.hidden)
        let t0 = Date()
        tokenizer = try Self.cachedTokenizer(gguf: gguf)
        CoreMLDecoder.trace?("vocab \(Int(Date().timeIntervalSince(t0) * 1000)) ms")
        guard embed.count == tokenizer.count else {
            throw LlamaClean.fail("the embeddings have \(embed.count) rows, the vocabulary \(tokenizer.count)")
        }
        self.reusePrefix = reusePrefix
    }

    /// The 0.8B's chunks are named chunk_L<a>-<b>, the 4B's chunk_<a>-<b>.
    static func isSmall(_ models: URL) -> Bool {
        ((try? FileManager.default.contentsOfDirectory(atPath: models.path)) ?? []).contains { $0.hasPrefix("chunk_L") }
    }

    /// The 4B on Core AI is not yet proven equal to the Core ML one: off in the app whatever its folder holds; tests turn it on.
    @TaskLocal static var coreAI4B = false

    static func isCoreAI(_ models: URL) -> Bool {
        FileManager.default.fileExists(atPath: models.appendingPathComponent("head.aimodel").path) && (coreAI4B || isSmall(models))
    }

    /// Core AI (iOS 27) when the folder holds its packages (the 0.8B; the 4B only with `coreAI4B`), else Core ML.
    private static func decoder(_ models: URL, mode: CoreMLDecoder.Load, loaded: @escaping (Double) -> Void) throws -> any CleanDecoder {
        if isCoreAI(models) {
            #if canImport(CoreAI)
            if #available(iOS 27.0, macOS 27.0, *), isSmall(models) { return try CoreAIHybridDecoder(models: models, loaded: loaded) }
            if #available(iOS 27.0, macOS 27.0, *) { return try CoreAIDecoder(models: models, theta: 5_000_000, loaded: loaded) }
            #endif
            throw LlamaClean.fail("these models need iOS 27")
        }
        return try CoreMLDecoder(models: models, theta: 5_000_000, mode: mode, loaded: loaded)
    }

    /// A bad compile loads and answers without an error, so the first load in a process compares the model's next tokens on
    /// a fixed text with the ones three good builds agree on (6-bit Core ML, 6-bit and int8 Core AI).
    /// Of 46 compared tokens, usable builds down to 4-bit miss at most 5; a build with four layers swapped misses 13 or more.
    func selfCheck(once folder: URL) throws {
        guard Self.checkedLock.withLock({ !Self.checked.contains(folder.path) }) else { return }
        defer { decoder.reset() }
        let rows = tokenizer.encode(line ? LinePrompt.checkText : Self.checkText, special: true).map(row)
        try line ? Self.selfCheck(decoder, rows, next: LinePrompt.checkNext) : Self.selfCheck(decoder, rows)
        Self.checkedLock.withLock { _ = Self.checked.insert(folder.path) }
    }
    static func selfCheck(_ decoder: any CleanDecoder, _ rows: [[Float16]], next: [Int] = checkNext) throws {
        let first = 64, last = rows.count - 1
        guard last == first + next.count - 2 else { throw LlamaClean.fail("the self-check text has \(rows.count) tokens") }
        var got = [try decoder.prefill(rows[..<first], start: 0)]
        for a in stride(from: first, to: last, by: decoder.q) { got += try decoder.verify(rows[a..<min(a + decoder.q, last)], start: a) }
        // One token at a time is a separate compiled function, and most replies use it: its own rows, its own limit.
        let single = try (last - 5...last).map { try decoder.decode(rows[$0], pos: $0) }
        got.append(single.last!)
        func misses(_ a: some Sequence<Int>, _ b: some Sequence<Int>) -> Int { zip(a, b).filter { $1 >= 0 && $0 != $1 }.count }
        let wrong = misses(got, next), wrongSingle = misses(single, next.suffix(6))
        CoreMLDecoder.trace?("self-check \(wrong) wrong, \(wrongSingle) one at a time")
        guard wrongSingle <= 2 else { throw LlamaClean.fail("the compiled clean-up model gives wrong answers one token at a time (\(wrongSingle) of 5)") }
        guard wrong <= 8 else { throw LlamaClean.fail("the compiled clean-up model gives wrong answers (\(wrong) of \(next.filter { $0 >= 0 }.count))") }
    }
    private static let checkedLock = NSLock()
    nonisolated(unsafe) private static var checked: Set<String> = []
    static let checkText = """
        <|im_start|>user
        Clean up this dictation and keep the meaning: um so the meeting is on Tuesday, no wait, Wednesday at three, and we need five, sorry, six copies of the sales report. 嗯，那个，明天上午九点，不对，十点，在二楼会议室开会，请把，请把合同打印两份。<|im_end|>
        <|im_start|>assistant
        So the meeting is on Wednesday at three, and we need six copies of the sales report. 明天上午十点在二楼会议室开会，请把合同打印两份。<|im_end|>

        """
    /// The token after each of the rows from 63 on; -1 where the builds differ.
    static let checkNext = [99360, 100352, -1, 99898, 69442, 3837, -1, 198, 151645, 785, 39814, 785, 279, 6438, 374, 389, 7920, 518, 220, -1,
                            323, 582, 1184, 4743, 10993, 315, 279, 6625, 1895, 13, 7281, 236, 35727, 102449, 94498, 27442, 96050, 114437,
                            112818, 113716, 37945, 102703, 101937, 102703, 77540, 69442, 1773, 151645, -1, 151645]

    func row(_ id: Int32) -> [Float16] {
        embed.row(Int(id))
    }

    func clean(system: String, user: String, maxTokens: Int = 512, cancelled: () -> Bool = { false }) throws -> LlamaClean.Result {
        do {
            let r = try run(system: system, user: user, maxTokens: maxTokens, cancelled: cancelled)
            if cancelled() { throw LlamaClean.Cancelled() }  // cancelled during the last model call: no text
            keepPrompt(system)
            return r
        } catch let e as LlamaClean.Cancelled {
            throw e  // a cancel stops between model calls: the KV still matches `cached`, so the next request can reuse it
        } catch {
            cached = []; decoder.reset(); throw error
        }
    }

    private var cachedPromptTokens: (system: String, fixed: [Int32], shared: [Int32])?

    private func promptTokens(_ system: String) -> (fixed: [Int32], shared: [Int32]) {
        if let hit = cachedPromptTokens, hit.system == system {
            return (hit.fixed, hit.shared)
        }
        let a = LlamaClean.fixedPrompt(tokenizer, system)
        let b = tokenizer.encode(LlamaClean.chat(system: system, user: "<"), special: true)
        let s = Array(a[..<LlamaClean.reusable(cached: a, toks: b, fixed: a)])
        cachedPromptTokens = (system, a, s)
        return (a, s)
    }

    /// The part of the fixed prompt that every request with this system text starts with.
    private func shared(_ system: String) -> [Int32] {
        promptTokens(system).shared
    }
    private func keepPrompt(_ system: String) {
        guard let prompts, !line else { return }
        let fixed = shared(system)
        guard fixed.count >= 256, cached.starts(with: fixed), !prompts.has(fixed) else { return }
        prompts.write(fixed, from: decoder)
    }
    /// Reads the fixed prompt's KV back when less than half of it is in memory.
    private func readPrompt(_ system: String) {
        guard let prompts, reusePrefix, !line else { return }
        let fixed = shared(system)
        guard zip(cached, fixed).prefix(while: ==).count < fixed.count / 2, prompts.has(fixed) else { return }
        cached = prompts.read(fixed, into: decoder) ? fixed : []
    }

    /// Runs the fixed prompt before the first request after a load, which otherwise waits for all of it. Stopped halfway,
    /// the request reuses what is there. Does nothing once another prompt is in the KV.
    /// shortcut: not for the 0.8B, whose state steps back only to the end of its own prompt; add it if its first request is slow.
    func warm(system: String, cancelled: () -> Bool) throws {
        guard reusePrefix, !line else { return }
        if cached.isEmpty { readPrompt(system) }
        do { try Self.warm(decoder, promptTokens(system).fixed, cached: &cached, row: row, cancelled: cancelled) }
        catch { cached = []; decoder.reset(); throw error }
    }
    static func warm(_ decoder: any CleanDecoder, _ fixed: [Int32], cached: inout [Int32], row: (Int32) -> [Float16], cancelled: () -> Bool) throws {
        guard fixed.count < decoder.maxLen, fixed.starts(with: cached) else { return }
        while cached.count < fixed.count, !cancelled() {
            let part = fixed[cached.count..<min(cached.count + 64, fixed.count)]
            _ = try decoder.prefill(part.map(row)[...], start: cached.count)
            cached += part
        }
    }

    private func run(system: String, user: String, maxTokens: Int, cancelled: () -> Bool) throws -> LlamaClean.Result {
        let own = line ? LinePrompt.make(user) : nil
        let maxTokens = own.map { min(maxTokens, LinePrompt.limit(tokenizer.encode($0.transcript, special: false).count)) } ?? maxTokens
        let fixed = own.map { tokenizer.encode($0.fixed, special: false) } ?? promptTokens(system).fixed
        let toks = own.map { fixed + tokenizer.encode($0.last, special: false) }
            ?? tokenizer.encode(LlamaClean.chat(system: system, user: user), special: true)
        let n = toks.count
        guard n > 0, n + maxTokens <= decoder.maxLen else {
            throw LlamaClean.TooLong(promptTokens: n, maxTokens: maxTokens, capacity: decoder.maxLen)
        }
        readPrompt(system)
        // The 0.8B's recurrent state steps back only to the end of its fixed prompt.
        let p = !reusePrefix ? 0 : sameRecording && !line ? LlamaClean.reusable(cached: cached, toks: toks, fixed: toks)
                                                  : LlamaClean.reusable(cached: cached, toks: toks, fixed: fixed)
        cached = Array(toks[..<p])
        if cancelled() { throw LlamaClean.Cancelled() }
        let t0 = Date()
        let src = draftK > 0 ? tokenizer.encode(own.map { " " + $0.transcript } ?? user, special: false) : []
        let rest = toks[p...], lastRows = (rest.count - 1) % decoder.q + 1  // rows in the last prefill call
        var cand: [Int32] = [], begins = -1  // begins: where in `src` the head's drafts come from, less the opening tag
        if tailDraft > 0 && draftK > 0 && !line {
            let tag = tokenizer.encode("<output>\n", special: false)
            cand = tag
            if tailDraft > 1, let i = src.firstIndex(of: tag.last!) { cand += src[(i + 1)...]; begins = i + 1 - tag.count }  // transcript after "<input>\n"
            cand = Array(cand.prefix(decoder.q - lastRows))
        }
        let closes = line || !closesTag || LocalCleanupModel.input(user).contains("</") ? [] : tokenizer.encode("output>", special: false)
        var next: Int32, head: [Int32] = []
        if cand.isEmpty {
            next = Int32(try decoder.prefill(rest.map(row)[...], start: p))
            cached = toks
        } else {
            if rest.count > lastRows { _ = try decoder.prefill(rest.dropLast(lastRows).map(row)[...], start: p) }
            let got = try decoder.verify((rest.suffix(lastRows) + cand).map(row)[...], start: p + rest.count - lastRows).map { Int32($0) }
            next = got[lastRows - 1]
            while head.count < cand.count && next == cand[head.count] && !ends(next) { head.append(next); next = got[lastRows - 1 + head.count] }
            cached = toks + head  // the KV of rejected candidates is overwritten later
        }
        let t1 = Date()
        func closing(_ t: Int32?) -> Bool { !closes.isEmpty && t.map { tokenizer.piece($0).suffix(2) == Array("</".utf8)[...] } ?? false }
        var out: [Int32] = head, steps = 0, drafted = 0, accepted = 0, cursor = begins >= 0 && head.count > 3 ? begins + head.count - 1 : -1, fromEarly = false, earlyOK = true, closed = false
        while !ends(next) && out.count < maxTokens {
            if !closing(out.last) { out.append(next) }  // else `next` already belongs to the tag
            if closing(out.last), out.count + closes.count <= maxTokens {
                out += closes
                closed = true
                break
            }
            if cancelled() { throw LlamaClean.Cancelled() }
            let pos = cached.count
            steps += 1
            if draftK == 0 {
                next = Int32(try decoder.decode(row(next), pos: pos))
                cached.append(out.last!)
                continue
            }
            let k = min(draftK, maxTokens - out.count, decoder.q - 1)
            let (at, d, early) = Self.pick(src: src, early: earlyOK ? earlyDraft : [], hist: out, k: k, cursor: cursor)
            fromEarly = early
            if d.isEmpty {  // D1: nothing to verify, so one row through decode (q1 when the decode function is loaded)
                next = Int32(try decoder.decode(row(out.last!), pos: pos))
                cached.append(out.last!)
                earlyOK = true  // as the verify path sets it when nothing came from the early draft
                continue
            }
            let toks = [out.last!] + d
            let got = try decoder.verify(toks.map(row)[...], start: pos).map { Int32($0) }
            var m = 0  // accepted drafts: got[m] is the greedy token after toks[...m]
            next = got[0]
            while m < d.count && next == d[m] && !ends(next) { m += 1; next = got[m] }
            drafted += d.count; accepted += m
            if m > 0 && !fromEarly { cursor = at + m - 1 }
            earlyOK = !fromEarly || m > 0  // an early draft rejected outright: draft from the transcript next step
            out += d[..<m]
            cached += toks[...m]  // the KV written for rejected drafts is overwritten by the next call
        }
        // The token that ends a line can hold the sentence's last character too.
        let tail = line && ends(next) ? tokenizer.piece(next).prefix { $0 != 10 } : []
        var r = LlamaClean.Result(text: String(decoding: out.flatMap { tokenizer.piece($0) } + tail, as: UTF8.self), promptTokens: n,
                                  reusedTokens: p, outTokens: out.count, prefillS: t1.timeIntervalSince(t0), decodeS: Date().timeIntervalSince(t1))
        r.stop = closed || ends(next) ? .eos : .maxTokens
        r.ids = out
        r.steps = steps; r.drafted = drafted; r.accepted = accepted
        return r
    }

    private func ends(_ t: Int32) -> Bool {
        tokenizer.isEnd(t) || line && tokenizer.piece(t).contains(10)
    }

    /// The drafts for the next verify: from the early draft when it matches the end of `hist` (suffix matches only, so a
    /// split falls back to the transcript), else from the transcript. Returns the source index of the first draft, the
    /// drafts, and their source.
    static func pick(src: [Int32], early: [Int32], hist: [Int32], k: Int, cursor: Int)
        -> (at: Int, toks: [Int32], fromEarly: Bool) {
        guard k > 0 else { return (0, [], false) }
        let e = LlamaClean.draft(src: early, hist: hist, k: k)
        if !e.toks.isEmpty { return (e.at, e.toks, true) }
        let t = LlamaClean.draft(src: src, hist: hist, k: k, cursor: cursor)
        return (t.at, t.toks, false)
    }

}
