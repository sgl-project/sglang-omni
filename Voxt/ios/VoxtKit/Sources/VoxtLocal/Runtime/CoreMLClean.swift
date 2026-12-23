import CoreML
import Foundation
import llama

// Cleanup with Qwen3-4B-Instruct-2507 on Core ML (CPU+ANE). llama.cpp is used only for its tokenizer and chat template,
// loaded vocab-only from the GGUF; all compute runs in the Core ML chunks. Same contract as LlamaClean: greedy, optional
// reuse of the previous request's KV from the first differing token, `cancelled` polled before every model call, and a
// thrown request leaves no reusable cache. With draftK > 0 (needs a `tokens` head, x4b_argmax.sh), each step verifies
// up to draftK tokens copied from the user text in one call, as LlamaClean does; the output stays plain greedy.
// Directory: dec_<a>-<b>.mlmodelc (x4b.sh, compiled) and embed.f16 ([vocab x hidden] float16, export_embed.py).
final class CoreMLClean {
    let decoder: any CleanDecoder
    let vocabModel: OpaquePointer, vocab: OpaquePointer
    let template: String
    let embed: Data
    let reusePrefix: Bool
    let draftK: Int
    private var cached: [llama_token] = []  // tokens whose KV the decoder states hold, in order
    /// Set by the caller only between two cleanups of the same recording: then the KV of the earlier prompt is kept up
    /// to the first token that differs, not only the fixed prompt. Off for any other pair of requests.
    var sameRecording = false
    /// Tokens tried as drafts before the transcript, for example an earlier cleanup of the same recording so far.
    /// Every draft is still checked token by token, so the output does not change.
    var earlyDraft: [llama_token] = []
    /// Fills the empty rows of the last prefill call with drafts, checked in that same call: 1 the answer's opening
    /// tag, 2 the tag and then the start of the transcript. 0 is off. The output does not change.
    var tailDraft = 0

    init(models: URL, gguf: String, reusePrefix: Bool = false, mode: CoreMLDecoder.Load = .both, draftK: Int = 0,
         loaded: @escaping (Double) -> Void = { _ in }) throws {
        decoder = try Self.decoder(models, mode: mode, loaded: loaded)
        guard draftK == 0 || (draftK < decoder.q && decoder.canVerify) else {
            throw LlamaClean.fail("draftK \(draftK) needs a tokens head and fewer than \(decoder.q) drafts")
        }
        self.draftK = draftK
        embed = try Data(contentsOf: models.appendingPathComponent("embed.f16"), options: .alwaysMapped)
        let t0 = Date()
        llama_backend_init()
        var mp = llama_model_default_params()
        mp.vocab_only = true
        guard let m = llama_model_load_from_file(gguf, mp) else { throw LlamaClean.fail("cannot load vocab from \(gguf)") }
        vocabModel = m; vocab = llama_model_get_vocab(m)
        CoreMLDecoder.trace?("vocab \(Int(Date().timeIntervalSince(t0) * 1000)) ms")
        guard embed.count == Int(llama_vocab_n_tokens(vocab)) * decoder.hidden * 2 else {
            throw LlamaClean.fail("embed.f16 has \(embed.count) bytes, want vocab x \(decoder.hidden) float16")
        }
        guard let t = llama_model_chat_template(m, nil) else { throw LlamaClean.fail("model has no chat template") }
        template = String(cString: t)
        self.reusePrefix = reusePrefix
    }

    deinit { llama_model_free(vocabModel) }

    /// Core AI (iOS 27) when the folder holds its packages, else Core ML.
    private static func decoder(_ models: URL, mode: CoreMLDecoder.Load, loaded: @escaping (Double) -> Void) throws -> any CleanDecoder {
        if FileManager.default.fileExists(atPath: models.appendingPathComponent("head.aimodel").path) {
            #if canImport(CoreAI)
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
        try Self.selfCheck(decoder, LlamaClean.tokenize(vocab, Self.checkText, special: true).map(row))
        Self.checkedLock.withLock { _ = Self.checked.insert(folder.path) }
    }
    static func selfCheck(_ decoder: any CleanDecoder, _ rows: [[Float16]]) throws {
        let first = 64, last = rows.count - 1
        guard last == first + checkNext.count - 2 else { throw LlamaClean.fail("the self-check text has \(rows.count) tokens") }
        var got = [try decoder.prefill(rows[..<first], start: 0)]
        for a in stride(from: first, to: last, by: decoder.q) { got += try decoder.verify(rows[a..<min(a + decoder.q, last)], start: a) }
        // One token at a time is a separate compiled function, and most replies use it: its own rows, its own limit.
        let single = try (last - 5...last).map { try decoder.decode(rows[$0], pos: $0) }
        got.append(single.last!)
        func misses(_ a: some Sequence<Int>, _ b: some Sequence<Int>) -> Int { zip(a, b).filter { $1 >= 0 && $0 != $1 }.count }
        let wrong = misses(got, checkNext), wrongSingle = misses(single, checkNext.suffix(6))
        CoreMLDecoder.trace?("self-check \(wrong) wrong, \(wrongSingle) one at a time")
        guard wrongSingle <= 2 else { throw LlamaClean.fail("the compiled clean-up model gives wrong answers one token at a time (\(wrongSingle) of 5)") }
        guard wrong <= 8 else { throw LlamaClean.fail("the compiled clean-up model gives wrong answers (\(wrong) of 46)") }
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

    func row(_ id: llama_token) -> [Float16] {
        let h = decoder.hidden
        return embed.withUnsafeBytes { Array(UnsafeBufferPointer(start: $0.bindMemory(to: Float16.self).baseAddress! + Int(id) * h, count: h)) }
    }

    func clean(system: String, user: String, maxTokens: Int = 512, cancelled: () -> Bool = { false }) throws -> LlamaClean.Result {
        do {
            let r = try run(system: system, user: user, maxTokens: maxTokens, cancelled: cancelled)
            if cancelled() { throw LlamaClean.Cancelled() }  // cancelled during the last model call: no text
            return r
        } catch let e as LlamaClean.Cancelled {
            throw e  // a cancel stops between model calls: the KV still matches `cached`, so the next request can reuse it
        } catch {
            cached = []; decoder.reset(); throw error
        }
    }

    private func run(system: String, user: String, maxTokens: Int, cancelled: () -> Bool) throws -> LlamaClean.Result {
        let toks = LlamaClean.tokenize(vocab, try LlamaClean.chat(template: template, system: system, user: user), special: true)
        let n = toks.count
        guard n > 0, n + maxTokens <= decoder.maxLen else {
            throw LlamaClean.TooLong(promptTokens: n, maxTokens: maxTokens, capacity: decoder.maxLen)
        }
        let fixed = try LlamaClean.fixedPrompt(vocab, template, system)
        let p = !reusePrefix ? 0 : sameRecording ? LlamaClean.reusable(cached: cached, toks: toks, fixed: toks)
                                                  : LlamaClean.reusable(cached: cached, toks: toks, fixed: fixed)
        cached = Array(toks[..<p])
        if cancelled() { throw LlamaClean.Cancelled() }
        let t0 = Date()
        let src = draftK > 0 ? LlamaClean.tokenize(vocab, user, special: false) : []
        let rest = toks[p...], lastRows = (rest.count - 1) % decoder.q + 1  // rows in the last prefill call
        var cand: [llama_token] = []
        if tailDraft > 0 && draftK > 0 {
            let tag = LlamaClean.tokenize(vocab, "<output>\n", special: false)
            cand = tag
            if tailDraft > 1, let i = src.firstIndex(of: tag.last!) { cand += src[(i + 1)...] }  // transcript after "<input>\n"
            cand = Array(cand.prefix(decoder.q - lastRows))
        }
        var next: llama_token, head: [llama_token] = []
        if cand.isEmpty {
            next = llama_token(try decoder.prefill(rest.map(row)[...], start: p))
            cached = toks
        } else {
            if rest.count > lastRows { _ = try decoder.prefill(rest.dropLast(lastRows).map(row)[...], start: p) }
            let got = try decoder.verify((rest.suffix(lastRows) + cand).map(row)[...], start: p + rest.count - lastRows).map { llama_token($0) }
            next = got[lastRows - 1]
            while head.count < cand.count && next == cand[head.count] && !llama_vocab_is_eog(vocab, next) { head.append(next); next = got[lastRows - 1 + head.count] }
            cached = toks + head  // the KV of rejected candidates is overwritten later
        }
        let t1 = Date()
        var out: [llama_token] = head, steps = 0, drafted = 0, accepted = 0, cursor = -1, fromEarly = false, earlyOK = true
        while !llama_vocab_is_eog(vocab, next) && out.count < maxTokens {
            out.append(next)
            if cancelled() { throw LlamaClean.Cancelled() }
            let pos = cached.count
            steps += 1
            if draftK == 0 {
                next = llama_token(try decoder.decode(row(next), pos: pos))
                cached.append(out.last!)
                continue
            }
            let k = min(draftK, maxTokens - out.count)
            let (at, d, early) = Self.pick(src: src, early: earlyOK ? earlyDraft : [], hist: out, k: k, cursor: cursor)
            fromEarly = early
            if d.isEmpty {  // D1: nothing to verify, so one row through decode (q1 when the decode function is loaded)
                next = llama_token(try decoder.decode(row(out.last!), pos: pos))
                cached.append(out.last!)
                earlyOK = true  // as the verify path sets it when nothing came from the early draft
                continue
            }
            let toks = [out.last!] + d
            let got = try decoder.verify(toks.map(row)[...], start: pos).map { llama_token($0) }
            var m = 0  // accepted drafts: got[m] is the greedy token after toks[...m]
            next = got[0]
            while m < d.count && next == d[m] && !llama_vocab_is_eog(vocab, next) { m += 1; next = got[m] }
            drafted += d.count; accepted += m
            if m > 0 && !fromEarly { cursor = at + m - 1 }
            earlyOK = !fromEarly || m > 0  // an early draft rejected outright: draft from the transcript next step
            out += d[..<m]
            cached += toks[...m]  // the KV written for rejected drafts is overwritten by the next call
        }
        var r = LlamaClean.Result(text: String(decoding: out.flatMap { LlamaClean.piece(vocab, $0) }, as: UTF8.self), promptTokens: n,
                                  reusedTokens: p, outTokens: out.count, prefillS: t1.timeIntervalSince(t0), decodeS: Date().timeIntervalSince(t1))
        r.stop = llama_vocab_is_eog(vocab, next) ? .eos : .maxTokens
        r.ids = out
        r.steps = steps; r.drafted = drafted; r.accepted = accepted
        return r
    }

    /// The drafts for the next verify: from the early draft when it matches the end of `hist` (suffix matches only, so a
    /// split falls back to the transcript), else from the transcript. Returns the source index of the first draft, the
    /// drafts, and their source.
    static func pick(src: [llama_token], early: [llama_token], hist: [llama_token], k: Int, cursor: Int)
        -> (at: Int, toks: [llama_token], fromEarly: Bool) {
        guard k > 0 else { return (0, [], false) }
        let e = LlamaClean.draft(src: early, hist: hist, k: k)
        if !e.toks.isEmpty { return (e.at, e.toks, true) }
        let t = LlamaClean.draft(src: src, hist: hist, k: k, cursor: cursor)
        return (t.at, t.toks, false)
    }

}
