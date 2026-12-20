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
    let decoder: CoreMLDecoder
    let vocabModel: OpaquePointer, vocab: OpaquePointer
    let template: String
    let embed: Data
    let reusePrefix: Bool
    let draftK: Int
    private var cached: [llama_token] = []  // tokens whose KV the decoder states hold, in order
    /// 2 keeps a second KV (about 300 MB for the 4B at 2048 positions) for another fixed prompt, such as the other
    /// language's template, so switching back and forth reuses both. `roomForSecond` is asked before that KV is first made.
    let prefixSlots: Int
    var roomForSecond: () -> Bool = { true }
    /// Whether a second KV is held now (it costs about 300 MB for the 4B).
    var holdsSecond: Bool { other.states != nil }
    /// Frees the second KV, for example when the app is low on memory; the next switch to that prompt prefills it again
    /// (after asking `roomForSecond`). The current KV and the output do not change.
    func dropSecond() { other = (nil, [], []) }
    var useCursor = true  // off: drafts only from a suffix match, the pre-cursor behavior
    var earlyCursor = false  // M5 dual cursor, off by default: the early draft also keeps a cursor, as the transcript does
    /// Set by the caller only between two cleanups of the same recording: then the KV of the earlier prompt is kept up
    /// to the first token that differs, not only the fixed prompt. Off for any other pair of requests.
    var sameRecording = false
    /// Tokens tried as drafts before the transcript, for example an earlier cleanup of the same recording so far.
    /// Every draft is still checked token by token, so the output does not change.
    var earlyDraft: [llama_token] = []
    /// Fills the empty rows of the last prefill call with drafts, checked in that same call: 1 the answer's opening
    /// tag, 2 the tag and then the start of the transcript. 0 is off. The output does not change.
    var tailDraft = 0
    private var fixedNow: [llama_token] = []  // fixed prompt the current KV was filled for
    private var other: (states: [MLState]?, cached: [llama_token], fixed: [llama_token]) = (nil, [], [])

    init(models: URL, gguf: String, reusePrefix: Bool = false, mode: CoreMLDecoder.Load = .both, draftK: Int = 0, prefixSlots: Int = 1, verifySizes: [Int] = []) throws {
        self.prefixSlots = prefixSlots
        decoder = try CoreMLDecoder(models: models, theta: 5_000_000, mode: mode)
        decoder.verifySizes = verifySizes
        decoder.preloadVerifySizes()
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

    /// D2 (experimental, off): when prompt + maxTokens does not fit the KV, generate up to what is left instead of
    /// refusing, if at least `minOutput` positions remain. An answer cut at that limit ends with "length", which the
    /// core keeps as recognised, the same as a refusal; an answer that ends earlier is cleaned as usual.
    var fitOutputToKV = false
    static let minOutput = 64

    /// The output tokens a call may generate, or nil when it must be refused.
    static func outputBudget(prompt: Int, maxTokens: Int, capacity: Int, fit: Bool) -> Int? {
        guard prompt > 0 else { return nil }
        if prompt + maxTokens <= capacity { return maxTokens }
        return fit && capacity - prompt >= minOutput ? capacity - prompt : nil
    }

    private func run(system: String, user: String, maxTokens: Int, cancelled: () -> Bool) throws -> LlamaClean.Result {
        let toks = LlamaClean.tokenize(vocab, try LlamaClean.chat(template: template, system: system, user: user), special: true)
        let n = toks.count
        guard let maxTokens = Self.outputBudget(prompt: n, maxTokens: maxTokens, capacity: decoder.maxLen, fit: fitOutputToKV) else {
            throw LlamaClean.TooLong(promptTokens: n, maxTokens: maxTokens, capacity: decoder.maxLen)
        }
        let fixed = try LlamaClean.fixedPrompt(vocab, template, system)
        if reusePrefix && prefixSlots > 1 && fixedNow != fixed && (other.states != nil || roomForSecond()) {
            // the current KV holds another prompt: switch to the other one (a hit, or the older KV to overwrite)
            let s = decoder.exchange(other.states)
            (other, cached, fixedNow) = ((s, cached, fixedNow), other.cached, other.fixed)
        }
        fixedNow = fixed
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
        var out: [llama_token] = head, steps = 0, drafted = 0, accepted = 0, cursor = -1, eCursor = -1, fromEarly = false, earlyOK = true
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
            let (at, d, early) = Self.pick(src: src, early: earlyOK ? earlyDraft : [], hist: out, k: k,
                                           cursor: useCursor ? cursor : -1, earlyCursor: earlyCursor ? eCursor : -1)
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
            if m > 0 { if fromEarly { eCursor = at + m - 1 } else { cursor = at + m - 1 } }
            earlyOK = !fromEarly || m > 0  // an early draft rejected outright: draft from the transcript next step  // early drafts: suffix matches only, so a split falls back to the transcript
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

    /// The drafts for the next verify: from the early draft when it matches the end of `hist` (or, with an early cursor,
    /// two past it), else from the transcript. Returns the source index of the first draft, the drafts, and their source.
    static func pick(src: [llama_token], early: [llama_token], hist: [llama_token], k: Int, cursor: Int, earlyCursor: Int)
        -> (at: Int, toks: [llama_token], fromEarly: Bool) {
        guard k > 0 else { return (0, [], false) }
        let e = LlamaClean.draft(src: early, hist: hist, k: k, cursor: earlyCursor)
        if !e.toks.isEmpty { return (e.at, e.toks, true) }
        let t = LlamaClean.draft(src: src, hist: hist, k: k, cursor: cursor)
        return (t.at, t.toks, false)
    }

}
