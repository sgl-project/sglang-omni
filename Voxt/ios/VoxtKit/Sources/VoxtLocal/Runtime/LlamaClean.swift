import Foundation
import llama

// Cleanup with a GGUF text model through llama.cpp on the CPU only: weights mmapped read-only (no mlock), no GPU
// layers, no repacked weight copies (use_extra_bufts off), KV cache and all ops on the CPU. Greedy decoding.
// With reusePrefix, the KV of the fixed prompt (system part and user header) stays from the previous request, so it
// is computed once; everything after it is computed again for every request.
// With draftK > 0 (source-text speculative decoding), the user text is the draft: after each committed token the
// model checks up to draftK tokens that follow the same tokens in the user text, all in one batch, keeps the ones
// that match its own greedy choice and drops the KV after the first mismatch. The output equals plain greedy
// decoding up to batch-vs-single numerics.
final class LlamaClean {
    enum Stop: String { case eos, maxTokens }
    struct Cancelled: Error {}
    struct TooLong: Error { let promptTokens: Int, maxTokens: Int, capacity: Int }
    struct Result { let text: String; let promptTokens: Int; let reusedTokens: Int; let outTokens: Int; let prefillS: Double; let decodeS: Double
                  var steps = 0; var drafted = 0; var accepted = 0; var stop = Stop.eos; var ids: [Int32] = [] }

    let model: OpaquePointer, ctx: OpaquePointer, vocab: OpaquePointer
    let sampler: UnsafeMutablePointer<llama_sampler>
    let template: String
    let nCtx: Int
    let reusePrefix: Bool
    let draftK: Int
    private var cached: [llama_token] = []  // tokens whose KV is in the context, in order

    init(path: String, threads: Int32, nCtx: Int = 2048, reusePrefix: Bool = false, draftK: Int = 0, repack: Bool = false) throws {
        self.reusePrefix = reusePrefix; self.draftK = draftK
        llama_backend_init()
        var mp = llama_model_default_params()
        mp.n_gpu_layers = 0
        mp.load_mode = LLAMA_LOAD_MODE_MMAP
        mp.use_extra_bufts = repack  // repacked copies of the weights enable batched CPU matmul but cost memory
        guard let m = llama_model_load_from_file(path, mp) else { throw Self.fail("cannot load \(path)") }
        var cp = llama_context_default_params()
        cp.n_ctx = UInt32(nCtx); cp.n_batch = UInt32(nCtx); cp.n_ubatch = 512
        cp.n_threads = threads; cp.n_threads_batch = threads
        cp.offload_kqv = false; cp.op_offload = false
        guard let c = llama_init_from_model(m, cp) else { llama_model_free(m); throw Self.fail("cannot create context") }
        model = m; ctx = c; vocab = llama_model_get_vocab(m); self.nCtx = nCtx
        guard let t = llama_model_chat_template(m, nil) else { throw Self.fail("model has no chat template") }
        template = String(cString: t)
        sampler = llama_sampler_chain_init(llama_sampler_chain_default_params())
        llama_sampler_chain_add(sampler, llama_sampler_init_greedy())
    }

    deinit { llama_sampler_free(sampler); llama_free(ctx); llama_model_free(model) }

    static func fail(_ m: String) -> NSError { NSError(domain: "llama", code: 1, userInfo: [NSLocalizedDescriptionKey: m]) }

    /// `cancelled` is polled before every decode call; when it returns true the request throws `Cancelled` and gives
    /// no text. Any thrown request leaves no reusable cache: the next one starts from an empty KV.
    func clean(system: String, user: String, maxTokens: Int = 512, cancelled: () -> Bool = { false }) throws -> Result {
        do {
            let r = try run(system: system, user: user, maxTokens: maxTokens, cancelled: cancelled)
            if cancelled() { throw LlamaClean.Cancelled() }  // cancelled during the last model call: no text
            return r
        } catch {
            cached = []; llama_memory_clear(llama_get_memory(ctx), true); throw error
        }
    }

    private func run(system: String, user: String, maxTokens: Int, cancelled: () -> Bool) throws -> Result {
        var toks = Self.tokenize(vocab, try Self.chat(template: template, system: system, user: user), special: true)
        let n = toks.count
        guard n > 0, n + maxTokens <= nCtx else { throw TooLong(promptTokens: n, maxTokens: maxTokens, capacity: nCtx) }
        let p = reusePrefix ? Self.reusable(cached: cached, toks: toks, fixed: try Self.fixedPrompt(vocab, template, system)) : 0
        let mem = llama_get_memory(ctx)
        if p == 0 { llama_memory_clear(mem, true) } else { guard llama_memory_seq_rm(mem, 0, Int32(p), -1) else { throw Self.fail("cannot trim KV") } }
        var rest = Array(toks[p...])
        cached = Array(toks[..<p])
        if cancelled() { throw Cancelled() }
        let t0 = Date()
        guard llama_decode(ctx, llama_batch_get_one(&rest, Int32(rest.count))) == 0 else { throw Self.fail("prefill failed") }
        cached = toks  // the KV now holds the whole prompt
        let t1 = Date()
        if draftK > 0 { return try speculate(user: user, maxTokens: maxTokens, n: n, p: p, t0: t0, t1: t1, cancelled: cancelled) }
        var out = [UInt8](), count = 0, ids: [Int32] = []
        var next = llama_sampler_sample(sampler, ctx, -1)
        while !llama_vocab_is_eog(vocab, next) && count < maxTokens {
            out += Self.piece(vocab, next)
            ids.append(next)
            count += 1
            var one = [next]
            if cancelled() { throw Cancelled() }
            guard llama_decode(ctx, llama_batch_get_one(&one, 1)) == 0 else { throw Self.fail("decode failed at \(count)") }
            cached.append(next)
            next = llama_sampler_sample(sampler, ctx, -1)
        }
        var r = Result(text: String(decoding: out, as: UTF8.self), promptTokens: n, reusedTokens: p, outTokens: count,
                       prefillS: t1.timeIntervalSince(t0), decodeS: Date().timeIntervalSince(t1))
        r.stop = llama_vocab_is_eog(vocab, next) ? .eos : .maxTokens
        r.ids = ids
        return r
    }

    /// Tokens of the chat prompt that do not depend on the user text: the system part and the user header.
    static func fixedPrompt(_ vocab: OpaquePointer, _ template: String, _ system: String) throws -> [llama_token] {
        tokenize(vocab, try chat(template: template, system: system, user: ""), special: true)
    }

    /// How many leading tokens of `toks` can keep their KV from the previous request: only the fixed prompt is shared
    /// across requests, and at least one prompt token is always computed, for its logits.
    static func reusable(cached: [llama_token], toks: [llama_token], fixed: [llama_token]) -> Int {
        let limit = min(cached.count, toks.count - 1, fixed.count)
        var p = 0
        while p < limit && cached[p] == toks[p] && fixed[p] == toks[p] { p += 1 }
        return p
    }

    static func piece(_ vocab: OpaquePointer, _ t: llama_token) -> [UInt8] {
        var buf = [CChar](repeating: 0, count: 256)
        let k = llama_token_to_piece(vocab, t, &buf, 256, 0, false)
        return buf[..<max(0, Int(k))].map { UInt8(bitPattern: $0) }
    }

    private func argmax(_ i: Int32) -> llama_token {
        let l = llama_get_logits_ith(ctx, i)!, nv = Int(llama_vocab_n_tokens(vocab))
        var best = 0
        for j in 1..<nv where l[j] > l[best] { best = j }
        return llama_token(best)
    }

    /// Up to k source tokens after the latest place in `src` whose tokens match the end of `hist` (longest match, at most 4).
    /// With no match, drafts from two past `cursor`, the source index of the last draft token the model accepted: the
    /// model most often swapped one source token for its own. Returns the source index of the first draft and the drafts.
    static func draft(src: [llama_token], hist: [llama_token], k: Int, cursor: Int = -1) -> (at: Int, toks: [llama_token]) {
        var bestLen = 0, bestEnd = -1
        for e in 0..<src.count {  // src[...e] ends like hist
            var m = 0
            while m < 4 && m <= e && m < hist.count && src[e - m] == hist[hist.count - 1 - m] { m += 1 }
            if m > 0 && m >= bestLen { bestLen = m; bestEnd = e }
        }
        let at = bestEnd >= 0 ? bestEnd + 1 : cursor >= 0 ? cursor + 2 : src.count
        return (at, at < src.count ? Array(src[at..<min(src.count, at + k)]) : [])
    }

    private func speculate(user: String, maxTokens: Int, n: Int, p: Int, t0: Date, t1: Date, cancelled: () -> Bool) throws -> Result {
        let src = Self.tokenize(vocab, user, special: false)
        var batch = llama_batch_init(Int32(draftK + 1), 0, 1)
        defer { llama_batch_free(batch) }
        let mem = llama_get_memory(ctx)
        var gen: [llama_token] = [], steps = 0, drafted = 0, accepted = 0, cursor = -1
        var next = argmax(-1)
        while !llama_vocab_is_eog(vocab, next) && gen.count < maxTokens {
            gen.append(next)
            let (at, d) = gen.count < maxTokens ? Self.draft(src: src, hist: gen, k: min(draftK, maxTokens - gen.count), cursor: cursor) : (0, [])
            let row = [next] + d, pos = cached.count
            batch.n_tokens = Int32(row.count)
            for (i, t) in row.enumerated() {
                batch.token[i] = t; batch.pos[i] = llama_pos(pos + i); batch.n_seq_id[i] = 1
                batch.seq_id[i]![0] = 0; batch.logits[i] = 1
            }
            if cancelled() { throw Cancelled() }
            guard llama_decode(ctx, batch) == 0 else { throw Self.fail("decode failed at \(gen.count)") }
            steps += 1; drafted += d.count
            var m = 0  // accepted draft tokens: row[m + 1] is the model's greedy choice after row[...m]
            next = argmax(0)
            while m < d.count && next == d[m] && !llama_vocab_is_eog(vocab, next) { m += 1; next = argmax(Int32(m)) }
            accepted += m
            if m > 0 { cursor = at + m - 1 }
            gen += d[..<m]
            cached += row[...m]
            if m < d.count { guard llama_memory_seq_rm(mem, 0, Int32(cached.count), -1) else { throw Self.fail("cannot trim KV") } }
        }
        var r = Result(text: String(decoding: gen.flatMap { Self.piece(vocab, $0) }, as: UTF8.self), promptTokens: n, reusedTokens: p,
                       outTokens: gen.count, prefillS: t1.timeIntervalSince(t0), decodeS: Date().timeIntervalSince(t1))
        r.steps = steps; r.drafted = drafted; r.accepted = accepted; r.ids = gen
        r.stop = llama_vocab_is_eog(vocab, next) ? .eos : .maxTokens
        return r
    }

    static func tokenize(_ vocab: OpaquePointer, _ text: String, special: Bool) -> [llama_token] {
        var toks = [llama_token](repeating: 0, count: text.utf8.count + 16)
        let n = llama_tokenize(vocab, text, Int32(text.utf8.count), &toks, Int32(toks.count), false, special)
        return Array(toks[..<max(0, Int(n))])
    }

    static func chat(template: String, system: String, user: String) throws -> String {
        let strings: [UnsafeMutablePointer<CChar>] = ["system", system, "user", user].map { strdup($0)! }
        defer { strings.forEach { free($0) } }
        let roles = [strings[0], strings[2]], texts = [strings[1], strings[3]]
        let msgs = (0..<2).map { llama_chat_message(role: roles[$0], content: texts[$0]) }
        var buf = [CChar](repeating: 0, count: 65536)
        let n = llama_chat_apply_template(template, msgs, 2, true, &buf, Int32(buf.count))
        guard n > 0, Int(n) < buf.count else { throw Self.fail("chat template failed (\(n))") }
        return String(decoding: buf[..<Int(n)].map { UInt8(bitPattern: $0) }, as: UTF8.self)
    }
}

/// The two cleanup backends (llama.cpp on the CPU, Core ML on CPU+ANE) behind one call, so callers and tests treat them alike.
protocol Cleaner: AnyObject {
    var capacity: Int { get }  // prompt plus output tokens that fit
    func clean(system: String, user: String, maxTokens: Int, cancelled: () -> Bool) throws -> LlamaClean.Result
}
extension LlamaClean: Cleaner { var capacity: Int { nCtx } }
extension CoreMLClean: Cleaner { var capacity: Int { decoder.maxLen } }
