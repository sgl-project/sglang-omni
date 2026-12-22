import Foundation
import llama

// The llama.cpp helpers the Core ML clean-up uses: the tokenizer and chat template of the 4B's GGUF (loaded vocab-only by
// CoreMLClean), prompt-prefix reuse, source-text drafts, and the clean-up's result and error types.
enum LlamaClean {
    enum Stop: String { case eos, maxTokens }
    struct Cancelled: Error {}
    struct TooLong: Error { let promptTokens: Int, maxTokens: Int, capacity: Int }
    struct Result { let text: String; let promptTokens: Int; let reusedTokens: Int; let outTokens: Int; let prefillS: Double; let decodeS: Double
                  var steps = 0; var drafted = 0; var accepted = 0; var stop = Stop.eos; var ids: [Int32] = [] }

    static func fail(_ m: String) -> NSError { NSError(domain: "llama", code: 1, userInfo: [NSLocalizedDescriptionKey: m]) }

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
