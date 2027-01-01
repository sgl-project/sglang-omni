import Foundation

// The helpers the Core ML clean-up uses: the chat prompt, prompt-prefix reuse, source-text drafts, and the clean-up's
// result and error types.
enum LlamaClean {
    enum Stop: String { case eos, maxTokens }
    struct Cancelled: Error {}
    struct TooLong: Error { let promptTokens: Int, maxTokens: Int, capacity: Int }
    struct Result { let text: String; let promptTokens: Int; let reusedTokens: Int; let outTokens: Int; let prefillS: Double; let decodeS: Double
                  var steps = 0; var drafted = 0; var accepted = 0; var stop = Stop.eos; var ids: [Int32] = [] }

    static func fail(_ m: String) -> NSError { NSError(domain: "clean-up", code: 1, userInfo: [NSLocalizedDescriptionKey: m]) }

    /// Tokens of the chat prompt that do not depend on the user text: the system part and the user header.
    static func fixedPrompt(_ tokenizer: Tokenizer, _ system: String) -> [Int32] {
        tokenizer.encode(chat(system: system, user: ""), special: true)
    }

    /// How many leading tokens of `toks` can keep their KV from the previous request: only the fixed prompt is shared
    /// across requests, and at least one prompt token is always computed, for its logits.
    static func reusable(cached: [Int32], toks: [Int32], fixed: [Int32]) -> Int {
        let limit = min(cached.count, toks.count - 1, fixed.count)
        var p = 0
        while p < limit && cached[p] == toks[p] && fixed[p] == toks[p] { p += 1 }
        return p
    }

    /// Up to k source tokens after the place in `src` whose tokens match the end of `hist` (longest match, at most 4; of
    /// equal ones the first past `cursor`, else the latest).
    /// With no match, drafts from two past `cursor`, the source index of the last draft token the model accepted: the
    /// model most often swapped one source token for its own. Returns the source index of the first draft and the drafts.
    static func draft(src: [Int32], hist: [Int32], k: Int, cursor: Int = -1) -> (at: Int, toks: [Int32]) {
        var bestLen = 0, bestEnd = -1
        for e in 0..<src.count {  // src[...e] ends like hist
            var m = 0
            while m < 4 && m <= e && m < hist.count && src[e - m] == hist[hist.count - 1 - m] { m += 1 }
            if m > 0 && (m > bestLen || m == bestLen && (cursor < 0 || bestEnd <= cursor)) { bestLen = m; bestEnd = e }
        }
        let at = bestEnd >= 0 ? bestEnd + 1 : cursor >= 0 ? cursor + 2 : src.count
        return (at, at < src.count ? Array(src[at..<min(src.count, at + k)]) : [])
    }

    /// Qwen3-Instruct's chat template for a system and a user message, ready for the answer.
    static func chat(system: String, user: String) -> String {
        "<|im_start|>system\n\(system)<|im_end|>\n<|im_start|>user\n\(user)<|im_end|>\n<|im_start|>assistant\n"
    }
}
