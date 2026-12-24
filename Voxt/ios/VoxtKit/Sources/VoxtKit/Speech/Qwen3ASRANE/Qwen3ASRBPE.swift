import Foundation

/// Clean-room GPT-2 byte-level BPE tokenizer for Qwen3-ASR (`vocab.json` + `merges.txt`),
/// supporting both encoding (for `SpeechContext`, `Dictionary` terms, and forced `Main language`
/// prefixes) and decoding (stripping Qwen3-ASR's `language <Name><asr_text>` header).
public final class Qwen3ASRBPE: Sendable {
    public static let imStartID = 151_644
    public static let imEndID = 151_645
    public static let endOfTextID = 151_643
    public static let audioStartID = 151_669
    public static let audioEndID = 151_670
    public static let asrTextID = 151_704
    public static let asrTextTag = "<asr_text>"

    public static let eosTokenIDs: Set<Int> = [endOfTextID, imEndID]

    private let tokenToID: [String: Int]
    private let idToBytes: [[UInt8]]
    private let mergeRanks: [String: Int]
    private let byteToUnicode: [Character]
    private let unicodeToByte: [Character: UInt8]

    /// Builds the standard GPT-2 bijective byte ↔ printable Unicode mapping.
    private static func makeByteMaps() -> ([Character], [Character: UInt8]) {
        var bs: [UInt8] = []
        bs.append(contentsOf: 33...126)
        bs.append(contentsOf: 161...172)
        bs.append(contentsOf: 174...255)
        var cs: [UInt32] = bs.map(UInt32.init)
        var n: UInt32 = 0
        for b in 0...255 {
            let byte = UInt8(b)
            if !bs.contains(byte) {
                bs.append(byte)
                cs.append(256 + n)
                n += 1
            }
        }
        var b2u = [Character](repeating: " ", count: 256)
        var u2b: [Character: UInt8] = [:]
        u2b.reserveCapacity(256)
        for (byte, scalarVal) in zip(bs, cs) {
            let ch = Character(UnicodeScalar(scalarVal)!)
            b2u[Int(byte)] = ch
            u2b[ch] = byte
        }
        return (b2u, u2b)
    }

    public init(vocabURL: URL, mergesURL: URL) throws {
        let (b2u, u2b) = Self.makeByteMaps()
        self.byteToUnicode = b2u
        self.unicodeToByte = u2b

        let vocabData = try Data(contentsOf: vocabURL)
        guard let rawVocab = try JSONSerialization.jsonObject(with: vocabData) as? [String: Int] else {
            throw SpeechError.unavailable("Invalid vocab.json format.")
        }
        self.tokenToID = rawVocab

        let maxID = max(rawVocab.values.max() ?? 0, 151_935)
        var table = [[UInt8]](repeating: [], count: maxID + 1)
        for (token, id) in rawVocab where id >= 0 && id <= maxID {
            var bytes: [UInt8] = []
            bytes.reserveCapacity(token.count)
            var allMapped = true
            for ch in token {
                if let b = u2b[ch] {
                    bytes.append(b)
                } else {
                    allMapped = false
                    break
                }
            }
            if allMapped {
                table[id] = bytes
            } else {
                table[id] = Array(token.utf8)
            }
        }
        if Self.asrTextID < table.count && table[Self.asrTextID].isEmpty {
            table[Self.asrTextID] = Array(Self.asrTextTag.utf8)
        }
        self.idToBytes = table

        var ranks: [String: Int] = [:]
        if let mergesText = try? String(contentsOf: mergesURL, encoding: .utf8) {
            var rank = 0
            mergesText.enumerateLines { line, _ in
                if line.isEmpty || line.hasPrefix("#") { return }
                ranks[line] = rank
                rank += 1
            }
        }
        self.mergeRanks = ranks
    }

    private init(syntheticByteLevel: Bool) {
        let (b2u, u2b) = Self.makeByteMaps()
        self.byteToUnicode = b2u
        self.unicodeToByte = u2b
        var map: [String: Int] = [:]
        var table = [[UInt8]](repeating: [], count: 256)
        for b in 0..<256 {
            let ch = String(b2u[b])
            map[ch] = b
            table[b] = [UInt8(b)]
        }
        self.tokenToID = map
        self.idToBytes = table
        self.mergeRanks = [:]
    }

    public static func byteLevelOnlyForTesting() -> Qwen3ASRBPE {
        Qwen3ASRBPE(syntheticByteLevel: true)
    }

    /// Encodes plain UTF-8 text into Qwen3 BPE token IDs (does not emit special tokens).
    public func encode(_ text: String) -> [Int] {
        guard !text.isEmpty else { return [] }
        // Split into coarse whitespace/word runs to keep BPE O(n) on short prompts.
        var chunks: [String] = []
        var current = ""
        for ch in text {
            if ch.isWhitespace && !current.isEmpty {
                chunks.append(current)
                current = String(ch)
            } else if !ch.isWhitespace && current.first?.isWhitespace == true {
                chunks.append(current)
                current = String(ch)
            } else {
                current.append(ch)
            }
        }
        if !current.isEmpty {
            chunks.append(current)
        }

        var ids: [Int] = []
        ids.reserveCapacity(text.utf8.count)
        for chunk in chunks {
            let mapped = chunk.utf8.map { String(byteToUnicode[Int($0)]) }
            let merged = applyBPE(mapped)
            for piece in merged {
                if let id = tokenToID[piece] {
                    ids.append(id)
                } else {
                    for b in piece.utf8 {
                        let fallbackKey = String(byteToUnicode[Int(b)])
                        if let fid = tokenToID[fallbackKey] {
                            ids.append(fid)
                        }
                    }
                }
            }
        }
        return ids
    }

    private func applyBPE(_ symbols: [String]) -> [String] {
        guard symbols.count > 1, !mergeRanks.isEmpty else { return symbols }
        var word = symbols
        while word.count > 1 {
            var bestRank = Int.max
            var bestIndex = -1
            for i in 0..<(word.count - 1) {
                let pair = word[i] + " " + word[i + 1]
                if let rank = mergeRanks[pair], rank < bestRank {
                    bestRank = rank
                    bestIndex = i
                }
            }
            guard bestIndex >= 0 else { break }
            let first = word[bestIndex]
            let second = word[bestIndex + 1]
            let combined = first + second
            var next: [String] = []
            next.reserveCapacity(word.count)
            var i = 0
            while i < word.count {
                if i + 1 < word.count && word[i] == first && word[i + 1] == second {
                    next.append(combined)
                    i += 2
                } else {
                    next.append(word[i])
                    i += 1
                }
            }
            word = next
        }
        return word
    }

    /// Decodes a sequence of generated token IDs into UTF-8 text (skipping special control tokens).
    public func decode(_ tokenIDs: [Int]) -> String {
        var bytes: [UInt8] = []
        bytes.reserveCapacity(tokenIDs.count * 3)
        for id in tokenIDs {
            if id == Self.imStartID || id == Self.imEndID || id == Self.endOfTextID { continue }
            guard id >= 0 && id < idToBytes.count else { continue }
            bytes.append(contentsOf: idToBytes[id])
        }
        return String(decoding: bytes, as: UTF8.self)
    }

    /// Strips Qwen3-ASR's `language <Name><asr_text>` prefix when present.
    public static func parseASRResponse(_ raw: String) -> (language: String?, text: String) {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let range = trimmed.range(of: asrTextTag) else {
            return (nil, trimmed)
        }
        let header = trimmed[..<range.lowerBound].trimmingCharacters(in: .whitespacesAndNewlines)
        let body = trimmed[range.upperBound...].trimmingCharacters(in: .whitespacesAndNewlines)
        var lang: String?
        if header.lowercased().hasPrefix("language ") {
            let candidate = header.dropFirst("language ".count).trimmingCharacters(in: .whitespacesAndNewlines)
            if !candidate.isEmpty && candidate.lowercased() != "none" {
                lang = candidate
            }
        }
        return (lang, body)
    }

    /// Maps a BCP-47 language code to Qwen3-ASR's supported language name (from `config.json`).
    public static func qwenLanguageName(for bcp47: String?) -> String? {
        guard let raw = bcp47?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty else {
            return nil
        }
        let lower = raw.lowercased()
        if lower == "yue" || lower.hasPrefix("yue-") || lower == "zh-yue" { return "Cantonese" }
        if lower == "zh" || lower.hasPrefix("zh-") { return "Chinese" }
        if lower == "en" || lower.hasPrefix("en-") { return "English" }
        if lower == "ja" || lower.hasPrefix("ja-") { return "Japanese" }
        if lower == "ko" || lower.hasPrefix("ko-") { return "Korean" }
        if lower == "fr" || lower.hasPrefix("fr-") { return "French" }
        if lower == "de" || lower.hasPrefix("de-") { return "German" }
        if lower == "es" || lower.hasPrefix("es-") { return "Spanish" }
        if lower == "pt" || lower.hasPrefix("pt-") { return "Portuguese" }
        if lower == "ru" || lower.hasPrefix("ru-") { return "Russian" }
        if lower == "it" || lower.hasPrefix("it-") { return "Italian" }
        if lower == "ar" || lower.hasPrefix("ar-") { return "Arabic" }
        if lower == "hi" || lower.hasPrefix("hi-") { return "Hindi" }
        if lower == "th" || lower.hasPrefix("th-") { return "Thai" }
        if lower == "vi" || lower.hasPrefix("vi-") { return "Vietnamese" }
        if lower == "id" || lower.hasPrefix("id-") { return "Indonesian" }
        if lower == "tr" || lower.hasPrefix("tr-") { return "Turkish" }
        if lower == "ms" || lower.hasPrefix("ms-") { return "Malay" }
        if lower == "nl" || lower.hasPrefix("nl-") { return "Dutch" }
        if lower == "sv" || lower.hasPrefix("sv-") { return "Swedish" }
        if lower == "da" || lower.hasPrefix("da-") { return "Danish" }
        if lower == "fi" || lower.hasPrefix("fi-") { return "Finnish" }
        if lower == "pl" || lower.hasPrefix("pl-") { return "Polish" }
        if lower == "cs" || lower.hasPrefix("cs-") { return "Czech" }
        if lower == "fil" || lower == "tl" { return "Filipino" }
        if lower == "fa" || lower.hasPrefix("fa-") { return "Persian" }
        if lower == "el" || lower.hasPrefix("el-") { return "Greek" }
        if lower == "ro" || lower.hasPrefix("ro-") { return "Romanian" }
        if lower == "hu" || lower.hasPrefix("hu-") { return "Hungarian" }
        if lower == "mk" || lower.hasPrefix("mk-") { return "Macedonian" }
        return nil
    }
}
