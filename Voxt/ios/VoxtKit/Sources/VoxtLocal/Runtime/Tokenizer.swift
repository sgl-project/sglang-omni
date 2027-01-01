import Foundation

// The clean-up models' tokenizer: Qwen2's byte-level BPE, read from the vocabulary of the model's GGUF.
final class Tokenizer {
    private let file: Data
    private var texts: [Range<Int>] = []  // each token's text in `file`, in the byte-to-character form of GPT-2
    private var types: [Int32] = []
    private var merges: [UInt64: UInt64] = [:]  // a pair of token ids -> the merge's rank and the token it makes
    private var bytes = [Int32](repeating: 0, count: 256)  // each single byte's token
    private var special: [(text: [UInt8], id: Int32)] = []  // longest first
    private var ends: Set<Int32> = []
    private var marks = false  // Qwen3.5: a combining mark belongs to the word
    var count: Int { texts.count }

    private static let normal: Int32 = 1, control: Int32 = 3, userDefined: Int32 = 4

    init(gguf path: String) throws {
        file = try Data(contentsOf: URL(fileURLWithPath: path), options: .alwaysMapped)
        var pairs: [Range<Int>] = []
        try file.withUnsafeBytes { raw in
            var r = Reader(raw: raw)
            guard raw.starts(with: Array("GGUF".utf8)) else { throw LlamaClean.fail("not a GGUF file") }
            r.at = 4
            guard try r.int(UInt32.self) == 3 else { throw LlamaClean.fail("not GGUF version 3") }
            _ = try r.int(UInt64.self)  // tensors
            var pre = ""
            for _ in 0..<(try r.int(UInt64.self)) {
                let key = r.string(try r.text()), type = try r.int(UInt32.self)
                switch key {
                case "tokenizer.ggml.pre" where type == 8: pre = r.string(try r.text())
                case "tokenizer.ggml.tokens": texts = try r.array(type, of: 8) { try $0.text() }
                case "tokenizer.ggml.merges": pairs = try r.array(type, of: 8) { try $0.text() }
                case "tokenizer.ggml.token_type": types = try r.array(type, of: 5) { try $0.int(Int32.self) }
                default: try r.skip(type)
                }
            }
            marks = pre == "qwen35"
            guard pre == "qwen2" || marks, !texts.isEmpty, types.count == texts.count else { throw LlamaClean.fail("no Qwen2 vocabulary in the GGUF") }

            // FNV-1a of a token's text: the hash of two texts in a row continues the first one's.
            func hash(_ r: Range<Int>, _ from: UInt64 = 0xcbf2_9ce4_8422_2325) -> UInt64 {
                raw[r].reduce(from) { ($0 ^ UInt64($1)) &* 0x100_0000_01b3 }
            }
            var ids: [UInt64: Int32] = [:]
            ids.reserveCapacity(texts.count)
            for (i, t) in texts.enumerated() {
                guard ids.updateValue(Int32(i), forKey: hash(t)) == nil else { throw LlamaClean.fail("two tokens with one text or hash") }
            }
            for b in 0..<256 {
                let text = Array(String(Self.characters[b]).utf8)
                guard let id = ids[text.reduce(0xcbf2_9ce4_8422_2325) { ($0 ^ UInt64($1)) &* 0x100_0000_01b3 }] else { throw LlamaClean.fail("no token for byte \(b)") }
                bytes[b] = id
            }
            merges.reserveCapacity(pairs.count)
            for (rank, p) in pairs.enumerated() {
                guard let gap = raw[p].firstIndex(of: 32), let a = ids[hash(p.lowerBound..<gap)], let b = ids[hash(gap + 1..<p.upperBound)],
                      let both = ids[hash(gap + 1..<p.upperBound, hash(p.lowerBound..<gap))] else { throw LlamaClean.fail("merge \(rank) names no token") }
                merges[Self.pair(a, b)] = UInt64(rank) << 32 | UInt64(both)
            }
            for (i, t) in texts.enumerated() where types[i] == Self.control || types[i] == Self.userDefined {
                special.append((Array(raw[t]), Int32(i)))
                if ["<|im_end|>", "<|endoftext|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>"].contains(r.string(t)) { ends.insert(Int32(i)) }
            }
            special.sort { $0.text.count > $1.text.count }
        }
    }

    /// Whether the model ends its answer with `id`.
    func isEnd(_ id: Int32) -> Bool { ends.contains(id) }

    /// The tokens of `text`. With `special`, control tokens written out in the text (`<|im_end|>`) become those tokens.
    func encode(_ text: String, special parse: Bool) -> [Int32] {
        var out: [Int32] = []
        split(Array(text.utf8)[...], special[...].filter { parse || types[Int($0.id)] == Self.userDefined }[...], &out)
        return out
    }

    /// The bytes `id` stands for: none for a control token.
    func piece(_ id: Int32) -> [UInt8] {
        guard texts.indices.contains(Int(id)) else { return [] }
        let text = file[texts[Int(id)]]
        switch types[Int(id)] {
        case Self.userDefined: return Array(text)
        case Self.normal: return String(decoding: text, as: UTF8.self).unicodeScalars.compactMap { Self.values[$0] }
        default: return []
        }
    }

    private func split(_ text: ArraySlice<UInt8>, _ specials: ArraySlice<(text: [UInt8], id: Int32)>, _ out: inout [Int32]) {
        guard !text.isEmpty else { return }
        guard let s = specials.first else {
            for word in Self.words(String(decoding: text, as: UTF8.self), marks: marks) { merge(word, &out) }
            return
        }
        var from = text.startIndex, at = from
        while at + s.text.count <= text.endIndex {
            if text[at] == s.text[0], text[at..<at + s.text.count].elementsEqual(s.text) {
                split(text[from..<at], specials.dropFirst(), &out)
                out.append(s.id)
                at += s.text.count; from = at
            } else { at += 1 }
        }
        split(text[from...], specials.dropFirst(), &out)
    }

    /// Joins the pair with the lowest rank, the leftmost first, until no pair has a merge.
    private func merge(_ word: String, _ out: inout [Int32]) {
        var ids = word.utf8.map { bytes[Int($0)] }
        var next = zip(ids, ids.dropFirst()).map { merges[Self.pair($0, $1)] ?? .max }  // each id's merge with the one after it
        while let best = next.indices.min(by: { next[$0] < next[$1] }), next[best] != .max {
            ids[best] = Int32(truncatingIfNeeded: next[best])
            ids.remove(at: best + 1); next.remove(at: best)
            if best < next.count { next[best] = merges[Self.pair(ids[best], ids[best + 1])] ?? .max }
            if best > 0 { next[best - 1] = merges[Self.pair(ids[best - 1], ids[best])] ?? .max }
        }
        out += ids
    }

    /// Qwen2's word split:
    /// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    /// Qwen3.5 has [\p{L}\p{M}]+ for \p{L}+ and no marks in the class of the others; a mark alone still starts a word.
    static func words(_ text: String, marks: Bool = false) -> [String] {
        enum Kind { case letter, number, newline, space, other }
        let s = Array(text.unicodeScalars)
        let kinds = s.map { c -> Kind in
            if c == "\r" || c == "\n" { return .newline }
            if c.properties.isWhitespace { return .space }
            switch c.properties.generalCategory {
            case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter, .otherLetter: return .letter
            case .nonspacingMark, .spacingMark, .enclosingMark: return marks ? .letter : .other
            case .decimalNumber, .letterNumber, .otherNumber: return .number
            default: return .other
            }
        }
        func run(_ from: Int, _ ok: (Kind) -> Bool) -> Int { kinds[from...].firstIndex { !ok($0) } ?? s.count }
        var out: [String] = [], i = 0
        while i < s.count {
            var end = i + 1
            let after = end < s.count ? kinds[end] : nil
            let short = s[i] == "'" ? ["s", "t", "re", "ve", "m", "ll", "d"].first { w in
                String(String.UnicodeScalarView(s[end..<min(s.count, end + w.count)])).lowercased() == w } : nil
            if let short { end += short.count }
            else if kinds[i] == .letter || (after == .letter && kinds[i] != .newline && kinds[i] != .number) { end = run(end) { $0 == .letter } }
            else if kinds[i] == .number {}
            else if kinds[i] == .other || (s[i] == " " && after == .other) { end = run(run(end) { $0 == .other }) { $0 == .newline } }
            else {
                end = run(i) { $0 == .space || $0 == .newline }
                if let last = kinds[i..<end].lastIndex(of: .newline) { end = last + 1 }
                else if end < s.count, end - i > 1 { end -= 1 }  // the last space goes with the next word
            }
            out.append(String(String.UnicodeScalarView(s[i..<end])))
            i = end
        }
        return out
    }

    private static func pair(_ a: Int32, _ b: Int32) -> UInt64 { UInt64(UInt32(bitPattern: a)) << 32 | UInt64(UInt32(bitPattern: b)) }

    /// GPT-2's printable character for each byte: itself, or one from U+0100 on.
    private static let characters: [Unicode.Scalar] = {
        var extra: UInt32 = 0
        return (0..<256).map { b in
            if (33...126).contains(b) || (161...172).contains(b) || (174...255).contains(b) { return Unicode.Scalar(UInt8(b)) }
            defer { extra += 1 }
            return Unicode.Scalar(256 + extra)!
        }
    }()
    private static let values = Dictionary(uniqueKeysWithValues: characters.enumerated().map { ($1, UInt8($0)) })

    /// Reads GGUF's little-endian metadata; anything past the end throws.
    private struct Reader {
        let raw: UnsafeRawBufferPointer
        var at = 0

        mutating func take(_ n: UInt64) throws -> Range<Int> {
            guard n <= UInt64(raw.count - at) else { throw LlamaClean.fail("the GGUF is cut short") }
            defer { at += Int(n) }
            return at..<at + Int(n)
        }
        mutating func int<T: FixedWidthInteger>(_: T.Type) throws -> T {
            raw.loadUnaligned(fromByteOffset: try take(UInt64(MemoryLayout<T>.size)).lowerBound, as: T.self)
        }
        mutating func text() throws -> Range<Int> { try take(try int(UInt64.self)) }
        func string(_ r: Range<Int>) -> String { String(decoding: raw[r], as: UTF8.self) }
        mutating func array<T>(_ type: UInt32, of want: UInt32, _ item: (inout Reader) throws -> T) throws -> [T] {
            guard type == 9, try int(UInt32.self) == want else { throw LlamaClean.fail("a GGUF list has the wrong type") }
            return try (0..<(try int(UInt64.self))).map { _ in try item(&self) }
        }
        mutating func skip(_ type: UInt32) throws {
            switch type {
            case 0, 1, 7: _ = try take(1)
            case 2, 3: _ = try take(2)
            case 4, 5, 6: _ = try take(4)
            case 10, 11, 12: _ = try take(8)
            case 8: _ = try text()
            case 9:
                let item = try int(UInt32.self)
                guard item != 9 else { throw LlamaClean.fail("a GGUF list of lists") }
                for _ in 0..<(try int(UInt64.self)) { try skip(item) }
            default: throw LlamaClean.fail("unknown GGUF type \(type)")
            }
        }
    }
}
