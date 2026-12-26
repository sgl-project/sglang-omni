import Foundation

/// Controls automatic half-width spaces between Han characters and adjacent
/// ASCII letters/digits (mirrors Go `textfmt.ChineseSpacingMode`).
public enum ChineseSpacingMode: String, Codable, CaseIterable, Equatable, Sendable {
    case off = "off"
    case latin = "latin"
    case latinAndDigits = "latin_and_digits"

    public init(from decoder: Decoder) throws {
        let raw = try decoder.singleValueContainer().decode(String.self)
        self = Self.parse(raw) ?? .latin
    }

    public static func parse(_ raw: String) -> ChineseSpacingMode? {
        switch raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "off": return .off
        case "latin": return .latin
        case "latin_and_digits": return .latinAndDigits
        default: return nil
        }
    }
}

/// Deterministic, Unicode-driven Transcribe formatting mirrored 1:1 with Go
/// `Voxt/internal/textfmt/format.go`, so the zero-Go iOS keyboard extension and
/// `SlidingWindowPolisher` produce byte-identical output to the shared Go core.
public enum TranscribeTextFormatter {
    // Matches Go `protectedSpanRE` in order:
    // fenced code, inline code, markdown image/link, URLs, emails, file paths, LaTeX.
    private static let protectedSpanRegex: NSRegularExpression? = {
        let pattern =
            "(?:" +
            "```[\\s\\S]*?```" +
            "|`[^`\\n]+`" +
            "|!?\\[[^\\]]*\\]\\([^)\\s]+\\)" +
            "|https?://[^\\s\\p{Han}，。！？；：（）【】「」《》]+" +
            "|[A-Za-z0-9._%+\\-]+@[A-Za-z0-9.\\-]+\\.[A-Za-z]{2,}" +
            "|(?:[A-Za-z0-9_.\\-]+/)+[A-Za-z0-9_.\\-]+" +
            "|\\\\\\([^\\n]+?\\\\\\)" +
            "|\\\\\\[[^\\n]+?\\\\\\]" +
            ")"
        return try? NSRegularExpression(pattern: pattern, options: [])
    }()

    // Matches ICU Unicode Script=Han (same category as Go's unicode.Han).
    private static let hanRegex: NSRegularExpression? = try? NSRegularExpression(pattern: "\\p{Han}", options: [])

    public static func format(
        _ text: String,
        omitTrailingPeriod: Bool,
        chineseSpacing: ChineseSpacingMode
    ) -> String {
        guard !text.isEmpty else { return text }
        let spaced = applyChineseSpacing(text, mode: chineseSpacing)
        return applyOmitTrailingPeriod(spaced, omit: omitTrailingPeriod)
    }

    private static func isHan(_ scalar: Unicode.Scalar) -> Bool {
        let v = scalar.value
        // Fast path for common CJK Unified Ideographs & Extension A.
        if (0x4E00...0x9FFF).contains(v) || (0x3400...0x4DBF).contains(v) {
            return true
        }
        // Fast reject for ASCII and common non-Han BMP scripts.
        if v < 0x2E80 {
            return false
        }
        guard let hanRegex else {
            return (0xF900...0xFAFF).contains(v)
                || (0x20000...0x2FFFF).contains(v)
                || (0x30000...0x323AF).contains(v)
        }
        let s = String(scalar)
        let nsRange = NSRange(s.startIndex..<s.endIndex, in: s)
        return hanRegex.firstMatch(in: s, options: [], range: nsRange) != nil
    }

    private static func hasKana(_ s: String) -> Bool {
        for scalar in s.unicodeScalars {
            let v = scalar.value
            if (0x3040...0x309F).contains(v) // Hiragana
                || (0x30A0...0x30FF).contains(v) // Katakana
                || (0x31F0...0x31FF).contains(v) // Katakana Phonetic Extensions
                || (0xFF66...0xFF9D).contains(v) // Halfwidth Katakana
            {
                return true
            }
        }
        return false
    }

    private static func isASCIILetter(_ s: Unicode.Scalar) -> Bool {
        let v = s.value
        return (0x41...0x5A).contains(v) || (0x61...0x7A).contains(v)
    }

    private static func isASCIIDigit(_ s: Unicode.Scalar) -> Bool {
        let v = s.value
        return (0x30...0x39).contains(v)
    }

    private static func isCurrency(_ s: Unicode.Scalar) -> Bool {
        switch s.value {
        case 0x0024, 0x00A5, 0x20AC, 0x00A3: // $, ¥, €, £
            return true
        default:
            return false
        }
    }

    private static func isNonPeriodSentenceEnd(_ s: Unicode.Scalar) -> Bool {
        switch s.value {
        case 0x003F, // ?
             0xFF1F, // ？
             0x061F, // ؟
             0x0021, // !
             0xFF01, // ！
             0x203D, // ‽
             0x2049, // ⁉
             0x2048, // ⁈
             0x00BF, // ¿
             0x00A1: // ¡
            return true
        default:
            return false
        }
    }

    private static func shouldSpaceBeforeSpan(_ span: Substring) -> Bool {
        guard let first = span.unicodeScalars.first else { return false }
        return first != "`" && first != "\\" && first != "[" && first != "!"
    }

    private static func shouldSpaceAfterSpan(_ span: Substring) -> Bool {
        guard let last = span.unicodeScalars.last else { return false }
        return last != "`" && last != "\\" && last != ")"
    }

    private static func protectedSpanRanges(in s: String) -> [Range<String.Index>] {
        guard let regex = protectedSpanRegex else { return [] }
        let nsRange = NSRange(s.startIndex..<s.endIndex, in: s)
        return regex.matches(in: s, options: [], range: nsRange).compactMap { Range($0.range, in: s) }
    }

    private static func applyChineseSpacingPlain(_ s: Substring, includeDigits: Bool) -> String {
        let scalars = Array(s.unicodeScalars)
        guard scalars.count >= 2 else { return String(s) }
        var out = String.UnicodeScalarView()
        out.reserveCapacity(scalars.count + 16)
        for i in 0..<scalars.count {
            let r = scalars[i]
            out.append(r)
            if i + 1 >= scalars.count { continue }
            let next = scalars[i + 1]

            if isHan(r) {
                if isASCIILetter(next) {
                    out.append(" ")
                } else if includeDigits && isASCIIDigit(next) {
                    out.append(" ")
                } else if includeDigits && isCurrency(next) && i + 2 < scalars.count && isASCIIDigit(scalars[i + 2]) {
                    out.append(" ")
                }
                continue
            }

            if isHan(next) {
                if isASCIILetter(r) {
                    out.append(" ")
                } else if includeDigits && isASCIIDigit(r) {
                    out.append(" ")
                } else if includeDigits && r == "%" && i > 0 && isASCIIDigit(scalars[i - 1]) {
                    out.append(" ")
                }
            }
        }
        return String(out)
    }

    private static func applyChineseSpacing(_ s: String, mode: ChineseSpacingMode) -> String {
        guard mode == .latin || mode == .latinAndDigits, !s.isEmpty else { return s }
        if hasKana(s) { return s }
        let includeDigits = (mode == .latinAndDigits)
        let ranges = protectedSpanRanges(in: s)
        if ranges.isEmpty {
            return applyChineseSpacingPlain(s[...], includeDigits: includeDigits)
        }
        var out = ""
        out.reserveCapacity(s.utf8.count + 16)
        var cursor = s.startIndex
        for range in ranges {
            let prefix = s[cursor..<range.lowerBound]
            let span = s[range]
            if !prefix.isEmpty {
                let spacedPrefix = applyChineseSpacingPlain(prefix, includeDigits: includeDigits)
                out.append(spacedPrefix)
                if let last = spacedPrefix.unicodeScalars.last, isHan(last), shouldSpaceBeforeSpan(span) {
                    out.append(" ")
                }
            }
            out.append(contentsOf: span)
            cursor = range.upperBound
            if cursor < s.endIndex,
               let next = s[cursor...].unicodeScalars.first,
               isHan(next),
               shouldSpaceAfterSpan(span) {
                out.append(" ")
            }
        }
        if cursor < s.endIndex {
            out.append(applyChineseSpacingPlain(s[cursor...], includeDigits: includeDigits))
        }
        return out
    }

    private static func endsWithProtectedSpan(_ s: String) -> Bool {
        let ranges = protectedSpanRanges(in: s)
        guard let last = ranges.last else { return false }
        return last.upperBound == s.endIndex
    }

    private static func applyOmitTrailingPeriod(_ s: String, omit: Bool) -> String {
        guard omit else { return s }
        var end = s.endIndex
        while end > s.startIndex {
            let prev = s.index(before: end)
            let ch = s[prev]
            if ch == " " || ch == "\t" {
                end = prev
            } else {
                break
            }
        }
        let trimmed = String(s[..<end])
        guard !trimmed.isEmpty, !endsWithProtectedSpan(trimmed) else { return s }
        let scalars = trimmed.unicodeScalars
        guard let lastR = scalars.last,
              lastR.properties.isSentenceTerminal,
              !isNonPeriodSentenceEnd(lastR) else {
            return s
        }
        let withoutEnd = scalars.index(before: scalars.endIndex)
        let without = String(scalars[..<withoutEnd])
        guard !without.isEmpty else { return trimmed }
        // Strip a single stray trailing '。' immediately after an ellipsis.
        if lastR == "。" && (without.hasSuffix("...") || without.hasSuffix("……")) {
            return without
        }
        let withoutScalars = without.unicodeScalars
        if let prevR = withoutScalars.last {
            // Preserve consecutive sentence-ending periods (e.g. "..", "...", "。。", "।।", "۔۔").
            if prevR == lastR {
                return trimmed
            }
            // Preserve abbreviations ending in ASCII period (e.g. "U.S.", "e.g.", "i.e.", "a.m.").
            if lastR == "." && isASCIILetter(prevR) {
                let beforePrevEnd = withoutScalars.index(before: withoutScalars.endIndex)
                let beforePrev = withoutScalars[..<beforePrevEnd]
                if beforePrev.last == "." {
                    return trimmed
                }
            }
        }
        return without
    }
}
