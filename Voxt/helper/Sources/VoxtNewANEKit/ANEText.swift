import Foundation

/// The text of SentencePiece tokens: "▁" is a space, <0xNN> pieces are bytes
/// (CJK characters come as their UTF-8 bytes), <|…|> control tokens are dropped.
public func pieceText(_ ids: [Int], vocab: [Int: String]) -> String {
    var bytes: [UInt8] = []
    for id in ids {
        guard let p = vocab[id], !(p.hasPrefix("<|") && p.hasSuffix("|>")) else { continue }
        if p.hasPrefix("<0x"), p.count == 6, let b = UInt8(p.dropFirst(3).prefix(2), radix: 16) {
            bytes.append(b)
            continue
        }
        bytes += Array(p.replacingOccurrences(of: "\u{2581}", with: " ").utf8)
    }
    return String(decoding: bytes, as: UTF8.self).trimmingCharacters(in: .whitespaces)
}

/// Joins two sentences: a space between them unless either side is CJK or full width.
public func joinSentences(_ a: String, _ b: String) -> String {
    guard let l = a.last, let f = b.first else { return a + b }
    return isWide(l) || isWide(f) ? a + b : a + " " + b
}

func isWide(_ c: Character) -> Bool {
    guard let u = c.unicodeScalars.first?.value else { return false }
    return (0x2E80...0x9FFF).contains(u) || (0xAC00...0xD7AF).contains(u) || (0xF900...0xFAFF).contains(u) || (0xFF00...0xFFEF).contains(u)
}
