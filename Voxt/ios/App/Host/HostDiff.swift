import CryptoKit
import Foundation

// D7: what one edit of a host field did, measured against the field's state before the edit (its text and selection).
// Only lengths and SHA-256 prefixes leave this file, never text.
struct HostDiff: Equatable {
    /// The text before and after the selection survived, so the edit only replaced the selection.
    var kept: Bool
    /// The text that replaced the selection, when `kept`.
    var insLen: Int?
    var insSha: String?

    /// `selection` is the UTF-16 range of `before` the edit started from.
    static func of(before: String, selection: NSRange, after: String) -> HostDiff {
        let b = before as NSString, a = after as NSString
        guard selection.location >= 0, NSMaxRange(selection) <= b.length else { return HostDiff(kept: false) }
        let head = b.substring(to: selection.location), tail = b.substring(from: NSMaxRange(selection))
        guard a.length >= head.utf16.count + tail.utf16.count, after.hasPrefix(head), after.hasSuffix(tail) else {
            return HostDiff(kept: false)
        }
        let ins = a.substring(with: NSRange(location: head.utf16.count, length: a.length - head.utf16.count - tail.utf16.count))
        // The keyboard puts one space before an English answer after English text; the hash is of the answer itself.
        return HostDiff(kept: true, insLen: ins.count, insSha: sha(String(ins.drop { $0 == " " })))
    }

    init(kept: Bool, insLen: Int? = nil, insSha: String? = nil) {
        self.kept = kept; self.insLen = insLen; self.insSha = insSha
    }

    static func sha(_ text: String) -> String {
        String(SHA256.hash(data: Data(text.utf8)).map { String(format: "%02x", $0) }.joined().prefix(16))
    }
}
