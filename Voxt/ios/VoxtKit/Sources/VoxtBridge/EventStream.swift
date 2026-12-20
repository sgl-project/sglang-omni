import CryptoKit
import Foundation

/// E2: one process's timeline, one JSON object per line, appended and never rewritten, so the app and the keyboard
/// each keep their own file and a script merges them by result id afterwards. Ids, kinds, lengths and times only.
public struct EventStream: Sendable {
    public let url: URL
    /// Names this stream's process run, so a merge can tell two launches apart under one result id.
    public let session: String
    public init(url: URL, session: String = String(UUID().uuidString.prefix(8))) { self.url = url; self.session = session }

    /// SHA-256 prefix of a text, as the test host logs it (App/Host/HostDiff.swift), so D7 can match the answer the app
    /// published with the text the host received without either file holding the text.
    public static func sha(_ text: String) -> String {
        String(SHA256.hash(data: Data(text.utf8)).map { String(format: "%02x", $0) }.joined().prefix(16))
    }

    public func append(_ kind: String, id: Int, _ fields: [String: Any] = [:], at: Date = Date()) {
        var o = fields
        o["e"] = kind; o["id"] = id; o["t"] = at.timeIntervalSince1970; o["s"] = session
        o["m"] = ProcessInfo.processInfo.systemUptime  // seconds since boot: one clock for the app and the extension, never set back
        guard var line = try? JSONSerialization.data(withJSONObject: o, options: .sortedKeys) else { return }
        line.append(0x0A)
        if let h = try? FileHandle(forWritingTo: url) {
            defer { try? h.close() }
            _ = try? h.seekToEnd(); try? h.write(contentsOf: line)
        } else {
            try? line.write(to: url)
        }
    }
}
