import Foundation

/// E2: one process's timeline, one JSON object per line, appended and never rewritten, so the app and the keyboard
/// each keep their own file and a script merges them by request id afterwards. Ids, kinds, counts and times only:
/// never text, audio, a field's contents or an app's name, nor a hash of any of them.
public struct EventStream: Sendable {
    public let url: URL
    /// Names this stream's process run, so a merge can tell two launches apart under one result id.
    public let session: String
    public init(url: URL, session: String = String(UUID().uuidString.prefix(8))) { self.url = url; self.session = session }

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
