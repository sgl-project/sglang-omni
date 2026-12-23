import Foundation

/// E2: one process's timeline, one JSON object per line, appended and never rewritten, so the app and the keyboard
/// each keep their own file and a script merges them by request id afterwards. Ids, kinds, counts and times only:
/// never text, audio, a field's contents or an app's name, nor a hash of any of them.
public struct EventStream: Sendable {
    public let url: URL
    /// Names this stream's process run, so a merge can tell two launches apart under one result id.
    public let session: String
    /// Lines are written only while this file exists (the diagnostics switch), so a process that opened its stream
    /// before the switch went off writes nothing more; nil: always.
    let marker: URL?
    /// Past this size the file moves to <name>.1 (replacing the older one) and starts again: at most twice this on disk.
    var limit = 2_000_000
    /// Tests only: runs inside append after the marker check and the rotation, before the file opens.
    var beforeOpen: (@Sendable () -> Void)?

    public init(url: URL, session: String = String(UUID().uuidString.prefix(8)), marker: URL? = nil) {
        self.url = url
        self.session = session
        self.marker = marker
    }

    /// The previous file, once this one passed `limit`.
    public var rotated: URL { url.appendingPathExtension("1") }

    public func append(_ kind: String, id: Int, _ fields: [String: Any] = [:], at: Date = Date()) {
        var o = fields
        o["e"] = kind; o["id"] = id; o["t"] = at.timeIntervalSince1970; o["s"] = session
        o["m"] = ProcessInfo.processInfo.systemUptime  // seconds since boot: one clock for the app and the extension, never set back
        guard var line = try? JSONSerialization.data(withJSONObject: o, options: .sortedKeys) else { return }
        line.append(0x0A)
        let files = FileManager.default
        if let marker, !files.fileExists(atPath: marker.path) { return }
        if let size = (try? files.attributesOfItem(atPath: url.path))?[.size] as? Int, size + line.count > limit {
            rename(url.path, rotated.path)  // one step replaces the older file, so two writers rotating at once lose nothing more
        }
        beforeOpen?()
        let file = open(url.path, O_WRONLY | O_APPEND | O_CREAT, 0o600)  // O_APPEND: each line lands at the end, never over another writer's
        guard file >= 0 else { return }
        _ = line.withUnsafeBytes { write(file, $0.baseAddress, $0.count) }
        close(file)
        // The switch went off after the check above: its delete may have run before this line or the rotation, so finish it.
        if let marker, !files.fileExists(atPath: marker.path) {
            try? files.removeItem(at: url)
            try? files.removeItem(at: rotated)
        }
    }
}
