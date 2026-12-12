import Foundation

/// A finished session, as the History tab lists it.
public struct HistoryEntry: Codable, Equatable, Identifiable, Sendable {
    public var id: UUID
    public var date: Date
    public var feature: Feature
    /// What was recognised (Transcribe's and Translate's speech, Rewrite's
    /// instruction); "" for typed text.
    public var speech: String
    /// The text a Translate or Rewrite worked on, when it was not spoken.
    public var source: String
    public var result: String
    public var title: String
    /// Why the result is the speech as recognised, when it is.
    public var warning: String
    public var seconds: Double
    /// Saved raw audio ID in `TakeStore`, allowing playback and re-transcription with another model.
    public var audioID: UUID?

    public init(id: UUID = UUID(), date: Date = Date(), feature: Feature, speech: String, source: String = "",
                result: String, title: String = "", warning: String = "", seconds: Double = 0, audioID: UUID? = nil) {
        self.id = id
        self.date = date
        self.feature = feature
        self.speech = speech
        self.source = source
        self.result = result
        self.title = title
        self.warning = warning
        self.seconds = seconds
        self.audioID = audioID
    }

    public init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        id = try values.decode(UUID.self, forKey: .id)
        date = try values.decode(Date.self, forKey: .date)
        feature = try values.decode(Feature.self, forKey: .feature)
        speech = try values.decode(String.self, forKey: .speech)
        source = try values.decode(String.self, forKey: .source)
        result = try values.decode(String.self, forKey: .result)
        title = try values.decode(String.self, forKey: .title)
        warning = try values.decode(String.self, forKey: .warning)
        seconds = try values.decode(Double.self, forKey: .seconds)
        audioID = try values.decodeIfPresent(UUID.self, forKey: .audioID)
    }
}

/// The history, newest first, in one JSON file; at most limit entries.
public final class HistoryStore: @unchecked Sendable {
    private struct FileStamp: Equatable {
        let inode: UInt64
        let size: Int64
        let mtimeSec: Int
        let mtimeNsec: Int
    }

    private enum StampState: Equatable {
        case missing
        case present(FileStamp)
        case unreadable
    }

    private let url: URL
    private let limit: Int
    private let lock = NSLock()
    private let encoder: JSONEncoder
    private let decoder: JSONDecoder
    private var directoryCreated = false
    private var cached: [HistoryEntry]?
    private var cachedStamp: StampState?

    public init(directory: URL, limit: Int = 500) {
        url = directory.appendingPathComponent("history.json")
        self.limit = limit
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        self.encoder = encoder
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        self.decoder = decoder
    }

    public func entries() -> [HistoryEntry] {
        lock.lock()
        defer { lock.unlock() }
        return (try? read(moveCorruptAside: false)) ?? []
    }

    @discardableResult
    public func add(_ entry: HistoryEntry) throws -> [HistoryEntry] {
        try update { list in
            list.insert(entry, at: 0)
            if list.count > limit {
                list.removeLast(list.count - limit)
            }
        }
    }

    @discardableResult
    public func replace(_ entry: HistoryEntry) throws -> [HistoryEntry] {
        try update { list in
            if let idx = list.firstIndex(where: { $0.id == entry.id }) {
                list[idx] = entry
            } else {
                list.insert(entry, at: 0)
            }
        }
    }

    @discardableResult
    public func delete(_ ids: Set<UUID>) throws -> [HistoryEntry] {
        try update { $0.removeAll { ids.contains($0.id) } }
    }

    @discardableResult
    public func clear() throws -> [HistoryEntry] {
        try update { $0.removeAll() }
    }

    private func update(_ change: (inout [HistoryEntry]) -> Void) throws -> [HistoryEntry] {
        lock.lock()
        defer { lock.unlock() }
        var list = try read(moveCorruptAside: true)
        change(&list)
        if !directoryCreated {
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            directoryCreated = true
        }
        let encoded = try encoder.encode(list)
        let writeOptions: Data.WritingOptions = [.atomic, .completeFileProtectionUntilFirstUserAuthentication]
        do {
            try encoded.write(to: url, options: writeOptions)
        } catch let error as CocoaError where error.code == .fileNoSuchFile {
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try encoded.write(to: url, options: writeOptions)
        }
        cached = list
        cachedStamp = currentStamp()
        return list
    }

    /// Reads the history file, returning the in-memory cache when the file's
    /// inode, size, and nanosecond mtime have not changed on disk. Missing
    /// files return []; unreadable files throw so update() never overwrites
    /// existing history on a transient I/O error. Corrupt JSON is moved aside
    /// to history.broken.json when moveCorruptAside is set.
    private func read(moveCorruptAside: Bool) throws -> [HistoryEntry] {
        let stamp = currentStamp()
        if let cached, let cachedStamp, stamp != .unreadable, stamp == cachedStamp {
            return cached
        }
        if stamp == .missing {
            cached = []
            cachedStamp = .missing
            return []
        }
        let data: Data
        do {
            data = try Data(contentsOf: url)
        } catch let error as CocoaError where error.code == .fileReadNoSuchFile {
            cached = []
            cachedStamp = .missing
            return []
        } catch let error as NSError where error.domain == NSPOSIXErrorDomain && error.code == Int(ENOENT) {
            cached = []
            cachedStamp = .missing
            return []
        }
        do {
            let decoded = try decoder.decode([HistoryEntry].self, from: data)
            cached = decoded
            cachedStamp = stamp == .unreadable ? currentStamp() : stamp
            return decoded
        } catch {
            cached = nil
            cachedStamp = nil
            if moveCorruptAside {
                let aside = url.deletingPathExtension().appendingPathExtension("broken.json")
                try? FileManager.default.removeItem(at: aside)
                try? FileManager.default.moveItem(at: url, to: aside)
                cached = []
                cachedStamp = .missing
                return []
            }
            throw error
        }
    }

    private func currentStamp() -> StampState {
        var st = stat()
        if stat(url.path, &st) == 0 {
            return .present(FileStamp(
                inode: st.st_ino,
                size: st.st_size,
                mtimeSec: st.st_mtimespec.tv_sec,
                mtimeNsec: st.st_mtimespec.tv_nsec
            ))
        }
        return errno == ENOENT ? .missing : .unreadable
    }
}
