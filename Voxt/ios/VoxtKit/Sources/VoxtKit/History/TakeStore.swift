import Foundation

/// A recording whose text has not been delivered yet.
public struct Take: Codable, Equatable, Identifiable, Sendable {
    public enum Status: String, Codable, Sendable {
        case recording, failed, cancelled, interrupted, archived
    }

    public var id: UUID
    /// When recording started.
    public var date: Date
    /// The feature a retry runs.
    public var feature: Feature
    /// The text a retry runs the feature on.
    public var source: String
    public var turns: [CoreTurn] = []
    public var status: Status
    /// Why the take failed, if it did.
    public var problem: SessionProblem?
    /// The recording's length, from the audio file's size.
    public var seconds: Double = 0
}

extension Take {
    public init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        id = try values.decode(UUID.self, forKey: .id)
        date = try values.decode(Date.self, forKey: .date)
        feature = try values.decode(Feature.self, forKey: .feature)
        source = try values.decode(String.self, forKey: .source)
        turns = try values.decodeIfPresent([CoreTurn].self, forKey: .turns) ?? []
        status = try values.decode(Status.self, forKey: .status)
        problem = try values.decodeIfPresent(SessionProblem.self, forKey: .problem)
        seconds = try values.decode(Double.self, forKey: .seconds)
    }
}

/// One raw 16 kHz mono PCM file per take, with its metadata beside it.
public final class TakeStore: @unchecked Sendable {
    /// How long a take waits for its text to be delivered before launch cleanup deletes it.
    private static let expiry: TimeInterval = 7 * 24 * 60 * 60

    private let directory: URL
    private let lock = NSLock()
    private var inUse: Set<UUID> = []
    private let options: Data.WritingOptions = [.atomic, .completeFileProtectionUntilFirstUserAuthentication]
    var removeItem: (URL) throws -> Void = FileManager.default.removeItem(at:)

    public init(directory: URL) { self.directory = directory }

    /// The raw audio is large and private: the Takes directory stays out of
    /// device backups, while the history beside it backs up as usual.
    private func excludeFromBackup() {
        var url = directory
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try? url.setResourceValues(values)
    }

    /// Starts a take with its feature and source.
    public func begin(feature: Feature, source: String, turns: [CoreTurn] = []) throws -> Take {
        try lock.withLock {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            excludeFromBackup()
            let take = Take(id: UUID(), date: Date(), feature: feature, source: source, turns: turns, status: .recording)
            try write(take)
            do {
                try Data().write(to: url(take.id, "pcm"), options: options)
            } catch {
                remove(take.id)
                throw error
            }
            return take
        }
    }

    /// Appends samples to a take's audio file.
    public func append(_ samples: ArraySlice<Float>, to id: UUID) throws {
        try append(samples, to: id, close: { try $0.close() })
    }

    func append(_ samples: ArraySlice<Float>, to id: UUID, close: (FileHandle) throws -> Void) throws {
        try lock.withLock {
            let file = try FileHandle(forWritingTo: url(id, "pcm"))
            do {
                try file.seekToEnd()
                let pcm = samples.map(WAV.pcm16)
                try file.write(contentsOf: pcm.withUnsafeBytes { Data($0) })
            } catch {
                try? file.close()
                throw error
            }
            try close(file)
        }
    }

    /// Reads a take's audio as a recording.
    public func recording(_ id: UUID) throws -> Recording {
        try lock.withLock {
            let data = try Data(contentsOf: url(id, "pcm"))
            return Recording(samples: data.withUnsafeBytes { bytes in
                stride(from: 0, to: bytes.count - 1, by: 2).map {
                    Float(Int16(littleEndian: bytes.loadUnaligned(fromByteOffset: $0, as: Int16.self))) / Float(Int16.max)
                }
            })
        }
    }

    /// Updates a take's status and retry details.
    public func mark(_ id: UUID, _ status: Take.Status, feature: Feature, source: String, turns: [CoreTurn], problem: SessionProblem? = nil) throws {
        try lock.withLock {
            var take = try read(url(id, "json"))
            take.status = status
            take.feature = feature
            take.source = source
            take.turns = turns
            take.problem = problem
            try write(take)
        }
    }

    /// Returns true once the audio is gone, even if its metadata needs cleanup at launch.
    @discardableResult
    public func delete(_ id: UUID) -> Bool { lock.withLock { remove(id) } }

    func claim(_ id: UUID) -> Bool { lock.withLock { inUse.insert(id).inserted } }

    func release(_ id: UUID) { _ = lock.withLock { inUse.remove(id) } }

    /// Returns true if raw PCM audio exists on disk for this take/history entry.
    public func hasAudio(_ id: UUID) -> Bool {
        lock.withLock {
            guard let size = try? url(id, "pcm").resourceValues(forKeys: [.fileSizeKey]).fileSize else { return false }
            return size > 0
        }
    }

    /// Exports a saved take's raw 16 kHz mono PCM audio as a playable/shareable WAV file.
    public func exportWAV(_ id: UUID, to directory: URL = FileManager.default.temporaryDirectory) throws -> URL {
        let rec = try recording(id)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let target = directory.appendingPathComponent("voxt-\(id.uuidString).wav")
        try WAV.encode(rec.samples, sampleRate: Recording.sampleRate).write(to: target, options: .atomic)
        return target
    }

    /// Lists unsent saved takes (failed, cancelled, or interrupted), newest first.
    public func takes() -> [Take] {
        lock.withLock { list().filter { $0.status != .recording && $0.status != .archived }.sorted { $0.date > $1.date } }
    }

    /// At launch nothing is recording. Only takes interrupted before Stop
    /// keep their starting feature (Transcribe for the keyboard). A take
    /// older than a week is deleted with its audio: too old to retry.
    public func recover() {
        lock.withLock {
            excludeFromBackup()
            for var take in list(cleanOrphans: true) {
                if Date().timeIntervalSince(take.date) > Self.expiry {
                    remove(take.id)
                } else if take.status == .recording {
                    if take.seconds == 0 {
                        remove(take.id)
                    } else {
                        take.status = .interrupted
                        try? write(take)
                    }
                }
            }
        }
    }

    private func list(cleanOrphans: Bool = false) -> [Take] {
        let files = try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
        return (files ?? []).compactMap { file in
            guard file.pathExtension == "json" else { return nil }
            let pcm = file.deletingPathExtension().appendingPathExtension("pcm")
            let size: Int
            do {
                guard let bytes = try pcm.resourceValues(forKeys: [.fileSizeKey]).fileSize else { return nil }
                size = bytes
            } catch let error as CocoaError where error.code == .fileReadNoSuchFile || error.code == .fileNoSuchFile {
                if cleanOrphans { try? removeItem(file) }
                return nil
            } catch {
                return nil
            }
            guard var take = try? read(file) else { return nil }
            take.seconds = Double(size) / Double(2 * Recording.sampleRate)
            return take
        }
    }

    private func url(_ id: UUID, _ ext: String) -> URL {
        directory.appendingPathComponent(id.uuidString).appendingPathExtension(ext)
    }

    @discardableResult
    private func remove(_ id: UUID) -> Bool {
        do {
            try removeItem(url(id, "pcm"))
        } catch let error as CocoaError where error.code == .fileNoSuchFile {
            // The audio was already removed.
        } catch {
            return false
        }
        try? removeItem(url(id, "json"))
        return true
    }

    private func read(_ file: URL) throws -> Take {
        try JSONDecoder().decode(Take.self, from: Data(contentsOf: file))
    }

    private func write(_ take: Take) throws {
        try JSONEncoder().encode(take).write(to: url(take.id, "json"), options: options)
    }
}
