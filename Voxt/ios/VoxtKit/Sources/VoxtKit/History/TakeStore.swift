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

/// High-performance SQLite3 WAL metadata index over raw 16 kHz mono PCM16 audio files.
///
/// Audio blobs remain as `<id>.pcm` files (fast streaming append, zero backup bloat),
/// while all metadata (`status`, `date`, `audio_bytes`, `problem`, `turns`) lives in
/// `takes.sqlite3` with an in-memory `unsent` & `audioIDs` index so `takes()` and
/// `hasAudio(_:)` never scan directories or `stat()` files on the main thread.
public final class TakeStore: @unchecked Sendable {
    /// How long a take waits for its text to be delivered before launch cleanup deletes it.
    private static let expiry: TimeInterval = 7 * 24 * 60 * 60

    private let directory: URL
    private let dbURL: URL
    private let lock = NSLock()
    private var inUse: Set<UUID> = []
    private let options: Data.WritingOptions = [.atomic, .completeFileProtectionUntilFirstUserAuthentication]
    private var db: SQLiteDatabase?
    private var migratedLegacyJSON = false
    private var audioIDsCache: Set<UUID>?
    private var unsentCache: [Take]?
    private var cachedDataVersion: Int64?
    private var lastDataVersionCheckUptime: TimeInterval = 0
    internal var dataVersionCheckMinInterval: TimeInterval = 0.20
    private var lastSyncUptimeByTake: [UUID: TimeInterval] = [:]
    internal var appendSyncInterval: TimeInterval = 15.0
    private var openHandles: [UUID: FileHandle] = [:]
    private let jsonEncoder = JSONEncoder()
    private let jsonDecoder = JSONDecoder()

    var removeItem: (URL) throws -> Void = FileManager.default.removeItem(at:)
    /// Test-only hook to simulate a metadata persistence failure without touching file flags.
    var failNextMetadataWrite = false

    public init(directory: URL) {
        self.directory = directory
        self.dbURL = directory.appendingPathComponent("takes.sqlite3")
    }

    deinit {
        for handle in openHandles.values {
            try? handle.close()
        }
        openHandles.removeAll()
    }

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
            let db = try ensureDBLocked()
            let take = Take(id: UUID(), date: Date(), feature: feature, source: source, turns: turns, status: .recording)
            try upsertLocked(take, audioBytes: 0, in: db)
            let pcmURL = url(take.id, "pcm")
            do {
                try Data().write(to: pcmURL, options: options)
            } catch {
                removeLocked(take.id, db: db)
                throw error
            }
            if let handle = try? FileHandle(forWritingTo: pcmURL) {
                openHandles[take.id] = handle
            }
            return take
        }
    }

    /// Appends samples to a take's audio file using a persistent open FileHandle.
    public func append(_ samples: ArraySlice<Float>, to id: UUID) throws {
        guard !samples.isEmpty else { return }
        try appendPCM16(WAV.encodePCM16(samples), to: id)
    }

    /// Appends raw 16 kHz mono little-endian PCM16 bytes directly to a take's `.pcm` file
    /// without repeated open/close syscalls or Float round-trips.
    public func appendPCM16(_ data: Data, to id: UUID) throws {
        guard !data.isEmpty else { return }
        try lock.withLock {
            let file = try openHandleLocked(for: id)
            var didSync = false
            do {
                try file.write(contentsOf: data)
                let now = ProcessInfo.processInfo.systemUptime
                if let lastSync = lastSyncUptimeByTake[id] {
                    if now - lastSync >= appendSyncInterval {
                        try file.synchronize()
                        lastSyncUptimeByTake[id] = now
                        didSync = true
                    }
                } else {
                    try file.synchronize()
                    lastSyncUptimeByTake[id] = now
                    didSync = true
                }
            } catch {
                closeHandleLocked(id)
                throw error
            }
            // Throttle SQLite WAL commits to the sync cadence (exact byte length is always
            // authoritative via `actualPCMBytes` stat() and persisted on `mark()`).
            if didSync, let db = try? ensureDBLocked() {
                let pcmBytes = actualPCMBytes(id)
                if pcmBytes >= 0,
                   let stmt = try? db.prepare("UPDATE takes SET audio_bytes = ? WHERE id = ?;") {
                    stmt.bind(1, int64: pcmBytes)
                    stmt.bind(2, text: id.uuidString)
                    try? stmt.stepDone()
                }
                if pcmBytes > 0 {
                    audioIDsCache?.insert(id)
                }
                unsentCache = nil
            }
        }
    }

    func append(_ samples: ArraySlice<Float>, to id: UUID, close: (FileHandle) throws -> Void) throws {
        try lock.withLock {
            closeHandleLocked(id)
            let pcmURL = url(id, "pcm")
            let file = try FileHandle(forWritingTo: pcmURL)
            let writtenBytes: Int64
            do {
                try file.seekToEnd()
                let data = WAV.encodePCM16(samples)
                try file.write(contentsOf: data)
                writtenBytes = Int64(data.count)
            } catch {
                try? file.close()
                throw error
            }
            try close(file)
            if writtenBytes > 0, let db = try? ensureDBLocked() {
                if let stmt = try? db.prepare("UPDATE takes SET audio_bytes = audio_bytes + ? WHERE id = ?;") {
                    stmt.bind(1, int64: writtenBytes)
                    stmt.bind(2, text: id.uuidString)
                    try? stmt.stepDone()
                }
                audioIDsCache?.insert(id)
                unsentCache = nil
            }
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

    /// Returns the current size in bytes of `<id>.pcm` in O(1) without reading audio into RAM,
    /// flushing any active recording handle first. Returns `0` if the file does not exist.
    public func pcmByteCount(_ id: UUID) -> Int64 {
        lock.withLock {
            if let handle = openHandles[id] {
                try? handle.synchronize()
            }
            let bytes = actualPCMBytes(id)
            return bytes > 0 ? bytes : 0
        }
    }

    /// Reads an exact byte slice from `<id>.pcm` using POSIX `pread` in O(1) RAM
    /// (allocating only the requested slice, never loading a 2-hour 230 MB file into memory
    /// and never disturbing an active append `FileHandle`). Clamps out-of-range offsets and EOF.
    public func readPCMRange(id: UUID, offset: Int64, length: Int) throws -> Data {
        guard length > 0 else { return Data() }
        let pcmURL = url(id, "pcm")
        let (fd, fileSize): (Int32, Int64) = try lock.withLock {
            if let handle = openHandles[id] {
                try? handle.synchronize()
            }
            let opened = open(pcmURL.path, O_RDONLY)
            guard opened >= 0 else {
                if errno == ENOENT {
                    throw CocoaError(.fileReadNoSuchFile)
                }
                throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
            }
            var st = stat()
            guard fstat(opened, &st) == 0 else {
                let err = errno
                close(opened)
                throw POSIXError(POSIXErrorCode(rawValue: err) ?? .EIO)
            }
            return (opened, Int64(st.st_size))
        }
        defer { close(fd) }

        let safeOffset = max(Int64(0), offset)
        guard safeOffset < fileSize else { return Data() }
        let remaining = fileSize - safeOffset
        let toRead = Int(min(Int64(length), remaining))
        guard toRead > 0 else { return Data() }

        var buffer = Data(count: toRead)
        var totalRead = 0
        try buffer.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return }
            while totalRead < toRead {
                let n = pread(
                    fd,
                    base.advanced(by: totalRead),
                    toRead - totalRead,
                    off_t(safeOffset + Int64(totalRead))
                )
                if n > 0 {
                    totalRead += n
                } else if n == 0 {
                    break
                } else if errno == EINTR {
                    continue
                } else {
                    throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
                }
            }
        }
        if totalRead < toRead {
            buffer.count = totalRead
        }
        return buffer
    }

    /// Stores raw 16 kHz mono PCM16 bytes as an archived or failed take so keyboard-captured
    /// dictations support playback, export, and 1-tap re-transcription/retry in History.
    public func savePCM16(
        _ pcm16: Data,
        feature: Feature,
        status: Take.Status = .archived,
        date: Date = Date(),
        source: String = "",
        problem: SessionProblem? = nil
    ) throws -> UUID {
        try lock.withLock {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            excludeFromBackup()
            let db = try ensureDBLocked()
            let audioBytes = Int64(pcm16.count)
            let seconds = Double(pcm16.count / 2) / Double(Recording.sampleRate)
            let take = Take(id: UUID(), date: date, feature: feature, source: source, turns: [], status: status, problem: problem, seconds: seconds)
            try upsertLocked(take, audioBytes: audioBytes, in: db)
            do {
                try pcm16.write(to: url(take.id, "pcm"), options: options)
            } catch {
                removeLocked(take.id, db: db)
                throw error
            }
            if audioBytes > 0 {
                audioIDsCache?.insert(take.id)
            }
            if status != .recording && status != .archived {
                unsentCache = nil
            }
            return take.id
        }
    }

    public func archivePCM16(_ pcm16: Data, feature: Feature, date: Date = Date(), source: String = "") throws -> UUID {
        try savePCM16(pcm16, feature: feature, status: .archived, date: date, source: source, problem: nil)
    }

    /// Updates a take's status and retry details.
    public func mark(_ id: UUID, _ status: Take.Status, feature: Feature, source: String, turns: [CoreTurn], problem: SessionProblem? = nil) throws {
        try lock.withLock {
            if status != .recording {
                closeHandleLocked(id)
            } else if let handle = openHandles[id] {
                try? handle.synchronize()
            }
            if failNextMetadataWrite {
                failNextMetadataWrite = false
                throw CocoaError(.fileWriteNoPermission)
            }
            let db = try ensureDBLocked()
            guard var take = try fetchTakeLocked(id, in: db) else {
                throw CocoaError(.fileReadNoSuchFile)
            }
            // Never regress a terminal status (.cancelled, .archived, .failed) back to .recording
            // from a late background flush racing after cancel/stop/archive.
            if status == .recording && (take.status == .cancelled || take.status == .archived || take.status == .failed) {
                closeHandleLocked(id)
                return
            }
            let pcmBytes = actualPCMBytes(id)
            guard pcmBytes >= 0 else {
                throw CocoaError(.fileReadNoSuchFile)
            }
            take.status = status
            take.feature = feature
            take.source = source
            take.turns = turns
            take.problem = problem
            take.seconds = Double(pcmBytes / 2) / Double(Recording.sampleRate)
            try upsertLocked(take, audioBytes: pcmBytes, in: db)
            if pcmBytes > 0 {
                audioIDsCache?.insert(id)
            } else {
                audioIDsCache?.remove(id)
            }
            unsentCache = nil
        }
    }

    /// Returns true once the audio is gone, even if its metadata needs cleanup at launch.
    @discardableResult
    public func delete(_ id: UUID) -> Bool {
        lock.withLock {
            removeLocked(id, db: try? ensureDBLocked())
        }
    }

    /// Removes every archived and unsent recording not currently claimed by an active capture.
    public func deleteAll() {
        lock.withLock {
            guard directoryExists() else { return }
            let db = try? ensureDBLocked()
            var ids = Set<UUID>()
            if let db, let stmt = try? db.prepare("SELECT id FROM takes;") {
                while (try? stmt.stepRow()) == true {
                    if let s = stmt.columnText(0), let id = UUID(uuidString: s) {
                        ids.insert(id)
                    }
                }
            }
            if let urls = try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil) {
                for item in urls where item.pathExtension == "pcm" || item.pathExtension == "json" {
                    let stem = item.deletingPathExtension().lastPathComponent
                    if let id = UUID(uuidString: stem) {
                        ids.insert(id)
                    }
                }
            }
            for id in ids where !inUse.contains(id) {
                _ = removeLocked(id, db: db)
            }
            audioIDsCache = nil
            unsentCache = nil
            if let db {
                cachedDataVersion = db.dataVersion()
            }
        }
    }

    func claim(_ id: UUID) -> Bool { lock.withLock { inUse.insert(id).inserted } }

    func release(_ id: UUID) { _ = lock.withLock { inUse.remove(id) } }

    /// O(1) memory-indexed check for whether raw PCM audio exists for this take/history entry.
    /// Zero filesystem `stat()` calls during HistoryView row rendering.
    public func hasAudio(_ id: UUID) -> Bool {
        lock.withLock {
            invalidateCachesIfDBChangedLocked()
            if let audioIDsCache {
                return audioIDsCache.contains(id)
            }
            guard directoryExists() else {
                return false
            }
            do {
                let db = try ensureDBLocked()
                let ids = try loadAudioIDsLocked(db: db)
                audioIDsCache = ids
                cachedDataVersion = db.dataVersion()
                return ids.contains(id)
            } catch {
                return actualPCMBytes(id) > 0
            }
        }
    }

    /// Exports a saved take's raw 16 kHz mono PCM audio as a playable/shareable WAV file
    /// by streaming 64 KB chunks directly from `<id>.pcm` (O(1) RAM, zero `[Float]` decoding).
    public func exportWAV(_ id: UUID, to directory: URL = FileManager.default.temporaryDirectory) throws -> URL {
        let pcmURL = url(id, "pcm")
        let (pcmBytes, isOpen): (Int64, Bool) = try lock.withLock {
            let handle = openHandles[id]
            if let handle {
                try? handle.synchronize()
            }
            let bytes = actualPCMBytes(id)
            guard bytes >= 0 else {
                throw CocoaError(.fileReadNoSuchFile)
            }
            return (bytes, handle != nil)
        }

        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let target = directory.appendingPathComponent("voxt-\(id.uuidString).wav")
        let fm = FileManager.default
        if !isOpen,
           let targetAttrs = try? fm.attributesOfItem(atPath: target.path),
           let pcmAttrs = try? fm.attributesOfItem(atPath: pcmURL.path),
           let targetSize = (targetAttrs[.size] as? NSNumber)?.int64Value,
           let targetMtime = targetAttrs[.modificationDate] as? Date,
           let pcmMtime = pcmAttrs[.modificationDate] as? Date,
           targetSize == 44 + pcmBytes,
           targetMtime >= pcmMtime {
            return target
        }
        let temp = directory.appendingPathComponent(".voxt-\(id.uuidString)-\(UUID().uuidString).wav.tmp")

        let dataBytes = UInt32(clamping: pcmBytes)
        var header = Data(count: 44)
        header.withUnsafeMutableBytes { raw in
            @inline(__always) func storeU8(_ value: UInt8, at offset: Int) {
                raw.storeBytes(of: value, toByteOffset: offset, as: UInt8.self)
            }
            @inline(__always) func storeU16(_ value: UInt16, at offset: Int) {
                raw.storeBytes(of: value.littleEndian, toByteOffset: offset, as: UInt16.self)
            }
            @inline(__always) func storeU32(_ value: UInt32, at offset: Int) {
                raw.storeBytes(of: value.littleEndian, toByteOffset: offset, as: UInt32.self)
            }
            // "RIFF"
            storeU8(0x52, at: 0); storeU8(0x49, at: 1); storeU8(0x46, at: 2); storeU8(0x46, at: 3)
            storeU32(36 &+ dataBytes, at: 4)
            // "WAVEfmt "
            storeU8(0x57, at: 8); storeU8(0x41, at: 9); storeU8(0x56, at: 10); storeU8(0x45, at: 11)
            storeU8(0x66, at: 12); storeU8(0x6D, at: 13); storeU8(0x74, at: 14); storeU8(0x20, at: 15)
            storeU32(16, at: 16)                                    // fmt chunk size
            storeU16(1, at: 20)                                     // PCM
            storeU16(1, at: 22)                                     // mono
            storeU32(UInt32(Recording.sampleRate), at: 24)
            storeU32(UInt32(Recording.sampleRate * 2), at: 28)      // byte rate
            storeU16(2, at: 32)                                     // block align
            storeU16(16, at: 34)                                    // bits per sample
            // "data"
            storeU8(0x64, at: 36); storeU8(0x61, at: 37); storeU8(0x74, at: 38); storeU8(0x61, at: 39)
            storeU32(dataBytes, at: 40)
        }

        do {
            let reader = try FileHandle(forReadingFrom: pcmURL)
            defer { try? reader.close() }
            try header.write(to: temp, options: [])
            let writer = try FileHandle(forWritingTo: temp)
            do {
                try writer.seekToEnd()
                let chunkSize = 64 * 1024
                var remaining = Int(dataBytes)
                while remaining > 0 {
                    let readLen = min(chunkSize, remaining)
                    guard let chunk = try reader.read(upToCount: readLen), !chunk.isEmpty else {
                        break
                    }
                    try writer.write(contentsOf: chunk)
                    remaining -= chunk.count
                }
                try writer.close()
            } catch {
                try? writer.close()
                throw error
            }
            if fm.fileExists(atPath: target.path) {
                try fm.removeItem(at: target)
            }
            try fm.moveItem(at: temp, to: target)
            return target
        } catch {
            try? fm.removeItem(at: temp)
            throw error
        }
    }

    /// Lists unsent saved takes (failed, cancelled, or interrupted), newest first.
    /// Backed by an indexed SQLite query + in-memory cache so switching to History never scans archived files.
    public func takes() -> [Take] {
        lock.withLock {
            invalidateCachesIfDBChangedLocked(force: true)
            if let unsentCache {
                return unsentCache
            }
            guard directoryExists() else {
                return []
            }
            do {
                let db = try ensureDBLocked()
                let result = try fetchUnsentLocked(db: db)
                unsentCache = result
                cachedDataVersion = db.dataVersion()
                return result
            } catch {
                return []
            }
        }
    }

    private func invalidateCachesIfDBChangedLocked(force: Bool = false) {
        let now = ProcessInfo.processInfo.systemUptime
        if !force,
           (audioIDsCache != nil || unsentCache != nil),
           (now - lastDataVersionCheckUptime) < dataVersionCheckMinInterval {
            return
        }
        lastDataVersionCheckUptime = now
        if let db {
            let ver = db.dataVersion()
            if cachedDataVersion != ver {
                audioIDsCache = nil
                unsentCache = nil
                cachedDataVersion = ver
            }
        } else if fileExists(dbURL) {
            audioIDsCache = nil
            unsentCache = nil
        }
    }

    private func fileExists(_ url: URL) -> Bool {
        var st = stat()
        return stat(url.path, &st) == 0
    }

    /// Promotes orphaned `.recording` takes (excluding any active takes such as Main App +
    /// Keyboard live sessions) to `.interrupted` at runtime when they have audio on disk,
    /// deleting 0-byte ghosts. Returns the newly promoted `.interrupted` takes.
    @discardableResult
    public func recoverStaleRecordings(excluding activeIDs: Set<UUID>) -> [Take] {
        lock.withLock {
            guard directoryExists() else { return [] }
            guard let db = try? ensureDBLocked() else { return [] }
            var staleRows: [(Take, Int64)] = []
            if let stmt = try? db.prepare("""
                SELECT id, date, feature, source, turns_json, status, problem_json, audio_bytes
                FROM takes
                WHERE status = 'recording';
                """) {
                while (try? stmt.stepRow()) == true {
                    if let parsed = decodeRow(stmt) {
                        staleRows.append(parsed)
                    }
                }
            }
            var promoted: [Take] = []
            var mutated = false
            for (var take, _) in staleRows {
                if activeIDs.contains(take.id) || inUse.contains(take.id) {
                    continue
                }
                closeHandleLocked(take.id)
                let pcmBytes = actualPCMBytes(take.id)
                if pcmBytes < 0 {
                    if let del = try? db.prepare("DELETE FROM takes WHERE id = ?;") {
                        del.bind(1, text: take.id.uuidString)
                        try? del.stepDone()
                    }
                    audioIDsCache?.remove(take.id)
                    mutated = true
                } else if pcmBytes == 0 {
                    removeLocked(take.id, db: db)
                    mutated = true
                } else {
                    take.status = .interrupted
                    take.seconds = Double(pcmBytes / 2) / Double(Recording.sampleRate)
                    try? upsertLocked(take, audioBytes: pcmBytes, in: db)
                    audioIDsCache?.insert(take.id)
                    promoted.append(take)
                    mutated = true
                }
            }
            if mutated {
                unsentCache = nil
                cachedDataVersion = db.dataVersion()
            }
            return promoted
        }
    }

    /// Promotes orphaned `.recording` takes (excluding an optional currently active take)
    /// to `.interrupted` at runtime when they have audio on disk, deleting 0-byte ghosts.
    @discardableResult
    public func recoverStaleRecordings(excluding activeID: UUID? = nil) -> [Take] {
        let excluded: Set<UUID> = activeID.map { [$0] } ?? []
        return recoverStaleRecordings(excluding: excluded)
    }

    /// At launch nothing is recording. Only takes interrupted before Stop
    /// keep their starting feature (Transcribe for the keyboard). A take
    /// older than a week is deleted with its audio: too old to retry.
    public func recover() {
        lock.withLock {
            for handle in openHandles.values {
                try? handle.close()
            }
            openHandles.removeAll()
            guard directoryExists() else { return }
            excludeFromBackup()
            guard let db = try? ensureDBLocked(cleanLegacyOrphans: true) else { return }
            let now = Date()
            var allRows: [(Take, Int64)] = []
            if let stmt = try? db.prepare("SELECT id, date, feature, source, turns_json, status, problem_json, audio_bytes FROM takes;") {
                while (try? stmt.stepRow()) == true {
                    if let parsed = decodeRow(stmt) {
                        allRows.append(parsed)
                    }
                }
            }
            for (var take, storedBytes) in allRows {
                let pcmBytes = actualPCMBytes(take.id)
                if pcmBytes < 0 {
                    // Underlying .pcm file disappeared externally: drop metadata row.
                    if let del = try? db.prepare("DELETE FROM takes WHERE id = ?;") {
                        del.bind(1, text: take.id.uuidString)
                        try? del.stepDone()
                    }
                    continue
                }
                if take.status != .archived && now.timeIntervalSince(take.date) > Self.expiry {
                    removeLocked(take.id, db: db)
                    continue
                }
                if take.status == .recording {
                    if pcmBytes == 0 {
                        removeLocked(take.id, db: db)
                    } else {
                        take.status = .interrupted
                        take.seconds = Double(pcmBytes / 2) / Double(Recording.sampleRate)
                        try? upsertLocked(take, audioBytes: pcmBytes, in: db)
                    }
                } else if pcmBytes != storedBytes {
                    take.seconds = Double(pcmBytes / 2) / Double(Recording.sampleRate)
                    try? upsertLocked(take, audioBytes: pcmBytes, in: db)
                }
            }
            unsentCache = nil
            audioIDsCache = nil
        }
    }

    // MARK: - SQLite & Legacy Migration Internals

    private func ensureDBLocked(cleanLegacyOrphans: Bool = false) throws -> SQLiteDatabase {
        let database: SQLiteDatabase
        if let existing = db {
            database = existing
        } else {
            let opened = try SQLiteDatabase(url: dbURL)
            try opened.exec("""
                CREATE TABLE IF NOT EXISTS takes (
                    id TEXT PRIMARY KEY NOT NULL,
                    date REAL NOT NULL,
                    feature TEXT NOT NULL,
                    source TEXT NOT NULL,
                    turns_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    problem_json TEXT,
                    audio_bytes INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS idx_takes_status_date ON takes(status, date DESC);
                """)
            self.db = opened
            database = opened
        }
        if !migratedLegacyJSON {
            migratedLegacyJSON = true
            migrateLegacyJSONFilesLocked(db: database, cleanOrphans: cleanLegacyOrphans)
        }
        return database
    }

    /// One-time lossless migration from legacy `<id>.json` sidecar files into `takes.sqlite3`.
    private func migrateLegacyJSONFilesLocked(db: SQLiteDatabase, cleanOrphans: Bool) {
        guard let files = try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil) else {
            return
        }
        let jsonFiles = files.filter { $0.pathExtension == "json" }
        guard !jsonFiles.isEmpty else { return }

        var migratedFiles: [URL] = []
        do {
            try db.withTransaction {
                for file in jsonFiles {
                    let pcmURL = file.deletingPathExtension().appendingPathExtension("pcm")
                    let pcmBytes: Int64
                    do {
                        guard let size = try pcmURL.resourceValues(forKeys: [.fileSizeKey]).fileSize else { continue }
                        pcmBytes = Int64(size)
                    } catch let error as CocoaError where error.code == .fileReadNoSuchFile || error.code == .fileNoSuchFile {
                        if cleanOrphans { try? removeItem(file) }
                        continue
                    } catch {
                        continue
                    }
                    guard let data = try? Data(contentsOf: file),
                          var take = try? jsonDecoder.decode(Take.self, from: data) else {
                        continue
                    }
                    take.seconds = Double(pcmBytes / 2) / Double(Recording.sampleRate)
                    try upsertLocked(take, audioBytes: pcmBytes, in: db)
                    migratedFiles.append(file)
                }
            }
            for file in migratedFiles {
                try? FileManager.default.removeItem(at: file)
            }
            unsentCache = nil
            audioIDsCache = nil
        } catch {
            // Keep legacy files untouched if migration transaction fails.
        }
    }

    private func upsertLocked(_ take: Take, audioBytes: Int64, in db: SQLiteDatabase) throws {
        let turnsJSON = (try? String(data: jsonEncoder.encode(take.turns), encoding: .utf8)) ?? "[]"
        let problemJSON: String?
        if let problem = take.problem, let data = try? jsonEncoder.encode(problem) {
            problemJSON = String(data: data, encoding: .utf8)
        } else {
            problemJSON = nil
        }
        let stmt = try db.prepare("""
            INSERT OR REPLACE INTO takes
            (id, date, feature, source, turns_json, status, problem_json, audio_bytes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """)
        stmt.bind(1, text: take.id.uuidString)
        stmt.bind(2, double: take.date.timeIntervalSinceReferenceDate)
        stmt.bind(3, text: take.feature.rawValue)
        stmt.bind(4, text: take.source)
        stmt.bind(5, text: turnsJSON)
        stmt.bind(6, text: take.status.rawValue)
        stmt.bind(7, text: problemJSON)
        stmt.bind(8, int64: audioBytes)
        try stmt.stepDone()
    }

    private func fetchTakeLocked(_ id: UUID, in db: SQLiteDatabase) throws -> Take? {
        let stmt = try db.prepare("""
            SELECT id, date, feature, source, turns_json, status, problem_json, audio_bytes
            FROM takes
            WHERE id = ?
            LIMIT 1;
            """)
        stmt.bind(1, text: id.uuidString)
        guard try stmt.stepRow() else { return nil }
        return decodeRow(stmt)?.0
    }

    private func fetchUnsentLocked(db: SQLiteDatabase) throws -> [Take] {
        let stmt = try db.prepare("""
            SELECT id, date, feature, source, turns_json, status, problem_json, audio_bytes
            FROM takes
            WHERE status NOT IN ('recording', 'archived')
            ORDER BY date DESC;
            """)
        var out: [Take] = []
        while try stmt.stepRow() {
            if let (take, _) = decodeRow(stmt) {
                out.append(take)
            }
        }
        return out
    }

    private func loadAudioIDsLocked(db: SQLiteDatabase) throws -> Set<UUID> {
        let stmt = try db.prepare("SELECT id FROM takes WHERE audio_bytes > 0;")
        var ids: Set<UUID> = []
        while try stmt.stepRow() {
            if let s = stmt.columnText(0), let id = UUID(uuidString: s) {
                ids.insert(id)
            }
        }
        return ids
    }

    private func decodeRow(_ stmt: SQLiteDatabase.Statement) -> (Take, Int64)? {
        guard let idStr = stmt.columnText(0), let id = UUID(uuidString: idStr) else { return nil }
        let date = Date(timeIntervalSinceReferenceDate: stmt.columnDouble(1) ?? 0)
        let feature = Feature(rawValue: stmt.columnText(2) ?? "") ?? .transcribe
        let source = stmt.columnText(3) ?? ""
        let turnsStr = stmt.columnText(4) ?? "[]"
        let turns = (try? jsonDecoder.decode([CoreTurn].self, from: Data(turnsStr.utf8))) ?? []
        let status = Take.Status(rawValue: stmt.columnText(5) ?? "") ?? .failed
        let problem: SessionProblem?
        if let probStr = stmt.columnText(6) {
            problem = try? jsonDecoder.decode(SessionProblem.self, from: Data(probStr.utf8))
        } else {
            problem = nil
        }
        let bytes = stmt.columnInt64(7) ?? 0
        let seconds = Double(bytes / 2) / Double(Recording.sampleRate)
        let take = Take(
            id: id,
            date: date,
            feature: feature,
            source: source,
            turns: turns,
            status: status,
            problem: problem,
            seconds: seconds
        )
        return (take, bytes)
    }

    private func url(_ id: UUID, _ ext: String) -> URL {
        directory.appendingPathComponent(id.uuidString).appendingPathExtension(ext)
    }

    /// Returns actual `.pcm` file size in bytes, or `-1` if the file does not exist.
    private func actualPCMBytes(_ id: UUID) -> Int64 {
        var st = stat()
        guard stat(url(id, "pcm").path, &st) == 0 else { return -1 }
        return Int64(st.st_size)
    }

    private func directoryExists() -> Bool {
        var st = stat()
        return stat(directory.path, &st) == 0
    }

    private func openHandleLocked(for id: UUID) throws -> FileHandle {
        if let existing = openHandles[id] {
            return existing
        }
        let handle = try FileHandle(forWritingTo: url(id, "pcm"))
        do {
            try handle.seekToEnd()
        } catch {
            try? handle.close()
            throw error
        }
        openHandles[id] = handle
        return handle
    }

    private func closeHandleLocked(_ id: UUID) {
        lastSyncUptimeByTake.removeValue(forKey: id)
        if let handle = openHandles.removeValue(forKey: id) {
            try? handle.synchronize()
            try? handle.close()
        }
    }

    @discardableResult
    private func removeLocked(_ id: UUID, db: SQLiteDatabase?) -> Bool {
        closeHandleLocked(id)
        do {
            try removeItem(url(id, "pcm"))
        } catch let error as CocoaError where error.code == .fileNoSuchFile {
            // The audio was already removed.
        } catch {
            return false
        }
        // Clean up any legacy sidecar if still present.
        try? removeItem(url(id, "json"))
        if let db, let stmt = try? db.prepare("DELETE FROM takes WHERE id = ?;") {
            stmt.bind(1, text: id.uuidString)
            try? stmt.stepDone()
        }
        audioIDsCache?.remove(id)
        unsentCache = nil
        return true
    }
}
