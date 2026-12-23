import Foundation

/// Per-session processing timing & model telemetry persisted alongside a `HistoryEntry`.
public struct HistoryPerformanceMetrics: Codable, Equatable, Sendable {
    public var totalMs: Int
    public var dspMs: Int?
    public var asrMs: Int?
    public var llmMs: Int?
    public var speechEngine: String?
    public var llmProvider: String?
    public var path: String?
    public var headStart: String?
    public var tokPerSec: Double?
    public var rtf: Double?
    public var ttftMs: Int?
    public var chunks: Int?

    public init(
        totalMs: Int,
        dspMs: Int? = nil,
        asrMs: Int? = nil,
        llmMs: Int? = nil,
        speechEngine: String? = nil,
        llmProvider: String? = nil,
        path: String? = nil,
        headStart: String? = nil,
        tokPerSec: Double? = nil,
        rtf: Double? = nil,
        ttftMs: Int? = nil,
        chunks: Int? = nil
    ) {
        self.totalMs = max(0, totalMs)
        self.dspMs = dspMs.map { max(0, $0) }
        self.asrMs = asrMs.map { max(0, $0) }
        self.llmMs = llmMs.map { max(0, $0) }
        self.speechEngine = speechEngine
        self.llmProvider = llmProvider
        self.path = path
        self.headStart = headStart
        self.tokPerSec = tokPerSec
        self.rtf = rtf
        self.ttftMs = ttftMs.map { max(0, $0) }
        self.chunks = chunks.map { max(0, $0) }
    }
}

/// Pure formatting helpers for compact History performance pills and breakdown tiles.
public enum HistoryPerformanceFormatter {
    public static func formatDuration(ms: Int) -> String {
        let clamped = max(0, ms)
        if clamped < 1_000 {
            return "\(clamped)ms"
        }
        let seconds = Double(clamped) / 1000.0
        if seconds < 100.0 {
            return String(format: "%.1fs", seconds)
        }
        return String(format: "%.0fs", seconds)
    }

    public static func inlinePill(for metrics: HistoryPerformanceMetrics, chinese: Bool) -> String {
        var parts: [String] = [
            "\(chinese ? "总" : "Total") \(formatDuration(ms: metrics.totalMs))"
        ]
        if let asrMs = metrics.asrMs {
            parts.append("ASR \(formatDuration(ms: asrMs))")
        }
        if let llmMs = metrics.llmMs {
            parts.append("LLM \(formatDuration(ms: llmMs))")
        }
        return parts.joined(separator: " · ")
    }
}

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
    /// Measured 10th-percentile ambient noise floor in dBFS (real acoustic telemetry).
    public var noiseFloorDB: Double?
    /// Measured 90th-percentile speech level in dBFS (real acoustic telemetry).
    public var speechLevelDB: Double?
    /// Per-stage latency & engine telemetry (DSP / ASR / LLM / Total).
    public var metrics: HistoryPerformanceMetrics?

    public init(id: UUID = UUID(), date: Date = Date(), feature: Feature, speech: String, source: String = "",
                result: String, title: String = "", warning: String = "", seconds: Double = 0, audioID: UUID? = nil,
                noiseFloorDB: Double? = nil, speechLevelDB: Double? = nil, metrics: HistoryPerformanceMetrics? = nil) {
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
        self.noiseFloorDB = noiseFloorDB
        self.speechLevelDB = speechLevelDB
        self.metrics = metrics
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
        noiseFloorDB = try values.decodeIfPresent(Double.self, forKey: .noiseFloorDB)
        speechLevelDB = try values.decodeIfPresent(Double.self, forKey: .speechLevelDB)
        metrics = try values.decodeIfPresent(HistoryPerformanceMetrics.self, forKey: .metrics)
    }
}

/// A single SQLite-backed page of history entries matching an optional feature filter & search query.
public struct HistoryPage: Equatable, Sendable {
    public let entries: [HistoryEntry]
    public let totalMatching: Int
    public let hasMore: Bool

    public init(entries: [HistoryEntry], totalMatching: Int, hasMore: Bool) {
        self.entries = entries
        self.totalMatching = totalMatching
        self.hasMore = hasMore
    }
}

/// High-performance SQLite3 WAL history store (newest first, bounded by `limit`).
///
/// Automatically and losslessly migrates legacy `history.json` files on first open
/// (or whenever an external `history.json` appears), then performs O(1) WAL writes
/// instead of rewriting the full JSON array on every dictation.
public final class HistoryStore: @unchecked Sendable {
    private let directory: URL
    private let dbURL: URL
    private let legacyURL: URL
    private let limit: Int
    private let lock = NSLock()
    private let decoder: JSONDecoder
    private var db: SQLiteDatabase?
    private var cached: [HistoryEntry]?
    private var cachedDataVersion: Int64?
    private var nextSeq: Int64 = 1

    public init(directory: URL, limit: Int = 500) {
        self.directory = directory
        self.dbURL = directory.appendingPathComponent("history.sqlite3")
        self.legacyURL = directory.appendingPathComponent("history.json")
        self.limit = max(limit, 1)
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        self.decoder = decoder
    }

    public func entries() -> [HistoryEntry] {
        lock.withLock {
            let legacyPresent = fileExists(legacyURL)
            let dbPresent = fileExists(dbURL)
            if !legacyPresent {
                if let db, let cached, let ver = cachedDataVersion, db.dataVersion() == ver {
                    return cached
                }
                if !dbPresent {
                    cached = []
                    return []
                }
            }
            do {
                let db = try ensureDBLocked()
                if legacyPresent {
                    _ = try migrateLegacyJSONLocked(db: db, moveCorruptAside: false)
                }
                let list = try fetchAllLocked(db: db)
                cached = list
                cachedDataVersion = db.dataVersion()
                return list
            } catch {
                return cached ?? []
            }
        }
    }

    /// Returns a single paginated slice from SQLite (`LIMIT` / `OFFSET`), pushing both
    /// feature filtering and case-insensitive substring search directly into SQLite across
    /// the entire stored history without loading all rows into memory.
    public func page(
        feature: Feature? = nil,
        search: String = "",
        limit pageLimit: Int = 40,
        offset: Int = 0
    ) -> HistoryPage {
        lock.withLock {
            let safeLimit = max(1, pageLimit)
            let safeOffset = max(0, offset)
            let legacyPresent = fileExists(legacyURL)
            if !legacyPresent && !fileExists(dbURL) {
                return HistoryPage(entries: [], totalMatching: 0, hasMore: false)
            }
            do {
                let db = try ensureDBLocked()
                if legacyPresent {
                    _ = try migrateLegacyJSONLocked(db: db, moveCorruptAside: false)
                }
                let trimmed = search.trimmingCharacters(in: .whitespacesAndNewlines)
                var clauses: [String] = []
                if feature != nil {
                    clauses.append("feature = ?")
                }
                if !trimmed.isEmpty {
                    clauses.append("(result LIKE ? ESCAPE '\\' OR title LIKE ? ESCAPE '\\' OR speech LIKE ? ESCAPE '\\' OR source LIKE ? ESCAPE '\\')")
                }
                let whereSQL = clauses.isEmpty ? "" : "WHERE " + clauses.joined(separator: " AND ")

                let likePattern = trimmed.isEmpty ? nil : "%\(Self.escapeLike(trimmed))%"

                let countStmt = try db.prepare("SELECT COUNT(*) FROM history \(whereSQL);")
                var bindIdx: Int32 = 1
                if let feature {
                    countStmt.bind(bindIdx, text: feature.rawValue)
                    bindIdx += 1
                }
                if let likePattern {
                    for _ in 0..<4 {
                        countStmt.bind(bindIdx, text: likePattern)
                        bindIdx += 1
                    }
                }
                let totalMatching = (try countStmt.stepRow()) ? Int(countStmt.columnInt64(0) ?? 0) : 0
                guard totalMatching > 0, safeOffset < totalMatching else {
                    return HistoryPage(entries: [], totalMatching: totalMatching, hasMore: false)
                }

                let stmt = try db.prepare("""
                    SELECT id, date, feature, speech, source, result, title, warning, seconds, audio_id, noise_floor_db, speech_level_db, metrics_json
                    FROM history
                    \(whereSQL)
                    ORDER BY seq DESC
                    LIMIT ? OFFSET ?;
                    """)
                bindIdx = 1
                if let feature {
                    stmt.bind(bindIdx, text: feature.rawValue)
                    bindIdx += 1
                }
                if let likePattern {
                    for _ in 0..<4 {
                        stmt.bind(bindIdx, text: likePattern)
                        bindIdx += 1
                    }
                }
                stmt.bind(bindIdx, int64: Int64(safeLimit))
                stmt.bind(bindIdx + 1, int64: Int64(safeOffset))

                let rows = try readEntries(from: stmt)
                return HistoryPage(
                    entries: rows,
                    totalMatching: totalMatching,
                    hasMore: safeOffset + rows.count < totalMatching
                )
            } catch {
                return HistoryPage(entries: [], totalMatching: 0, hasMore: false)
            }
        }
    }

    /// Returns the number of currently stored rows in the `history` table (distinct from
    /// lifetime cumulative `history_stats.total_sessions`, which is preserved across deletions/trims).
    public func totalCount() -> Int {
        lock.withLock {
            let legacyPresent = fileExists(legacyURL)
            if !legacyPresent && !fileExists(dbURL) { return 0 }
            do {
                let db = try ensureDBLocked()
                if legacyPresent {
                    _ = try migrateLegacyJSONLocked(db: db, moveCorruptAside: false)
                }
                let stmt = try db.prepare("SELECT COUNT(*) FROM history;")
                return (try stmt.stepRow()) ? Int(stmt.columnInt64(0) ?? 0) : 0
            } catch {
                return 0
            }
        }
    }

    /// Returns the newest `count` history entries (e.g. top 3 for VoiceView) without loading the full table.
    public func recent(_ count: Int = 3) -> [HistoryEntry] {
        page(feature: nil, search: "", limit: max(1, count), offset: 0).entries
    }

    /// Reads precomputed `VoiceInsights` in O(1) from the single-row materialized `history_stats`
    /// table (zero row scan — maintained transactionally on every insert, replace, delete, trim, and clear).
    public func summarizeInsights() -> VoiceInsights {
        lock.withLock {
            let legacyPresent = fileExists(legacyURL)
            if !legacyPresent && !fileExists(dbURL) {
                return VoiceInsights.summarize([])
            }
            do {
                let db = try ensureDBLocked()
                if legacyPresent {
                    _ = try migrateLegacyJSONLocked(db: db, moveCorruptAside: false)
                }
                let stmt = try db.prepare("""
                    SELECT total_sessions, total_units, total_seconds, longest_seconds, noisy_rescues, whisper_sessions
                    FROM history_stats
                    WHERE id = 1;
                    """)
                guard try stmt.stepRow() else {
                    return VoiceInsights.summarize([])
                }
                let totalSessions = max(0, Int(stmt.columnInt64(0) ?? 0))
                let totalUnits = max(0, Int(stmt.columnInt64(1) ?? 0))
                let totalSeconds = max(0.0, stmt.columnDouble(2) ?? 0.0)
                let longestSeconds = max(0.0, stmt.columnDouble(3) ?? 0.0)
                let noisyRescues = max(0, Int(stmt.columnInt64(4) ?? 0))
                let whisperSessions = max(0, Int(stmt.columnInt64(5) ?? 0))
                let typingMinutes = Double(totalUnits) / 38.0
                let speakingMinutes = totalSeconds / 60.0
                let savedMinutes = max(0, Int((typingMinutes - speakingMinutes).rounded()))
                let multiplier: Double?
                if totalSeconds >= 10, totalUnits >= 15 {
                    let raw = (Double(totalUnits) / (totalSeconds / 60.0)) / 38.0
                    multiplier = raw >= 1.2 ? min(6.0, (raw * 10.0).rounded() / 10.0) : nil
                } else {
                    multiplier = nil
                }
                return VoiceInsights(
                    totalSessions: totalSessions,
                    totalWordsOrChars: totalUnits,
                    totalSeconds: totalSeconds,
                    longestSeconds: longestSeconds,
                    noisyRescues: noisyRescues,
                    whisperSessions: whisperSessions,
                    estimatedMinutesSaved: savedMinutes,
                    speedMultiplier: multiplier
                )
            } catch {
                return VoiceInsights.summarize([])
            }
        }
    }

    private static func escapeLike(_ query: String) -> String {
        query
            .replacingOccurrences(of: "\\", with: "\\\\")
            .replacingOccurrences(of: "%", with: "\\%")
            .replacingOccurrences(of: "_", with: "\\_")
    }

    @discardableResult
    public func add(_ entry: HistoryEntry) throws -> [HistoryEntry] {
        try addAll([entry])
    }

    /// Inserts one or more entries (ordered oldest → newest) inside a single SQLite WAL transaction.
    @discardableResult
    public func addAll(_ entries: [HistoryEntry]) throws -> [HistoryEntry] {
        try lock.withLock {
            let db = try ensureDBLocked()
            if fileExists(legacyURL) {
                _ = try migrateLegacyJSONLocked(db: db, moveCorruptAside: true)
            }
            let validCache = validCacheLocked(db: db)
            guard !entries.isEmpty else {
                return validCache ?? []
            }
            try db.withTransaction {
                let insertStmt = try db.prepare("""
                    INSERT OR REPLACE INTO history
                    (id, seq, date, feature, speech, source, result, title, warning, seconds, audio_id, noise_floor_db, speech_level_db, unit_count, is_noisy, is_whisper, metrics_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """)
                var deltaSessions: Int64 = 0
                var deltaUnits: Int64 = 0
                var deltaSeconds: Double = 0
                var deltaNoisy: Int64 = 0
                var deltaWhisper: Int64 = 0
                var maxAddedSeconds: Double = 0

                for entry in entries {
                    if let old = try fetchRowMetricsLocked(id: entry.id, db: db) {
                        deltaSessions -= 1
                        deltaUnits -= old.units
                        deltaSeconds -= old.seconds
                        deltaNoisy -= old.isNoisy
                        deltaWhisper -= old.isWhisper
                    }
                    let m = Self.rowMetrics(for: entry)
                    let seq = nextSeq
                    nextSeq += 1
                    insertStmt.reset()
                    bind(entry, seq: seq, metrics: m, to: insertStmt)
                    try insertStmt.stepDone()

                    deltaSessions += 1
                    deltaUnits += m.units
                    deltaSeconds += m.seconds
                    deltaNoisy += m.isNoisy
                    deltaWhisper += m.isWhisper
                    if m.seconds > maxAddedSeconds { maxAddedSeconds = m.seconds }
                }
                try applyStatsDeltaLocked(
                    db: db,
                    deltaSessions: deltaSessions,
                    deltaUnits: deltaUnits,
                    deltaSeconds: deltaSeconds,
                    deltaNoisy: deltaNoisy,
                    deltaWhisper: deltaWhisper,
                    candidateLongest: maxAddedSeconds
                )
                try trimLocked(db: db)
            }
            if var current = validCache {
                for entry in entries {
                    if let existingIdx = current.firstIndex(where: { $0.id == entry.id }) {
                        current.remove(at: existingIdx)
                    }
                    current.insert(entry, at: 0)
                }
                if current.count > limit {
                    current.removeLast(current.count - limit)
                }
                cached = current
                cachedDataVersion = db.dataVersion()
                return current
            }
            cached = nil
            cachedDataVersion = nil
            return []
        }
    }

    @discardableResult
    public func replace(_ entry: HistoryEntry) throws -> [HistoryEntry] {
        try lock.withLock {
            let db = try ensureDBLocked()
            if fileExists(legacyURL) {
                _ = try migrateLegacyJSONLocked(db: db, moveCorruptAside: true)
            }
            let validCache = validCacheLocked(db: db)
            try db.withTransaction {
                let newM = Self.rowMetrics(for: entry)
                if let oldM = try fetchRowMetricsLocked(id: entry.id, db: db) {
                    let stmt = try db.prepare("""
                        UPDATE history
                        SET date = ?, feature = ?, speech = ?, source = ?, result = ?, title = ?,
                            warning = ?, seconds = ?, audio_id = ?, noise_floor_db = ?, speech_level_db = ?,
                            unit_count = ?, is_noisy = ?, is_whisper = ?, metrics_json = ?
                        WHERE id = ?;
                        """)
                    stmt.bind(1, double: entry.date.timeIntervalSinceReferenceDate)
                    stmt.bind(2, text: entry.feature.rawValue)
                    stmt.bind(3, text: entry.speech)
                    stmt.bind(4, text: entry.source)
                    stmt.bind(5, text: entry.result)
                    stmt.bind(6, text: entry.title)
                    stmt.bind(7, text: entry.warning)
                    stmt.bind(8, double: entry.seconds)
                    stmt.bind(9, text: entry.audioID?.uuidString)
                    stmt.bind(10, double: entry.noiseFloorDB)
                    stmt.bind(11, double: entry.speechLevelDB)
                    stmt.bind(12, int64: newM.units)
                    stmt.bind(13, int64: newM.isNoisy)
                    stmt.bind(14, int64: newM.isWhisper)
                    stmt.bind(15, text: Self.encodeMetrics(entry.metrics))
                    stmt.bind(16, text: entry.id.uuidString)
                    try stmt.stepDone()

                    try applyStatsDeltaLocked(
                        db: db,
                        deltaSessions: 0,
                        deltaUnits: newM.units - oldM.units,
                        deltaSeconds: newM.seconds - oldM.seconds,
                        deltaNoisy: newM.isNoisy - oldM.isNoisy,
                        deltaWhisper: newM.isWhisper - oldM.isWhisper,
                        candidateLongest: newM.seconds
                    )
                } else {
                    let insertStmt = try db.prepare("""
                        INSERT INTO history
                        (id, seq, date, feature, speech, source, result, title, warning, seconds, audio_id, noise_floor_db, speech_level_db, unit_count, is_noisy, is_whisper, metrics_json)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """)
                    let seq = nextSeq
                    nextSeq += 1
                    bind(entry, seq: seq, metrics: newM, to: insertStmt)
                    try insertStmt.stepDone()
                    try applyStatsDeltaLocked(
                        db: db,
                        deltaSessions: 1,
                        deltaUnits: newM.units,
                        deltaSeconds: newM.seconds,
                        deltaNoisy: newM.isNoisy,
                        deltaWhisper: newM.isWhisper,
                        candidateLongest: newM.seconds
                    )
                    try trimLocked(db: db)
                }
            }
            if var current = validCache {
                if let idx = current.firstIndex(where: { $0.id == entry.id }) {
                    current[idx] = entry
                } else {
                    current.insert(entry, at: 0)
                    if current.count > limit {
                        current.removeLast(current.count - limit)
                    }
                }
                cached = current
                cachedDataVersion = db.dataVersion()
                return current
            }
            cached = nil
            cachedDataVersion = nil
            return []
        }
    }

    @discardableResult
    public func delete(_ ids: Set<UUID>) throws -> [HistoryEntry] {
        try lock.withLock {
            let db = try ensureDBLocked()
            if fileExists(legacyURL) {
                _ = try migrateLegacyJSONLocked(db: db, moveCorruptAside: true)
            }
            let validCache = validCacheLocked(db: db)
            if !ids.isEmpty {
                // Deleting individual history rows preserves lifetime cumulative `history_stats`;
                // only an explicit `resetLifetimeStats()` resets lifetime speaking milestones.
                try db.withTransaction {
                    let stmt = try db.prepare("DELETE FROM history WHERE id = ?;")
                    for id in ids {
                        stmt.reset()
                        stmt.bind(1, text: id.uuidString)
                        try stmt.stepDone()
                    }
                }
            }
            if var current = validCache {
                if !ids.isEmpty {
                    current.removeAll { ids.contains($0.id) }
                }
                cached = current
                cachedDataVersion = db.dataVersion()
                return current
            }
            cached = nil
            cachedDataVersion = nil
            return []
        }
    }

    /// Removes all rows from the `history` table while intentionally preserving lifetime
    /// cumulative `history_stats` (`VoiceInsights` milestones). Call `resetLifetimeStats()`
    /// explicitly when performing a full data & milestone reset.
    @discardableResult
    public func clear() throws -> [HistoryEntry] {
        try lock.withLock {
            let db = try ensureDBLocked()
            if fileExists(legacyURL) {
                _ = try migrateLegacyJSONLocked(db: db, moveCorruptAside: true)
            }
            try db.withTransaction {
                try db.exec("DELETE FROM history;")
            }
            cached = []
            cachedDataVersion = db.dataVersion()
            return []
        }
    }

    /// Permanently zeroes the materialized lifetime `history_stats` row (`VoiceInsights` milestones).
    /// Separate from `clear()` so deleting or clearing history transcripts never wipes lifetime milestones.
    public func resetLifetimeStats() throws {
        try lock.withLock {
            let db = try ensureDBLocked()
            if fileExists(legacyURL) {
                _ = try migrateLegacyJSONLocked(db: db, moveCorruptAside: true)
            }
            try db.withTransaction {
                try resetStatsRowLocked(db: db)
            }
            cachedDataVersion = db.dataVersion()
        }
    }

    // MARK: - SQLite Internals

    private struct RowMetrics {
        let units: Int64
        let seconds: Double
        let isNoisy: Int64
        let isWhisper: Int64
    }

    private static func rowMetrics(for entry: HistoryEntry) -> RowMetrics {
        let text = entry.result.trimmingCharacters(in: .whitespacesAndNewlines)
        let units = Int64(VoiceInsights.countUnits(text))
        let secs = max(0.0, entry.seconds)
        let isNoisy: Int64 = (entry.noiseFloorDB.map { $0 > -45.0 } == true) ? 1 : 0
        let isWhisper: Int64 = (isNoisy == 0 && entry.speechLevelDB.map { $0 < -36.0 } == true && (entry.noiseFloorDB ?? -60.0) < -50.0) ? 1 : 0
        return RowMetrics(units: units, seconds: secs, isNoisy: isNoisy, isWhisper: isWhisper)
    }

    private func ensureDBLocked() throws -> SQLiteDatabase {
        if let db { return db }
        let database = try SQLiteDatabase(url: dbURL)
        try database.exec("""
            CREATE TABLE IF NOT EXISTS history (
                id TEXT PRIMARY KEY NOT NULL,
                seq INTEGER NOT NULL,
                date REAL NOT NULL,
                feature TEXT NOT NULL,
                speech TEXT NOT NULL,
                source TEXT NOT NULL,
                result TEXT NOT NULL,
                title TEXT NOT NULL,
                warning TEXT NOT NULL,
                seconds REAL NOT NULL,
                audio_id TEXT,
                noise_floor_db REAL,
                speech_level_db REAL,
                unit_count INTEGER NOT NULL DEFAULT 0,
                is_noisy INTEGER NOT NULL DEFAULT 0,
                is_whisper INTEGER NOT NULL DEFAULT 0,
                metrics_json TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_history_seq ON history(seq DESC);
            CREATE INDEX IF NOT EXISTS idx_history_feature_seq ON history(feature, seq DESC);
            CREATE TABLE IF NOT EXISTS history_stats (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                total_sessions INTEGER NOT NULL DEFAULT 0,
                total_units INTEGER NOT NULL DEFAULT 0,
                total_seconds REAL NOT NULL DEFAULT 0,
                longest_seconds REAL NOT NULL DEFAULT 0,
                noisy_rescues INTEGER NOT NULL DEFAULT 0,
                whisper_sessions INTEGER NOT NULL DEFAULT 0
            );
            """)

        // Seamless upgrade for Build 79/80 SQLite databases created before materialized stats columns.
        let colsStmt = try database.prepare("PRAGMA table_info(history);")
        var columns: Set<String> = []
        while try colsStmt.stepRow() {
            if let name = colsStmt.columnText(1) { columns.insert(name) }
        }
        var migratedSchema = false
        if !columns.contains("unit_count") {
            try database.exec("ALTER TABLE history ADD COLUMN unit_count INTEGER NOT NULL DEFAULT 0;")
            migratedSchema = true
        }
        if !columns.contains("is_noisy") {
            try database.exec("ALTER TABLE history ADD COLUMN is_noisy INTEGER NOT NULL DEFAULT 0;")
            migratedSchema = true
        }
        if !columns.contains("is_whisper") {
            try database.exec("ALTER TABLE history ADD COLUMN is_whisper INTEGER NOT NULL DEFAULT 0;")
            migratedSchema = true
        }
        if !columns.contains("metrics_json") {
            try database.exec("ALTER TABLE history ADD COLUMN metrics_json TEXT;")
        }

        let statsCheck = try database.prepare("SELECT 1 FROM history_stats WHERE id = 1;")
        let hasStatsRow = try statsCheck.stepRow()
        if migratedSchema || !hasStatsRow {
            try database.withTransaction {
                if migratedSchema {
                    try backfillRowMetricsLocked(db: database)
                }
                try rebuildStatsLocked(db: database)
            }
        }

        let seqStmt = try database.prepare("SELECT COALESCE(MAX(seq), 0) FROM history;")
        if try seqStmt.stepRow() {
            nextSeq = (seqStmt.columnInt64(0) ?? 0) + 1
        }
        self.db = database
        return database
    }

    private func bind(_ entry: HistoryEntry, seq: Int64, metrics: RowMetrics, to stmt: SQLiteDatabase.Statement) {
        stmt.bind(1, text: entry.id.uuidString)
        stmt.bind(2, int64: seq)
        stmt.bind(3, double: entry.date.timeIntervalSinceReferenceDate)
        stmt.bind(4, text: entry.feature.rawValue)
        stmt.bind(5, text: entry.speech)
        stmt.bind(6, text: entry.source)
        stmt.bind(7, text: entry.result)
        stmt.bind(8, text: entry.title)
        stmt.bind(9, text: entry.warning)
        stmt.bind(10, double: entry.seconds)
        stmt.bind(11, text: entry.audioID?.uuidString)
        stmt.bind(12, double: entry.noiseFloorDB)
        stmt.bind(13, double: entry.speechLevelDB)
        stmt.bind(14, int64: metrics.units)
        stmt.bind(15, int64: metrics.isNoisy)
        stmt.bind(16, int64: metrics.isWhisper)
        stmt.bind(17, text: Self.encodeMetrics(entry.metrics))
    }

    private static func encodeMetrics(_ metrics: HistoryPerformanceMetrics?) -> String? {
        guard let metrics, let data = try? JSONEncoder().encode(metrics) else { return nil }
        return String(data: data, encoding: .utf8)
    }

    private static func decodeMetrics(_ json: String?) -> HistoryPerformanceMetrics? {
        guard let json, !json.isEmpty, let data = json.data(using: .utf8) else { return nil }
        return try? JSONDecoder().decode(HistoryPerformanceMetrics.self, from: data)
    }

    private func fetchRowMetricsLocked(id: UUID, db: SQLiteDatabase) throws -> RowMetrics? {
        let stmt = try db.prepare("SELECT unit_count, seconds, is_noisy, is_whisper FROM history WHERE id = ? LIMIT 1;")
        stmt.bind(1, text: id.uuidString)
        guard try stmt.stepRow() else { return nil }
        return RowMetrics(
            units: stmt.columnInt64(0) ?? 0,
            seconds: max(0.0, stmt.columnDouble(1) ?? 0.0),
            isNoisy: stmt.columnInt64(2) ?? 0,
            isWhisper: stmt.columnInt64(3) ?? 0
        )
    }

    private func resetStatsRowLocked(db: SQLiteDatabase) throws {
        try db.exec("""
            INSERT OR REPLACE INTO history_stats
            (id, total_sessions, total_units, total_seconds, longest_seconds, noisy_rescues, whisper_sessions)
            VALUES (1, 0, 0, 0, 0, 0, 0);
            """)
    }

    private func applyStatsDeltaLocked(
        db: SQLiteDatabase,
        deltaSessions: Int64,
        deltaUnits: Int64,
        deltaSeconds: Double,
        deltaNoisy: Int64,
        deltaWhisper: Int64,
        candidateLongest: Double
    ) throws {
        let updateStmt = try db.prepare("""
            UPDATE history_stats
            SET total_sessions = MAX(0, total_sessions + ?),
                total_units = MAX(0, total_units + ?),
                total_seconds = MAX(0.0, total_seconds + ?),
                longest_seconds = MAX(longest_seconds, ?),
                noisy_rescues = MAX(0, noisy_rescues + ?),
                whisper_sessions = MAX(0, whisper_sessions + ?)
            WHERE id = 1;
            """)
        updateStmt.bind(1, int64: deltaSessions)
        updateStmt.bind(2, int64: deltaUnits)
        updateStmt.bind(3, double: deltaSeconds)
        updateStmt.bind(4, double: candidateLongest)
        updateStmt.bind(5, int64: deltaNoisy)
        updateStmt.bind(6, int64: deltaWhisper)
        try updateStmt.stepDone()
    }

    private func backfillRowMetricsLocked(db: SQLiteDatabase) throws {
        let sel = try db.prepare("SELECT id, result, seconds, noise_floor_db, speech_level_db FROM history;")
        var updates: [(String, RowMetrics)] = []
        while try sel.stepRow() {
            guard let id = sel.columnText(0) else { continue }
            let result = (sel.columnText(1) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            let secs = max(0.0, sel.columnDouble(2) ?? 0.0)
            let floor = sel.columnDouble(3)
            let speech = sel.columnDouble(4)
            let isNoisy: Int64 = (floor.map { $0 > -45.0 } == true) ? 1 : 0
            let isWhisper: Int64 = (isNoisy == 0 && speech.map { $0 < -36.0 } == true && (floor ?? -60.0) < -50.0) ? 1 : 0
            updates.append((id, RowMetrics(units: Int64(VoiceInsights.countUnits(result)), seconds: secs, isNoisy: isNoisy, isWhisper: isWhisper)))
        }
        let upd = try db.prepare("UPDATE history SET unit_count = ?, is_noisy = ?, is_whisper = ? WHERE id = ?;")
        for (id, m) in updates {
            upd.reset()
            upd.bind(1, int64: m.units)
            upd.bind(2, int64: m.isNoisy)
            upd.bind(3, int64: m.isWhisper)
            upd.bind(4, text: id)
            try upd.stepDone()
        }
    }

    private func rebuildStatsLocked(db: SQLiteDatabase) throws {
        try db.exec("""
            INSERT OR REPLACE INTO history_stats
            (id, total_sessions, total_units, total_seconds, longest_seconds, noisy_rescues, whisper_sessions)
            SELECT
                1,
                COUNT(*),
                COALESCE(SUM(unit_count), 0),
                COALESCE(SUM(MAX(0.0, seconds)), 0.0),
                COALESCE(MAX(MAX(0.0, seconds)), 0.0),
                COALESCE(SUM(is_noisy), 0),
                COALESCE(SUM(is_whisper), 0)
            FROM history;
            """)
    }

    private func trimLocked(db: SQLiteDatabase) throws {
        // Trimming old rows beyond `limit` intentionally preserves lifetime cumulative `history_stats`.
        let trimStmt = try db.prepare("""
            DELETE FROM history
            WHERE id NOT IN (
                SELECT id FROM history ORDER BY seq DESC LIMIT ?
            );
            """)
        trimStmt.bind(1, int64: Int64(limit))
        try trimStmt.stepDone()
    }

    private func fetchAllLocked(db: SQLiteDatabase) throws -> [HistoryEntry] {
        let stmt = try db.prepare("""
            SELECT id, date, feature, speech, source, result, title, warning, seconds, audio_id, noise_floor_db, speech_level_db, metrics_json
            FROM history
            ORDER BY seq DESC
            LIMIT ?;
            """)
        stmt.bind(1, int64: Int64(limit))
        return try readEntries(from: stmt)
    }

    private func readEntries(from stmt: SQLiteDatabase.Statement) throws -> [HistoryEntry] {
        var out: [HistoryEntry] = []
        while try stmt.stepRow() {
            guard let idStr = stmt.columnText(0), let id = UUID(uuidString: idStr) else { continue }
            let date = Date(timeIntervalSinceReferenceDate: stmt.columnDouble(1) ?? 0)
            let feature = Feature(rawValue: stmt.columnText(2) ?? "") ?? .transcribe
            let speech = stmt.columnText(3) ?? ""
            let source = stmt.columnText(4) ?? ""
            let result = stmt.columnText(5) ?? ""
            let title = stmt.columnText(6) ?? ""
            let warning = stmt.columnText(7) ?? ""
            let seconds = stmt.columnDouble(8) ?? 0
            let audioID = stmt.columnText(9).flatMap(UUID.init(uuidString:))
            let noiseFloorDB = stmt.columnDouble(10)
            let speechLevelDB = stmt.columnDouble(11)
            let metrics = Self.decodeMetrics(stmt.columnText(12))
            out.append(HistoryEntry(
                id: id,
                date: date,
                feature: feature,
                speech: speech,
                source: source,
                result: result,
                title: title,
                warning: warning,
                seconds: seconds,
                audioID: audioID,
                noiseFloorDB: noiseFloorDB,
                speechLevelDB: speechLevelDB,
                metrics: metrics
            ))
        }
        return out
    }

    /// Migrates a legacy `history.json` file into SQLite inside one atomic transaction.
    /// Corrupt JSON is moved aside to `history.broken.json` when `moveCorruptAside` is true.
    @discardableResult
    private func migrateLegacyJSONLocked(db: SQLiteDatabase, moveCorruptAside: Bool) throws -> Bool {
        let data: Data
        do {
            data = try Data(contentsOf: legacyURL)
        } catch let error as CocoaError where error.code == .fileReadNoSuchFile {
            return false
        } catch let error as NSError where error.domain == NSPOSIXErrorDomain && error.code == Int(ENOENT) {
            return false
        }
        let decoded: [HistoryEntry]
        do {
            decoded = try decoder.decode([HistoryEntry].self, from: data)
        } catch {
            if moveCorruptAside {
                let aside = legacyURL.deletingPathExtension().appendingPathExtension("broken.json")
                try? FileManager.default.removeItem(at: aside)
                try? FileManager.default.moveItem(at: legacyURL, to: aside)
                return false
            }
            return false
        }

        // Preserve exact order of `history.json` (index 0 = newest).
        let bounded = Array(decoded.prefix(limit))
        try db.withTransaction {
            try db.exec("DELETE FROM history;")
            let insertStmt = try db.prepare("""
                INSERT OR REPLACE INTO history
                (id, seq, date, feature, speech, source, result, title, warning, seconds, audio_id, noise_floor_db, speech_level_db, unit_count, is_noisy, is_whisper)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """)
            for (idx, entry) in bounded.enumerated() {
                let seq = Int64(bounded.count - idx)
                insertStmt.reset()
                bind(entry, seq: seq, metrics: Self.rowMetrics(for: entry), to: insertStmt)
                try insertStmt.stepDone()
            }
            nextSeq = Int64(bounded.count) + 1
            try rebuildStatsLocked(db: db)
        }
        try? FileManager.default.removeItem(at: legacyURL)
        cached = nil
        return true
    }

    private func validCacheLocked(db: SQLiteDatabase) -> [HistoryEntry]? {
        guard let cached, let ver = cachedDataVersion, db.dataVersion() == ver else {
            self.cached = nil
            self.cachedDataVersion = nil
            return nil
        }
        return cached
    }

    private func fileExists(_ url: URL) -> Bool {
        var st = stat()
        return stat(url.path, &st) == 0
    }
}
