import Foundation
import VoxtBridge
import KotoSessionKit

public extension KotoMeetingSummary {
    /// True when actual summary text, takeaways, or action items exist (distinct from `hasMeetingView`,
    /// which is also true for diarized-only recordings without a summary).
    var hasSummaryContent: Bool {
        !body.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            || !takeaways.isEmpty
            || !todos.isEmpty
    }

    /// True when non-summary metadata (diarization, speaker roster, notes, send receipts, refinement tag)
    /// exists and must be retained when clearing a summary.
    var hasNonSummaryData: Bool {
        !segments.isEmpty
            || !roster.bindings.isEmpty
            || !sentReceipts.isEmpty
            || !notes.isEmpty
            || (refinedBy?.isEmpty == false)
    }

    /// Clears summary text, title, takeaways, todos, and saved versions while preserving transcript
    /// segments, speaker roster, notes, send receipts, and refinement provenance.
    mutating func clearSummary() {
        title = ""
        body = ""
        takeaways = []
        todos = []
        generatedAt = nil
        versions = []
        activeVersionID = nil
    }

    /// Returns a copy carrying only summary-level payload fields (for storage in the `artifacts` table)
    /// without duplicating recording-level diarization, roster, notes, or refinement tags.
    func summaryOnlyCopy() -> KotoMeetingSummary {
        KotoMeetingSummary(
            title: title,
            body: body,
            takeaways: takeaways,
            todos: todos,
            generatedAt: generatedAt,
            refinedBy: nil,
            segments: [],
            roster: KotoSpeakerRoster(),
            sentReceipts: sentReceipts,
            notes: [],
            versions: versions,
            activeVersionID: activeVersionID
        )
    }

    /// Overlays recording-level metadata (diarization, roster, notes, refinement provenance, and
    /// recording receipts) onto this summary payload for unified dual-tab display.
    func mergingRecordingMetadata(from recordingMeeting: KotoMeetingSummary?) -> KotoMeetingSummary {
        guard let recordingMeeting else { return self }
        var merged = self
        if merged.segments.isEmpty { merged.segments = recordingMeeting.segments }
        if merged.roster.bindings.isEmpty { merged.roster = recordingMeeting.roster }
        if merged.notes.isEmpty { merged.notes = recordingMeeting.notes }
        if merged.refinedBy == nil { merged.refinedBy = recordingMeeting.refinedBy }
        if !recordingMeeting.sentReceipts.isEmpty {
            let existingIDs = Set(merged.sentReceipts.map(\.id))
            merged.sentReceipts.append(contentsOf: recordingMeeting.sentReceipts.filter { !existingIDs.contains($0.id) })
        }
        return merged
    }
}

/// Kind of derived artifact aggregated from 1..N underlying recordings.
public enum HistoryArtifactKind: String, Codable, Equatable, Hashable, Sendable, CaseIterable {
    case summary
}

/// First-class derived artifact (e.g. a summary with takeaways & action items) linked N:M
/// to zero, one, or many underlying recordings via `artifact_sources`.
/// Deleting an artifact never touches any underlying recording; deleting a recording never
/// deletes or corrupts any artifact referencing it.
public struct HistoryArtifact: Codable, Equatable, Identifiable, Sendable {
    public var id: UUID
    public var kind: HistoryArtifactKind
    public var createdAt: Date
    public var updatedAt: Date
    public var sourceRecordingIDs: [UUID]
    public var seconds: Double
    public var summary: KotoMeetingSummary

    public init(
        id: UUID = UUID(),
        kind: HistoryArtifactKind = .summary,
        createdAt: Date = Date(),
        updatedAt: Date = Date(),
        sourceRecordingIDs: [UUID] = [],
        seconds: Double = 0,
        summary: KotoMeetingSummary = KotoMeetingSummary()
    ) {
        self.id = id
        self.kind = kind
        self.createdAt = createdAt
        self.updatedAt = updatedAt
        self.sourceRecordingIDs = sourceRecordingIDs
        self.seconds = seconds
        self.summary = summary
    }

    public var displayTitle: String {
        let trimmedTitle = summary.title.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedTitle.isEmpty { return trimmedTitle }
        return summary.body.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

/// Paginated slice of `HistoryArtifact` rows returned by SQLite (`LIMIT` / `OFFSET`).
public struct HistoryArtifactPage: Equatable, Sendable {
    public let artifacts: [HistoryArtifact]
    public let totalMatching: Int
    public let hasMore: Bool

    public init(artifacts: [HistoryArtifact], totalMatching: Int, hasMore: Bool) {
        self.artifacts = artifacts
        self.totalMatching = totalMatching
        self.hasMore = hasMore
    }
}

/// Per-session processing timing & model telemetry persisted alongside a `HistoryEntry`.
public struct HistoryPerformanceMetrics: Codable, Equatable, Sendable {
    public var totalMs: Int
    public var dspMs: Int?
    public var asrMs: Int?
    public var llmMs: Int?
    public var speechEngine: String?
    public var llmProvider: String?
    public var llmModel: String?
    public var path: String?
    public var headStart: String?
    public var tokPerSec: Double?
    public var rtf: Double?
    public var ttftMs: Int?
    public var chunks: Int?
    public var breakdown: PerformanceStageBreakdown?

    public init(
        totalMs: Int,
        dspMs: Int? = nil,
        asrMs: Int? = nil,
        llmMs: Int? = nil,
        speechEngine: String? = nil,
        llmProvider: String? = nil,
        llmModel: String? = nil,
        path: String? = nil,
        headStart: String? = nil,
        tokPerSec: Double? = nil,
        rtf: Double? = nil,
        ttftMs: Int? = nil,
        chunks: Int? = nil,
        breakdown: PerformanceStageBreakdown? = nil
    ) {
        self.totalMs = max(0, totalMs)
        self.dspMs = dspMs.map { max(0, $0) }
        self.asrMs = asrMs.map { max(0, $0) }
        self.llmMs = llmMs.map { max(0, $0) }
        self.speechEngine = speechEngine
        self.llmProvider = llmProvider
        self.llmModel = llmModel
        self.path = path
        self.headStart = headStart
        self.tokPerSec = tokPerSec
        self.rtf = rtf
        self.ttftMs = ttftMs.map { max(0, $0) }
        self.chunks = chunks.map { max(0, $0) }
        self.breakdown = breakdown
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

    public static func inlinePill(for metrics: HistoryPerformanceMetrics, totalPrefix: String) -> String {
        let totalLabel = formatDuration(ms: metrics.totalMs)
        var parts: [String] = [
            "\(totalPrefix) \(totalLabel)"
        ]
        if let asrMs = metrics.asrMs {
            parts.append("ASR \(formatDuration(ms: asrMs))")
        }
        if let llmMs = metrics.llmMs {
            let llmLabel = formatDuration(ms: llmMs)
            // Omit redundant LLM duration when ASR is absent and LLM equals total duration.
            if !(metrics.asrMs == nil && llmLabel == totalLabel) {
                parts.append("LLM \(llmLabel)")
            }
        }
        return parts.joined(separator: "  ")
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
    /// H4: why a local result is not the full clean-up; nil otherwise (and in entries written before it).
    public var cleanupSkip: CleanupSkip?
    public var seconds: Double
    /// Saved raw audio ID in `TakeStore`, allowing playback and re-transcription with another model.
    public var audioID: UUID?
    /// Measured 10th-percentile ambient noise floor in dBFS (real acoustic telemetry).
    public var noiseFloorDB: Double?
    /// Measured 90th-percentile speech level in dBFS (real acoustic telemetry).
    public var speechLevelDB: Double?
    /// Per-stage latency & engine telemetry (DSP / ASR / LLM / Total).
    public var metrics: HistoryPerformanceMetrics?
    /// Structured meeting summary, action items & diarized timeline (`KotoCore` `KotoMeetingSummary`).
    public var meeting: KotoMeetingSummary?
    /// Ordered source recording IDs when this entry is a multi-session combined summary (N:M `artifact_sources`).
    public var sourceEntryIDs: [UUID]

    public init(id: UUID = UUID(), date: Date = Date(), feature: Feature, speech: String, source: String = "",
                result: String, title: String = "", warning: String = "", cleanupSkip: CleanupSkip? = nil, seconds: Double = 0, audioID: UUID? = nil,
                noiseFloorDB: Double? = nil, speechLevelDB: Double? = nil, metrics: HistoryPerformanceMetrics? = nil,
                meeting: KotoMeetingSummary? = nil, sourceEntryIDs: [UUID] = []) {
        self.id = id
        self.date = date
        self.feature = feature
        self.speech = speech
        self.source = source
        self.result = result
        self.title = title
        self.warning = warning
        self.cleanupSkip = cleanupSkip
        self.seconds = seconds
        self.audioID = audioID
        self.noiseFloorDB = noiseFloorDB
        self.speechLevelDB = speechLevelDB
        self.metrics = metrics
        self.meeting = meeting
        self.sourceEntryIDs = sourceEntryIDs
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
        cleanupSkip = try? values.decodeIfPresent(CleanupSkip.self, forKey: .cleanupSkip) // a reason a newer build added must not lose the entry
        seconds = try values.decode(Double.self, forKey: .seconds)
        audioID = try values.decodeIfPresent(UUID.self, forKey: .audioID)
        noiseFloorDB = try values.decodeIfPresent(Double.self, forKey: .noiseFloorDB)
        speechLevelDB = try values.decodeIfPresent(Double.self, forKey: .speechLevelDB)
        metrics = try values.decodeIfPresent(HistoryPerformanceMetrics.self, forKey: .metrics)
        meeting = try values.decodeIfPresent(KotoMeetingSummary.self, forKey: .meeting)
        sourceEntryIDs = try values.decodeIfPresent([UUID].self, forKey: .sourceEntryIDs) ?? []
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

/// High-performance SQLite3 WAL history store (newest first, unlimited text retention by default).
///
/// Automatically and losslessly migrates legacy `history.json` files on first open
/// (or whenever an external `history.json` appears), maintains N:M `artifact_sources`
/// links for multi-session combined summaries, and performs O(1) WAL writes.
public final class HistoryStore: @unchecked Sendable {
    private let directory: URL
    private let dbURL: URL
    private let legacyURL: URL
    /// Optional row cap for tests; production defaults to `nil` (no hard text deletion).
    private let limit: Int?
    private let lock = NSLock()
    private let decoder: JSONDecoder
    private let payloadEncoder = JSONEncoder()
    private let payloadDecoder = JSONDecoder()
    private var db: SQLiteDatabase?
    private var cached: [HistoryEntry]?
    private var cachedDataVersion: Int64?
    private var nextSeq: Int64 = 1
    private var nextArtifactSeq: Int64 = 1

    public init(directory: URL, limit: Int? = nil) {
        self.directory = directory
        self.dbURL = directory.appendingPathComponent("history.sqlite3")
        self.legacyURL = directory.appendingPathComponent("history.json")
        self.limit = limit.map { max($0, 1) }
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

    /// Returns a single history entry by UUID in O(1) via primary key lookup.
    public func entry(id: UUID) -> HistoryEntry? {
        lock.withLock {
            let legacyPresent = fileExists(legacyURL)
            if !legacyPresent && !fileExists(dbURL) { return nil }
            do {
                let db = try ensureDBLocked()
                if legacyPresent {
                    _ = try migrateLegacyJSONLocked(db: db, moveCorruptAside: false)
                }
                let stmt = try db.prepare("""
                    SELECT id, date, feature, speech, source, result, title, warning, seconds, audio_id, noise_floor_db, speech_level_db, metrics_json, meeting_json, cleanup_skip
                    FROM history
                    WHERE id = ?
                    LIMIT 1;
                    """)
                stmt.bind(1, text: id.uuidString)
                return try readEntries(from: stmt, db: db).first
            } catch {
                return nil
            }
        }
    }

    /// Returns a single paginated slice from SQLite (`LIMIT` / `OFFSET`), pushing feature,
    /// summary-only filtering, and case-insensitive substring search directly into SQLite
    /// without loading all rows into memory.
    public func page(
        feature: Feature? = nil,
        summariesOnly: Bool = false,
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
                if summariesOnly {
                    clauses.append("has_summary = 1")
                }
                if !trimmed.isEmpty {
                    clauses.append("(result LIKE ? ESCAPE '\\' OR title LIKE ? ESCAPE '\\' OR speech LIKE ? ESCAPE '\\' OR source LIKE ? ESCAPE '\\' OR COALESCE(meeting_json, '') LIKE ? ESCAPE '\\')")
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
                    for _ in 0..<5 {
                        countStmt.bind(bindIdx, text: likePattern)
                        bindIdx += 1
                    }
                }
                let totalMatching = (try countStmt.stepRow()) ? Int(countStmt.columnInt64(0) ?? 0) : 0
                guard totalMatching > 0, safeOffset < totalMatching else {
                    return HistoryPage(entries: [], totalMatching: totalMatching, hasMore: false)
                }

                let stmt = try db.prepare("""
                    SELECT id, date, feature, speech, source, result, title, warning, seconds, audio_id, noise_floor_db, speech_level_db, metrics_json, meeting_json, cleanup_skip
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
                    for _ in 0..<5 {
                        stmt.bind(bindIdx, text: likePattern)
                        bindIdx += 1
                    }
                }
                stmt.bind(bindIdx, int64: Int64(safeLimit))
                stmt.bind(bindIdx + 1, int64: Int64(safeOffset))

                let rows = try readEntries(from: stmt, db: db)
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
                    (id, seq, date, feature, speech, source, result, title, warning, seconds, audio_id, noise_floor_db, speech_level_db, unit_count, is_noisy, is_whisper, metrics_json, meeting_json, has_summary, cleanup_skip)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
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
                if let limit, current.count > limit {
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
                            unit_count = ?, is_noisy = ?, is_whisper = ?, metrics_json = ?, meeting_json = ?, has_summary = ?, cleanup_skip = ?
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
                    stmt.bind(15, text: encodeMetrics(entry.metrics))
                    stmt.bind(16, text: encodeMeeting(entry.meeting))
                    stmt.bind(17, int64: Self.hasSummaryFlag(entry))
                    stmt.bind(18, text: encodeSkip(entry.cleanupSkip))
                    stmt.bind(19, text: entry.id.uuidString)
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
                        (id, seq, date, feature, speech, source, result, title, warning, seconds, audio_id, noise_floor_db, speech_level_db, unit_count, is_noisy, is_whisper, metrics_json, meeting_json, has_summary, cleanup_skip)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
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
                    if let limit, current.count > limit {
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
                    let srcStmt = try db.prepare("DELETE FROM artifact_sources WHERE recording_id = ?;")
                    for id in ids {
                        stmt.reset()
                        stmt.bind(1, text: id.uuidString)
                        try stmt.stepDone()
                        srcStmt.reset()
                        srcStmt.bind(1, text: id.uuidString)
                        try srcStmt.stepDone()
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
                try db.exec("DELETE FROM artifact_sources;")
                try db.exec("DELETE FROM artifacts;")
                try db.exec("DELETE FROM history;")
            }
            cached = []
            cachedDataVersion = db.dataVersion()
            return []
        }
    }

    // MARK: - First-Class Artifacts (`artifacts` + N:M `artifact_sources`)

    /// Inserts or updates a derived artifact and replaces its ordered N:M `artifact_sources` links.
    /// Updating an existing artifact preserves its display order (`seq`).
    public func saveArtifact(_ artifact: HistoryArtifact) throws {
        try lock.withLock {
            let db = try ensureDBLocked()
            let cleanSummary = artifact.summary.summaryOnlyCopy()
            let payloadJSON = encodeMeeting(cleanSummary) ?? "{}"
            let titleText = artifact.displayTitle
            try db.withTransaction {
                let existsStmt = try db.prepare("SELECT 1 FROM artifacts WHERE id = ? LIMIT 1;")
                existsStmt.bind(1, text: artifact.id.uuidString)
                let exists = try existsStmt.stepRow()
                if exists {
                    let upd = try db.prepare("""
                        UPDATE artifacts
                        SET kind = ?, updated_at = ?, seconds = ?, title = ?, payload_json = ?
                        WHERE id = ?;
                        """)
                    upd.bind(1, text: artifact.kind.rawValue)
                    upd.bind(2, double: artifact.updatedAt.timeIntervalSinceReferenceDate)
                    upd.bind(3, double: artifact.seconds)
                    upd.bind(4, text: titleText)
                    upd.bind(5, text: payloadJSON)
                    upd.bind(6, text: artifact.id.uuidString)
                    try upd.stepDone()
                } else {
                    let seq = nextArtifactSeq
                    nextArtifactSeq += 1
                    let ins = try db.prepare("""
                        INSERT INTO artifacts (id, seq, kind, created_at, updated_at, seconds, title, payload_json)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                        """)
                    ins.bind(1, text: artifact.id.uuidString)
                    ins.bind(2, int64: seq)
                    ins.bind(3, text: artifact.kind.rawValue)
                    ins.bind(4, double: artifact.createdAt.timeIntervalSinceReferenceDate)
                    ins.bind(5, double: artifact.updatedAt.timeIntervalSinceReferenceDate)
                    ins.bind(6, double: artifact.seconds)
                    ins.bind(7, text: titleText)
                    ins.bind(8, text: payloadJSON)
                    try ins.stepDone()
                }
                try saveArtifactSourcesLocked(artifactID: artifact.id, sourceRecordingIDs: artifact.sourceRecordingIDs, db: db)
            }
        }
    }

    public func artifact(id: UUID) -> HistoryArtifact? {
        lock.withLock {
            guard fileExists(dbURL) else { return nil }
            do {
                let db = try ensureDBLocked()
                let stmt = try db.prepare("""
                    SELECT id, kind, created_at, updated_at, seconds, payload_json
                    FROM artifacts
                    WHERE id = ?
                    LIMIT 1;
                    """)
                stmt.bind(1, text: id.uuidString)
                return try readArtifacts(from: stmt, db: db).first
            } catch {
                return nil
            }
        }
    }

    public func artifacts(forRecordingID recordingID: UUID, kind: HistoryArtifactKind? = nil) -> [HistoryArtifact] {
        lock.withLock {
            guard fileExists(dbURL) else { return [] }
            do {
                let db = try ensureDBLocked()
                let stmt: SQLiteDatabase.Statement
                if let kind {
                    stmt = try db.prepare("""
                        SELECT a.id, a.kind, a.created_at, a.updated_at, a.seconds, a.payload_json
                        FROM artifacts a
                        INNER JOIN artifact_sources s ON s.artifact_id = a.id
                        WHERE s.recording_id = ? AND a.kind = ?
                        ORDER BY a.seq DESC;
                        """)
                    stmt.bind(1, text: recordingID.uuidString)
                    stmt.bind(2, text: kind.rawValue)
                } else {
                    stmt = try db.prepare("""
                        SELECT a.id, a.kind, a.created_at, a.updated_at, a.seconds, a.payload_json
                        FROM artifacts a
                        INNER JOIN artifact_sources s ON s.artifact_id = a.id
                        WHERE s.recording_id = ?
                        ORDER BY a.seq DESC;
                        """)
                    stmt.bind(1, text: recordingID.uuidString)
                }
                return try readArtifacts(from: stmt, db: db)
            } catch {
                return []
            }
        }
    }

    public func artifactCounts(forRecordingIDs recordingIDs: [UUID], kind: HistoryArtifactKind? = nil) -> [UUID: Int] {
        lock.withLock {
            guard !recordingIDs.isEmpty, fileExists(dbURL) else { return [:] }
            do {
                let db = try ensureDBLocked()
                var counts: [UUID: Int] = [:]
                let uniqueIDs = Array(Set(recordingIDs))
                let chunkSize = 400
                var start = 0
                while start < uniqueIDs.count {
                    let end = min(start + chunkSize, uniqueIDs.count)
                    let chunk = uniqueIDs[start..<end]
                    let placeholders = Array(repeating: "?", count: chunk.count).joined(separator: ",")
                    let sql: String
                    if kind != nil {
                        sql = """
                            SELECT s.recording_id, COUNT(*)
                            FROM artifact_sources s
                            INNER JOIN artifacts a ON a.id = s.artifact_id
                            WHERE s.recording_id IN (\(placeholders)) AND a.kind = ?
                            GROUP BY s.recording_id;
                            """
                    } else {
                        sql = """
                            SELECT recording_id, COUNT(*)
                            FROM artifact_sources
                            WHERE recording_id IN (\(placeholders))
                            GROUP BY recording_id;
                            """
                    }
                    let stmt = try db.prepare(sql)
                    var idx: Int32 = 1
                    for uid in chunk {
                        stmt.bind(idx, text: uid.uuidString)
                        idx += 1
                    }
                    if let kind {
                        stmt.bind(idx, text: kind.rawValue)
                    }
                    while try stmt.stepRow() {
                        if let raw = stmt.columnText(0), let uid = UUID(uuidString: raw) {
                            counts[uid] = Int(stmt.columnInt64(1) ?? 0)
                        }
                    }
                    start = end
                }
                return counts
            } catch {
                return [:]
            }
        }
    }

    public func artifactPage(
        kind: HistoryArtifactKind? = nil,
        search: String = "",
        limit pageLimit: Int = 40,
        offset: Int = 0
    ) -> HistoryArtifactPage {
        lock.withLock {
            guard fileExists(dbURL) else {
                return HistoryArtifactPage(artifacts: [], totalMatching: 0, hasMore: false)
            }
            do {
                let db = try ensureDBLocked()
                let safeLimit = max(1, pageLimit)
                let safeOffset = max(0, offset)
                let trimmed = search.trimmingCharacters(in: .whitespacesAndNewlines)
                var clauses: [String] = []
                if kind != nil {
                    clauses.append("kind = ?")
                }
                if !trimmed.isEmpty {
                    clauses.append("(title LIKE ? ESCAPE '\\' OR payload_json LIKE ? ESCAPE '\\')")
                }
                let whereSQL = clauses.isEmpty ? "" : "WHERE " + clauses.joined(separator: " AND ")
                let likePattern = trimmed.isEmpty ? nil : "%\(Self.escapeLike(trimmed))%"

                let countStmt = try db.prepare("SELECT COUNT(*) FROM artifacts \(whereSQL);")
                var bindIdx: Int32 = 1
                if let kind {
                    countStmt.bind(bindIdx, text: kind.rawValue)
                    bindIdx += 1
                }
                if let likePattern {
                    countStmt.bind(bindIdx, text: likePattern)
                    countStmt.bind(bindIdx + 1, text: likePattern)
                }
                let totalMatching = (try countStmt.stepRow()) ? Int(countStmt.columnInt64(0) ?? 0) : 0
                guard totalMatching > 0, safeOffset < totalMatching else {
                    return HistoryArtifactPage(artifacts: [], totalMatching: totalMatching, hasMore: false)
                }

                let stmt = try db.prepare("""
                    SELECT id, kind, created_at, updated_at, seconds, payload_json
                    FROM artifacts
                    \(whereSQL)
                    ORDER BY seq DESC
                    LIMIT ? OFFSET ?;
                    """)
                bindIdx = 1
                if let kind {
                    stmt.bind(bindIdx, text: kind.rawValue)
                    bindIdx += 1
                }
                if let likePattern {
                    stmt.bind(bindIdx, text: likePattern)
                    stmt.bind(bindIdx + 1, text: likePattern)
                    bindIdx += 2
                }
                stmt.bind(bindIdx, int64: Int64(safeLimit))
                stmt.bind(bindIdx + 1, int64: Int64(safeOffset))
                let items = try readArtifacts(from: stmt, db: db)
                return HistoryArtifactPage(
                    artifacts: items,
                    totalMatching: totalMatching,
                    hasMore: safeOffset + items.count < totalMatching
                )
            } catch {
                return HistoryArtifactPage(artifacts: [], totalMatching: 0, hasMore: false)
            }
        }
    }

    public func artifactTotalCount(kind: HistoryArtifactKind? = nil) -> Int {
        lock.withLock {
            guard fileExists(dbURL) else { return 0 }
            do {
                let db = try ensureDBLocked()
                let stmt: SQLiteDatabase.Statement
                if let kind {
                    stmt = try db.prepare("SELECT COUNT(*) FROM artifacts WHERE kind = ?;")
                    stmt.bind(1, text: kind.rawValue)
                } else {
                    stmt = try db.prepare("SELECT COUNT(*) FROM artifacts;")
                }
                return (try stmt.stepRow()) ? Int(stmt.columnInt64(0) ?? 0) : 0
            } catch {
                return 0
            }
        }
    }

    /// Permanently removes the given artifact rows and their `artifact_sources` links.
    /// Never modifies or deletes any underlying recording in `history`.
    public func deleteArtifacts(_ ids: Set<UUID>) throws {
        guard !ids.isEmpty else { return }
        try lock.withLock {
            let db = try ensureDBLocked()
            try db.withTransaction {
                let linkStmt = try db.prepare("DELETE FROM artifact_sources WHERE artifact_id = ?;")
                let delStmt = try db.prepare("DELETE FROM artifacts WHERE id = ?;")
                for id in ids {
                    linkStmt.reset()
                    linkStmt.bind(1, text: id.uuidString)
                    try linkStmt.stepDone()
                    delStmt.reset()
                    delStmt.bind(1, text: id.uuidString)
                    try delStmt.stepDone()
                }
            }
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
                metrics_json TEXT,
                meeting_json TEXT,
                has_summary INTEGER NOT NULL DEFAULT 0,
                cleanup_skip TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_history_seq ON history(seq DESC);
            CREATE INDEX IF NOT EXISTS idx_history_feature_seq ON history(feature, seq DESC);
            CREATE TABLE IF NOT EXISTS artifacts (
                id TEXT PRIMARY KEY NOT NULL,
                seq INTEGER NOT NULL,
                kind TEXT NOT NULL DEFAULT 'summary',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                seconds REAL NOT NULL DEFAULT 0,
                title TEXT NOT NULL DEFAULT '',
                payload_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_artifacts_kind_seq ON artifacts(kind, seq DESC);
            CREATE INDEX IF NOT EXISTS idx_artifacts_seq ON artifacts(seq DESC);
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
        if !columns.contains("meeting_json") {
            try database.exec("ALTER TABLE history ADD COLUMN meeting_json TEXT;")
        }
        if !columns.contains("has_summary") {
            try database.exec("ALTER TABLE history ADD COLUMN has_summary INTEGER NOT NULL DEFAULT 0;")
        }
        if !columns.contains("cleanup_skip") {
            try database.exec("ALTER TABLE history ADD COLUMN cleanup_skip TEXT;")
        }
        try database.exec("CREATE INDEX IF NOT EXISTS idx_history_summary_seq ON history(has_summary, seq DESC);")

        let userVersion: Int64
        do {
            let versionStmt = try database.prepare("PRAGMA user_version;")
            defer { versionStmt.finalize() }
            userVersion = (try versionStmt.stepRow()) ? (versionStmt.columnInt64(0) ?? 0) : 0
        }

        var srcColumns: Set<String> = []
        do {
            let srcColsStmt = try database.prepare("PRAGMA table_info(artifact_sources);")
            defer { srcColsStmt.finalize() }
            while try srcColsStmt.stepRow() {
                if let name = srcColsStmt.columnText(1) { srcColumns.insert(name) }
            }
        }
        let hasLegacySources = srcColumns.contains("artifact_entry_id")

        if hasLegacySources || userVersion < 2 {
            let historyCount: Int64
            do {
                let countStmt = try database.prepare("SELECT COUNT(*) FROM history;")
                defer { countStmt.finalize() }
                historyCount = (try countStmt.stepRow()) ? (countStmt.columnInt64(0) ?? 0) : 0
            }
            if !hasLegacySources && historyCount == 0 {
                try database.exec("""
                    DROP TABLE IF EXISTS artifact_sources;
                    CREATE TABLE IF NOT EXISTS artifact_sources (
                        artifact_id TEXT NOT NULL,
                        recording_id TEXT NOT NULL,
                        sort_order INTEGER NOT NULL DEFAULT 0,
                        PRIMARY KEY (artifact_id, recording_id)
                    );
                    CREATE INDEX IF NOT EXISTS idx_artifact_sources_recording ON artifact_sources(recording_id);
                    PRAGMA user_version = 2;
                    """)
            } else {
                try migrateLegacyArtifactsLocked(db: database, hasLegacySources: hasLegacySources)
            }
        } else {
            try database.exec("""
                CREATE TABLE IF NOT EXISTS artifact_sources (
                    artifact_id TEXT NOT NULL,
                    recording_id TEXT NOT NULL,
                    sort_order INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (artifact_id, recording_id)
                );
                CREATE INDEX IF NOT EXISTS idx_artifact_sources_recording ON artifact_sources(recording_id);
                """)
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
        let artSeqStmt = try database.prepare("SELECT COALESCE(MAX(seq), 0) FROM artifacts;")
        if try artSeqStmt.stepRow() {
            nextArtifactSeq = (artSeqStmt.columnInt64(0) ?? 0) + 1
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
        stmt.bind(17, text: encodeMetrics(entry.metrics))
        stmt.bind(18, text: encodeMeeting(entry.meeting))
        stmt.bind(19, int64: Self.hasSummaryFlag(entry))
        stmt.bind(20, text: encodeSkip(entry.cleanupSkip))
    }

    private static func hasSummaryFlag(_ entry: HistoryEntry) -> Int64 {
        (entry.meeting?.hasSummaryContent == true || !entry.sourceEntryIDs.isEmpty) ? 1 : 0
    }

    /// One-time lossless migration from Build ≤117 databases (`PRAGMA user_version < 2`)
    /// into first-class `artifacts` + N:M `artifact_sources(artifact_id, recording_id, sort_order)`.
    private func migrateLegacyArtifactsLocked(db: SQLiteDatabase, hasLegacySources: Bool) throws {
        var legacyLinksByArtifact: [String: [UUID]] = [:]
        if hasLegacySources {
            do {
                let linkSel = try db.prepare("""
                    SELECT artifact_entry_id, source_entry_id
                    FROM artifact_sources
                    ORDER BY artifact_entry_id ASC, sort_order ASC;
                    """)
                defer { linkSel.finalize() }
                while try linkSel.stepRow() {
                    guard let artID = linkSel.columnText(0),
                          let srcRaw = linkSel.columnText(1),
                          let srcID = UUID(uuidString: srcRaw) else { continue }
                    legacyLinksByArtifact[artID, default: []].append(srcID)
                }
            }
        }

        var artSeq: Int64 = 1
        do {
            let maxSeqStmt = try db.prepare("SELECT COALESCE(MAX(seq), 0) FROM artifacts;")
            defer { maxSeqStmt.finalize() }
            if try maxSeqStmt.stepRow() {
                artSeq = (maxSeqStmt.columnInt64(0) ?? 0) + 1
            }
        }

        try db.withTransaction {
            try db.exec("""
                DROP TABLE IF EXISTS artifact_sources;
                CREATE TABLE IF NOT EXISTS artifact_sources (
                    artifact_id TEXT NOT NULL,
                    recording_id TEXT NOT NULL,
                    sort_order INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (artifact_id, recording_id)
                );
                CREATE INDEX IF NOT EXISTS idx_artifact_sources_recording ON artifact_sources(recording_id);
                """)

            let insArt = try db.prepare("""
                INSERT OR REPLACE INTO artifacts (id, seq, kind, created_at, updated_at, seconds, title, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """)
            let delHistory = try db.prepare("DELETE FROM history WHERE id = ?;")
            let updHistory = try db.prepare("UPDATE history SET title = ?, meeting_json = ?, has_summary = 0 WHERE id = ?;")

            var removedFakeRows = false

            // 1. Promote legacy combined summary rows referenced by old `artifact_sources`.
            if !legacyLinksByArtifact.isEmpty {
                let selCombined = try db.prepare("""
                    SELECT id, date, title, seconds, meeting_json
                    FROM history
                    WHERE id = ?
                    LIMIT 1;
                    """)
                for (legacyID, sourceIDs) in legacyLinksByArtifact.sorted(by: { $0.key < $1.key }) {
                    guard let artUUID = UUID(uuidString: legacyID) else { continue }
                    selCombined.reset()
                    selCombined.bind(1, text: legacyID)
                    guard try selCombined.stepRow() else { continue }
                    let dateRef = selCombined.columnDouble(1) ?? Date().timeIntervalSinceReferenceDate
                    let rowTitle = selCombined.columnText(2) ?? ""
                    let seconds = selCombined.columnDouble(3) ?? 0
                    let decoded = decodeMeeting(selCombined.columnText(4)) ?? KotoMeetingSummary()
                    let summaryOnly = decoded.summaryOnlyCopy()
                    let artTitle = summaryOnly.title.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                        ? rowTitle
                        : summaryOnly.title
                    let payload = encodeMeeting(summaryOnly) ?? "{}"

                    insArt.reset()
                    insArt.bind(1, text: artUUID.uuidString)
                    insArt.bind(2, int64: artSeq)
                    insArt.bind(3, text: HistoryArtifactKind.summary.rawValue)
                    insArt.bind(4, double: dateRef)
                    insArt.bind(5, double: dateRef)
                    insArt.bind(6, double: seconds)
                    insArt.bind(7, text: artTitle)
                    insArt.bind(8, text: payload)
                    try insArt.stepDone()
                    artSeq += 1

                    try saveArtifactSourcesLocked(artifactID: artUUID, sourceRecordingIDs: sourceIDs, db: db)

                    delHistory.reset()
                    delHistory.bind(1, text: legacyID)
                    try delHistory.stepDone()
                    removedFakeRows = true
                }
            }

            // 2. Promote remaining inline single-recording summaries from `history.meeting_json`.
            let selInline = try db.prepare("""
                SELECT id, date, title, seconds, meeting_json
                FROM history
                WHERE COALESCE(meeting_json, '') != ''
                ORDER BY seq ASC;
                """)
            var inlineRows: [(id: UUID, dateRef: Double, title: String, seconds: Double, meeting: KotoMeetingSummary)] = []
            while try selInline.stepRow() {
                guard let idRaw = selInline.columnText(0),
                      let recID = UUID(uuidString: idRaw),
                      let meeting = decodeMeeting(selInline.columnText(4)),
                      meeting.hasSummaryContent else { continue }
                inlineRows.append((
                    id: recID,
                    dateRef: selInline.columnDouble(1) ?? Date().timeIntervalSinceReferenceDate,
                    title: selInline.columnText(2) ?? "",
                    seconds: selInline.columnDouble(3) ?? 0,
                    meeting: meeting
                ))
            }

            for row in inlineRows {
                let artUUID = UUID()
                let summaryOnly = row.meeting.summaryOnlyCopy()
                let prevSummaryTitle = row.meeting.title.trimmingCharacters(in: .whitespacesAndNewlines)
                let artTitle = prevSummaryTitle.isEmpty ? row.title : prevSummaryTitle
                let payload = encodeMeeting(summaryOnly) ?? "{}"

                insArt.reset()
                insArt.bind(1, text: artUUID.uuidString)
                insArt.bind(2, int64: artSeq)
                insArt.bind(3, text: HistoryArtifactKind.summary.rawValue)
                insArt.bind(4, double: row.dateRef)
                insArt.bind(5, double: row.dateRef)
                insArt.bind(6, double: row.seconds)
                insArt.bind(7, text: artTitle)
                insArt.bind(8, text: payload)
                try insArt.stepDone()
                artSeq += 1

                try saveArtifactSourcesLocked(artifactID: artUUID, sourceRecordingIDs: [row.id], db: db)

                var remaining = row.meeting
                remaining.clearSummary()
                let newMeetingJSON = remaining.hasNonSummaryData ? encodeMeeting(remaining) : nil
                let newTitle = (!prevSummaryTitle.isEmpty && row.title.trimmingCharacters(in: .whitespacesAndNewlines) == prevSummaryTitle)
                    ? ""
                    : row.title

                updHistory.reset()
                updHistory.bind(1, text: newTitle)
                updHistory.bind(2, text: newMeetingJSON)
                updHistory.bind(3, text: row.id.uuidString)
                try updHistory.stepDone()
            }

            // 3. Clear any remaining stale `has_summary` flags on diarized-only rows.
            try db.exec("UPDATE history SET has_summary = 0 WHERE has_summary != 0;")

            if removedFakeRows {
                try rebuildStatsLocked(db: db)
            }
            try db.exec("PRAGMA user_version = 2;")
        }
        nextArtifactSeq = artSeq
    }

    private func saveArtifactSourcesLocked(artifactID: UUID, sourceRecordingIDs: [UUID], db: SQLiteDatabase) throws {
        let del = try db.prepare("DELETE FROM artifact_sources WHERE artifact_id = ?;")
        del.bind(1, text: artifactID.uuidString)
        try del.stepDone()
        guard !sourceRecordingIDs.isEmpty else { return }
        let ins = try db.prepare("""
            INSERT OR REPLACE INTO artifact_sources (artifact_id, recording_id, sort_order)
            VALUES (?, ?, ?);
            """)
        var seen = Set<UUID>()
        var order: Int64 = 0
        for sid in sourceRecordingIDs where seen.insert(sid).inserted {
            ins.reset()
            ins.bind(1, text: artifactID.uuidString)
            ins.bind(2, text: sid.uuidString)
            ins.bind(3, int64: order)
            try ins.stepDone()
            order += 1
        }
    }

    private func readArtifacts(from stmt: SQLiteDatabase.Statement, db: SQLiteDatabase) throws -> [HistoryArtifact] {
        var out: [HistoryArtifact] = []
        while try stmt.stepRow() {
            guard let idRaw = stmt.columnText(0), let id = UUID(uuidString: idRaw) else { continue }
            let kind = HistoryArtifactKind(rawValue: stmt.columnText(1) ?? "") ?? .summary
            let createdAt = Date(timeIntervalSinceReferenceDate: stmt.columnDouble(2) ?? 0)
            let updatedAt = Date(timeIntervalSinceReferenceDate: stmt.columnDouble(3) ?? 0)
            let seconds = stmt.columnDouble(4) ?? 0
            let summary = decodeMeeting(stmt.columnText(5)) ?? KotoMeetingSummary()
            out.append(HistoryArtifact(
                id: id,
                kind: kind,
                createdAt: createdAt,
                updatedAt: updatedAt,
                sourceRecordingIDs: [],
                seconds: seconds,
                summary: summary
            ))
        }
        guard !out.isEmpty else { return out }
        var sourcesByArtifactID: [UUID: [UUID]] = [:]
        sourcesByArtifactID.reserveCapacity(out.count)
        let chunkSize = 400
        var start = 0
        while start < out.count {
            let end = min(start + chunkSize, out.count)
            let slice = out[start..<end]
            let placeholders = Array(repeating: "?", count: slice.count).joined(separator: ",")
            let srcStmt = try db.prepare("""
                SELECT artifact_id, recording_id
                FROM artifact_sources
                WHERE artifact_id IN (\(placeholders))
                ORDER BY artifact_id ASC, sort_order ASC;
                """)
            var bindIdx: Int32 = 1
            for item in slice {
                srcStmt.bind(bindIdx, text: item.id.uuidString)
                bindIdx += 1
            }
            while try srcStmt.stepRow() {
                if let artRaw = srcStmt.columnText(0),
                   let artID = UUID(uuidString: artRaw),
                   let recRaw = srcStmt.columnText(1),
                   let recID = UUID(uuidString: recRaw) {
                    sourcesByArtifactID[artID, default: []].append(recID)
                }
            }
            start = end
        }
        for idx in out.indices {
            out[idx].sourceRecordingIDs = sourcesByArtifactID[out[idx].id] ?? []
        }
        return out
    }

    private func encodeMetrics(_ metrics: HistoryPerformanceMetrics?) -> String? {
        guard let metrics, let data = try? payloadEncoder.encode(metrics) else { return nil }
        return String(data: data, encoding: .utf8)
    }

    private func decodeMetrics(_ json: String?) -> HistoryPerformanceMetrics? {
        guard let json, !json.isEmpty, let data = json.data(using: .utf8) else { return nil }
        return try? payloadDecoder.decode(HistoryPerformanceMetrics.self, from: data)
    }

    private func encodeMeeting(_ meeting: KotoMeetingSummary?) -> String? {
        guard let meeting, let data = try? payloadEncoder.encode(meeting) else { return nil }
        return String(data: data, encoding: .utf8)
    }

    private func decodeMeeting(_ json: String?) -> KotoMeetingSummary? {
        guard let json, !json.isEmpty, let data = json.data(using: .utf8) else { return nil }
        return try? payloadDecoder.decode(KotoMeetingSummary.self, from: data)
    }

    private func encodeSkip(_ skip: CleanupSkip?) -> String? {
        guard let skip, let data = try? payloadEncoder.encode(skip) else { return nil }
        return String(data: data, encoding: .utf8)
    }

    private func decodeSkip(_ json: String?) -> CleanupSkip? {
        guard let json else { return nil }
        return try? payloadDecoder.decode(CleanupSkip.self, from: Data(json.utf8))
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
        guard let limit else { return }
        // Trimming old rows beyond explicit `limit` intentionally preserves lifetime cumulative `history_stats`.
        let trimStmt = try db.prepare("""
            DELETE FROM history
            WHERE id NOT IN (
                SELECT id FROM history ORDER BY seq DESC LIMIT ?
            );
            """)
        trimStmt.bind(1, int64: Int64(limit))
        try trimStmt.stepDone()
        try db.exec("""
            DELETE FROM artifact_sources
            WHERE recording_id NOT IN (SELECT id FROM history);
            """)
    }

    private func fetchAllLocked(db: SQLiteDatabase) throws -> [HistoryEntry] {
        let stmt: SQLiteDatabase.Statement
        if let limit {
            stmt = try db.prepare("""
                SELECT id, date, feature, speech, source, result, title, warning, seconds, audio_id, noise_floor_db, speech_level_db, metrics_json, meeting_json, cleanup_skip
                FROM history
                ORDER BY seq DESC
                LIMIT ?;
                """)
            stmt.bind(1, int64: Int64(limit))
        } else {
            stmt = try db.prepare("""
                SELECT id, date, feature, speech, source, result, title, warning, seconds, audio_id, noise_floor_db, speech_level_db, metrics_json, meeting_json, cleanup_skip
                FROM history
                ORDER BY seq DESC;
                """)
        }
        return try readEntries(from: stmt, db: db)
    }

    private func readEntries(from stmt: SQLiteDatabase.Statement, db: SQLiteDatabase) throws -> [HistoryEntry] {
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
            let metrics = decodeMetrics(stmt.columnText(12))
            let meeting = decodeMeeting(stmt.columnText(13))
            let cleanupSkip = decodeSkip(stmt.columnText(14))
            out.append(HistoryEntry(
                id: id,
                date: date,
                feature: feature,
                speech: speech,
                source: source,
                result: result,
                title: title,
                warning: warning,
                cleanupSkip: cleanupSkip,
                seconds: seconds,
                audioID: audioID,
                noiseFloorDB: noiseFloorDB,
                speechLevelDB: speechLevelDB,
                metrics: metrics,
                meeting: meeting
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
        let bounded = limit.map { Array(decoded.prefix($0)) } ?? decoded
        try db.withTransaction {
            try db.exec("DELETE FROM history;")
            let insertStmt = try db.prepare("""
                INSERT OR REPLACE INTO history
                (id, seq, date, feature, speech, source, result, title, warning, seconds, audio_id, noise_floor_db, speech_level_db, unit_count, is_noisy, is_whisper, metrics_json, meeting_json, has_summary, cleanup_skip)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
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
