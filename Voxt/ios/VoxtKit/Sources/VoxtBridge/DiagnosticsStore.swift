import Foundation
import SQLite3

/// Cross-process, crash-safe SQLite3 WAL telemetry store shared by the Main App
/// (`DiagnosticsLog`) and Keyboard Extension (`DictationChannel`).
///
/// Mirrors `SQLiteDatabase` (`HistoryStore`/`TakeStore`):
/// - `PRAGMA journal_mode = WAL; synchronous = NORMAL; busy_timeout = 3000;`
/// - O(1) page appends instead of rewriting full JSON files on every event
/// - Survives iOS background evictions and crashes so root-cause trails are never lost
/// - Indexed `(source, ts)` queries for instant time-range export (`last5Minutes`, etc.)
public final class DiagnosticsStore: @unchecked Sendable {
    public struct Row: Equatable, Sendable {
        public let id: UUID
        public let timestamp: Date
        public let source: String
        public let category: String
        public let name: String
        public let durationMs: Int?
        public let fields: [String: String]

        public init(
            id: UUID = UUID(),
            timestamp: Date = Date(),
            source: String,
            category: String,
            name: String,
            durationMs: Int? = nil,
            fields: [String: String] = [:]
        ) {
            self.id = id
            self.timestamp = timestamp
            self.source = source
            self.category = category
            self.name = name
            self.durationMs = durationMs
            self.fields = fields
        }
    }

    public struct TelemetryRun: Codable, Equatable, Sendable {
        public let id: UUID
        public let timestamp: Date
        public let source: String
        public let stage: String
        public let speechProvider: String
        public let llmProvider: String
        public let audioDurationMs: Int?
        public let totalMs: Int?
        public let dspMs: Int?
        public let asrMs: Int?
        public let llmMs: Int?
        public let success: Bool
        public let errorCategory: String?
        public let batteryBeforePct: Int?
        public let batteryAfterPct: Int?
        public let batteryDeltaPct: Double?
        public let batteryCharging: Bool
        public let residentMB: Double?
        public let peakResidentMB: Double?
        public let thermalState: String
        public let modelLoadMs: Int?
        public let wasColdLoad: Bool
        public let wasCompiled: Bool
        public let memoryMode: String
        public let idleUnloadSec: Int?
        public let detail: String?
        public let energyMJ: Int?
        public let breakdown: PerformanceStageBreakdown?

        private enum CodingKeys: String, CodingKey {
            case id, timestamp, source, stage, speechProvider, llmProvider
            case audioDurationMs, totalMs, dspMs, asrMs, llmMs
            case success, errorCategory
            case batteryBeforePct, batteryAfterPct, batteryDeltaPct, batteryCharging
            case residentMB, peakResidentMB, thermalState
            case modelLoadMs, wasColdLoad, wasCompiled, memoryMode, idleUnloadSec, detail, energyMJ
            case breakdown
        }

        public init(
            id: UUID = UUID(),
            timestamp: Date = Date(),
            source: String = "app",
            stage: String = "utterance",
            speechProvider: String,
            llmProvider: String = "",
            audioDurationMs: Int? = nil,
            totalMs: Int? = nil,
            dspMs: Int? = nil,
            asrMs: Int? = nil,
            llmMs: Int? = nil,
            success: Bool,
            errorCategory: String? = nil,
            batteryBeforePct: Int? = nil,
            batteryAfterPct: Int? = nil,
            batteryDeltaPct: Double? = nil,
            batteryCharging: Bool = false,
            residentMB: Double? = nil,
            peakResidentMB: Double? = nil,
            thermalState: String = "nominal",
            modelLoadMs: Int? = nil,
            wasColdLoad: Bool = false,
            wasCompiled: Bool = false,
            memoryMode: String = "",
            idleUnloadSec: Int? = nil,
            detail: String? = nil,
            energyMJ: Int? = nil,
            breakdown: PerformanceStageBreakdown? = nil
        ) {
            self.id = id
            self.timestamp = timestamp
            self.source = source
            self.stage = stage
            self.speechProvider = speechProvider
            self.llmProvider = llmProvider
            self.audioDurationMs = audioDurationMs
            self.totalMs = totalMs
            self.dspMs = dspMs
            self.asrMs = asrMs
            self.llmMs = llmMs
            self.success = success
            self.errorCategory = errorCategory
            self.batteryBeforePct = batteryBeforePct
            self.batteryAfterPct = batteryAfterPct
            self.batteryDeltaPct = batteryDeltaPct
            self.batteryCharging = batteryCharging
            self.residentMB = residentMB
            self.peakResidentMB = peakResidentMB
            self.thermalState = thermalState
            self.modelLoadMs = modelLoadMs
            self.wasColdLoad = wasColdLoad
            self.wasCompiled = wasCompiled
            self.memoryMode = memoryMode
            self.idleUnloadSec = idleUnloadSec
            self.detail = detail
            self.energyMJ = energyMJ
            self.breakdown = breakdown
        }

        public init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            id = try c.decodeIfPresent(UUID.self, forKey: .id) ?? UUID()
            timestamp = try c.decodeIfPresent(Date.self, forKey: .timestamp) ?? Date()
            source = try c.decodeIfPresent(String.self, forKey: .source) ?? "app"
            stage = try c.decodeIfPresent(String.self, forKey: .stage) ?? "utterance"
            speechProvider = try c.decodeIfPresent(String.self, forKey: .speechProvider) ?? ""
            llmProvider = try c.decodeIfPresent(String.self, forKey: .llmProvider) ?? ""
            audioDurationMs = try c.decodeIfPresent(Int.self, forKey: .audioDurationMs)
            totalMs = try c.decodeIfPresent(Int.self, forKey: .totalMs)
            dspMs = try c.decodeIfPresent(Int.self, forKey: .dspMs)
            asrMs = try c.decodeIfPresent(Int.self, forKey: .asrMs)
            llmMs = try c.decodeIfPresent(Int.self, forKey: .llmMs)
            success = try c.decodeIfPresent(Bool.self, forKey: .success) ?? true
            errorCategory = try c.decodeIfPresent(String.self, forKey: .errorCategory)
            batteryBeforePct = try c.decodeIfPresent(Int.self, forKey: .batteryBeforePct)
            batteryAfterPct = try c.decodeIfPresent(Int.self, forKey: .batteryAfterPct)
            batteryDeltaPct = try c.decodeIfPresent(Double.self, forKey: .batteryDeltaPct)
            batteryCharging = try c.decodeIfPresent(Bool.self, forKey: .batteryCharging) ?? false
            residentMB = try c.decodeIfPresent(Double.self, forKey: .residentMB)
            peakResidentMB = try c.decodeIfPresent(Double.self, forKey: .peakResidentMB)
            thermalState = try c.decodeIfPresent(String.self, forKey: .thermalState) ?? "nominal"
            modelLoadMs = try c.decodeIfPresent(Int.self, forKey: .modelLoadMs)
            wasColdLoad = try c.decodeIfPresent(Bool.self, forKey: .wasColdLoad) ?? false
            wasCompiled = try c.decodeIfPresent(Bool.self, forKey: .wasCompiled) ?? false
            memoryMode = try c.decodeIfPresent(String.self, forKey: .memoryMode) ?? ""
            idleUnloadSec = try c.decodeIfPresent(Int.self, forKey: .idleUnloadSec)
            detail = try c.decodeIfPresent(String.self, forKey: .detail)
            energyMJ = try c.decodeIfPresent(Int.self, forKey: .energyMJ)
            breakdown = try c.decodeIfPresent(PerformanceStageBreakdown.self, forKey: .breakdown)
        }
    }

    private static let transientDestructor = unsafeBitCast(-1, to: sqlite3_destructor_type.self)
    public let url: URL
    private let lock = NSLock()
    private var db: OpaquePointer?
    private var insertsSincePrune: [String: Int] = [:]
    private var telemetryInsertsSincePrune: Int = 0

    public init(url: URL) throws {
        self.url = url
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        var handle: OpaquePointer?
        let flags = SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX
        let rc = sqlite3_open_v2(url.path, &handle, flags, nil)
        guard rc == SQLITE_OK, let handle else {
            let msg = handle.flatMap { String(cString: sqlite3_errmsg($0)) } ?? "sqlite3_open_v2 failed (\(rc))"
            if let handle { sqlite3_close(handle) }
            throw NSError(domain: "VoxtDiagnosticsStore", code: Int(rc), userInfo: [NSLocalizedDescriptionKey: msg])
        }
        self.db = handle
        applyFileProtection()
        try execLocked("PRAGMA busy_timeout = 3000;")
        try execLocked("PRAGMA journal_mode = WAL;")
        try execLocked("PRAGMA synchronous = NORMAL;")
        try execLocked("PRAGMA temp_store = MEMORY;")
        try execLocked("""
            CREATE TABLE IF NOT EXISTS diag_events (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                id TEXT NOT NULL,
                ts REAL NOT NULL,
                source TEXT NOT NULL,
                category TEXT NOT NULL,
                name TEXT NOT NULL,
                duration_ms INTEGER,
                fields_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_diag_ts ON diag_events(ts);
            CREATE INDEX IF NOT EXISTS idx_diag_source_ts ON diag_events(source, ts);
            CREATE INDEX IF NOT EXISTS idx_diag_source_seq ON diag_events(source, seq DESC);
            CREATE TABLE IF NOT EXISTS telemetry_runs (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                id TEXT NOT NULL,
                ts REAL NOT NULL,
                source TEXT NOT NULL,
                stage TEXT NOT NULL,
                speech_provider TEXT NOT NULL,
                llm_provider TEXT NOT NULL,
                audio_ms INTEGER,
                total_ms INTEGER,
                dsp_ms INTEGER,
                asr_ms INTEGER,
                llm_ms INTEGER,
                success INTEGER NOT NULL,
                error_category TEXT,
                battery_before INTEGER,
                battery_after INTEGER,
                battery_delta REAL,
                battery_charging INTEGER NOT NULL,
                resident_mb REAL,
                peak_mb REAL,
                thermal_state TEXT NOT NULL,
                model_load_ms INTEGER,
                was_cold_load INTEGER NOT NULL DEFAULT 0,
                was_compiled INTEGER NOT NULL DEFAULT 0,
                memory_mode TEXT NOT NULL DEFAULT '',
                idle_unload_sec INTEGER,
                detail TEXT,
                energy_mj INTEGER,
                breakdown_json TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_telemetry_ts ON telemetry_runs(ts);
            CREATE UNIQUE INDEX IF NOT EXISTS idx_telemetry_id ON telemetry_runs(id);
            """)
        migrateTelemetrySchemaLocked()
    }

    private func migrateTelemetrySchemaLocked() {
        guard let db else { return }
        var existing = Set<String>()
        var stmt: OpaquePointer?
        if sqlite3_prepare_v2(db, "PRAGMA table_info(telemetry_runs);", -1, &stmt, nil) == SQLITE_OK, let stmt {
            defer { sqlite3_finalize(stmt) }
            while sqlite3_step(stmt) == SQLITE_ROW {
                if let ptr = sqlite3_column_text(stmt, 1) {
                    existing.insert(String(cString: ptr))
                }
            }
        }
        let migrations: [(String, String)] = [
            ("model_load_ms", "ALTER TABLE telemetry_runs ADD COLUMN model_load_ms INTEGER;"),
            ("was_cold_load", "ALTER TABLE telemetry_runs ADD COLUMN was_cold_load INTEGER NOT NULL DEFAULT 0;"),
            ("was_compiled", "ALTER TABLE telemetry_runs ADD COLUMN was_compiled INTEGER NOT NULL DEFAULT 0;"),
            ("memory_mode", "ALTER TABLE telemetry_runs ADD COLUMN memory_mode TEXT NOT NULL DEFAULT '';"),
            ("idle_unload_sec", "ALTER TABLE telemetry_runs ADD COLUMN idle_unload_sec INTEGER;"),
            ("detail", "ALTER TABLE telemetry_runs ADD COLUMN detail TEXT;"),
            ("energy_mj", "ALTER TABLE telemetry_runs ADD COLUMN energy_mj INTEGER;"),
            ("breakdown_json", "ALTER TABLE telemetry_runs ADD COLUMN breakdown_json TEXT;"),
        ]
        for (col, sql) in migrations where !existing.contains(col) {
            try? execLocked(sql)
        }
        try? execLocked("CREATE UNIQUE INDEX IF NOT EXISTS idx_telemetry_id ON telemetry_runs(id);")
    }

    deinit {
        if let db {
            sqlite3_close_v2(db)
        }
    }

    private func applyFileProtection() {
        #if os(iOS)
        let attrs: [FileAttributeKey: Any] = [.protectionKey: FileProtectionType.completeUntilFirstUserAuthentication]
        for suffix in ["", "-wal", "-shm"] {
            let path = url.path + suffix
            if FileManager.default.fileExists(atPath: path) {
                try? FileManager.default.setAttributes(attrs, ofItemAtPath: path)
            }
        }
        #endif
    }

    private func execLocked(_ sql: String) throws {
        guard let db else { return }
        var errMsg: UnsafeMutablePointer<CChar>?
        let rc = sqlite3_exec(db, sql, nil, nil, &errMsg)
        if rc != SQLITE_OK {
            let msg = errMsg.map { String(cString: $0) } ?? String(cString: sqlite3_errmsg(db))
            if let errMsg { sqlite3_free(errMsg) }
            throw NSError(domain: "VoxtDiagnosticsStore", code: Int(rc), userInfo: [NSLocalizedDescriptionKey: msg])
        }
    }

    public func append(_ row: Row, maxRowsPerSource: Int = 2000) {
        let fieldsJSON: String
        if row.fields.isEmpty {
            fieldsJSON = "{}"
        } else if let data = try? JSONEncoder().encode(row.fields),
                  let str = String(data: data, encoding: .utf8) {
            fieldsJSON = str
        } else {
            fieldsJSON = "{}"
        }

        lock.lock()
        defer { lock.unlock() }
        guard let db else { return }

        var stmt: OpaquePointer?
        let sql = "INSERT INTO diag_events (id, ts, source, category, name, duration_ms, fields_json) VALUES (?, ?, ?, ?, ?, ?, ?);"
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK, let stmt else { return }
        defer { sqlite3_finalize(stmt) }

        sqlite3_bind_text(stmt, 1, row.id.uuidString, -1, Self.transientDestructor)
        sqlite3_bind_double(stmt, 2, row.timestamp.timeIntervalSince1970)
        sqlite3_bind_text(stmt, 3, row.source, -1, Self.transientDestructor)
        sqlite3_bind_text(stmt, 4, row.category, -1, Self.transientDestructor)
        sqlite3_bind_text(stmt, 5, row.name, -1, Self.transientDestructor)
        if let dur = row.durationMs {
            sqlite3_bind_int64(stmt, 6, Int64(dur))
        } else {
            sqlite3_bind_null(stmt, 6)
        }
        sqlite3_bind_text(stmt, 7, fieldsJSON, -1, Self.transientDestructor)
        _ = sqlite3_step(stmt)

        let cap = max(1, maxRowsPerSource)
        let n = (insertsSincePrune[row.source] ?? 0) + 1
        if n >= min(64, cap) {
            insertsSincePrune[row.source] = 0
            pruneLocked(source: row.source, maxRows: cap)
        } else {
            insertsSincePrune[row.source] = n
        }
    }

    private func pruneLocked(source: String, maxRows: Int) {
        guard let db else { return }
        var stmt: OpaquePointer?
        let sql = """
            DELETE FROM diag_events
            WHERE source = ? AND seq NOT IN (
                SELECT seq FROM diag_events WHERE source = ? ORDER BY seq DESC LIMIT ?
            );
            """
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK, let stmt else { return }
        defer { sqlite3_finalize(stmt) }
        sqlite3_bind_text(stmt, 1, source, -1, Self.transientDestructor)
        sqlite3_bind_text(stmt, 2, source, -1, Self.transientDestructor)
        sqlite3_bind_int64(stmt, 3, Int64(maxRows))
        _ = sqlite3_step(stmt)
    }

    public func query(source: String? = nil, since cutoff: Date? = nil, limit: Int = 2000) -> [Row] {
        lock.lock()
        defer { lock.unlock() }
        guard let db else { return [] }

        var clauses: [String] = []
        if source != nil { clauses.append("source = ?") }
        if cutoff != nil { clauses.append("ts >= ?") }
        let whereSQL = clauses.isEmpty ? "" : "WHERE " + clauses.joined(separator: " AND ")
        let sql = """
            SELECT id, ts, source, category, name, duration_ms, fields_json
            FROM (
                SELECT seq, id, ts, source, category, name, duration_ms, fields_json
                FROM diag_events
                \(whereSQL)
                ORDER BY seq DESC
                LIMIT ?
            )
            ORDER BY ts ASC, seq ASC;
            """
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK, let stmt else { return [] }
        defer { sqlite3_finalize(stmt) }

        var bindIdx: Int32 = 1
        if let source {
            sqlite3_bind_text(stmt, bindIdx, source, -1, Self.transientDestructor)
            bindIdx += 1
        }
        if let cutoff {
            sqlite3_bind_double(stmt, bindIdx, cutoff.timeIntervalSince1970)
            bindIdx += 1
        }
        sqlite3_bind_int64(stmt, bindIdx, Int64(max(1, limit)))

        var rows: [Row] = []
        let decoder = JSONDecoder()
        while sqlite3_step(stmt) == SQLITE_ROW {
            let idStr = sqlite3_column_text(stmt, 0).map { String(cString: $0) } ?? ""
            let ts = sqlite3_column_double(stmt, 1)
            let src = sqlite3_column_text(stmt, 2).map { String(cString: $0) } ?? ""
            let cat = sqlite3_column_text(stmt, 3).map { String(cString: $0) } ?? ""
            let name = sqlite3_column_text(stmt, 4).map { String(cString: $0) } ?? ""
            let dur: Int? = sqlite3_column_type(stmt, 5) == SQLITE_NULL ? nil : Int(sqlite3_column_int64(stmt, 5))
            let fieldsStr = sqlite3_column_text(stmt, 6).map { String(cString: $0) } ?? "{}"
            let fields = (try? decoder.decode([String: String].self, from: Data(fieldsStr.utf8))) ?? [:]
            rows.append(Row(
                id: UUID(uuidString: idStr) ?? UUID(),
                timestamp: Date(timeIntervalSince1970: ts),
                source: src,
                category: cat,
                name: name,
                durationMs: dur,
                fields: fields
            ))
        }
        return rows
    }

    public func count(source: String? = nil) -> Int {
        lock.lock()
        defer { lock.unlock() }
        guard let db else { return 0 }
        let sql = source == nil
            ? "SELECT COUNT(*) FROM diag_events;"
            : "SELECT COUNT(*) FROM diag_events WHERE source = ?;"
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK, let stmt else { return 0 }
        defer { sqlite3_finalize(stmt) }
        if let source {
            sqlite3_bind_text(stmt, 1, source, -1, Self.transientDestructor)
        }
        if sqlite3_step(stmt) == SQLITE_ROW {
            return Int(sqlite3_column_int64(stmt, 0))
        }
        return 0
    }

    public func clear(source: String? = nil) {
        lock.lock()
        defer { lock.unlock() }
        guard let db else { return }
        if let source {
            var stmt: OpaquePointer?
            if sqlite3_prepare_v2(db, "DELETE FROM diag_events WHERE source = ?;", -1, &stmt, nil) == SQLITE_OK, let stmt {
                defer { sqlite3_finalize(stmt) }
                sqlite3_bind_text(stmt, 1, source, -1, Self.transientDestructor)
                _ = sqlite3_step(stmt)
            }
            insertsSincePrune[source] = 0
        } else {
            try? execLocked("DELETE FROM diag_events;")
            insertsSincePrune.removeAll()
        }
    }

    public func recordTelemetryRun(_ run: TelemetryRun, retentionDays: Int = 7, maxRows: Int = 10_000) {
        lock.lock()
        defer { lock.unlock() }
        guard let db else { return }

        var stmt: OpaquePointer?
        let sql = """
            INSERT OR IGNORE INTO telemetry_runs (
                id, ts, source, stage, speech_provider, llm_provider,
                audio_ms, total_ms, dsp_ms, asr_ms, llm_ms,
                success, error_category,
                battery_before, battery_after, battery_delta, battery_charging,
                resident_mb, peak_mb, thermal_state,
                model_load_ms, was_cold_load, was_compiled, memory_mode, idle_unload_sec, detail, energy_mj, breakdown_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK, let stmt else { return }
        defer { sqlite3_finalize(stmt) }

        func bindInt(_ idx: Int32, _ value: Int?) {
            if let value { sqlite3_bind_int64(stmt, idx, Int64(value)) } else { sqlite3_bind_null(stmt, idx) }
        }
        func bindDouble(_ idx: Int32, _ value: Double?) {
            if let value, value.isFinite { sqlite3_bind_double(stmt, idx, value) } else { sqlite3_bind_null(stmt, idx) }
        }
        func bindOptText(_ idx: Int32, _ value: String?) {
            if let value, !value.isEmpty { sqlite3_bind_text(stmt, idx, value, -1, Self.transientDestructor) } else { sqlite3_bind_null(stmt, idx) }
        }

        sqlite3_bind_text(stmt, 1, run.id.uuidString, -1, Self.transientDestructor)
        sqlite3_bind_double(stmt, 2, run.timestamp.timeIntervalSince1970)
        sqlite3_bind_text(stmt, 3, run.source, -1, Self.transientDestructor)
        sqlite3_bind_text(stmt, 4, run.stage, -1, Self.transientDestructor)
        sqlite3_bind_text(stmt, 5, run.speechProvider, -1, Self.transientDestructor)
        sqlite3_bind_text(stmt, 6, run.llmProvider, -1, Self.transientDestructor)
        bindInt(7, run.audioDurationMs)
        bindInt(8, run.totalMs)
        bindInt(9, run.dspMs)
        bindInt(10, run.asrMs)
        bindInt(11, run.llmMs)
        sqlite3_bind_int64(stmt, 12, run.success ? 1 : 0)
        bindOptText(13, run.errorCategory)
        bindInt(14, run.batteryBeforePct)
        bindInt(15, run.batteryAfterPct)
        bindDouble(16, run.batteryDeltaPct)
        sqlite3_bind_int64(stmt, 17, run.batteryCharging ? 1 : 0)
        bindDouble(18, run.residentMB)
        bindDouble(19, run.peakResidentMB)
        sqlite3_bind_text(stmt, 20, run.thermalState, -1, Self.transientDestructor)
        bindInt(21, run.modelLoadMs)
        sqlite3_bind_int64(stmt, 22, run.wasColdLoad ? 1 : 0)
        sqlite3_bind_int64(stmt, 23, run.wasCompiled ? 1 : 0)
        sqlite3_bind_text(stmt, 24, run.memoryMode, -1, Self.transientDestructor)
        bindInt(25, run.idleUnloadSec)
        bindOptText(26, run.detail)
        bindInt(27, run.energyMJ)
        let breakdownJSON: String? = run.breakdown.flatMap { bd in
            guard let data = try? JSONEncoder().encode(bd) else { return nil }
            return String(data: data, encoding: .utf8)
        }
        bindOptText(28, breakdownJSON)
        _ = sqlite3_step(stmt)

        telemetryInsertsSincePrune += 1
        if telemetryInsertsSincePrune >= 32 {
            telemetryInsertsSincePrune = 0
            pruneTelemetryLocked(retentionDays: retentionDays, maxRows: maxRows, now: run.timestamp)
        }
    }

    private func pruneTelemetryLocked(retentionDays: Int, maxRows: Int, now: Date) {
        guard let db else { return }
        let cutoff = now.timeIntervalSince1970 - Double(max(1, retentionDays)) * 86_400
        var ageStmt: OpaquePointer?
        if sqlite3_prepare_v2(db, "DELETE FROM telemetry_runs WHERE ts < ?;", -1, &ageStmt, nil) == SQLITE_OK, let ageStmt {
            defer { sqlite3_finalize(ageStmt) }
            sqlite3_bind_double(ageStmt, 1, cutoff)
            _ = sqlite3_step(ageStmt)
        }
        var capStmt: OpaquePointer?
        let capSQL = """
            DELETE FROM telemetry_runs
            WHERE seq NOT IN (
                SELECT seq FROM telemetry_runs ORDER BY seq DESC LIMIT ?
            );
            """
        if sqlite3_prepare_v2(db, capSQL, -1, &capStmt, nil) == SQLITE_OK, let capStmt {
            defer { sqlite3_finalize(capStmt) }
            sqlite3_bind_int64(capStmt, 1, Int64(max(1, maxRows)))
            _ = sqlite3_step(capStmt)
        }
    }

    public func queryTelemetryRuns(since cutoff: Date? = nil, limit: Int = 5000) -> [TelemetryRun] {
        lock.lock()
        defer { lock.unlock() }
        guard let db else { return [] }

        let whereSQL = cutoff == nil ? "" : "WHERE ts >= ?"
        let sql = """
            SELECT id, ts, source, stage, speech_provider, llm_provider,
                   audio_ms, total_ms, dsp_ms, asr_ms, llm_ms,
                   success, error_category,
                   battery_before, battery_after, battery_delta, battery_charging,
                   resident_mb, peak_mb, thermal_state,
                   model_load_ms, was_cold_load, was_compiled, memory_mode, idle_unload_sec, detail, energy_mj, breakdown_json
            FROM (
                SELECT * FROM telemetry_runs
                \(whereSQL)
                ORDER BY seq DESC
                LIMIT ?
            )
            ORDER BY ts ASC, seq ASC;
            """
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK, let stmt else { return [] }
        defer { sqlite3_finalize(stmt) }

        var bindIdx: Int32 = 1
        if let cutoff {
            sqlite3_bind_double(stmt, bindIdx, cutoff.timeIntervalSince1970)
            bindIdx += 1
        }
        sqlite3_bind_int64(stmt, bindIdx, Int64(max(1, limit)))

        func colInt(_ idx: Int32) -> Int? {
            sqlite3_column_type(stmt, idx) == SQLITE_NULL ? nil : Int(sqlite3_column_int64(stmt, idx))
        }
        func colDouble(_ idx: Int32) -> Double? {
            sqlite3_column_type(stmt, idx) == SQLITE_NULL ? nil : sqlite3_column_double(stmt, idx)
        }
        func colText(_ idx: Int32) -> String? {
            sqlite3_column_type(stmt, idx) == SQLITE_NULL ? nil : sqlite3_column_text(stmt, idx).map { String(cString: $0) }
        }

        var rows: [TelemetryRun] = []
        while sqlite3_step(stmt) == SQLITE_ROW {
            rows.append(TelemetryRun(
                id: UUID(uuidString: colText(0) ?? "") ?? UUID(),
                timestamp: Date(timeIntervalSince1970: sqlite3_column_double(stmt, 1)),
                source: colText(2) ?? "app",
                stage: colText(3) ?? "utterance",
                speechProvider: colText(4) ?? "",
                llmProvider: colText(5) ?? "",
                audioDurationMs: colInt(6),
                totalMs: colInt(7),
                dspMs: colInt(8),
                asrMs: colInt(9),
                llmMs: colInt(10),
                success: sqlite3_column_int64(stmt, 11) != 0,
                errorCategory: colText(12),
                batteryBeforePct: colInt(13),
                batteryAfterPct: colInt(14),
                batteryDeltaPct: colDouble(15),
                batteryCharging: sqlite3_column_int64(stmt, 16) != 0,
                residentMB: colDouble(17),
                peakResidentMB: colDouble(18),
                thermalState: colText(19) ?? "nominal",
                modelLoadMs: colInt(20),
                wasColdLoad: sqlite3_column_int64(stmt, 21) != 0,
                wasCompiled: sqlite3_column_int64(stmt, 22) != 0,
                memoryMode: colText(23) ?? "",
                idleUnloadSec: colInt(24),
                detail: colText(25),
                energyMJ: colInt(26),
                breakdown: colText(27).flatMap { raw in
                    guard let data = raw.data(using: .utf8) else { return nil }
                    return try? JSONDecoder().decode(PerformanceStageBreakdown.self, from: data)
                }
            ))
        }
        return rows
    }

    public func clearTelemetryRuns() {
        lock.lock()
        defer { lock.unlock() }
        try? execLocked("DELETE FROM telemetry_runs;")
        telemetryInsertsSincePrune = 0
    }
}
