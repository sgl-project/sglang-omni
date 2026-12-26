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

    private static let transientDestructor = unsafeBitCast(-1, to: sqlite3_destructor_type.self)
    public let url: URL
    private let lock = NSLock()
    private var db: OpaquePointer?
    private var insertsSincePrune: [String: Int] = [:]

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
            """)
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
}
