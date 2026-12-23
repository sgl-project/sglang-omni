import Foundation
import SQLite3

/// Minimal, zero-dependency SQLite3 WAL wrapper used by `HistoryStore` and `TakeStore`.
///
/// Uses Apple's system `libsqlite3` in WAL mode (`PRAGMA journal_mode=WAL; synchronous=NORMAL;`)
/// so inserts, updates, deletes, and indexed queries stay sub-millisecond with minimal NAND
/// write amplification (4 KB page appends instead of rewriting full JSON files).
final class SQLiteDatabase: @unchecked Sendable {
    enum SQLiteError: LocalizedError {
        case openFailed(String)
        case execFailed(String)
        case prepareFailed(String)
        case stepFailed(String)

        var errorDescription: String? {
            switch self {
            case .openFailed(let m), .execFailed(let m), .prepareFailed(let m), .stepFailed(let m):
                return m
            }
        }
    }

    private static let transientDestructor = unsafeBitCast(-1, to: sqlite3_destructor_type.self)

    let url: URL
    private var db: OpaquePointer?

    init(url: URL) throws {
        self.url = url
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        var handle: OpaquePointer?
        let flags = SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX
        let rc = sqlite3_open_v2(url.path, &handle, flags, nil)
        guard rc == SQLITE_OK, let handle else {
            let msg = handle.flatMap { String(cString: sqlite3_errmsg($0)) } ?? "sqlite3_open_v2 failed (\(rc))"
            if let handle { sqlite3_close(handle) }
            throw SQLiteError.openFailed(msg)
        }
        self.db = handle
        applyFileProtection()
        try exec("PRAGMA busy_timeout = 3000;")
        try exec("PRAGMA journal_mode = WAL;")
        try exec("PRAGMA synchronous = NORMAL;")
        try exec("PRAGMA temp_store = MEMORY;")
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

    func exec(_ sql: String) throws {
        guard let db else { throw SQLiteError.execFailed("Database closed") }
        var errMsg: UnsafeMutablePointer<CChar>?
        let rc = sqlite3_exec(db, sql, nil, nil, &errMsg)
        if rc != SQLITE_OK {
            let msg = errMsg.map { String(cString: $0) } ?? String(cString: sqlite3_errmsg(db))
            if let errMsg { sqlite3_free(errMsg) }
            throw SQLiteError.execFailed(msg)
        }
    }

    func withTransaction<T>(_ body: () throws -> T) throws -> T {
        try exec("BEGIN IMMEDIATE;")
        do {
            let result = try body()
            try exec("COMMIT;")
            return result
        } catch {
            try? exec("ROLLBACK;")
            throw error
        }
    }

    func prepare(_ sql: String) throws -> Statement {
        guard let db else { throw SQLiteError.prepareFailed("Database closed") }
        var stmt: OpaquePointer?
        let rc = sqlite3_prepare_v2(db, sql, -1, &stmt, nil)
        guard rc == SQLITE_OK, let stmt else {
            throw SQLiteError.prepareFailed(String(cString: sqlite3_errmsg(db)))
        }
        return Statement(db: db, stmt: stmt)
    }

    /// Returns SQLite's connection-local `PRAGMA data_version`, which increments whenever
    /// any other connection modifies the database (fast in-memory shm header read).
    func dataVersion() -> Int64 {
        guard let stmt = try? prepare("PRAGMA data_version;"),
              (try? stmt.stepRow()) == true else {
            return -1
        }
        return stmt.columnInt64(0) ?? -1
    }

    final class Statement {
        private let db: OpaquePointer
        private var stmt: OpaquePointer?

        init(db: OpaquePointer, stmt: OpaquePointer) {
            self.db = db
            self.stmt = stmt
        }

        deinit {
            finalize()
        }

        func finalize() {
            if let stmt {
                sqlite3_finalize(stmt)
                self.stmt = nil
            }
        }

        func reset() {
            guard let stmt else { return }
            sqlite3_reset(stmt)
            sqlite3_clear_bindings(stmt)
        }

        func bind(_ index: Int32, text value: String?) {
            guard let stmt else { return }
            if let value {
                value.withCString { cstr in
                    sqlite3_bind_text(stmt, index, cstr, -1, SQLiteDatabase.transientDestructor)
                }
            } else {
                sqlite3_bind_null(stmt, index)
            }
        }

        func bind(_ index: Int32, double value: Double?) {
            guard let stmt else { return }
            if let value {
                sqlite3_bind_double(stmt, index, value)
            } else {
                sqlite3_bind_null(stmt, index)
            }
        }

        func bind(_ index: Int32, int64 value: Int64?) {
            guard let stmt else { return }
            if let value {
                sqlite3_bind_int64(stmt, index, value)
            } else {
                sqlite3_bind_null(stmt, index)
            }
        }

        /// Steps a query statement. Returns `true` for `SQLITE_ROW`, `false` for `SQLITE_DONE`.
        func stepRow() throws -> Bool {
            guard let stmt else { throw SQLiteError.stepFailed("Statement finalized") }
            let rc = sqlite3_step(stmt)
            if rc == SQLITE_ROW { return true }
            if rc == SQLITE_DONE { return false }
            throw SQLiteError.stepFailed(String(cString: sqlite3_errmsg(db)))
        }

        func stepDone() throws {
            guard let stmt else { throw SQLiteError.stepFailed("Statement finalized") }
            let rc = sqlite3_step(stmt)
            guard rc == SQLITE_DONE else {
                throw SQLiteError.stepFailed(String(cString: sqlite3_errmsg(db)))
            }
        }

        func columnText(_ index: Int32) -> String? {
            guard let stmt, sqlite3_column_type(stmt, index) != SQLITE_NULL,
                  let ptr = sqlite3_column_text(stmt, index) else {
                return nil
            }
            return String(cString: ptr)
        }

        func columnDouble(_ index: Int32) -> Double? {
            guard let stmt, sqlite3_column_type(stmt, index) != SQLITE_NULL else { return nil }
            return sqlite3_column_double(stmt, index)
        }

        func columnInt64(_ index: Int32) -> Int64? {
            guard let stmt, sqlite3_column_type(stmt, index) != SQLITE_NULL else { return nil }
            return sqlite3_column_int64(stmt, index)
        }
    }
}
