import Darwin
import Foundation
#if canImport(MetricKit) && os(iOS)
import MetricKit
#endif

/// Sanitized device, runtime, and storage telemetry attached as `system.json` in debug bundles.
public struct DiagnosticsSystemSnapshot: Codable, Equatable, Sendable {
    public var deviceModel: String
    public var osVersion: String
    public var physicalMemoryGB: Double
    public var availableDiskGB: Double
    public var residentMemoryMB: Double
    public var thermalState: String
    public var lowPowerMode: Bool
    public var previousUncleanExit: Bool
    public var historyCount: Int
    public var unsentTakeCount: Int

    public init(
        deviceModel: String = "",
        osVersion: String = ProcessInfo.processInfo.operatingSystemVersionString,
        physicalMemoryGB: Double = 0,
        availableDiskGB: Double = 0,
        residentMemoryMB: Double = 0,
        thermalState: String = "nominal",
        lowPowerMode: Bool = false,
        previousUncleanExit: Bool = false,
        historyCount: Int = 0,
        unsentTakeCount: Int = 0
    ) {
        self.deviceModel = deviceModel
        self.osVersion = osVersion
        self.physicalMemoryGB = physicalMemoryGB
        self.availableDiskGB = availableDiskGB
        self.residentMemoryMB = residentMemoryMB
        self.thermalState = thermalState
        self.lowPowerMode = lowPowerMode
        self.previousUncleanExit = previousUncleanExit
        self.historyCount = historyCount
        self.unsentTakeCount = unsentTakeCount
    }

    public static func current(
        previousUncleanExit: Bool = false,
        historyCount: Int = 0,
        unsentTakeCount: Int = 0
    ) -> DiagnosticsSystemSnapshot {
        let info = ProcessInfo.processInfo
        return DiagnosticsSystemSnapshot(
            deviceModel: hardwareModelIdentifier(),
            osVersion: info.operatingSystemVersionString,
            physicalMemoryGB: (Double(info.physicalMemory) / 1_073_741_824.0 * 10).rounded() / 10,
            availableDiskGB: (availableDiskBytes() / 1_073_741_824.0 * 10).rounded() / 10,
            residentMemoryMB: (residentFootprintMB() * 10).rounded() / 10,
            thermalState: thermalName(info.thermalState),
            lowPowerMode: info.isLowPowerModeEnabled,
            previousUncleanExit: previousUncleanExit,
            historyCount: historyCount,
            unsentTakeCount: unsentTakeCount
        )
    }

    private static func hardwareModelIdentifier() -> String {
        var sys = utsname()
        uname(&sys)
        return withUnsafePointer(to: &sys.machine) { ptr in
            ptr.withMemoryRebound(to: CChar.self, capacity: Int(_SYS_NAMELEN)) {
                String(cString: $0)
            }
        }
    }

    private static func availableDiskBytes() -> Double {
        let home = URL(fileURLWithPath: NSHomeDirectory())
        let vals = try? home.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey, .volumeAvailableCapacityKey])
        if let important = vals?.volumeAvailableCapacityForImportantUsage, important > 0 {
            return Double(important)
        }
        if let standard = vals?.volumeAvailableCapacity, standard > 0 {
            return Double(standard)
        }
        return 0
    }

    private static func residentFootprintMB() -> Double {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size) / 4
        let kerr: kern_return_t = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        guard kerr == KERN_SUCCESS else { return 0 }
        return Double(info.phys_footprint) / (1024 * 1024)
    }

    private static func thermalName(_ state: ProcessInfo.ThermalState) -> String {
        switch state {
        case .nominal: return "nominal"
        case .fair: return "fair"
        case .serious: return "serious"
        case .critical: return "critical"
        @unknown default: return "unknown"
        }
    }
}

/// One crash/diagnostic artifact packaged under `crashes/` in a debug `.zip` bundle.
public struct DiagnosticsCrashArtifact: Equatable, Sendable {
    public let archivePath: String
    public let summary: String
    public let data: Data

    public init(archivePath: String, summary: String, data: Data) {
        self.archivePath = archivePath
        self.summary = summary
        self.data = data
    }
}

private struct UncaughtExceptionRecord: Codable {
    let timestamp: String
    let name: String
    let reason: String
    let stack: [String]
}

// Pre-allocated C path buffer for async-signal-safe fatal signal handler (zero malloc in signal context).
private nonisolated(unsafe) var gVoxtSignalCrashPathBuf: [CChar] = Array(repeating: 0, count: 1024)
private nonisolated(unsafe) var gVoxtSignalCrashPathLen: Int = 0
private nonisolated(unsafe) var gVoxtPreviousExceptionHandler: (@convention(c) (NSException) -> Void)?
private nonisolated(unsafe) weak var gVoxtInstalledCrashRecorder: VoxtCrashRecorder?

private func voxtFatalSignalHandler(_ sig: Int32) {
    if gVoxtSignalCrashPathLen > 0 {
        let fd = gVoxtSignalCrashPathBuf.withUnsafeBufferPointer { ptr -> Int32 in
            guard let base = ptr.baseAddress else { return -1 }
            return Darwin.open(base, O_WRONLY | O_CREAT | O_TRUNC, 0o600)
        }
        if fd >= 0 {
            let header: StaticString
            switch sig {
            case SIGABRT: header = "FATAL SIGNAL: SIGABRT (6)\n"
            case SIGSEGV: header = "FATAL SIGNAL: SIGSEGV (11)\n"
            case SIGBUS: header = "FATAL SIGNAL: SIGBUS (10)\n"
            case SIGILL: header = "FATAL SIGNAL: SIGILL (4)\n"
            case SIGTRAP: header = "FATAL SIGNAL: SIGTRAP (5)\n"
            case SIGFPE: header = "FATAL SIGNAL: SIGFPE (8)\n"
            default: header = "FATAL SIGNAL\n"
            }
            header.withUTF8Buffer { buf in
                if let base = buf.baseAddress {
                    _ = Darwin.write(fd, base, buf.count)
                }
            }
            var frames = [UnsafeMutableRawPointer?](repeating: nil, count: 64)
            let count = frames.withUnsafeMutableBufferPointer { buf -> Int32 in
                guard let base = buf.baseAddress else { return 0 }
                return backtrace(base, Int32(buf.count))
            }
            if count > 0 {
                frames.withUnsafeMutableBufferPointer { buf in
                    if let base = buf.baseAddress {
                        backtrace_symbols_fd(base, count, fd)
                    }
                }
            }
            _ = Darwin.close(fd)
        }
    }
    Darwin.signal(sig, SIG_DFL)
    Darwin.raise(sig)
}

private func voxtUncaughtExceptionHandler(_ exception: NSException) {
    gVoxtInstalledCrashRecorder?.recordUncaughtException(
        name: exception.name.rawValue,
        reason: exception.reason ?? "(no reason)",
        stack: exception.callStackSymbols
    )
    gVoxtPreviousExceptionHandler?(exception)
}

/// Zero-dependency crash, uncaught exception, unclean-exit, and MetricKit recorder.
/// Persists crash files under `<appGroup>/crashes/` so exported `.zip` debug bundles
/// always include real crash stack traces when a crash occurs.
public final class VoxtCrashRecorder: NSObject, @unchecked Sendable {
    public static let shared = VoxtCrashRecorder()

    private let lock = NSLock()
    private var directory: URL
    private var installed = false
    public private(set) var previousUncleanExit = false

    public init(directory: URL? = nil) {
        self.directory = directory ?? FileManager.default.temporaryDirectory.appendingPathComponent("voxt-crashes", isDirectory: true)
        super.init()
    }

    /// Configures storage directory, checks for an unclean previous exit, and installs
    /// uncaught Obj-C exception, POSIX signal, and iOS MetricKit subscribers.
    public func install(in directory: URL) {
        let shouldInstall = lock.withLock { () -> Bool in
            self.directory = directory
            if installed { return false }
            installed = true
            return true
        }
        try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)

        let sentinel = directory.appendingPathComponent("session-active.flag")
        let hadUnclean = FileManager.default.fileExists(atPath: sentinel.path)
        lock.withLock {
            previousUncleanExit = hadUnclean
        }
        try? Data("active".utf8).write(to: sentinel, options: .atomic)

        guard shouldInstall else { return }

        gVoxtInstalledCrashRecorder = self
        gVoxtPreviousExceptionHandler = NSGetUncaughtExceptionHandler()
        NSSetUncaughtExceptionHandler(voxtUncaughtExceptionHandler)

        let signalFile = directory.appendingPathComponent("last-signal.log").path
        let utf8 = Array(signalFile.utf8CString)
        if utf8.count < gVoxtSignalCrashPathBuf.count {
            for i in 0..<utf8.count {
                gVoxtSignalCrashPathBuf[i] = utf8[i]
            }
            gVoxtSignalCrashPathLen = utf8.count - 1
            for sig in [SIGABRT, SIGSEGV, SIGBUS, SIGILL, SIGTRAP, SIGFPE] {
                Darwin.signal(sig, voxtFatalSignalHandler)
            }
        }

        #if canImport(MetricKit) && os(iOS)
        MXMetricManager.shared.add(self)
        #endif
    }

    public func markActive() {
        let dir = lock.withLock { directory }
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let sentinel = dir.appendingPathComponent("session-active.flag")
        try? Data("active".utf8).write(to: sentinel, options: .atomic)
    }

    public func markCleanBackground() {
        let dir = lock.withLock { directory }
        let sentinel = dir.appendingPathComponent("session-active.flag")
        try? FileManager.default.removeItem(at: sentinel)
    }

    public struct BackgroundResidencySnapshot: Codable, Equatable, Sendable {
        public let savedAt: Date
        public let dictationActive: Bool
        public let loadedModels: String
        public let residentMB: Double
        public let memoryMode: String
        public let idleUnloadSec: Int?

        public init(
            savedAt: Date = Date(),
            dictationActive: Bool,
            loadedModels: String,
            residentMB: Double,
            memoryMode: String,
            idleUnloadSec: Int? = nil
        ) {
            self.savedAt = savedAt
            self.dictationActive = dictationActive
            self.loadedModels = loadedModels
            self.residentMB = residentMB
            self.memoryMode = memoryMode
            self.idleUnloadSec = idleUnloadSec
        }
    }

    public func markBackgroundResidency(
        dictationActive: Bool,
        loadedModels: String,
        residentMB: Double,
        memoryMode: String,
        idleUnloadSec: Int? = nil,
        now: Date = Date()
    ) {
        let dir = lock.withLock { directory }
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let snap = BackgroundResidencySnapshot(
            savedAt: now,
            dictationActive: dictationActive,
            loadedModels: loadedModels,
            residentMB: residentMB,
            memoryMode: memoryMode,
            idleUnloadSec: idleUnloadSec
        )
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        if let data = try? encoder.encode(snap) {
            let url = dir.appendingPathComponent("background-residency.json")
            try? data.write(to: url, options: .atomic)
        }
    }

    public func clearBackgroundResidency() {
        let dir = lock.withLock { directory }
        let url = dir.appendingPathComponent("background-residency.json")
        try? FileManager.default.removeItem(at: url)
    }

    public func consumeInterruptedBackgroundResidency() -> BackgroundResidencySnapshot? {
        let dir = lock.withLock { directory }
        let url = dir.appendingPathComponent("background-residency.json")
        defer { try? FileManager.default.removeItem(at: url) }
        guard let data = try? Data(contentsOf: url) else { return nil }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        guard let snap = try? decoder.decode(BackgroundResidencySnapshot.self, from: data),
              snap.dictationActive else {
            return nil
        }
        return snap
    }

    public func recordUncaughtException(name: String, reason: String, stack: [String], now: Date = Date()) {
        let dir = lock.withLock { directory }
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let iso = ISO8601DateFormatter()
        iso.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        let record = UncaughtExceptionRecord(
            timestamp: iso.string(from: now),
            name: name,
            reason: reason,
            stack: Array(stack.prefix(80))
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        if let data = try? encoder.encode(record) {
            let url = dir.appendingPathComponent("uncaught-exception.json")
            try? data.write(to: url, options: .atomic)
        }
    }

    public func collectArtifacts() -> [DiagnosticsCrashArtifact] {
        let dir = lock.withLock { directory }
        var out: [DiagnosticsCrashArtifact] = []

        let excURL = dir.appendingPathComponent("uncaught-exception.json")
        if let data = try? Data(contentsOf: excURL), !data.isEmpty {
            let summary: String
            if let rec = try? JSONDecoder().decode(UncaughtExceptionRecord.self, from: data) {
                let topFrame = rec.stack.first ?? ""
                summary = "Uncaught \(rec.name) at \(rec.timestamp): \(rec.reason) | top=\(topFrame)"
            } else {
                summary = "Uncaught exception (\(data.count) bytes)"
            }
            out.append(DiagnosticsCrashArtifact(archivePath: "crashes/uncaught-exception.json", summary: summary, data: data))
        }

        let sigURL = dir.appendingPathComponent("last-signal.log")
        if let data = try? Data(contentsOf: sigURL), !data.isEmpty {
            let text = String(decoding: data, as: UTF8.self)
            let firstLines = text.components(separatedBy: .newlines).filter { !$0.isEmpty }.prefix(3).joined(separator: " | ")
            out.append(DiagnosticsCrashArtifact(archivePath: "crashes/last-signal.log", summary: firstLines, data: data))
        }

        let mkDir = dir.appendingPathComponent("metrickit", isDirectory: true)
        if let files = try? FileManager.default.contentsOfDirectory(at: mkDir, includingPropertiesForKeys: [.contentModificationDateKey]) {
            let sorted = files
                .filter { $0.pathExtension == "json" }
                .sorted { $0.lastPathComponent > $1.lastPathComponent }
                .prefix(5)
            for file in sorted {
                if let data = try? Data(contentsOf: file), !data.isEmpty {
                    out.append(DiagnosticsCrashArtifact(
                        archivePath: "crashes/\(file.lastPathComponent)",
                        summary: "MetricKit diagnostic payload \(file.lastPathComponent) (\(data.count) bytes)",
                        data: data
                    ))
                }
            }
        }
        return out
    }

    public func clearCrashArtifacts() {
        let dir = lock.withLock { directory }
        try? FileManager.default.removeItem(at: dir.appendingPathComponent("uncaught-exception.json"))
        try? FileManager.default.removeItem(at: dir.appendingPathComponent("last-signal.log"))
        try? FileManager.default.removeItem(at: dir.appendingPathComponent("metrickit", isDirectory: true))
    }
}

#if canImport(MetricKit) && os(iOS)
extension VoxtCrashRecorder: MXMetricManagerSubscriber {
    public func didReceive(_ payloads: [MXMetricPayload]) {
        guard !payloads.isEmpty else { return }
        let dir = lock.withLock { directory }.appendingPathComponent("metrickit", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = TimeZone(secondsFromGMT: 0)
        formatter.dateFormat = "yyyyMMdd-HHmmss"
        let stamp = formatter.string(from: Date())
        for (idx, payload) in payloads.enumerated() {
            let data = payload.jsonRepresentation()
            let file = dir.appendingPathComponent("metrickit-metrics-\(stamp)-\(idx).json")
            try? data.write(to: file, options: .atomic)
        }
        if let files = try? FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil) {
            let sorted = files
                .filter { $0.lastPathComponent.hasPrefix("metrickit-metrics-") }
                .sorted { $0.lastPathComponent > $1.lastPathComponent }
            for stale in sorted.dropFirst(5) {
                try? FileManager.default.removeItem(at: stale)
            }
        }
    }

    public func didReceive(_ payloads: [MXDiagnosticPayload]) {
        guard !payloads.isEmpty else { return }
        let dir = lock.withLock { directory }.appendingPathComponent("metrickit", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = TimeZone(secondsFromGMT: 0)
        formatter.dateFormat = "yyyyMMdd-HHmmss"
        let stamp = formatter.string(from: Date())
        for (idx, payload) in payloads.enumerated() {
            let data = payload.jsonRepresentation()
            let file = dir.appendingPathComponent("metrickit-\(stamp)-\(idx).json")
            try? data.write(to: file, options: .atomic)
        }
        // Keep only the latest 5 MetricKit payloads on disk.
        if let files = try? FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil) {
            let sorted = files.sorted { $0.lastPathComponent > $1.lastPathComponent }
            for stale in sorted.dropFirst(5) {
                try? FileManager.default.removeItem(at: stale)
            }
        }
    }
}
#endif
