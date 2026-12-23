import Foundation

/// Device capability assessment for running Qwen3-ASR-1.7B on Apple Neural Engine (Core AI + Core ML).
/// Grounded in real iPhone telemetry (~2.17 GB peak resident footprint):
/// - < iOS 27: Core AI unavailable (hard-blocked).
/// - < 5.2 GiB usable RAM (4 GB class iPhones, ~2.0 GB Jetsam limit): guaranteed OOM crash (hard-blocked).
/// - 5.2..<7.0 GiB usable RAM (6 GB class iPhones, ~2.8–3.0 GB Jetsam limit): borderline, requires strong warning confirmation.
/// - >= 7.0 GiB usable RAM (8 GB+ class iPhones, ~1.2 GB verified headroom): supported with experimental notice.
public enum Qwen3ASRANEDeviceCapability: Equatable, Sendable {
    case supported
    case borderlineMemory(ramGB: Double)
    case unsupportedOS
    case unsupportedMemory(ramGB: Double)

    /// Minimum usable physical RAM (GiB) to allow enabling Qwen3-ASR-1.7B (6 GB iPhones report ~5.5–5.7 GiB).
    public static let minimumRAMGB: Double = 5.2
    /// Recommended usable physical RAM (GiB) for comfortable Jetsam headroom (8 GB iPhones report ~7.5–7.8 GiB).
    public static let recommendedRAMGB: Double = 7.0
    /// Minimum free storage (GB) required to download weights + Core AI compiled cache.
    public static let minimumDownloadDiskGB: Double = 4.5

    /// True when the device meets hard minimum OS and RAM requirements.
    public var isAllowed: Bool {
        switch self {
        case .supported, .borderlineMemory:
            return true
        case .unsupportedOS, .unsupportedMemory:
            return false
        }
    }

    /// True when running the model carries elevated freeze / Jetsam crash risk and requires explicit user acknowledgement.
    public var requiresHighRiskConfirmation: Bool {
        if case .borderlineMemory = self { return true }
        return false
    }

    public static func evaluate(
        coreAISupported: Bool,
        physicalMemoryGB: Double
    ) -> Qwen3ASRANEDeviceCapability {
        guard coreAISupported else { return .unsupportedOS }
        if physicalMemoryGB < minimumRAMGB {
            return .unsupportedMemory(ramGB: physicalMemoryGB)
        }
        if physicalMemoryGB < recommendedRAMGB {
            return .borderlineMemory(ramGB: physicalMemoryGB)
        }
        return .supported
    }

    public static func hasEnoughStorageForDownload(availableDiskGB: Double) -> Bool {
        availableDiskGB >= minimumDownloadDiskGB
    }

    /// Adaptive idle-unload timeout scaled to device physical memory (paired with OS memory-pressure unload):
    /// - 12 GB+ class (>= 10.0 GiB usable): 10 minutes (600 s)
    /// - 8 GB class (7.0..<10.0 GiB usable): 5 minutes (300 s)
    /// - 6 GB class (< 7.0 GiB usable): 90 seconds (tight Jetsam headroom)
    public static func recommendedIdleUnloadSeconds(physicalMemoryGB: Double) -> TimeInterval {
        if physicalMemoryGB >= 10.0 {
            return 600
        }
        if physicalMemoryGB >= recommendedRAMGB {
            return 300
        }
        return 90
    }
}

/// Mirror options for downloading the Apache-2.0 `luokelabs/Qwen3-ASR-1.7B-CoreAI-ANE` weights.
public enum Qwen3ASRANEMirror: String, CaseIterable, Codable, Sendable, Identifiable {
    case huggingFace = "huggingface"
    case hfMirror = "hf-mirror"

    public var id: String { rawValue }

    public var baseURLString: String {
        switch self {
        case .huggingFace:
            return "https://huggingface.co"
        case .hfMirror:
            return "https://hf-mirror.com"
        }
    }
}

/// Manages local storage, integrity checks, and resumable on-demand downloads for
/// `luokelabs/Qwen3-ASR-1.7B-CoreAI-ANE` (Apache-2.0).
public final class Qwen3ASRANEModelStore: Sendable {
    public struct FileEntry: Equatable, Sendable {
        public let path: String
        public let bytes: Int64

        public init(path: String, bytes: Int64) {
            self.path = path
            self.bytes = bytes
        }
    }

    public struct DownloadProgress: Equatable, Sendable {
        public let downloadedBytes: Int64
        public let totalBytes: Int64
        public let completedFiles: Int
        public let totalFiles: Int
        public let currentFile: String

        public var fraction: Double {
            guard totalBytes > 0 else { return 0 }
            return min(1.0, max(0.0, Double(downloadedBytes) / Double(totalBytes)))
        }
    }

    public static let repoID = "luokelabs/Qwen3-ASR-1.7B-CoreAI-ANE"
    public static let modelFolderName = "qwen3-asr-1.7b-coreai-ane"

    /// Exact Apache-2.0 weight & tokenizer manifest from Hugging Face (`luokelabs/Qwen3-ASR-1.7B-CoreAI-ANE`).
    public static let manifest: [FileEntry] = [
        FileEntry(path: "cai_q4m/build.json", bytes: 156),
        FileEntry(path: "cai_q4m/chunk0.aimodel/main.hash", bytes: 32),
        FileEntry(path: "cai_q4m/chunk0.aimodel/main.mlirb", bytes: 220_896_332),
        FileEntry(path: "cai_q4m/chunk0.aimodel/metadata.json", bytes: 105),
        FileEntry(path: "cai_q4m/chunk1.aimodel/main.hash", bytes: 32),
        FileEntry(path: "cai_q4m/chunk1.aimodel/main.mlirb", bytes: 220_896_331),
        FileEntry(path: "cai_q4m/chunk1.aimodel/metadata.json", bytes: 105),
        FileEntry(path: "cai_q4m/chunk2.aimodel/main.hash", bytes: 32),
        FileEntry(path: "cai_q4m/chunk2.aimodel/main.mlirb", bytes: 220_896_345),
        FileEntry(path: "cai_q4m/chunk2.aimodel/metadata.json", bytes: 105),
        FileEntry(path: "cai_q4m/chunk3.aimodel/main.hash", bytes: 32),
        FileEntry(path: "cai_q4m/chunk3.aimodel/main.mlirb", bytes: 220_896_339),
        FileEntry(path: "cai_q4m/chunk3.aimodel/metadata.json", bytes: 105),
        FileEntry(path: "cai_q4m/head.aimodel/main.hash", bytes: 32),
        FileEntry(path: "cai_q4m/head.aimodel/main.mlirb", bytes: 156_201_391),
        FileEntry(path: "cai_q4m/head.aimodel/metadata.json", bytes: 105),
        FileEntry(path: "chat_template.json", bytes: 1_161),
        FileEntry(path: "config.json", bytes: 7_188),
        FileEntry(path: "e17m.mlmodelc/analytics/coremldata.bin", bytes: 243),
        FileEntry(path: "e17m.mlmodelc/coremldata.bin", bytes: 389),
        FileEntry(path: "e17m.mlmodelc/metadata.json", bytes: 2_172),
        FileEntry(path: "e17m.mlmodelc/model.mil", bytes: 278_170),
        FileEntry(path: "e17m.mlmodelc/weights/weight.bin", bytes: 635_009_280),
        FileEntry(path: "embed.f16", bytes: 622_329_856),
        FileEntry(path: "generation_config.json", bytes: 142),
        FileEntry(path: "merges.txt", bytes: 1_671_853),
        FileEntry(path: "preprocessor_config.json", bytes: 330),
        FileEntry(path: "tokenizer_config.json", bytes: 12_487),
        FileEntry(path: "vocab.json", bytes: 2_776_833),
    ]

    public static var totalBytes: Int64 {
        manifest.reduce(0) { $0 + $1.bytes }
    }

    public let rootDirectory: URL
    public let files: [FileEntry]

    private final class StatusCache: @unchecked Sendable {
        enum State {
            case incomplete(firstMissingIndex: Int)
            case downloaded(compiled: Bool)
        }
        private let lock = NSLock()
        private var state: State?

        func get() -> State? { lock.withLock { state } }
        func set(_ newState: State?) { lock.withLock { state = newState } }
    }

    private let statusCache = StatusCache()

    public static var defaultRootDirectory: URL {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
        return base
            .appendingPathComponent("VoxtANEModels", isDirectory: true)
            .appendingPathComponent(modelFolderName, isDirectory: true)
    }

    public static let shared = Qwen3ASRANEModelStore()

    /// iOS puts the app at a new path with every install, and each install (and system update) compiles the encoder
    /// again, so a marker written by another one no longer counts.
    public static let currentInstall: String = {
        let os = ProcessInfo.processInfo.operatingSystemVersion
        return "\(os.majorVersion).\(os.minorVersion).\(os.patchVersion) \(Bundle.main.bundlePath)"
    }()
    private let install: String

    public init(rootDirectory: URL = Qwen3ASRANEModelStore.defaultRootDirectory, manifest: [FileEntry] = Qwen3ASRANEModelStore.manifest,
                install: String = Qwen3ASRANEModelStore.currentInstall) {
        self.install = install
        self.rootDirectory = rootDirectory
        self.files = manifest
    }

    public static func downloadURL(for relativePath: String, mirror: Qwen3ASRANEMirror) -> URL {
        URL(string: "\(mirror.baseURLString)/\(repoID)/resolve/main/\(relativePath)")!
    }

    public func fileURL(for relativePath: String) -> URL {
        rootDirectory.appendingPathComponent(relativePath)
    }

    public var encoderURL: URL { fileURL(for: "e17m.mlmodelc") }
    public var decoderDirectoryURL: URL { fileURL(for: "cai_q4m") }
    public var embedURL: URL { fileURL(for: "embed.f16") }
    public var vocabURL: URL { fileURL(for: "vocab.json") }
    public var mergesURL: URL { fileURL(for: "merges.txt") }
    private var compiledMarkerURL: URL { fileURL(for: ".ane-compiled") }
    private var markedByThisInstall: Bool { (try? String(contentsOf: compiledMarkerURL, encoding: .utf8)) == install }

    /// Explicitly invalidates cached `isDownloaded` / `isCompiled` status so the next read re-verifies disk state.
    public func invalidateStatusCache() {
        statusCache.set(nil)
    }

    private func verifyFileEntry(_ entry: FileEntry, fm: FileManager) -> Bool {
        let url = fileURL(for: entry.path)
        guard let attrs = try? fm.attributesOfItem(atPath: url.path),
              let size = attrs[.size] as? NSNumber,
              size.int64Value == entry.bytes else {
            return false
        }
        return true
    }

    private func scanDownloadState() -> StatusCache.State {
        let fm = FileManager.default
        for (idx, entry) in files.enumerated() {
            if !verifyFileEntry(entry, fm: fm) {
                return .incomplete(firstMissingIndex: idx)
            }
        }
        let compiled = markedByThisInstall
        return .downloaded(compiled: compiled)
    }

    /// Returns true only when every manifest file exists on disk with its exact expected byte length.
    /// Cached in-memory to eliminate 58–87 synchronous `stat()` syscalls on startup and stream start.
    public var isDownloaded: Bool {
        if let cached = statusCache.get() {
            switch cached {
            case .downloaded:
                return true
            case .incomplete(let idx):
                // Fast O(1) re-check of the first missing file so external/test writes are still observed
                // while missing models only incur 1 stat() instead of scanning all 29 manifest entries.
                if idx < files.count && !verifyFileEntry(files[idx], fm: FileManager.default) {
                    return false
                }
            }
        }
        let fresh = scanDownloadState()
        statusCache.set(fresh)
        if case .downloaded = fresh {
            return true
        }
        return false
    }

    /// True once ANE compilation/warmup has succeeded for the currently downloaded model package.
    /// Persisted on disk so Settings stays "Ready" after RAM idle-unload or app restart.
    public var isCompiled: Bool {
        if let cached = statusCache.get() {
            switch cached {
            case .downloaded(compiled: true):
                return true
            case .downloaded(compiled: false):
                if markedByThisInstall {
                    statusCache.set(.downloaded(compiled: true))
                    return true
                }
                return false
            case .incomplete(let idx):
                if idx < files.count && !verifyFileEntry(files[idx], fm: FileManager.default) {
                    return false
                }
            }
        }
        let fresh = scanDownloadState()
        statusCache.set(fresh)
        if case .downloaded(let compiled) = fresh {
            return compiled
        }
        return false
    }

    public func markCompiled() {
        let fm = FileManager.default
        try? fm.createDirectory(at: rootDirectory, withIntermediateDirectories: true)
        var url = compiledMarkerURL
        try? Data(install.utf8).write(to: url, options: .atomic)
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try? url.setResourceValues(values)
        if case .downloaded = statusCache.get() {
            statusCache.set(.downloaded(compiled: true))
        } else {
            statusCache.set(nil)
        }
    }

    /// Total bytes of completely verified files already stored on disk.
    public func existingBytes() -> Int64 {
        let fm = FileManager.default
        var sum: Int64 = 0
        for entry in files {
            if verifyFileEntry(entry, fm: fm) {
                sum += entry.bytes
            }
        }
        return sum
    }

    public func deleteModel() throws {
        defer { statusCache.set(nil) }
        let fm = FileManager.default
        if fm.fileExists(atPath: rootDirectory.path) {
            try fm.removeItem(at: rootDirectory)
        }
    }

    /// Available disk capacity in gigabytes (important because Core AI evicts caches below ~15 GB).
    public static func availableDiskGB() -> Double {
        let home = URL(fileURLWithPath: NSHomeDirectory())
        let values = try? home.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey, .volumeAvailableCapacityKey])
        if let important = values?.volumeAvailableCapacityForImportantUsage {
            return Double(important) / 1_000_000_000.0
        }
        if let avail = values?.volumeAvailableCapacity {
            return Double(avail) / 1_000_000_000.0
        }
        return 0
    }

    /// Physical device RAM in gigabytes.
    public static func physicalMemoryGB() -> Double {
        Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824.0
    }

    /// True when the current build + OS can invoke Apple's Core AI framework on ANE.
    public static var isCoreAISupported: Bool {
        #if canImport(CoreAI)
        if #available(iOS 27.0, macOS 27.0, *) {
            return true
        }
        return false
        #else
        return false
        #endif
    }

    /// Live capability assessment for the current device (OS + physical RAM).
    public static func deviceCapability() -> Qwen3ASRANEDeviceCapability {
        Qwen3ASRANEDeviceCapability.evaluate(
            coreAISupported: isCoreAISupported,
            physicalMemoryGB: physicalMemoryGB()
        )
    }

    /// Streams download progress from CFNetwork's `URLSessionDownloadTask` without per-byte Swift loops.
    private final class DownloadProgressDelegate: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {
        private let lock = NSLock()
        private var lastReportedBytes: Int64 = 0
        private let baseCompletedBytes: Int64
        private let totalExpectedBytes: Int64
        private let completedFiles: Int
        private let totalFiles: Int
        private let currentFile: String
        private let onProgress: @Sendable (DownloadProgress) -> Void

        init(
            baseCompletedBytes: Int64,
            totalExpectedBytes: Int64,
            completedFiles: Int,
            totalFiles: Int,
            currentFile: String,
            onProgress: @escaping @Sendable (DownloadProgress) -> Void
        ) {
            self.baseCompletedBytes = baseCompletedBytes
            self.totalExpectedBytes = totalExpectedBytes
            self.completedFiles = completedFiles
            self.totalFiles = totalFiles
            self.currentFile = currentFile
            self.onProgress = onProgress
        }

        func urlSession(
            _ session: URLSession,
            downloadTask: URLSessionDownloadTask,
            didWriteData bytesWritten: Int64,
            totalBytesWritten: Int64,
            totalBytesExpectedToWrite: Int64
        ) {
            let shouldReport: Bool = lock.withLock {
                guard totalBytesWritten - lastReportedBytes >= 1_048_576 else { return false }
                lastReportedBytes = totalBytesWritten
                return true
            }
            if shouldReport {
                onProgress(DownloadProgress(
                    downloadedBytes: baseCompletedBytes + totalBytesWritten,
                    totalBytes: totalExpectedBytes,
                    completedFiles: completedFiles,
                    totalFiles: totalFiles,
                    currentFile: currentFile
                ))
            }
        }

        func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didFinishDownloadingTo location: URL) {
            // Handoff of the temporary file is handled by `URLSession.download(for:delegate:)`.
        }
    }

    /// Downloads all missing or size-mismatched files from Hugging Face (or mirror) with atomic writes
    /// and `isExcludedFromBackup = true`. Safe to cancel and resume without losing already completed files.
    public func downloadAll(
        mirror: Qwen3ASRANEMirror = .huggingFace,
        session: URLSession? = nil,
        onProgress: @escaping @Sendable (DownloadProgress) -> Void
    ) async throws {
        statusCache.set(nil)
        let fm = FileManager.default
        try fm.createDirectory(at: rootDirectory, withIntermediateDirectories: true)
        var excludedURL = rootDirectory
        var resourceValues = URLResourceValues()
        resourceValues.isExcludedFromBackup = true
        try? excludedURL.setResourceValues(resourceValues)

        let totalExpected = files.reduce(Int64(0)) { $0 + $1.bytes }
        var completedBytes: Int64 = 0
        var completedCount = 0

        let ownedSession: URLSession?
        let urlSession: URLSession
        if let session {
            ownedSession = nil
            urlSession = session
        } else {
            let cfg = URLSessionConfiguration.default
            cfg.timeoutIntervalForRequest = 60
            cfg.timeoutIntervalForResource = 3600
            cfg.waitsForConnectivity = true
            let created = URLSession(configuration: cfg)
            ownedSession = created
            urlSession = created
        }
        defer {
            ownedSession?.finishTasksAndInvalidate()
        }

        // First count already verified files so resume starts accurately.
        for entry in files {
            if verifyFileEntry(entry, fm: fm) {
                completedBytes += entry.bytes
                completedCount += 1
            }
        }
        onProgress(DownloadProgress(
            downloadedBytes: completedBytes,
            totalBytes: totalExpected,
            completedFiles: completedCount,
            totalFiles: files.count,
            currentFile: ""
        ))

        for entry in files {
            try Task.checkCancellation()
            let dest = fileURL(for: entry.path)
            if verifyFileEntry(entry, fm: fm) {
                continue
            }

            try fm.createDirectory(at: dest.deletingLastPathComponent(), withIntermediateDirectories: true)
            let url = Self.downloadURL(for: entry.path, mirror: mirror)
            var request = URLRequest(url: url)
            request.setValue("VoxtANE/1.0", forHTTPHeaderField: "User-Agent")

            let tmpURL = dest.appendingPathExtension("part")
            try? fm.removeItem(at: tmpURL)

            let progressDelegate = DownloadProgressDelegate(
                baseCompletedBytes: completedBytes,
                totalExpectedBytes: totalExpected,
                completedFiles: completedCount,
                totalFiles: files.count,
                currentFile: entry.path,
                onProgress: onProgress
            )

            // Stream straight to disk inside CFNetwork via URLSessionDownloadTask (avoids 2.3 GB Swift byte loop).
            let (downloadedTempURL, response) = try await urlSession.download(for: request, delegate: progressDelegate)
            defer { try? fm.removeItem(at: downloadedTempURL) }

            guard let http = response as? HTTPURLResponse, (200...299).contains(http.statusCode) else {
                let status = (response as? HTTPURLResponse)?.statusCode ?? -1
                throw SpeechError.unavailable("Download failed for \(entry.path) (HTTP \(status)).")
            }

            do {
                try fm.moveItem(at: downloadedTempURL, to: tmpURL)
                let attrs = try fm.attributesOfItem(atPath: tmpURL.path)
                let fileWritten = (attrs[.size] as? NSNumber)?.int64Value ?? -1
                if fileWritten != entry.bytes {
                    try? fm.removeItem(at: tmpURL)
                    throw SpeechError.unavailable("Incomplete download for \(entry.path): expected \(entry.bytes) B, got \(fileWritten) B.")
                }

                var partURL = tmpURL
                var partValues = URLResourceValues()
                partValues.isExcludedFromBackup = true
                try? partURL.setResourceValues(partValues)

                if fm.fileExists(atPath: dest.path) {
                    try fm.removeItem(at: dest)
                }
                try fm.moveItem(at: tmpURL, to: dest)
            } catch {
                try? fm.removeItem(at: tmpURL)
                throw error
            }

            completedBytes += entry.bytes
            completedCount += 1
            onProgress(DownloadProgress(
                downloadedBytes: completedBytes,
                totalBytes: totalExpected,
                completedFiles: completedCount,
                totalFiles: files.count,
                currentFile: entry.path
            ))
        }
        statusCache.set(.downloaded(compiled: markedByThisInstall))
    }
}
