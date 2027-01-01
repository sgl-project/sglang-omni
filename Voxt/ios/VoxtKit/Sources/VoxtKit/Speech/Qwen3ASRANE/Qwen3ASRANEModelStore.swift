import Foundation

/// Device capability assessment for running Qwen3-ASR-1.7B on Apple Neural Engine (Core AI).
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
    /// The files, and what their compile needs.
    public static let minimumDownloadBytes = Qwen3ASRANEModelStore.totalBytes + LocalRecognitionChoice.qwen3_17B.compileSpace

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
        availableDiskGB * 1_000_000_000 >= Double(minimumDownloadBytes)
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

/// Manages local storage and integrity checks (ModelDownloader downloads) for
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

    public static let repoID = "luokelabs/Qwen3-ASR-1.7B-CoreAI-ANE"
    public static let modelFolderName = "qwen3-asr-1.7b-coreai-ane"

    /// Exact Apache-2.0 weight & tokenizer manifest from Hugging Face (`luokelabs/Qwen3-ASR-1.7B-CoreAI-ANE`).
    public static let manifest = catalog.files.map { FileEntry(path: $0.path, bytes: $0.bytes) }

    public static var totalBytes: Int64 {
        manifest.reduce(0) { $0 + $1.bytes }
    }

    /// What a user of the older version downloads: files of the same path and size are cloned from it (ModelDownloader.reuse).
    public static var updateBytes: Int64 {
        let older = Dictionary(uniqueKeysWithValues: olderManifest.map { ($0.path, $0.bytes) })
        return manifest.reduce(0) { $0 + (older[$1.path] == $1.bytes ? 0 : $1.bytes) }
    }

    public let rootDirectory: URL
    public let files: [FileEntry]
    private let olderFiles: [FileEntry]

    private final class StatusCache: @unchecked Sendable {
        enum State {
            case incomplete(firstMissingIndex: Int)
            case downloaded(compiled: Bool, older: Bool)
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
                older: [FileEntry] = Qwen3ASRANEModelStore.olderManifest, install: String = Qwen3ASRANEModelStore.currentInstall) {
        self.install = install
        self.rootDirectory = rootDirectory
        self.files = manifest
        olderFiles = older
    }

    public static func baseURL(_ mirror: Qwen3ASRANEMirror) -> URL {
        URL(string: "\(mirror.baseURLString)/\(repoID)/resolve/\(revision)")!
    }

    /// Where a download stands until every file is there and checked.
    var stagingDirectory: URL { rootDirectory.appendingPathExtension("download") }

    /// The app's downloader for this model: it goes on while the app is away and takes the other mirror when one fails.
    public static func downloader(_ store: Qwen3ASRANEModelStore) -> ModelDownloader {
        .background(catalog: catalog, baseURL: baseURL(.huggingFace), mirrors: [baseURL(.hfMirror)], root: store.stagingDirectory,
                    name: "models.asr17", reserveBytes: LocalRecognitionChoice.qwen3_17B.compileSpace, reuseFolders: [store.rootDirectory])
    }

    /// The older version, from the install of the new one until that has compiled.
    private var replacedDirectory: URL { rootDirectory.appendingPathExtension("older") }

    /// Moves the downloader's checked files into place of an older version. Interrupted after the older one has moved, the
    /// next launch finds the checked files in the staging and installs them.
    func install(from ready: URL) throws {
        defer { statusCache.set(nil) }
        ModelLoad.forget(LocalRecognitionChoice.qwen3_17B)
        let fm = FileManager.default
        try? fm.removeItem(at: ready.appendingPathComponent("manifest.json"))
        if isOlder {
            try? fm.removeItem(at: replacedDirectory)
            try fm.moveItem(at: rootDirectory, to: replacedDirectory)
        } else { try? fm.removeItem(at: rootDirectory) }
        try fm.moveItem(at: ready, to: rootDirectory)
        var root = rootDirectory, values = URLResourceValues()
        values.isExcludedFromBackup = true
        try? root.setResourceValues(values)
        try? fm.removeItem(at: stagingDirectory)
    }

    /// The new version did not compile: the older one takes its place again.
    func restoreOlder() {
        let fm = FileManager.default
        guard fm.fileExists(atPath: replacedDirectory.path) else { return }
        try? fm.removeItem(at: rootDirectory)
        try? fm.moveItem(at: replacedDirectory, to: rootDirectory)
        statusCache.set(nil)
        if isCompiled { ModelLoad.remember(LocalRecognitionChoice.qwen3_17B) }
    }

    public func fileURL(for relativePath: String) -> URL {
        rootDirectory.appendingPathComponent(relativePath)
    }

    public var encoderURL: URL { fileURL(for: isOlder ? "e17m.mlmodelc" : "e17m.aimodel") }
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
                guard !olderFiles.isEmpty, olderFiles.allSatisfy({ verifyFileEntry($0, fm: fm) }) else { return .incomplete(firstMissingIndex: idx) }
                return .downloaded(compiled: markedByThisInstall, older: true)
            }
        }
        return .downloaded(compiled: markedByThisInstall, older: false)
    }

    /// The model here is the version before this build's: it works until the user has downloaded the new one.
    public var isOlder: Bool {
        guard isDownloaded, case .downloaded(_, older: true) = statusCache.get() else { return false }
        return true
    }
    /// This build's version is here: nothing to download.
    public var isCurrent: Bool { isDownloaded && !isOlder }

    /// Returns true only when every file of this version, or of the one before it, exists on disk with its exact expected byte length.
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
            case .downloaded(compiled: true, _):
                return true
            case .downloaded(compiled: false, let older):
                if markedByThisInstall {
                    statusCache.set(.downloaded(compiled: true, older: older))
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
        if case .downloaded(let compiled, _) = fresh {
            return compiled
        }
        return false
    }

    public func markCompiled() {
        let fm = FileManager.default
        try? fm.createDirectory(at: rootDirectory, withIntermediateDirectories: true)
        var url = compiledMarkerURL
        try? Data(install.utf8).write(to: url, options: .atomic)
        try? fm.removeItem(at: replacedDirectory)
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try? url.setResourceValues(values)
        if case .downloaded(_, let older) = statusCache.get() {
            statusCache.set(.downloaded(compiled: true, older: older))
        } else {
            statusCache.set(nil)
        }
    }

    public func deleteModel() throws {
        defer { statusCache.set(nil) }
        ModelLoad.forget(LocalRecognitionChoice.qwen3_17B)
        let fm = FileManager.default
        try? fm.removeItem(at: replacedDirectory)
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
}
