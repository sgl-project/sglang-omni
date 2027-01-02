import Combine
import CryptoKit
import Foundation
import Network

/// What the download screen shows.
public struct DownloadState: Equatable, Sendable {
    public enum Phase: Equatable, Sendable {
        case idle
        case waitingForWiFi
        /// Offline or the server unreachable: retries with backoff, and at once when the network returns.
        case waitingForNetwork
        case downloading
        case paused
        case verifying
        case ready
        case failed(DownloadFailure)
    }
    public var phase: Phase = .idle
    public var bytesDone: Int64 = 0
    public var bytesTotal: Int64 = 0
    /// Parts whose files are all assembled, verified and listed in the ready folder's manifest.json.
    public var readyParts: Set<String> = []
    /// The exact set of model parts currently targeted by this download (used by per-model UI rows to scope progress).
    public var activeParts: Set<String> = []
    /// The user's choice to download over cellular data, saved across launches.
    public var cellularAllowed = false
    /// The clean-up model the download is for, and its size while the download leaves it out until the user accepts it
    /// (0 otherwise).
    public var cleanupModel = LocalCleanupChoice.qwen3_4B
    public var cleanupBytes: Int64 = 0
}

/// Downloads the catalog's models into Application Support, chunk by chunk, in the main app only (never the keyboard).
/// Layout under `root` (excluded from backup): chunks/<sha256> verified chunks, incoming/ chunks being checked,
/// <version>.partial/ files being assembled, <version>/ the ready folder (assembled files and manifest.json, which
/// LocalInstall verifies), settings.json the user's pause and cellular choices. A file is assembled by appending its
/// chunks in order and deleting each chunk once no other file needs it, so the models are never on disk twice.
/// All state lives on `queue`, which is also the session's delegate queue.
public final class ModelDownloader: NSObject, ObservableObject, URLSessionDownloadDelegate, @unchecked Sendable {
    public enum Network: Sendable { case unknown, offline, wifi, cellular }

    /// Room kept free beyond the download itself: what the models of `parts` still take when they compile, and what a
    /// compile leaves free. A part that is there has begun to compile: the free storage already shows what it took.
    static func defaultReserveBytes(_ parts: Set<String>) -> Int64 {
        let recognition = parts.contains(ModelCatalog.firstPart) ? LocalRecognitionChoice.qwen3_06B.compilePeak : 0
        let cleanup = LocalCleanupChoice.allCases.filter { !parts.isDisjoint(with: $0.parts) }.map(\.compilePeak).max() ?? 0
        return recognition + cleanup + ModelLoad.spaceLeft
    }
    static let maximumBackoffSeconds: TimeInterval = 300
    static let maximumCorruptArrivals = 3
    static let readBlockBytes = 1 << 20

    /// Main thread: the state for the UI.
    @Published public private(set) var state = DownloadState()
    /// The assembled files and their manifest.json. Complete when the phase is ready; each part in readyParts is usable earlier.
    public let readyFolder: URL

    /// What the user asked for: the recognition, and the clean-up model in use once accepted. Changed only by choose and
    /// addCleanup, on the main thread inside `queue`, so both may read it.
    public private(set) var catalog: ModelCatalog
    /// Everything this build lists, both clean-up models included.
    private let full: ModelCatalog
    private let asksForCleanup: Bool
    /// The build's base URL, then optional mirrors chosen manually via `selectSource(index:)`.
    /// When `autoFailoverMirrors` is false (the default), downloads never silently redirect to a mirror.
    private let baseURLs: [URL]
    public let autoFailoverMirrors: Bool
    private var base: URL { baseURLs[(settings.base ?? 0) % baseURLs.count] }
    /// The transfers and bytes at the last checkStall, and how many checks in a row found the same.
    private var lastSeen: (ids: Set<Int>, bytes: Int64)?
    private var stalledChecks = 0
    private var stallTimer: DispatchSourceTimer?
    private let root: URL
    private let chunksFolder: URL
    private let incomingFolder: URL
    private let partialFolder: URL
    private let settingsURL: URL
    private let maximumConcurrentChunks: Int
    private let fixedReserveBytes: Int64?
    private let reuseFolders: [URL]
    private let freeBytes: @Sendable (URL) -> Int64
    private let after: @Sendable (TimeInterval, @escaping @Sendable () -> Void) -> Void
    let queue = DispatchQueue(label: "voxt.model-download")
    private(set) var session: URLSession!
    /// Used while the app is in front: iOS held a background session to 5-10 MB/s on an iPhone where this one reached
    /// 33-43 (12-23). nil: `session` does everything.
    private var foregroundSession: URLSession?
    private var inForeground = false
    /// Lists the session's tasks for adoption; tests hold it to put a network change before adoption ends.
    var listTasks: (URLSession, @escaping @Sendable ([URLSessionTask]) -> Void) -> Void = { $0.getAllTasks(completionHandler: $1) }
    private var monitor: NWPathMonitor?

    private struct Settings: Codable {
        var paused = false
        var allowCellular = false
        /// switchesWhenReady; optional so that a settings.json from before it still decodes.
        var switchWhenReady: Bool?
        /// Written before there was a choice of clean-up models: the download had no 4B. `cleanups` replaces it.
        var recognitionOnly: Bool?
        /// The clean-up models the user accepted (LocalCleanupChoice): the app asks before fetching another one.
        var cleanups: [String]?
        /// Which of baseURLs served last: a launch in the background goes on with the host that works.
        var base: Int?
        /// Explicit per-model target parts requested via `downloadParts(_:)`. When set, `scope()` fetches ONLY these parts.
        var explicitParts: [String]? = nil
    }
    private var current = DownloadState()
    private var settings = Settings()
    private var started = false
    /// Between the first start and the session listing its tasks: nothing is scheduled, or a transfer still running in
    /// the background would be fetched again and the copy adopted later cancelled.
    private var adopting = false
    private var invalidated = false
    /// The parts manifest.json lists; nil until this run first writes it.
    private var manifestParts: Set<String>?
    private var network = Network.unknown
    /// Task identifier (negative in the foreground session: each session counts from 1) -> chunk hash; a cancelled task's late completion finds nothing here and is ignored.
    private(set) var inflight: [Int: String] = [:]
    private var tasks: [Int: URLSessionDownloadTask] = [:]
    private var rejected: [Int: DownloadFailure] = [:]
    private var corruptArrivals: [String: Int] = [:]
    private var verifiedChunks: Set<String> = []
    private var appendedChunks: [String: Int] = [:]
    private var completeFiles: Set<String> = []
    private var networkFailures = 0
    private var retryPending = false
    private var retryGeneration = 0
    private var backgroundCompletion: (() -> Void)?

    /// - Parameters:
    ///   - asksForCleanup: a first download leaves the 4B out until addCleanup.
    ///   - foreground: for the transfers started while the app is in front (`setForeground`).
    ///   - reuseFolders: folders (the installed Models) whose matching files are cloned instead of fetched.
    public init(catalog: ModelCatalog, baseURL: URL, mirrors: [URL] = [], autoFailoverMirrors: Bool = false, root: URL, configuration: URLSessionConfiguration,
                foreground: URLSessionConfiguration? = nil, maximumConcurrentChunks: Int = 3, reserveBytes: Int64? = nil,
                asksForCleanup: Bool = false, reuseFolders: [URL] = [],
                freeBytes: @escaping @Sendable (URL) -> Int64 = { ModelDownloader.volumeFreeBytes($0) },
                after: @escaping @Sendable (TimeInterval, @escaping @Sendable () -> Void) -> Void = { delay, work in
                    DispatchQueue.global().asyncAfter(deadline: .now() + delay, execute: work)
                }) {
        self.catalog = catalog
        full = catalog
        self.asksForCleanup = asksForCleanup
        baseURLs = [baseURL] + mirrors
        self.autoFailoverMirrors = autoFailoverMirrors
        self.root = root
        chunksFolder = root.appendingPathComponent("chunks", isDirectory: true)
        incomingFolder = root.appendingPathComponent("incoming", isDirectory: true)
        partialFolder = root.appendingPathComponent(catalog.version + ".partial", isDirectory: true)
        readyFolder = root.appendingPathComponent(catalog.version, isDirectory: true)
        settingsURL = root.appendingPathComponent("settings.json")
        self.maximumConcurrentChunks = maximumConcurrentChunks
        fixedReserveBytes = reserveBytes
        self.reuseFolders = reuseFolders
        self.freeBytes = freeBytes
        self.after = after
        super.init()
        if let data = try? Data(contentsOf: settingsURL), let saved = try? JSONDecoder().decode(Settings.self, from: data) {
            settings = saved
        }
        scope()  // the screen shows the size and the network choice before the first start
        current.cellularAllowed = settings.allowCellular
        state = current
        let delegateQueue = OperationQueue()
        delegateQueue.underlyingQueue = queue
        delegateQueue.maxConcurrentOperationCount = 1
        configuration.httpMaximumConnectionsPerHost = maximumConcurrentChunks
        session = URLSession(configuration: configuration, delegate: self, delegateQueue: delegateQueue)
        foreground?.httpMaximumConnectionsPerHost = maximumConcurrentChunks
        foregroundSession = foreground.map { URLSession(configuration: $0, delegate: self, delegateQueue: delegateQueue) }
    }

    /// The app's one downloader: a background session that iOS keeps running after the app is suspended or ended.
    /// Create it once, at launch, so that it re-attaches to the session's tasks; root defaults to Application
    /// Support/ModelDownload, on the same volume as the Models folder.
    /// `name` tells the sessions of two downloaders apart.
    public static func background(catalog: ModelCatalog, baseURL: URL, mirrors: [URL] = [], autoFailoverMirrors: Bool = false, root: URL? = nil, name: String = "models",
                                  reserveBytes: Int64? = nil, asksForCleanup: Bool = false, reuseFolders: [URL] = []) -> ModelDownloader {
        let configuration = URLSessionConfiguration.background(withIdentifier: (Bundle.main.bundleIdentifier ?? "voxt") + "." + name)
        configuration.sessionSendsLaunchEvents = true
        configuration.isDiscretionary = false
        let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        let downloader = ModelDownloader(catalog: catalog, baseURL: baseURL, mirrors: mirrors, autoFailoverMirrors: autoFailoverMirrors,
                                         root: root ?? support.appendingPathComponent("ModelDownload", isDirectory: true),
                                         configuration: configuration, foreground: .ephemeral, reserveBytes: reserveBytes,
                                         asksForCleanup: asksForCleanup, reuseFolders: reuseFolders)
        downloader.monitorNetwork()
        downloader.watchForStalls()
        inApp[configuration.identifier!] = downloader
        return downloader
    }

    /// The app's downloader for this build (`catalog`: its catalog.json, `baseURL`: VoxtModelBaseURL); nil without
    /// both, or with a base that is not HTTPS: the app then says downloads are not available. `models`, the installed
    /// Models, is reused: after an install moved the files out, a relaunch clones them back instead of fetching.
    /// Where the models take turns in memory the 4B is a trial, so its download is asked for apart.
    /// `root` and `configuration`: tests only; the app's are the defaults of `background`.
    public static func forBuild(catalog: Data?, baseURL: String?, models: URL, root: URL? = nil,
                                configuration: URLSessionConfiguration? = nil, autoFailoverMirrors: Bool = false,
                                freeBytes: @escaping @Sendable (URL) -> Int64 = { ModelDownloader.volumeFreeBytes($0) }) -> ModelDownloader? {
        let asks = LocalEngines.littleMemory
        guard let base = baseURL.flatMap(URL.init(string:)), base.scheme == "https",
              let catalog = catalog.flatMap({ try? ModelCatalog(data: $0) }) else { return nil }
        let mirrors = Self.mirrors(of: base)
        guard let root, let configuration else {
            return background(catalog: catalog, baseURL: base, mirrors: mirrors, autoFailoverMirrors: autoFailoverMirrors, asksForCleanup: asks, reuseFolders: [models])
        }
        return ModelDownloader(catalog: catalog, baseURL: base, mirrors: mirrors, autoFailoverMirrors: autoFailoverMirrors, root: root, configuration: configuration,
                               asksForCleanup: asks, reuseFolders: [models], freeBytes: freeBytes)
    }

    /// Where Hugging Face cannot be reached, hf-mirror.com serves the same paths; any other host has no mirror.
    static func mirrors(of base: URL) -> [URL] {
        let official = Qwen3ASRANEMirror.huggingFace.baseURLString + "/", text = base.absoluteString
        guard text.hasPrefix(official) else { return [] }
        return [URL(string: Qwen3ASRANEMirror.hfMirror.baseURLString + "/" + text.dropFirst(official.count))].compactMap { $0 }
    }

    /// Why the 4B in `models` must not load on this launch, nil when it may. Where the models take turns only this
    /// build's 4B (`catalog`: its catalog.json) is known to fit: another one installed before it could end the app. A build
    /// that lists no 4B refuses any, also when it cannot download.
    public static func refusedCleanup(in models: URL, catalog: Data?) -> LocalReadiness.Model? {
        guard LocalEngines.littleMemory else { return nil }
        let cleanup = catalog.flatMap { try? ModelCatalog(data: $0) }?.cleaning(with: .qwen3_4B).files.filter { $0.part != ModelCatalog.firstPart } ?? []
        let listed = ModelCatalog.listed(models)
        return !cleanup.isEmpty && cleanup.allSatisfy { ModelCatalog.lists(listed, $0) } ? nil : .notInstalled
    }

    /// Free bytes on the volume of `url`, or of its nearest folder that exists (the staging root before the first start).
    public static func volumeFreeBytes(_ url: URL) -> Int64 {
        var url = url
        while !FileManager.default.fileExists(atPath: url.path), url.pathComponents.count > 1 { url.deleteLastPathComponent() }
        let values = try? url.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey, .volumeAvailableCapacityKey])
        return values?.volumeAvailableCapacityForImportantUsage ?? Int64(values?.volumeAvailableCapacity ?? 0)
    }

    // MARK: Entry points for the UI

    /// Whether start() ever ran here: the user asked for the models, so a relaunch may continue without asking again.
    public var wasStarted: Bool { FileManager.default.fileExists(atPath: readyFolder.path) }

    /// The user's pause, saved across launches (read before the first start too).
    public var isPaused: Bool { queue.sync { settings.paused } }

    /// True when the active download was started explicitly for individual model parts via `downloadParts(_:)`.
    public var hasExplicitParts: Bool { queue.sync { settings.explicitParts != nil } }

    /// The user asked for the local models with another engine in use: the app switches to them once their ASR is ready
    /// (AppModel.wantsLocal). Saved across launches, apart from the download itself, which may be long finished.
    public var switchesWhenReady: Bool { queue.sync { settings.switchWhenReady == true } }

    public func switchWhenReady(_ on: Bool) {
        queue.async {
            self.settings.switchWhenReady = on
            self.saveSettings()
        }
    }

    /// Free bytes the rest of the download lacks now (0 when it fits), as start() and resume() check it. Main thread.
    public var shortfall: Int64 { max(0, neededBytes(state) - freeBytes(root)) }

    /// The rest of the download, a chunk per transfer (temporary files) and the reserve.
    private func neededBytes(_ s: DownloadState) -> Int64 {
        s.bytesTotal - s.bytesDone + Int64(maximumConcurrentChunks) * catalog.chunkBytes
            + (fixedReserveBytes ?? Self.defaultReserveBytes(Set(catalog.files.map(\.part)).subtracting(s.readyParts)))
    }

    /// Starts or continues the download; a user's pause stays until resume().
    public func start() { queue.async { self.begin() } }

    /// The clean-up model in use. Another one than before ends the transfers in progress and forgets what this run read of
    /// the staging, as after a launch: the caller then starts what is missing. Main thread.
    public func choose(_ choice: LocalCleanupChoice) {
        queue.sync {
            guard choice != current.cleanupModel else { return }
            current.cleanupModel = choice
            if settings.explicitParts != nil {
                publish()
                return
            }
            cancelTransfers()
            forget()
            started = false
            current.phase = .idle
            scope()
            publish()
        }
    }

    /// Whether the user asked for `choice`: with the first download unless the app asks apart, or later (addCleanup).
    private func accepted(_ choice: LocalCleanupChoice) -> Bool {
        if let cleanups = settings.cleanups { return cleanups.contains(choice.rawValue) }
        return wasStarted ? choice == .qwen3_4B && settings.recognitionOnly != true : !asksForCleanup
    }

    /// `catalog` and the state's sizes, from explicit per-model parts when set, otherwise the clean-up bundle.
    private func scope() {
        if let explicit = settings.explicitParts, !explicit.isEmpty {
            let target = Set(explicit)
            catalog = full.filtering(parts: target)
            current.activeParts = target
            refreshProgress()
            current.cleanupBytes = 0
            return
        }
        let whole = full.cleaning(with: current.cleanupModel)
        catalog = accepted(current.cleanupModel) ? whole : whole.recognitionOnly
        current.activeParts = Set(catalog.files.map(\.part))
        refreshProgress()
        current.cleanupBytes = whole.files.reduce(0) { $0 + $1.bytes } - current.bytesTotal
    }

    /// Downloads ONLY the requested model parts (e.g. `["qasr06am"]`, `["coreai-08b"]`, or `["coreml-4b-am", "q4b.gguf"]`)
    /// without bundling unrelated models and while preserving previously installed parts in `readyFolder/manifest.json`.
    @discardableResult
    public func downloadParts(_ parts: [String]) -> DownloadState? {
        guard !parts.isEmpty else { return nil }
        let nextState = queue.sync { () -> DownloadState? in
            guard !invalidated else { return nil }
            settings.explicitParts = parts
            settings.paused = false
            saveSettings()
            cancelTransfers()
            forget()
            started = false
            current.phase = .idle
            networkFailures = 0
            retryPending = false
            scope()
            current.activeParts = Set(parts)
            current.phase = .downloading
            publish()
            return current
        }
        if nextState != nil {
            queue.async { self.begin() }
        }
        return nextState
    }

    /// True when every file belonging to `part` exists with matching byte size in `readyFolder` or any `reuseFolders`.
    public func isPartReadyOnDisk(_ part: String) -> Bool {
        let partFiles = full.files.filter { $0.part == part }
        guard !partFiles.isEmpty else { return false }
        let roots = [readyFolder] + reuseFolders
        return partFiles.allSatisfy { file in
            roots.contains { root in
                guard let url = try? safeURL(root, file.path) else { return false }
                return Self.size(url) == file.bytes
            }
        }
    }

    /// Deletes ONLY the specified model parts from staging and installed folders while preserving all other parts.
    public func deleteParts(_ parts: [String]) {
        let target = Set(parts)
        guard !target.isEmpty else { return }
        queue.sync {
            if !target.isDisjoint(with: current.activeParts) {
                cancelTransfers()
                if let explicit = settings.explicitParts, !Set(explicit).isDisjoint(with: target) {
                    settings.explicitParts = nil
                    saveSettings()
                }
                if [.downloading, .verifying, .waitingForWiFi, .waitingForNetwork, .paused].contains(current.phase) {
                    current.phase = .idle
                }
            }
            let fm = FileManager.default
            let folders = [readyFolder, partialFolder] + reuseFolders
            for folder in folders {
                for part in target {
                    let url = folder.appendingPathComponent(part)
                    try? fm.removeItem(at: url)
                    try? fm.removeItem(at: folder.appendingPathComponent(".\(part).release"))
                    try? fm.removeItem(at: folder.appendingPathComponent(".\(part).verified"))
                }
                let manifestURL = folder.appendingPathComponent("manifest.json")
                if let existing = ModelCatalog.listed(folder) {
                    let filtered = existing.filter { key, _ in
                        let part = String(key.split(separator: "/")[0])
                        return !target.contains(part)
                    }
                    if let data = try? JSONSerialization.data(withJSONObject: filtered, options: [.sortedKeys, .prettyPrinted]) {
                        try? data.write(to: manifestURL, options: .atomic)
                    }
                }
            }
            forget()
            started = false
            scope()
            publish()
        }
    }

    /// Drops what this run knows of the staged files: openStaging reads them again.
    private func forget() {
        completeFiles = []
        appendedChunks = [:]
        verifiedChunks = []
        manifestParts = nil
    }

    /// The user accepted the clean-up's download (DownloadState.cleanupBytes): from now on it belongs to what they asked for.
    /// False when there is nothing to add. Main thread; resume() then starts it.
    public func addCleanup() -> Bool {
        let added = queue.sync {
            guard current.cleanupBytes > 0 else { return false }
            settings.cleanups = LocalCleanupChoice.allCases.filter { $0 == current.cleanupModel || accepted($0) }.map(\.rawValue)
            saveSettings()
            scope()
            return true
        }
        if added { repair() }  // a finished download opens again and reads what is there of the clean-up
        return added
    }

    /// Try again on the models: the staged and installed files may have changed since this run read them, so it forgets
    /// what it knew of them, reads them again as a relaunch does (off the main thread) and fetches what is gone or damaged.
    /// `damaged`: the parts the loader found damaged, whose installed files are hashed first (takeBack).
    public func repair(damaged parts: Set<String> = []) {
        queue.async {
            do {
                try self.takeBack(parts)
                guard self.started else { return self.begin() }
                self.cancelTransfers()
                self.forget()
                switch self.current.phase {
                case .ready, .failed: self.current.phase = .idle
                default: break
                }
                try self.openStaging()
            } catch {
                return self.fail(error as? DownloadFailure ?? .storage(error.localizedDescription))
            }
            self.begin()
        }
    }

    /// An installed file of `parts` keeps its size when its bytes change, so each is hashed: one that differs from the
    /// catalog stops being installed. It moves to the ready folder (unless a copy is there), where openStaging keeps
    /// its good chunks and fetches the bad ones.
    private func takeBack(_ parts: Set<String>) throws {
        for (folder, listed) in reuseFolders.map({ ($0, ModelCatalog.listed($0)) }) {
            for file in catalog.files where parts.contains(file.part) && ModelCatalog.lists(listed, file) {
                guard let installed = try? safeURL(folder, file.path), Self.size(installed) == file.bytes,
                      (try? Self.sha256(installed)) != file.sha256 else { continue }
                let final = try safeURL(readyFolder, file.path)
                if FileManager.default.fileExists(atPath: final.path) {
                    try FileManager.default.removeItem(at: installed)
                } else {
                    try FileManager.default.createDirectory(at: final.deletingLastPathComponent(), withIntermediateDirectories: true)
                    try FileManager.default.moveItem(at: installed, to: final)
                }
            }
        }
    }

    /// Stops every transfer and stays paused, across network changes and relaunches, until resume().
    public func pause() {
        queue.async {
            self.settings.paused = true
            self.saveSettings()
            self.cancelTransfers()
            self.schedule()
        }
    }

    /// Continues after pause() or retries after a failure (space checked again).
    public func resume() {
        queue.async {
            self.settings.paused = false
            self.saveSettings()
            if case .failed = self.current.phase { self.current.phase = .idle }
            self.networkFailures = 0
            self.retryPending = false
            self.begin()
        }
    }

    /// The user's choice to download over cellular data; off by default.
    public func allowCellular(_ allowed: Bool) {
        queue.async {
            guard allowed != self.settings.allowCellular else { return }
            self.settings.allowCellular = allowed
            self.current.cellularAllowed = allowed
            self.saveSettings()
            // the running requests carry the old choice
            self.cancelTransfers()
            self.schedule()
        }
    }

    /// The app came to the front or is leaving it. Leaving, the chunks on their way start again in the background
    /// session, which goes on while the app is suspended; coming back, the background's chunks finish where they are.
    public func setForeground(_ active: Bool) {
        queue.async {
            guard active != self.inForeground else { return }
            self.inForeground = active
            if !active {
                for (id, task) in self.tasks where id < 0 {
                    task.cancel()
                    self.tasks[id] = nil
                    self.inflight[id] = nil
                }
            }
            self.schedule()
        }
    }

    private func key(_ task: URLSessionTask, in session: URLSession) -> Int {
        session === foregroundSession ? -task.taskIdentifier : task.taskIdentifier
    }

    /// From NWPathMonitor (monitorNetwork) or a test.
    func networkChanged(_ network: Network) {
        queue.async {
            self.network = network
            if self.usable(network) {
                // back online: continue now instead of waiting for the backoff
                self.retryPending = false
                self.retryGeneration += 1
            }
            self.schedule()
        }
    }

    /// Fetches the models again after a cancel, a failure or their deletion, from `baseURLs[index]` first.
    public func restart(from index: Int) {
        queue.async {
            self.settings.paused = false
            self.settings.base = max(0, min(index, self.baseURLs.count - 1))
            self.networkFailures = 0
            self.retryPending = false
            self.saveSettings()
        }
        repair()
    }

    /// Explicitly chooses `baseURLs[index]` (0 = official, 1 = optional mirror) without automatic failover.
    public func selectSource(index: Int) {
        queue.async {
            let clamped = max(0, min(index, self.baseURLs.count - 1))
            guard self.settings.base != clamped else { return }
            self.settings.base = clamped
            self.saveSettings()
            if self.started && !self.settings.paused && !self.inflight.isEmpty {
                self.cancelTransfers()
                self.schedule()
            }
        }
    }

    /// The app's downloaders by the identifier of their background session. Main thread.
    nonisolated(unsafe) private static var inApp: [String: ModelDownloader] = [:]

    /// From application(_:handleEventsForBackgroundURLSession:completionHandler:).
    public static func handleBackgroundEvents(of session: String, _ completion: @escaping () -> Void) {
        guard let downloader = inApp[session] else { return completion() }
        downloader.handleBackgroundEvents(completion)
    }

    func handleBackgroundEvents(_ completion: @escaping () -> Void) { queue.async { self.backgroundCompletion = completion } }

    func monitorNetwork() {
        let monitor = NWPathMonitor()
        monitor.pathUpdateHandler = { [weak self] path in
            let network: Network
            if path.status != .satisfied {
                network = .offline
            } else if path.isExpensive || (path.usesInterfaceType(.cellular) && !path.usesInterfaceType(.wifi)) {
                network = .cellular
            } else {
                network = .wifi
            }
            self?.networkChanged(network)
        }
        monitor.start(queue: queue)
        self.monitor = monitor
    }

    /// A background session keeps trying a host it cannot reach and reports no error, so the mirror would never get its
    /// turn: 30 s of the app running without one new byte moves on to it. Time spent suspended counts as one check.
    private func watchForStalls() {
        guard autoFailoverMirrors, baseURLs.count > 1 else { return }
        let timer = DispatchSource.makeTimerSource(queue: queue)
        timer.schedule(deadline: .now() + 10, repeating: 10)
        timer.setEventHandler { [weak self] in self?.checkStall() }
        timer.resume()
        stallTimer = timer
    }

    /// On `queue`.
    func checkStall() {
        let seen = (ids: Set(inflight.keys), bytes: tasks.values.reduce(0) { $0 + $1.countOfBytesReceived })
        let same = lastSeen.map { $0 == seen } ?? false
        lastSeen = seen
        stalledChecks = same && !inflight.isEmpty && network != .offline ? stalledChecks + 1 : 0
        guard stalledChecks >= 3 else { return }
        stalledChecks = 0
        useNextBase()
        cancelTransfers()
        schedule()
    }

    private func useNextBase() {
        guard baseURLs.count > 1 else { return }
        settings.base = ((settings.base ?? 0) + 1) % baseURLs.count
        saveSettings()
    }

    /// Ends the session without waiting for its tasks, as the app ending does; for tests.
    func invalidate() {
        queue.sync {
            invalidated = true
            started = false
            cancelTransfers()
        }
        monitor?.cancel()
        stallTimer?.cancel()
        session.invalidateAndCancel()
        foregroundSession?.invalidateAndCancel()
    }

    /// The state as of now, read off the main thread; for tests.
    var snapshot: DownloadState { queue.sync { current } }

    // MARK: Queue

    private func usable(_ network: Network) -> Bool {
        network == .wifi || network == .unknown || (network == .cellular && settings.allowCellular)
    }

    private func publish() {
        let state = current
        DispatchQueue.main.async { self.state = state }
    }

    private func fail(_ failure: DownloadFailure) {
        cancelTransfers()
        current.phase = .failed(failure)
        publish()
    }

    private func saveSettings() {
        do {
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
            try JSONEncoder().encode(settings).write(to: settingsURL, options: .atomic)
        } catch { fail(.storage("settings: \(error.localizedDescription)")) }
    }

    private func cancelTransfers() {
        tasks.values.forEach { $0.cancel() }
        tasks.removeAll()
        inflight.removeAll()
    }

    private func begin() {
        guard !invalidated, !adopting else { return }  // adopt() begins once the tasks are known
        do {
            if !started {
                if !wasStarted {
                    settings.cleanups = accepted(current.cleanupModel) ? [current.cleanupModel.rawValue] : []
                    saveSettings()
                }
                try openStaging()
                started = true
                adopting = true
                listTasks(session) { running in
                    self.queue.async { self.adopt(running) }
                }
                return
            }
            try assemble()
            refreshProgress()
            if current.readyParts != manifestParts {
                // Only whole parts: LocalInstall installs what manifest.json lists.
                // Merge previously installed parts outside `catalog` so downloading one model never drops another.
                let existingManifest = ModelCatalog.listed(readyFolder) ?? [:]
                let catalogParts = Set(catalog.files.map(\.part))
                var mergedFiles: [ModelCatalog.File] = catalog.files.filter { current.readyParts.contains($0.part) }
                for file in full.files where !catalogParts.contains(file.part) {
                    if ModelCatalog.lists(existingManifest, file),
                       let url = try? safeURL(readyFolder, file.path),
                       Self.size(url) == file.bytes {
                        mergedFiles.append(file)
                    }
                }
                try ModelCatalog.manifest(mergedFiles)
                    .write(to: readyFolder.appendingPathComponent("manifest.json"), options: .atomic)
                manifestParts = current.readyParts
            }
            if current.readyParts.count == Set(catalog.files.map(\.part)).count {
                try finish()
            } else if case .failed = current.phase {
                publish()
            } else if !settings.paused {
                let neededBytes = neededBytes(current)
                let availableBytes = freeBytes(root)
                if availableBytes < neededBytes {
                    fail(.insufficientSpace(neededBytes: neededBytes, availableBytes: availableBytes))
                } else {
                    schedule()
                }
            } else {
                schedule()
            }
        } catch let failure as DownloadFailure {
            fail(failure)
        } catch {
            fail(.storage(error.localizedDescription))
        }
    }

    /// Creates the folders, reads what earlier runs left: settings, verified chunks, partly assembled files.
    private func openStaging() throws {
        let files = FileManager.default
        for folder in [root, chunksFolder, incomingFolder, partialFolder, readyFolder] {
            try files.createDirectory(at: folder, withIntermediateDirectories: true)
        }
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        var excluded = root
        try excluded.setResourceValues(values)
        if let data = try? Data(contentsOf: settingsURL), let saved = try? JSONDecoder().decode(Settings.self, from: data) {
            settings = saved
            current.cellularAllowed = saved.allowCellular
        }
        for leftover in try files.contentsOfDirectory(atPath: incomingFolder.path) {
            try files.removeItem(at: incomingFolder.appendingPathComponent(leftover))
        }
        // chunks are content-addressed: another version's chunk this catalog also lists is kept
        let wanted = Set(full.files.flatMap(\.chunks))
        for name in try files.contentsOfDirectory(atPath: chunksFolder.path) {
            if wanted.contains(name) { verifiedChunks.insert(name) } else { try files.removeItem(at: chunksFolder.appendingPathComponent(name)) }
        }
        let reuseSources = reuseFolders + (try files.contentsOfDirectory(atPath: root.path))
            .filter { ModelCatalog.isHash($0) && $0 != catalog.version }
            .map { root.appendingPathComponent($0, isDirectory: true) }
        for file in catalog.files {
            let final = try safeURL(readyFolder, file.path), partial = try safeURL(partialFolder, file.path)
            if let size = Self.size(final), size == file.bytes {
                // its size proves nothing: a byte changed on disk keeps it (on `queue`, never the main thread)
                if try Self.sha256(final) == file.sha256 {
                    completeFiles.insert(file.path)
                } else {
                    try? files.removeItem(at: partial)
                    try files.createDirectory(at: partial.deletingLastPathComponent(), withIntermediateDirectories: true)
                    try files.moveItem(at: final, to: partial)
                    try repair(file, partial: partial, final: final)
                }
            } else if let size = Self.size(final), Self.size(partial) == nil {
                // a final cut short or grown since it was staged: kept as the partial, its good chunks are kept
                try files.createDirectory(at: partial.deletingLastPathComponent(), withIntermediateDirectories: true)
                try files.moveItem(at: final, to: partial)
                let handle = try FileHandle(forWritingTo: partial)
                try handle.truncate(atOffset: UInt64(min(size, file.bytes)))
                try handle.close()
                try repair(file, partial: partial, final: final)
            } else if let size = Self.size(partial) {
                try? files.removeItem(at: final)  // a wrong-length final: the partial is kept, it blocks completeFile's move
                // a crash can cut the last append short: keep whole chunks only
                let whole = min(Int(size / catalog.chunkBytes), file.chunks.count)
                let handle = try FileHandle(forWritingTo: partial)
                try handle.truncate(atOffset: UInt64(Int64(whole) * catalog.chunkBytes))
                try handle.close()
                appendedChunks[file.path] = whole
            } else if try reuse(file, from: reuseSources, to: partial) {
                try repair(file, partial: partial, final: final)
            }
        }
        refreshProgress()
    }

    /// A whole-length file that may be damaged: its good chunks after the first bad one become verified chunks, the file
    /// is cut at the bad one, and the assembly fetches only the bad ones and checks the whole file again (completeFile).
    private func repair(_ file: ModelCatalog.File, partial: URL, final: URL) throws {
        let reader = try FileHandle(forReadingFrom: partial)
        defer { try? reader.close() }
        var firstBad: Int?
        for (index, chunk) in file.chunks.enumerated() {
            let data = try autoreleasepool { try reader.read(upToCount: Int(catalog.chunkBytes)) ?? Data() }
            guard ModelCatalog.hex(SHA256.hash(data: data)) == chunk else {
                if firstBad == nil { firstBad = index }
                continue
            }
            if firstBad != nil, !verifiedChunks.contains(chunk) {
                try data.write(to: chunksFolder.appendingPathComponent(chunk), options: .atomic)
                verifiedChunks.insert(chunk)
            }
        }
        guard let firstBad else { return try completeFile(file, partial: partial, final: final) }
        let writer = try FileHandle(forWritingTo: partial)
        try writer.truncate(atOffset: UInt64(Int64(firstBad) * catalog.chunkBytes))
        try writer.close()
        appendedChunks[file.path] = firstBad
    }

    /// Clones a file another version or the installed Models already has (same path and size; `repair` hashes the clone).
    /// Their manifest.json is not asked: an install cut short has moved files into Models that it does not list yet.
    private func reuse(_ file: ModelCatalog.File, from sources: [URL], to partial: URL) throws -> Bool {
        for source in sources {
            guard let existing = try? safeURL(source, file.path),
                  (try? existing.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true,
                  Self.size(existing) == file.bytes else { continue }  // one cut short is fetched instead
            try FileManager.default.createDirectory(at: partial.deletingLastPathComponent(), withIntermediateDirectories: true)
            try FileManager.default.copyItem(at: existing, to: partial)
            return true
        }
        return false
    }

    private func adopt(_ running: [URLSessionTask]) {
        adopting = false
        let needed = Set(catalog.files.filter { !completeFiles.contains($0.path) }.flatMap(\.chunks)).subtracting(verifiedChunks)
        for task in running {
            if let download = task as? URLSessionDownloadTask, let chunk = task.taskDescription, needed.contains(chunk),
               !inflight.values.contains(chunk), !settings.paused {
                inflight[task.taskIdentifier] = chunk
                tasks[task.taskIdentifier] = download
            } else {
                task.cancel()
            }
        }
        begin()
    }

    /// Starts transfers up to the concurrency limit, in catalog order, one per chunk however many files share it.
    private func schedule() {
        defer { publish() }
        if case .failed = current.phase { return }
        guard started, !adopting, current.phase != .ready else { return }
        if settings.paused {
            current.phase = .paused
        } else if network == .offline || retryPending {
            current.phase = .waitingForNetwork
        } else if network == .cellular && !settings.allowCellular {
            current.phase = .waitingForWiFi
        } else {
            var wanted: [String] = []
            for file in catalog.files where !completeFiles.contains(file.path) {
                for chunk in file.chunks.dropFirst(appendedChunks[file.path, default: 0])
                where !verifiedChunks.contains(chunk) && !inflight.values.contains(chunk) && !wanted.contains(chunk) {
                    wanted.append(chunk)
                }
            }
            let session = inForeground ? foregroundSession ?? self.session! : self.session!
            for chunk in wanted.prefix(max(0, maximumConcurrentChunks - inflight.count)) {
                var request = request(chunk)
                request.allowsCellularAccess = settings.allowCellular
                request.allowsExpensiveNetworkAccess = settings.allowCellular
                let task = session.downloadTask(with: request)
                task.taskDescription = chunk
                inflight[key(task, in: session)] = chunk
                tasks[key(task, in: session)] = task
                task.resume()
            }
            current.phase = .downloading
        }
    }

    private func request(_ chunk: String) -> URLRequest {
        guard catalog.wholeFiles, let file = catalog.files.first(where: { $0.chunks.contains(chunk) }), let index = file.chunks.firstIndex(of: chunk) else {
            return URLRequest(url: base.appendingPathComponent(chunk))
        }
        var request = URLRequest(url: base.appendingPathComponent(file.path))
        let start = Int64(index) * catalog.chunkBytes
        if file.chunks.count > 1 { request.setValue("bytes=\(start)-\(min(start + catalog.chunkBytes, file.bytes) - 1)", forHTTPHeaderField: "Range") }
        return request
    }

    /// Appends every chunk that is next in its file; a file with all its chunks is verified and moved to the ready folder.
    private func assemble() throws {
        for file in catalog.files where !completeFiles.contains(file.path) {
            let partial = try safeURL(partialFolder, file.path), final = try safeURL(readyFolder, file.path)
            if !FileManager.default.fileExists(atPath: partial.path) {
                try FileManager.default.createDirectory(at: partial.deletingLastPathComponent(), withIntermediateDirectories: true)
                try Data().write(to: partial)
            }
            var appended = appendedChunks[file.path, default: 0]
            while appended < file.chunks.count, verifiedChunks.contains(file.chunks[appended]) {
                let chunk = file.chunks[appended], chunkURL = chunksFolder.appendingPathComponent(chunk)
                let writer = try FileHandle(forWritingTo: partial), reader = try FileHandle(forReadingFrom: chunkURL)
                try writer.seek(toOffset: UInt64(Int64(appended) * catalog.chunkBytes))
                var hasher = SHA256()
                while let block = try autoreleasepool(invoking: { try reader.read(upToCount: Self.readBlockBytes) }), !block.isEmpty {
                    hasher.update(data: block)
                    try writer.write(contentsOf: block)
                }
                try writer.synchronize()
                try writer.close()
                try reader.close()
                guard ModelCatalog.hex(hasher.finalize()) == chunk else {
                    // damaged on disk since it was verified: fetch this chunk again
                    verifiedChunks.remove(chunk)
                    try FileManager.default.removeItem(at: chunkURL)
                    break
                }
                appended += 1
                appendedChunks[file.path] = appended
                let stillNeeded = catalog.files.contains { other in
                    !completeFiles.contains(other.path) && other.chunks.dropFirst(appendedChunks[other.path, default: 0]).contains(chunk)
                }
                if !stillNeeded {
                    verifiedChunks.remove(chunk)
                    try FileManager.default.removeItem(at: chunkURL)
                }
            }
            if appended == file.chunks.count {
                try completeFile(file, partial: partial, final: final)
            }
        }
    }

    private func completeFile(_ file: ModelCatalog.File, partial: URL, final: URL) throws {
        current.phase = .verifying
        publish()
        guard try Self.sha256(partial) == file.sha256, Self.size(partial) == file.bytes else {
            try FileManager.default.removeItem(at: partial)
            appendedChunks[file.path] = nil
            throw DownloadFailure.fileMismatch(file.path)
        }
        try FileManager.default.createDirectory(at: final.deletingLastPathComponent(), withIntermediateDirectories: true)
        try FileManager.default.moveItem(at: partial, to: final)
        completeFiles.insert(file.path)
        appendedChunks[file.path] = nil
    }

    /// Every part is ready: drop the staging leftovers and the folders of other catalog versions.
    private func finish() throws {
        guard current.phase != .ready else { return }  // a second pass: the install may have taken the folders already
        let files = FileManager.default
        // a clean-up model not accepted yet may stand beside another one's half-finished download: choosing that one
        // again goes on where it was
        if current.cleanupBytes == 0 {
            try? files.removeItem(at: partialFolder)
            for name in try files.contentsOfDirectory(atPath: chunksFolder.path) {
                try files.removeItem(at: chunksFolder.appendingPathComponent(name))
            }
            verifiedChunks.removeAll()
        }
        for name in try files.contentsOfDirectory(atPath: root.path) {
            let version = name.hasSuffix(".partial") ? String(name.dropLast(".partial".count)) : name
            if ModelCatalog.isHash(version), version != catalog.version {
                try files.removeItem(at: root.appendingPathComponent(name))
            }
        }
        current.phase = .ready
        refreshProgress()
        publish()
    }

    private func refreshProgress() {
        current.bytesTotal = catalog.files.reduce(0) { $0 + $1.bytes }
        let parts = Set(catalog.files.map(\.part))
        current.readyParts = parts.filter { part in catalog.files.allSatisfy { $0.part != part || completeFiles.contains($0.path) } }
        current.bytesDone = catalog.files.reduce(0) { total, file in
            if completeFiles.contains(file.path) { return total + file.bytes }
            let appended = appendedChunks[file.path, default: 0]
            return total + file.chunks.indices.reduce(0) { sum, index in
                let chunkLength = min(catalog.chunkBytes, file.bytes - Int64(index) * catalog.chunkBytes)
                return sum + (index < appended || verifiedChunks.contains(file.chunks[index]) ? chunkLength : 0)
            }
        }
    }

    /// The URL of a catalog path under `base`, refusing any component on disk that is a symlink.
    private func safeURL(_ base: URL, _ path: String) throws -> URL {
        guard ModelCatalog.isSafe(path) else { throw DownloadFailure.unsafePath(path) }
        var url = base
        for component in path.split(separator: "/") {
            url.appendPathComponent(String(component))
            if (try? FileManager.default.destinationOfSymbolicLink(atPath: url.path)) != nil { throw DownloadFailure.unsafePath(path) }
        }
        return url
    }

    static func size(_ url: URL) -> Int64? {
        (try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? NSNumber)?.int64Value
    }

    static func sha256(_ url: URL) throws -> String {
        let reader = try FileHandle(forReadingFrom: url)
        defer { try? reader.close() }
        var hasher = SHA256()
        // each block is autoreleased: without a pool per read, every file hashed stays in memory until `queue`'s work ends
        while let block = try autoreleasepool(invoking: { try reader.read(upToCount: readBlockBytes) }), !block.isEmpty { hasher.update(data: block) }
        return ModelCatalog.hex(hasher.finalize())
    }

    // MARK: URLSessionDownloadDelegate (on queue)

    /// The file at `location` is deleted when this returns: check it and keep it as a verified chunk, or drop it.
    public func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didFinishDownloadingTo location: URL) {
        guard let chunk = downloadTask.taskDescription else { return }
        let id = key(downloadTask, in: session)
        let status = (downloadTask.response as? HTTPURLResponse)?.statusCode ?? 200
        let sentRange = downloadTask.originalRequest?.value(forHTTPHeaderField: "Range") != nil
        if sentRange && status == 200 {
            rejected[id] = .server(statusCode: 416)
            return
        }
        guard (200..<300).contains(status) else {
            rejected[id] = .server(statusCode: status)
            return
        }
        let incoming = incomingFolder.appendingPathComponent(UUID().uuidString)
        do {
            try FileManager.default.moveItem(at: location, to: incoming)
            if try Self.sha256(incoming) == chunk {
                let verified = chunksFolder.appendingPathComponent(chunk)
                _ = try? FileManager.default.removeItem(at: verified) // a duplicate arrival replaces the first
                try FileManager.default.moveItem(at: incoming, to: verified)
                verifiedChunks.insert(chunk)
                corruptArrivals[chunk] = nil
            } else {
                try FileManager.default.removeItem(at: incoming)
                rejected[id] = .corruptChunk(chunk)
            }
        } catch {
            rejected[id] = .storage(error.localizedDescription)
        }
    }

    public func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        let id = key(task, in: session), rejection = rejected.removeValue(forKey: id)
        tasks[id] = nil
        guard inflight.removeValue(forKey: id) != nil else { return }
        switch (error, rejection) {
        case (.some, _), (nil, .server(statusCode: 429)), (nil, .server(statusCode: 500..<600)):
            networkFailures += 1
            // Only switch hosts automatically when caller explicitly opted in to `autoFailoverMirrors`.
            if autoFailoverMirrors, task.originalRequest?.url?.host == base.host { useNextBase() }
            if !retryPending {
                retryPending = true
                let delay = min(pow(2, Double(networkFailures - 1)), Self.maximumBackoffSeconds), generation = retryGeneration
                after(delay) { [weak self] in
                    self?.queue.async {
                        guard let self, self.retryGeneration == generation, self.retryPending else { return }
                        self.retryPending = false
                        self.schedule()
                    }
                }
            }
            schedule()
        case (nil, .corruptChunk(let corrupt)):
            corruptArrivals[corrupt, default: 0] += 1
            if corruptArrivals[corrupt]! >= Self.maximumCorruptArrivals { fail(.corruptChunk(corrupt)) } else { schedule() }
        case (nil, .some(let failure)):
            fail(failure)
        case (nil, nil):
            networkFailures = 0
            begin()
        }
    }

    public func urlSessionDidFinishEvents(forBackgroundURLSession session: URLSession) {
        let completion = backgroundCompletion
        backgroundCompletion = nil
        DispatchQueue.main.async { completion?() }
    }
}
