import CoreML
import Foundation
import VoxtBridge

/// The local clean-up models a user can choose.
public enum LocalCleanupChoice: String, Codable, CaseIterable, Sendable {
    /// Core AI on the Neural Engine: fast and small, with more mistakes than the 4B.
    case qwen35_08B = "qwen3.5-0.8b"
    /// Core ML: the best text, and the most memory.
    case qwen3_4B = "qwen3-4b"

    public var name: String { self == .qwen3_4B ? "Qwen3-4B" : "Qwen3.5-0.8B" }
    /// Its model folder in Models and in the catalog.
    public var folder: String { self == .qwen3_4B ? "coreml-4b-am" : "coreai-08b" }
    /// Its tokenizer: beside the 4B's folder, inside the 0.8B's.
    public var vocab: String { self == .qwen3_4B ? "q4b.gguf" : "coreai-08b/vocab.gguf" }
    public var parts: [String] { self == .qwen3_4B ? [folder, vocab] : [folder] }
    /// Core AI needs iOS 27.
    public func runs(on device: Qwen3ASRANEDeviceCapability = Qwen3ASRANEModelStore.deviceCapability()) -> Bool {
        self == .qwen3_4B || device != .unsupportedOS
    }
}

/// The recognition models that work with the on-device clean-up (engine .local).
public enum LocalRecognitionChoice: String, Codable, CaseIterable, Sendable {
    /// Core ML, the smaller one.
    case qwen3_06B = "qwen3-asr-0.6b"
    /// Qwen3ASRANESpeechEngine: a Core ML encoder and a Core AI decoder, more accurate and larger.
    case qwen3_17B = "qwen3-asr-1.7b"

    public var name: String { self == .qwen3_17B ? "Qwen3-ASR 1.7B" : "Qwen3-ASR 0.6B" }
    public func runs(on device: Qwen3ASRANEDeviceCapability = Qwen3ASRANEModelStore.deviceCapability()) -> Bool {
        self == .qwen3_06B || device.isAllowed
    }
}

/// What a user reads about a local model before choosing it, with one line of text from VoxtUI: what it is good at, never
/// what it is not.
public struct LocalModelFacts: Equatable, Sendable {
    public enum Tag: CaseIterable, Sendable { case fast, compact, mostAccurate, mostThorough }
    public var tags: [Tag]
    public var downloadBytes: Int64
}

extension LocalRecognitionChoice {
    public var facts: LocalModelFacts {
        switch self {
        case .qwen3_06B: LocalModelFacts(tags: [.fast, .compact], downloadBytes: 860_000_000)
        case .qwen3_17B: LocalModelFacts(tags: [.mostAccurate], downloadBytes: Qwen3ASRANEModelStore.totalBytes)
        }
    }
}

extension LocalCleanupChoice {
    public var facts: LocalModelFacts {
        switch self {
        case .qwen35_08B: LocalModelFacts(tags: [.fast, .compact], downloadBytes: 904_000_000)
        case .qwen3_4B: LocalModelFacts(tags: [.mostThorough], downloadBytes: 3_260_000_000)
        }
    }
}

/// How recognition and clean-up share memory. The user's choice; Voxt only recommends one.
public enum LocalMemoryMode: String, Codable, CaseIterable, Sendable {
    /// Unload every local model immediately after each dictation ends (lowest RAM usage; next start warms up ~0.4-1 s).
    case onDemand
    /// One at a time (dual model) or keep the single ASR warm until the idle timeout expires.
    case turns
    /// Both stay loaded until the idle timeout or memory pressure expires: clean-up starts at once.
    case together

    public var unloadsAfterUse: Bool { self == .onDemand }
    public var takesTurns: Bool { self != .together }
}

/// Experimental, off by default: Voxt's own models on this iPhone. A build with VoxtLocal registers a factory at
/// launch; without one, choosing the local models fails with a message and never falls back to Apple's recognition
/// or a remote service.
public enum LocalEngines {
    /// What the factory gives for one recording: the speech engine and, when cleanup is on, the cleanup model.
    public struct Loaded: Sendable {
        public var speech: SpeechEngine
        public var cleanup: LocalLanguageModel?
        /// Called when a take's processing ends, however it ends: the recognition comes back (`LocalMemoryMode.turns`).
        public var ended: (@Sendable () -> Void)?

        public init(speech: SpeechEngine, cleanup: LocalLanguageModel?, ended: (@Sendable () -> Void)? = nil) {
            self.speech = speech
            self.cleanup = cleanup
            self.ended = ended
        }
    }

    /// Set once at launch by a VoxtLocal build. Must be cheap: loading happens when the engine is first used.
    nonisolated(unsafe) public static var factory: (@Sendable (AppSettings.Speech) throws -> Loaded)?
    /// The packages the build finds, for the settings screen: (package, state) such as ("qasr06am", "ready").
    nonisolated(unsafe) public static var status: (@Sendable () -> [(String, String)])?

    public static var available: Bool { factory != nil }

    /// Whether this iPhone gives Voxt too little memory for the recognition and the 4B together: Voxt then recommends
    /// taking turns and asks before it downloads the 4B. From what the system lets this app use, read at launch
    /// (VoxtApp.init) before anything loads; an unknown amount (0) counts as little. The limit depends on the phone and on whether the
    /// build was signed with increased-memory-limit: a 12 GB iPhone gives about 6 GB with it and 3.4 GB without. The
    /// simulator and a Mac have no such limit.
    #if os(iOS) && !targetEnvironment(simulator)
    nonisolated(unsafe) public static var littleMemory = !fitsBoth(launchMemory)
    public static let launchMemory = os_proc_available_memory()
    nonisolated(unsafe) public static var availableMemory: () -> Int = { os_proc_available_memory() }
    #else
    nonisolated(unsafe) public static var littleMemory = false
    public static let launchMemory = 0
    nonisolated(unsafe) public static var availableMemory: () -> Int = { 0 }
    #endif
    /// Both took 4 GB on a phone (from samples, not a peak), so 5 GB.
    static func fitsBoth(_ available: Int) -> Bool { available >= bothNeed }
    // shortcut: one amount for every pair of models, measured with the 0.6B and the 4B; per pair once a phone measured them
    public static let bothNeed = 5 << 30
    public static var recommendedMemory: LocalMemoryMode { littleMemory ? .turns : .together }
    /// Where both recognition models' Core ML encoder runs. The launch argument `-localEncoder gpu` puts it on the GPU to
    /// measure it; iOS may refuse the GPU while Voxt is in the background, so the settings do not offer it.
    nonisolated(unsafe) public static var encoderUnits = encoderUnits(UserDefaults.standard.string(forKey: "localEncoder"))
    static func encoderUnits(_ argument: String?) -> MLComputeUnits { argument == "gpu" ? .cpuAndGPU : .cpuAndNeuralEngine }
    /// The mode of the newest load. Under stateLock.
    nonisolated(unsafe) private static var loadedMode: LocalMemoryMode?

    /// Lets a model go and waits, a second at most, until iOS has taken its memory back: that comes late (about 70 ms,
    /// measured on an iPhone), and a model loaded before it is counted on top of the one let go. `available` reads 0 where the
    /// system has no limit: no wait. Both models hold more than 512 MB.
    public static func release(_ letGo: () -> Void, available: () -> Int = availableMemory,
                               sleep: (TimeInterval) -> Void = { Thread.sleep(forTimeInterval: $0) }) {
        let before = available()
        letGo()
        guard before > 0 else { return }
        var last = before
        for _ in 0..<50 {
            sleep(0.02)
            let now = available()
            if now - before >= 512 << 20, now - last < 16 << 20 { return }
            last = now
        }
    }

    /// ENG-014: the messages the final clean-up would send for `text`, prepared by the Go core with the settings of the
    /// moment, so an early clean-up while recording works on the same request. Set by LocalSwitchCore; nil: no early pass.
    nonisolated(unsafe) public static var earlyParts: (@Sendable (String) async -> [[CoreMessage]]?)?
    /// The request before anything is heard, as if the speech were in the main language: the rules follow the speech's language.
    nonisolated(unsafe) public static var firstParts: (@Sendable () async -> [[CoreMessage]]?)?

    /// What the local models can do now. The loader (`load` here and the factory a VoxtLocal build registers) is its
    /// only writer; the settings page and the request path read it. A request uses the 4B only when `cleanup` is ready.
    public static var readiness: LocalReadiness { stateLock.withLock { current } }
    /// Set by the app: called on the loader's thread after each change of `readiness`.
    nonisolated(unsafe) public static var readinessChanged: (@Sendable (LocalReadiness) -> Void)?
    private static let stateLock = NSLock()
    nonisolated(unsafe) private static var current = LocalReadiness()
    /// M2 item 3: loads started so far. A load's own writes land only while it is the newest: an older one that ends
    /// later is late.
    nonisolated(unsafe) private static var started = 0

    /// For the loader only. The factory's writes pass `load` nil: its own lock and generation keep them in order.
    public static func update(_ change: (inout LocalReadiness) -> Void) { update(load: nil, change) }

    private static func update(load: Int?, _ change: (inout LocalReadiness) -> Void) {
        let (changed, woken) = stateLock.withLock { () -> (LocalReadiness?, [CheckedContinuation<Void, Never>]) in
            if let load, load != started { return (nil, []) }
            var next = current
            change(&next)
            if next.cleanup == .ready { next.cleanupWasReady = true }
            if !next.preparingAgain, next.cleanup != .loading || next.cleanupWasReady { next.cleanupLoaded = nil }  // a warm reload takes no bar
            if next.cleanup != .released(.memory) { next.cleanupRetryAt = nil }
            if next.asr == .released(.memory) && current.asr != next.asr { asrMemoryReleaseAt = ProcessInfo.processInfo.systemUptime }
            if case .released = next.asr { next.loadedASR = nil }
            if next.asr == .notInstalled { next.loadedASR = nil }
            if case .released = next.cleanup { next.loadedCleanup = nil }
            if next.cleanup == .notInstalled { next.loadedCleanup = nil }
            if case .installing = next.cleanup { next.cleanupWasReady = false }  // new files: their first load may compile
            guard next != current else { return (nil, []) }
            current = next
            guard next.cleanup != .loading else { return (next, []) }
            defer { cleanupWaiters = [:] }
            return (next, Array(cleanupWaiters.values))
        }
        woken.forEach { $0.resume() }
        if let changed { readinessChanged?(changed) }
    }

    /// The loader's first wait after a failure, which a 4B let go for low memory also gets (LocalInstall.Cache.backoff).
    public static let memoryBackoff: TimeInterval = 15
    /// When (process uptime) the ASR was last let go for low memory; tests age it.
    nonisolated(unsafe) static var asrMemoryReleaseAt: TimeInterval?
    /// The ASR was let go for low memory within `memoryBackoff`: loading it back now would meet the same pressure, so
    /// only a press does (the keyboard appearing alone does not).
    public static var asrReleasedForMemoryLately: Bool {
        stateLock.withLock {
            current.asr == .released(.memory) && asrMemoryReleaseAt.map { ProcessInfo.processInfo.systemUptime - $0 < memoryBackoff } == true
        }
    }

    /// P0 LOAD: how long a take that chose the 4B waits, at its first clean-up, for a 4B coming back after a release.
    nonisolated(unsafe) public static var restoreWait: Duration = .seconds(1)
    nonisolated(unsafe) private static var cleanupWaiters: [Int: CheckedContinuation<Void, Never>] = [:]
    nonisolated(unsafe) private static var waiterIDs = 0

    /// P0 LOAD: waits for the 4B load in flight to end, at most `restoreWait`, only while the 4B is coming back
    /// (`restoringCleanup`). Starts no load, so the memory backoff holds. True when the 4B is ready.
    static func cleanupRestored() async -> Bool {
        await withCheckedContinuation { (c: CheckedContinuation<Void, Never>) in
            let id = stateLock.withLock { () -> Int? in
                guard current.restoringCleanup else { return nil }
                waiterIDs += 1
                cleanupWaiters[waiterIDs] = c
                return waiterIDs
            }
            guard let id else { return c.resume() }
            let limit = restoreWait
            Task {
                try? await Task.sleep(for: limit)
                stateLock.withLock { cleanupWaiters.removeValue(forKey: id) }?.resume()
            }
        }
        return readiness.cleanup == .ready
    }

    /// The user chose to keep both loaded (not the recommendation): a memory warning lets nothing go, since loading the
    /// second model can bring one by itself. iOS may then end the app. Set by the app when the settings change.
    nonisolated(unsafe) public static var keepsBoth = false
    private static let cleanerLock = NSLock()
    nonisolated(unsafe) private static var _chunkCleaner: Qwen3ASRANEStreamingSession.ChunkCleaner?
    public static func setChunkCleaner(_ cleaner: Qwen3ASRANEStreamingSession.ChunkCleaner?) {
        cleanerLock.withLock { _chunkCleaner = cleaner }
    }
    public static func currentChunkCleaner() -> Qwen3ASRANEStreamingSession.ChunkCleaner? {
        cleanerLock.withLock { _chunkCleaner }
    }
    /// Set by the loader (M2): lets go of the 4B, or with no 4B attached or loading, of every model.
    nonisolated(unsafe) public static var relieveMemory: (@Sendable () -> Void)?
    nonisolated(unsafe) private static var relievePending = false
    /// The system warned of low memory. Never mid-take: with a dictation in progress (`busy`) the models stay and the
    /// release waits for the end of its final processing (`takeEnded`). Off the caller's thread: the loader's lock is
    /// held through a model load, and the warning comes on the main thread.
    public static func memoryWarning(busy: Bool) {
        let availMB = availableMemory() >> 20
        let resident = TelemetryAnalytics.currentResidentMB()
        TakeLog.shared?.event("memory.warning", ["availableMB": availMB, "kept": keepsBoth ? 1 : 0])
        DiagnosticsLog.shared.recordTelemetryRun(DiagnosticsStore.TelemetryRun(
            source: "app",
            stage: "memory_warning",
            speechProvider: readiness.loadedASR?.name ?? "local",
            llmProvider: readiness.cleanup == .ready ? (readiness.loadedCleanup?.name ?? "") : "",
            success: true,
            residentMB: resident,
            peakResidentMB: resident,
            thermalState: TelemetryAnalytics.currentThermalState(),
            memoryMode: memoryModeLabel(keepsBoth: keepsBoth),
            detail: "availMB=\(availMB) kept=\(keepsBoth ? 1 : 0) busy=\(busy ? 1 : 0)"
        ))
        if keepsBoth { return }
        stateLock.withLock { relievePending = busy }
        if !busy {
            DispatchQueue.global(qos: .userInitiated).async {
                relieveMemory?()
                recordModelUnload(reason: "memory")
            }
        }
    }
    private static func memoryModeLabel(keepsBoth: Bool) -> String {
        if keepsBoth { return "together" }
        switch loadedMode {
        case .onDemand: return "on_demand"
        case .turns: return "turns"
        case .together, .none: return "single_asr"
        }
    }

    /// Off the caller's thread too: the take's end comes on the main thread, and letting go waits for a 4B call in flight.
    static func takeEnded() {
        let (shouldRelieve, shouldUnloadOnDemand): (Bool, Bool) = stateLock.withLock {
            let relieve = relievePending && (loadedMode ?? recommendedMemory) == .together
            relievePending = false
            let onDemand = loadedMode == .onDemand
            return (relieve, onDemand)
        }
        if shouldRelieve {
            DispatchQueue.global(qos: .userInitiated).async {
                relieveMemory?()
                recordModelUnload(reason: "memory_deferred")
            }
            restartIdleTimer()
            return
        }
        if shouldUnloadOnDemand {
            let mine = stateLock.withLock { idleTimer += 1; return idleTimer }
            let still: @Sendable () -> Bool = { stateLock.withLock { idleTimer == mine } }
            DispatchQueue.global(qos: .utility).async {
                if unloadIdle?(still) == true {
                    recordModelUnload(reason: "on_demand")
                }
            }
            return
        }
        restartIdleTimer()
    }

    public static func recordModelUnload(reason: String, provider: String = "") {
        let resident = TelemetryAnalytics.currentResidentMB()
        DiagnosticsLog.shared.recordTelemetryRun(DiagnosticsStore.TelemetryRun(
            source: "app",
            stage: "model_unload",
            speechProvider: provider.isEmpty ? (readiness.loadedASR?.name ?? "local") : provider,
            llmProvider: readiness.cleanup == .ready ? (readiness.loadedCleanup?.name ?? "") : "",
            success: true,
            residentMB: resident,
            thermalState: TelemetryAnalytics.currentThermalState(),
            memoryMode: memoryModeLabel(keepsBoth: keepsBoth),
            detail: reason
        ))
    }

    /// How long loaded models stay unused: 90 s, 5 or 10 minutes by the device's memory.
    nonisolated(unsafe) static var idleTime = Duration.seconds(Qwen3ASRANEDeviceCapability.recommendedIdleUnloadSeconds(
        physicalMemoryGB: Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824))
    /// Set by the loader: lets go of every model if `still` idle once no load runs; false when a clean-up is loading.
    nonisolated(unsafe) public static var unloadIdle: (@Sendable (_ still: () -> Bool) -> Bool)?
    /// Under `stateLock`: a load or a take's end makes the timers before it void.
    nonisolated(unsafe) private static var idleTimer = 0

    private static func restartIdleTimer() {
        let mine = stateLock.withLock { idleTimer += 1; return idleTimer }
        let still: @Sendable () -> Bool = { stateLock.withLock { idleTimer == mine } }
        Task.detached {
            try? await Task.sleep(for: idleTime)
            guard still(), await !(dictating?() ?? false) else { return }  // the take's end starts another
            DispatchQueue.global(qos: .utility).async {
                let unloaded = unloadIdle?(still)
                if unloaded == true {
                    recordModelUnload(reason: "idle")
                } else if unloaded == false, still() {
                    restartIdleTimer()
                }
            }
        }
    }

    /// Lets the models go before their idle time, for a compile that needs their memory. A load or a take's end from
    /// here on keeps them. Off the caller's thread: the loader's lock is held through a model load.
    public static func makeRoom() {
        let now = stateLock.withLock { idleTimer }
        DispatchQueue.global(qos: .utility).async { _ = unloadIdle? { stateLock.withLock { idleTimer == now } } }
    }
    /// Set by the loader: unloads only the cleanup model from RAM while leaving recognition loaded.
    nonisolated(unsafe) public static var unloadCleanupOnly: (@Sendable () -> Void)?
    /// Unloads only the cleanup model from RAM while keeping recognition resident.
    public static func unloadCleanup() {
        DispatchQueue.global(qos: .utility).async { unloadCleanupOnly?() }
    }
    /// Set by the loader: loads only the specified cleanup model into RAM without changing user settings.
    nonisolated(unsafe) public static var loadCleanupOnly: (@Sendable (LocalCleanupChoice, Bool) -> Void)?
    /// Explicitly loads (and compiles if needed) the specified cleanup model into RAM.
    public static func preloadCleanupOnly(_ choice: LocalCleanupChoice, busy: Bool = false) {
        DispatchQueue.global(qos: .userInitiated).async {
            forgetFailures?()
            loadCleanupOnly?(choice, busy)
        }
    }

    static func load(_ s: AppSettings.Speech) throws -> Loaded {
        guard let factory else { throw LocalEngineError.notInThisBuild }
        let id = stateLock.withLock { started += 1; idleTimer += 1; loadedMode = s.memoryMode; return started }
        // a load that finds the models in memory returns at once: a ready ASR does not blink to loading; nor does a
        // noSpace failure the loader refuses to retry (it says loading itself when it does load)
        update(load: id) {
            if $0.asr != .ready && PackageProblem($0.asr.reason ?? "") != .noSpace {
                $0.asr = .loading
                $0.loadedASR = s.localRecognition
            }
        }
        do {
            let loaded = try factory(s)
            update(load: id) {
                $0.asr = .ready
                $0.loadedASR = s.localRecognition
            }
            restartIdleTimer()
            return loaded
        } catch {
            let error = loadFailure(error)
            // the factory may have said more (damaged, when to retry): keep that
            update(load: id) {
                if [.loading, .ready].contains($0.asr) {
                    $0.asr = LocalReadiness.Model(problem: error.localizedDescription)
                    $0.loadedASR = nil
                }
            }
            throw error
        }
    }

    /// The storage (bytes) free right now, which is what a compile can use; nil when unknown. Tests inject their own.
    nonisolated(unsafe) public static var freeStorage: @Sendable () -> Int64? = {
        (try? URL(fileURLWithPath: NSHomeDirectory()).resourceValues(forKeys: [.volumeAvailableCapacityKey]).volumeAvailableCapacity).map(Int64.init)
    }
    /// The same with everything iOS could delete to make room: 21 GB on an iPhone that had 1.9 GB free.
    nonisolated(unsafe) public static var purgeableStorage: @Sendable () -> Int64? = {
        try? URL(fileURLWithPath: NSHomeDirectory()).resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
            .volumeAvailableCapacityForImportantUsage
    }

    static func outOfStorage(_ error: Error, free: Int64) -> Bool { free < ("\(error)".contains("functionName") ? 4 << 30 : 1 << 30) }
    /// The growth of free storage after which a load that ran out of it may run again.
    public static let spaceToRetry: Int64 = 2 << 30
    /// The free storage from which a load that ended with `error` waits for `spaceToRetry` more; nil when it did not run
    /// out. One that lacks less waits for less: the user freed what the message asked for.
    public static func freeWhenFull(_ error: Error) -> Int64? {
        guard PackageProblem("\(error)") == .noSpace, let free = freeStorage() else { return nil }
        return free - spaceToRetry + min(PackageProblem.shortage("\(error)")?.bytes ?? spaceToRetry, spaceToRetry)
    }

    /// RC3: a model load's error as the loader reports it. Core ML that cannot build its compile cache (the phone out of
    /// storage) fails with an unrelated functionName message; that with under 4 GB free, or any error with under 1 GB,
    /// reads as no space. A no-space failure stops the retries, so unknown or ample free storage never reads as one. The
    /// free amount and the system's text stay in the reason (diagnostics); the user sees PackageProblem's message only.
    public static func loadFailure(_ error: Error) -> LocalEngineError {
        if let error = error as? LocalEngineError { return error }
        let free = freeStorage()
        let noSpace = free.map { outOfStorage(error, free: $0) } == true
        let amount = free.map { "\($0 >> 20) MB free" } ?? "free storage unknown"
        return .unavailable("load failed\(noSpace ? ": not enough free storage" : "") (\(amount)): \(error)")
    }

    /// The load in flight. A foreground, a settings change and a recording that ask for the same settings at once all
    /// wait on this one task instead of queueing loads behind the loader's lock.
    nonisolated(unsafe) private static var inflight: (id: Int, speech: AppSettings.Speech, task: Task<Loaded, Error>)?
    nonisolated(unsafe) private static var loadIDs = 0
    /// Dedicated concurrent queue so `OutsideRecognition.wait` / `DispatchSemaphore` never blocks Swift's cooperative pool,
    /// while overlapping loads (e.g. a newer load superseding a stalled one) still execute concurrently.
    private static let loadQueue = DispatchQueue(label: "voxt.local.engines.load", qos: .userInitiated, attributes: .concurrent)

    static func shared(_ s: AppSettings.Speech) -> Task<Loaded, Error> {
        stateLock.withLock {
            if let f = inflight, f.speech == s { return f.task }
            loadIDs += 1
            let id = loadIDs
            let task = Task<Loaded, Error> {
                try await withCheckedThrowingContinuation { continuation in
                    loadQueue.async {
                        defer { stateLock.withLock { if inflight?.id == id { inflight = nil } } }
                        do {
                            continuation.resume(returning: try load(s))
                        } catch {
                            continuation.resume(throwing: error)
                        }
                    }
                }
            }
            inflight = (id, s, task)
            return task
        }
    }

    /// Starts loading the models for these settings in the background when they choose the local engine, so the
    /// first recording does not wait minutes for the load (the build's loader keeps what it loaded). Errors are left
    /// to the recording, which reports them. Never while a load runs: the recording that needs other models loads them.
    /// `busy`: a dictation is in progress; it has its models, and a reload under it would hold two sets in memory.
    /// Returns the load it started or joined, nil when it started none.
    @discardableResult public static func preload(_ s: AppSettings.Speech, busy: Bool = false) -> Task<Loaded, Error>? {
        start(s, busy: busy, cleanup: s.localCleanup)
    }

    /// `cleanup`: the loader brings the 4B too. The user's choice goes to `readiness` as it is.
    @discardableResult private static func start(_ s: AppSettings.Speech, busy: Bool, cleanup: Bool) -> Task<Loaded, Error>? {
        guard available, s.engine == .local else { return nil }
        update { $0.cleanupWanted = s.localCleanup }
        // H3: the chosen ASR is still being installed; the install loads it when done. P0 LOAD: an install goes ahead
        // under a take or a load (it only moves files in), so a downloaded part is not left waiting; its load waits.
        if prepare?(s) == true { return nil }
        guard !busy, !loading else { return nil }
        var load = s
        load.localCleanup = cleanup
        return shared(load)
    }

    /// H3, set by the loader: when the models these settings need are not ready and a package set waits to be
    /// installed, starts installing it in the background (then loads). True while the chosen ASR is not there yet.
    nonisolated(unsafe) public static var prepare: (@Sendable (AppSettings.Speech) -> Bool)?
    /// Set by the app: a dictation is in progress, so a load that an install ends with must wait (see `preload`).
    nonisolated(unsafe) public static var dictating: (@MainActor () -> Bool)?
    static var loading: Bool { stateLock.withLock { inflight != nil } }

    /// H4: why the phone asks apps to save energy now: Low Power Mode, or a serious or critical thermal state.
    public enum Strain: String, Codable, Equatable, Sendable { case lowPower, hot }
    /// The device's strain, read at each decision; tests inject their own.
    nonisolated(unsafe) public static var deviceStrain: @Sendable () -> Strain? = {
        let p = ProcessInfo.processInfo
        if p.isLowPowerModeEnabled { return .lowPower }
        return p.thermalState == .serious || p.thermalState == .critical ? .hot : nil
    }
    /// H4: the strain that holds back the early clean-ups while recording, or nil. `saveEnergy`
    /// is the loader's switch (on by default); off, nothing is held back. The final clean-up always runs.
    public static func strain(saveEnergy: Bool = true) -> Strain? { saveEnergy ? deviceStrain() : nil }
    /// Set by the loader: forgets past load failures, so the next load tries at once instead of waiting out its backoff.
    nonisolated(unsafe) public static var forgetFailures: (@Sendable () -> Void)?
    /// The settings page's prepare, repair and try-again entry: forget the failures and load now, the 4B included
    /// while "Recognition only" is chosen, so it can be chosen once it is ready. The choice itself stays. Off the
    /// caller's thread (a tap on the main thread): forgetting waits for the loader's lock, held through a model load.
    public static func retry(_ s: AppSettings.Speech, busy: Bool = false, cleanup: Bool? = nil) {
        DispatchQueue.global(qos: .userInitiated).async {
            forgetFailures?()
            start(s, busy: busy, cleanup: cleanup ?? true)
        }
    }

    /// The speech engine for these settings, or one that fails every call with the reason. Returns at once: the
    /// models load on a background task (the first Core ML load on a phone takes minutes) while the recording runs,
    /// and the engine's calls wait for them. Loading on the caller froze the app's main thread on a real device.
    public static func speech(_ s: AppSettings.Speech) -> SpeechEngine {
        guard available else { return FailingSpeechEngine(error: LocalEngineError.notInThisBuild) }
        return LoadingSpeechEngine(loaded: shared(s))
    }
}

/// What each local model can do now, apart from what the user chose. Written only by the loader (`LocalEngines.update`).
public struct LocalReadiness: Equatable, Sendable {
    public enum Model: Equatable, Sendable {
        /// Not in Models, and no set to install waits in Import.
        case notInstalled
        /// Moving in from Import, each file checked; the share done when the size is known.
        case installing(Double?)
        /// The files fail their check against manifest.json or their shape; the reason is the loader's.
        case damaged(String)
        /// The device cannot run it: memory or system version.
        case unsupported(String)
        /// Installed; loading into memory (compiling on a first launch).
        case loading
        /// In memory: the next press can use it.
        case ready
        /// Installed and not in memory: let go, or not loaded yet. The next press, or Prepare, loads it.
        case released(Reason)
        /// The load failed; `retryAt`: a request before then gets the failure without a new load.
        case failed(String, retryAt: Date?)

        /// The model a load failure or a package problem leaves (PackageProblem reads the loader's reason).
        public init(problem why: String, retryAt: Date? = nil) {
            self = switch PackageProblem(why) {
            case .missing: .notInstalled
            case .loadFailed, .noSpace: .failed(why, retryAt: retryAt)
            case .manifestCorrupt, .incomplete, .versionMismatch: .damaged(why)
            }
        }
    }
    public enum Reason: String, Sendable { case memory, energy, idle }

    public var asr: Model
    public var cleanup: Model
    /// The exact recognition model currently loading or resident in RAM (`nil` when unloaded).
    public var loadedASR: LocalRecognitionChoice?
    /// The exact cleanup model currently loading or resident in RAM (`nil` when unloaded).
    public var loadedCleanup: LocalCleanupChoice?
    /// The user's choice of the 4B, apart from whether it can run.
    public var cleanupWanted: Bool
    /// Why newer model files on disk were refused while the models in use keep working (a bad or half-copied swap).
    public var refusedUpdate: String?
    /// When a 4B let go for low memory may load again (the loader's backoff); nil once it is not let go for memory.
    public var cleanupRetryAt: Date?
    /// The 4B was ready before with these files (set by `LocalEngines.update`), so loading it again is a warm reload.
    public var cleanupWasReady = false
    /// The share of the 4B's files loaded, during its first load with these files (minutes when iOS compiles them).
    public var cleanupLoaded: Double?
    /// A model that this install had compiled is being compiled again, because iOS threw the result away (`ModelLoad`).
    public var preparingAgain = false
    /// P0 LOAD: the 4B is loading back after a release. A take that chose it waits up to `LocalEngines.restoreWait`
    /// at its first clean-up, and the keyboard says "Restoring the cleanup" (the settings stage's text) meanwhile.
    public var restoringCleanup: Bool { cleanup == .loading && cleanupWasReady }
    /// A model is being checked, compiled or loaded: a locked screen would suspend the app in the middle of it.
    public var preparing: Bool {
        [asr, cleanup].contains { if case .installing = $0 { true } else { $0 == .loading } }
    }

    public init(
        asr: Model = .released(.idle),
        cleanup: Model = .released(.idle),
        cleanupWanted: Bool = true,
        loadedASR: LocalRecognitionChoice? = nil,
        loadedCleanup: LocalCleanupChoice? = nil
    ) {
        self.asr = asr
        self.cleanup = cleanup
        self.cleanupWanted = cleanupWanted
        self.loadedASR = loadedASR
        self.loadedCleanup = loadedCleanup
    }
}

extension LocalReadiness.Model {
    /// The diagnostics name of this state, without the loader's reason text: "loading", "released:memory" (let go;
    /// a memory backoff keeps it there), "failed:backoff" (a retry waits) and so on.
    public var logKey: String {
        switch self {
        case .notInstalled: "notInstalled"
        case .installing: "installing"
        case .damaged: "damaged"
        case .unsupported: "unsupported"
        case .loading: "loading"
        case .ready: "ready"
        case .released(let reason): "released:\(reason.rawValue)"
        case .failed(_, let retryAt): retryAt == nil ? "failed" : "failed:backoff"
        }
    }

    /// The loader's reason for a failed, damaged or unsupported model (an error or a file check, never user text).
    public var reason: String? {
        switch self {
        case .failed(let why, _), .damaged(let why), .unsupported(let why): why
        default: nil
        }
    }
}

/// The local engine while its models load: each call waits for the load, then goes to the loaded engine.
struct LoadingSpeechEngine: StreamingSpeechEngine {
    let loaded: Task<LocalEngines.Loaded, Error>

    func transcribe(_ input: SpeechInput) async throws -> String {
        try await loaded.value.speech.transcribe(input)
    }

    func startStreaming(language: String?, terms: [Term]) async throws -> (any StreamingSpeechSession)? {
        guard let engine = try await loaded.value.speech as? StreamingSpeechEngine else { return nil }
        return try await engine.startStreaming(language: language, terms: terms)
    }

    func startStreaming(language: String?, languageHints: [String]?, terms: [Term], prompt: String?) async throws -> (any StreamingSpeechSession)? {
        guard let engine = try await loaded.value.speech as? StreamingSpeechEngine else { return nil }
        return try await engine.startStreaming(language: language, languageHints: languageHints, terms: terms, prompt: prompt)
    }
}

/// What is wrong with the local model files, so the settings page and the keyboard can say what to do. The loader's raw
/// reason (which file, how many bytes) goes to the trace only.
public enum PackageProblem: String, Codable, Equatable, Sendable {
    case manifestCorrupt, missing, incomplete, versionMismatch, loadFailed, noSpace

    /// shortcut: reads LocalInstall's own reason strings (each pinned by aPackageProblemSaysWhatToDo); carry a typed
    /// reason in LocalEngineError if those strings start to drift.
    public init(_ why: String) {
        func has(_ s: String...) -> Bool { s.contains { why.contains($0) } }
        self = if has("not enough free storage") { .noSpace }
            else if has("load failed") { .loadFailed }
            else if has("manifest.json is damaged") { .manifestCorrupt }
            else if has("another version", "not in manifest.json", "does not match manifest.json") { .versionMismatch }
            else if has("cut short", "incomplete", "cannot read") { .incomplete }
            else if has("missing", "not in Models") { .missing }
            else { .loadFailed }
    }
}

public enum LocalEngineError: LocalizedError, Equatable {
    case notInThisBuild
    case unavailable(String)

    public var errorDescription: String? {
        switch self {
        case .notInThisBuild: "This build of Voxt has no local models. Choose another speech model in Settings."
        case .unavailable(let why): "The local model cannot be used: \(why)"
        }
    }
}

/// A speech engine that only reports why it cannot run.
struct FailingSpeechEngine: SpeechEngine {
    let error: Error
    func transcribe(_ input: SpeechInput) async throws -> String { throw error }
}

/// The local request names no provider, so it needs no keys.
private struct NoKeys: KeyStore {
    func key(_ account: String) -> String? { nil }
    func setKey(_ key: String?, for account: String) throws {}
}

/// Recognition only: every part is kept as recognised (the Go core marks the result degraded) and no model runs.
struct RecognitionOnly: LocalLanguageModel {
    var why = "local cleanup off"
    func answer(_ messages: [CoreMessage]) async throws -> LocalAnswer { .failed(why) }
}

/// P0 LOAD: the clean-up of a take that chose the 4B while it was coming back after a release. The take's first
/// clean-up waits for that load (`cleanupRestored`); then every part goes to the 4B, or, if it is not back in time,
/// every part is kept as recognised: the take is typed once, never cleaned later and never sent to a server.
struct RestoringCleanup: LocalLanguageModel {
    let model: Task<LocalLanguageModel?, Never>

    init(speech: AppSettings.Speech) {
        // the loader hands over the 4B attached since this take's load
        model = Task { await LocalEngines.cleanupRestored() ? try? await LocalEngines.shared(speech).value.cleanup : nil }
    }

    func answer(_ messages: [CoreMessage]) async throws -> LocalAnswer {
        guard let model = await model.value else { return .failed("4B still restoring") }
        return try await model.answer(messages)
    }
}

/// The core for an app that may run the local models: while the settings choose engine .local, Dictation's model
/// call is answered on the device (LocalProcessCore) and nothing goes to a remote language model; otherwise, and for
/// every other call, base answers as before.
public struct LocalSwitchCore: CoreService {
    public let base: CoreService & LocalProcessing
    public let settings: @Sendable () -> AppSettings

    public init(base: CoreService & LocalProcessing, settings: @escaping @Sendable () -> AppSettings) {
        self.base = base
        self.settings = settings
        let parts: @Sendable (String) async -> [[CoreMessage]]? = { text in
            let req = VoiceSession.request(feature: .transcribe, speech: text, source: "", turns: [], settings: settings(), keys: NoKeys())
            return try? await base.prepare(req).parts
        }
        LocalEngines.earlyParts = parts
        LocalEngines.firstParts = { await parts(["zh", "yue"].contains { settings().mainLanguage().hasPrefix($0) } ? "今天下午开会。" : "The meeting is today.") }
    }

    /// APP-05: the speech settings the session snapshotted for this request; a change made while it is processing
    /// (local to an API or back) does not reroute it. nil (callers without a session): the live settings.
    @TaskLocal public static var speech: AppSettings.Speech?

    public func process(_ request: ProcessRequest) async throws -> ProcessResult {
        var s = Self.speech ?? settings().effectiveLocalSpeech
        if !request.feature.cleanup {
            s.localCleanup = false
        }
        // Keep dictation strictly on-device unless the user explicitly opted into a cloud language
        // model with local ASR (`useCloudCleanupWithLocalASR == true && localCleanup == false`).
        // Legacy `localCleanup == false` stays strictly offline `raw_only`.
        guard request.task == "transcribe", s.engine == .local, !(s.useCloudCleanupWithLocalASR && !s.localCleanup && request.feature.cleanup) else {
            return try await base.process(request)
        }
        defer { LocalEngines.takeEnded() }  // M2: a memory warning during the take lets go of the models now
        let loaded = try await LocalEngines.shared(s).value
        defer { loaded.ended?() }
        // the 4B only when the loader says it is ready: an attached model it is letting go or replacing is not used
        let cleanup = LocalEngines.readiness.cleanup
        let restoring = s.localCleanup && LocalEngines.readiness.restoringCleanup ? RestoringCleanup(speech: s) : nil
        let model: LocalLanguageModel = s.localCleanup ? restoring ?? (cleanup == .ready ? loaded.cleanup : nil) ?? RecognitionOnly(why: Self.noCleanup(cleanup)) : RecognitionOnly()
        var result = try await LocalProcessCore(base: base, model: model).process(request)
        if let restoring, result.local?.source != "not_called", await restoring.model.value == nil {
            result.local?.source = "not_attached"
            result.local?.skip = .restoring
        }
        if model is RecognitionOnly {
            let called = result.local?.source != "not_called"  // the core needed no model: nothing was lost
            result.local?.source = s.localCleanup ? "not_attached" : "raw_only"
            result.local?.skip = s.localCleanup && called ? CleanupSkip.notLoaded : nil
            result.local?.cleanup = s.localCleanup && called ? cleanup.logKey : nil  // still loading, or let go (backoff)
        }
        return result
    }

    /// D7/MEAS-01: why cleanup was chosen and still not run, so a run can tell a 4B still loading from one missing.
    static func noCleanup(_ cleanup: LocalReadiness.Model) -> String {
        switch cleanup {
        case .loading, .ready: "4B still loading"  // ready: attached after this request's load
        case .installing: "4B installing"
        case .failed(let why, _): "4B failed to load: \(why)"
        case .released(let reason): "4B released: \(reason.rawValue)"
        case .damaged(let why), .unsupported(let why): "4B unusable: \(why)"
        case .notInstalled: "4B missing"
        }
    }

    public func warmup(_ request: WarmupRequest) async throws -> WarmupResult {
        settings().speech.engine == .local ? WarmupResult(warmed: false) : try await base.warmup(request)
    }
    public func transcribe(_ request: SpeechRequest) async throws -> SpeechResult { try await base.transcribe(request) }
    public func testProvider(_ provider: CoreProvider) async throws -> TestResult { try await base.testProvider(provider) }
    public func testSpeech(_ provider: SpeechProvider) async throws -> TestResult { try await base.testSpeech(provider) }
    public func presets() async throws -> [Preset] { try await base.presets() }
    public func speechPresets() async throws -> [SpeechPreset] { try await base.speechPresets() }
    public func speechTransports(_ request: SpeechTransportsRequest) async throws -> SpeechTransportsResult { try await base.speechTransports(request) }
    public func languages() async throws -> [Language] { try await base.languages() }
    public func cleanAudio(_ request: AudioCleanRequest) async throws -> AudioCleanResult { try await base.cleanAudio(request) }
    public func streamStart(_ request: StreamStartRequest) async throws -> StreamStartResult { try await base.streamStart(request) }
    public func streamPush(_ request: StreamPushRequest) async throws -> StreamPushResult { try await base.streamPush(request) }
    public func streamFinish(_ request: StreamFinishRequest) async throws -> SpeechResult { try await base.streamFinish(request) }
    public func streamCancel(_ request: StreamCancelRequest) async throws -> StreamCancelResult { try await base.streamCancel(request) }
}

/// The settings as last set, readable from any thread (LocalSwitchCore runs off the main actor).
public final class SettingsSnapshot: @unchecked Sendable {
    private let lock = NSLock()
    private var value: AppSettings

    public init(_ value: AppSettings) { self.value = value }

    public var current: AppSettings {
        get { lock.withLock { value } }
        set { lock.withLock { value = newValue } }
    }
}
