import Foundation
import VoxtBridge

/// Experimental, off by default: Voxt's own models on this iPhone. A build with VoxtLocal registers a factory at
/// launch; without one, choosing the local models fails with a message and never falls back to Apple's recognition
/// or a remote service.
public enum LocalEngines {
    /// What the factory gives for one recording: the speech engine and, when cleanup is on, the cleanup model.
    public struct Loaded: Sendable {
        public var speech: SpeechEngine
        public var cleanup: LocalLanguageModel?

        public init(speech: SpeechEngine, cleanup: LocalLanguageModel?) {
            self.speech = speech
            self.cleanup = cleanup
        }
    }

    /// Set once at launch by a VoxtLocal build. Must be cheap: loading happens when the engine is first used.
    nonisolated(unsafe) public static var factory: (@Sendable (AppSettings.Speech) throws -> Loaded)?
    /// The packages the build finds, for the settings screen: (package, state) such as ("qasr06am", "ready").
    nonisolated(unsafe) public static var status: (@Sendable () -> [(String, String)])?

    public static var available: Bool { factory != nil }

    /// ENG-014: the messages the final clean-up would send for `text`, prepared by the Go core with the settings of the
    /// moment, so an early clean-up while recording works on the same request. Set by LocalSwitchCore; nil: no early pass.
    nonisolated(unsafe) public static var earlyParts: (@Sendable (String) async -> [[CoreMessage]]?)?

    /// Where the models are, for the settings screen: the first load after an install takes minutes on a phone.
    /// ready(cleanup: false) with cleanup chosen means the cleanup model is missing and recordings are recognised only.
    public enum LoadState: Equatable, Sendable { case notLoaded, loading, ready(cleanup: Bool), failed(String) }
    private static let stateLock = NSLock()
    nonisolated(unsafe) private static var loads = 0
    nonisolated(unsafe) private static var last: LoadState = .notLoaded
    /// M2 item 3: loads started so far. Only the newest load's end sets `last`: an older one that ends later is late.
    nonisolated(unsafe) private static var started = 0
    public static var loadState: LoadState { stateLock.withLock { loads > 0 ? .loading : last } }

    /// APP-02: a build whose loader brings the clean-up model after recognition reports it here, so the settings
    /// page can say "recognition ready, preparing cleanup" and then "both ready" without another recording.
    /// released: installed, let go after an idle period (MEM-01); the next recording loads it again.
    /// lowMemory: let go because the system warned of low memory (M2); it loads again at a later recording.
    public enum CleanupPhase: Equatable, Sendable { case none, preparing, ready, released, lowMemory, failed(String) }
    nonisolated(unsafe) private static var cleanup = CleanupPhase.none
    public static var cleanupPhase: CleanupPhase { stateLock.withLock { cleanup } }
    public static func report(_ phase: CleanupPhase) { stateLock.withLock { cleanup = phase } }
    /// MEM-01: every model was let go after an idle period; they are installed and load at the next recording.
    public static func released(_ phase: CleanupPhase = .released) { stateLock.withLock { last = .notLoaded; cleanup = phase } }

    /// Set by the loader (M2): lets go of the 4B, or with no 4B attached or loading, of every model.
    nonisolated(unsafe) public static var relieveMemory: (@Sendable () -> Void)?
    nonisolated(unsafe) private static var relievePending = false
    /// The system warned of low memory. Never mid-take: with a dictation in progress (`busy`) the models stay and the
    /// release waits for the end of its final processing (`takeEnded`).
    public static func memoryWarning(busy: Bool) {
        noteMemory("warning", ["busy": busy])
        stateLock.withLock { relievePending = busy }
        if !busy { relieveMemory?() }
    }
    static func takeEnded() {
        dictationEnded?()
        noteMemory("dictation_end")
        if stateLock.withLock({ defer { relievePending = false }; return relievePending }) { relieveMemory?() }
    }

    /// M3: the app's event stream (nil unless events are on): one "memory" line per model load, release, memory warning
    /// and dictation end, so a daily-use log tells the files on disk, the resident pages and the footprint apart.
    nonisolated(unsafe) public static var events: EventStream?
    /// Set by the loader (M3): which models are held and their bytes on disk, for the memory lines.
    nonisolated(unsafe) public static var held: (@Sendable () -> [String: Any])?
    /// Set by the loader (M3): a dictation ended, for the idle-gap history.
    nonisolated(unsafe) public static var dictationEnded: (@Sendable () -> Void)?
    /// Metadata only: memory numbers, model names and sizes. Written on the main queue, so lines from the loader's
    /// threads never interleave with DictationHost's.
    public static func noteMemory(_ why: String, _ extra: [String: Any] = [:]) {
        guard let events else { return }
        var f = MemoryUse.now().fields.merging(held?() ?? [:]) { $1 }.merging(extra) { $1 }
        f["why"] = why
        DispatchQueue.main.async { events.append("memory", id: 0, f) }
    }

    static func load(_ s: AppSettings.Speech) throws -> Loaded {
        guard let factory else { throw LocalEngineError.notInThisBuild }
        let id = stateLock.withLock { loads += 1; started += 1; return started }
        do {
            let loaded = try factory(s)
            stateLock.withLock { loads -= 1; if id == started { last = .ready(cleanup: loaded.cleanup != nil) } }
            return loaded
        } catch {
            stateLock.withLock { loads -= 1; if id == started { last = .failed(error.localizedDescription) } }
            throw error
        }
    }

    /// The load in flight. A foreground, a settings change and a recording that ask for the same settings at once all
    /// wait on this one task instead of queueing loads behind the loader's lock.
    nonisolated(unsafe) private static var inflight: (id: Int, speech: AppSettings.Speech, task: Task<Loaded, Error>)?
    nonisolated(unsafe) private static var loadIDs = 0

    static func shared(_ s: AppSettings.Speech) -> Task<Loaded, Error> {
        stateLock.withLock {
            if let f = inflight, f.speech == s { return f.task }
            loadIDs += 1
            let id = loadIDs
            let task = Task.detached(priority: .userInitiated) {
                defer { stateLock.withLock { if inflight?.id == id { inflight = nil } } }
                return try load(s)
            }
            inflight = (id, s, task)
            return task
        }
    }

    /// Starts loading the models for these settings in the background when they choose the local engine, so the
    /// first recording does not wait minutes for the load (the build's loader keeps what it loaded). Errors are left
    /// to the recording, which reports them. Never while a load runs: the recording that needs other models loads them.
    /// `busy`: a dictation is in progress; it has its models, and a reload under it would hold two sets in memory.
    public static func preload(_ s: AppSettings.Speech, busy: Bool = false) {
        guard available, s.engine == .local, !busy, !loading else { return }
        if prepare?(s) == true { return }  // H3: the chosen ASR is still being installed; the install loads it when done
        _ = shared(s)
    }

    /// H3, set by the loader: when the models these settings need are not ready and a package set waits to be
    /// installed, starts installing it in the background (then loads). True while the chosen ASR is not there yet.
    nonisolated(unsafe) public static var prepare: (@Sendable (AppSettings.Speech) -> Bool)?
    /// H3: the install's progress (0...1) while one runs, for the settings page.
    nonisolated(unsafe) public static var preparing: (@Sendable () -> Double?)?
    /// Set by the app: a dictation is in progress, so a load that an install ends with must wait (see `preload`).
    nonisolated(unsafe) public static var dictating: (@MainActor () -> Bool)?
    static var loading: Bool { stateLock.withLock { inflight != nil || loads > 0 } }

    /// H4: why the phone asks apps to save energy now: Low Power Mode, or a serious or critical thermal state.
    public enum Strain: String, Codable, Equatable, Sendable { case lowPower, hot }
    /// The device's strain, read at each decision; tests inject their own.
    nonisolated(unsafe) public static var deviceStrain: @Sendable () -> Strain? = {
        let p = ProcessInfo.processInfo
        if p.isLowPowerModeEnabled { return .lowPower }
        return p.thermalState == .serious || p.thermalState == .critical ? .hot : nil
    }
    /// H4: the strain that holds back the early clean-ups while recording and the auto-install, or nil. `saveEnergy`
    /// is the loader's switch (on by default); off, nothing is held back. The final clean-up always runs.
    public static func strain(saveEnergy: Bool = true) -> Strain? { saveEnergy ? deviceStrain() : nil }
    nonisolated(unsafe) private static var heldStrain: Strain?
    /// H4, set by the loader: the strain that held back the last auto-install of the 4B, so a recording without it
    /// can say why. nil when no install was held.
    public static var installHeld: Strain? {
        get { stateLock.withLock { heldStrain } }
        set { stateLock.withLock { heldStrain = newValue } }
    }

    /// Set by the loader: forgets past load failures, so the next load tries at once instead of waiting out its backoff.
    nonisolated(unsafe) public static var forgetFailures: (@Sendable () -> Void)?
    /// Try again after a failed load (the settings page): forget the failures and load now.
    public static func retry(_ s: AppSettings.Speech, busy: Bool = false) {
        forgetFailures?()
        preload(s, busy: busy)
    }

    /// The speech engine for these settings, or one that fails every call with the reason. Returns at once: the
    /// models load on a background task (the first Core ML load on a phone takes minutes) while the recording runs,
    /// and the engine's calls wait for them. Loading on the caller froze the app's main thread on a real device.
    public static func speech(_ s: AppSettings.Speech) -> SpeechEngine {
        guard available else { return FailingSpeechEngine(error: LocalEngineError.notInThisBuild) }
        return LoadingSpeechEngine(loaded: shared(s))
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
}

/// What is wrong with the local model files, so the settings page and the keyboard can say what to do. The loader's raw
/// reason (which file, how many bytes) goes to the trace only.
public enum PackageProblem: String, Codable, Equatable, Sendable {
    case manifestCorrupt, missing, incomplete, versionMismatch, loadFailed

    /// shortcut: reads LocalInstall's own reason strings (each pinned by aPackageProblemSaysWhatToDo); carry a typed
    /// reason in LocalEngineError if those strings start to drift.
    public init(_ why: String) {
        func has(_ s: String...) -> Bool { s.contains { why.contains($0) } }
        self = if has("load failed:") { .loadFailed }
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

/// The core for an app that may run the local models: while the settings choose engine .local, Dictation's model
/// call is answered on the device (LocalProcessCore) and nothing goes to a remote language model; otherwise, and for
/// every other call, base answers as before.
public struct LocalSwitchCore: CoreService {
    public let base: CoreService & LocalProcessing
    public let settings: @Sendable () -> AppSettings

    public init(base: CoreService & LocalProcessing, settings: @escaping @Sendable () -> AppSettings) {
        self.base = base
        self.settings = settings
        LocalEngines.earlyParts = { text in
            let req = VoiceSession.request(feature: .transcribe, speech: text, source: "", turns: [], settings: settings(), keys: NoKeys())
            return try? await base.prepare(req).parts
        }
    }

    /// APP-05: the speech settings the session snapshotted for this request; a change made while it is processing
    /// (local to an API or back) does not reroute it. nil (callers without a session): the live settings.
    @TaskLocal public static var speech: AppSettings.Speech?

    public func process(_ request: ProcessRequest) async throws -> ProcessResult {
        let s = Self.speech ?? settings().speech
        guard request.task == "transcribe", s.engine == .local else { return try await base.process(request) }
        defer { LocalEngines.takeEnded() }  // M2: a memory warning during the take lets go of the models now
        let loaded = try await LocalEngines.shared(s).value
        let model: LocalLanguageModel = s.localCleanup ? (loaded.cleanup ?? RecognitionOnly(why: Self.noCleanup(LocalEngines.cleanupPhase))) : RecognitionOnly()
        var result = try await LocalProcessCore(base: base, model: model).process(request)
        if model is RecognitionOnly {
            let called = result.local?.source != "not_called"  // the core needed no model: nothing was lost
            result.local?.source = s.localCleanup ? "not_attached" : "raw_only"
            result.local?.skip = s.localCleanup && called ? LocalEngines.installHeld.map(CleanupSkip.held) ?? .notLoaded : nil
        }
        return result
    }

    /// D7/MEAS-01: why cleanup was chosen and still not run, so a run can tell a 4B still loading from one missing.
    static func noCleanup(_ phase: LocalEngines.CleanupPhase) -> String {
        switch phase {
        case .preparing, .ready: "4B still loading"  // ready: attached after this request's load
        case .failed(let why): "4B failed to load: \(why)"
        case .released: "4B released while idle"
        case .lowMemory: "4B released: low memory"
        case .none: "4B missing"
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
