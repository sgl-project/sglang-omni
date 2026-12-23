import Combine
import Foundation
import KotoSessionKit
import VoxtBridge
#if os(iOS)
import UIKit
#endif

#if os(iOS)
private final class BackgroundTaskBox: @unchecked Sendable {
    private let lock = NSLock()
    private var id: UIBackgroundTaskIdentifier = .invalid

    func set(_ value: UIBackgroundTaskIdentifier) {
        lock.withLock { id = value }
    }

    func take() -> UIBackgroundTaskIdentifier {
        lock.withLock {
            let current = id
            id = .invalid
            return current
        }
    }
}
#endif

/// Serializes incremental audio appends to a single TakeStore take off `@MainActor`
/// so periodic flushes, stop-time tail flushes, and synchronous cancels never duplicate
/// or reorder samples, and a transient append error never destroys earlier flushed audio.
private final class TakeSpooler: @unchecked Sendable {
    private let lock = NSLock()
    let takeID: UUID
    private let takes: TakeStore
    private let diagnostics: DiagnosticsLog
    private var _written: Int = 0
    private var _segmentBase: Int = 0

    init(takeID: UUID, takes: TakeStore, diagnostics: DiagnosticsLog, initialWritten: Int = 0) {
        self.takeID = takeID
        self.takes = takes
        self.diagnostics = diagnostics
        self._written = initialWritten
        self._segmentBase = initialWritten
    }

    var written: Int {
        lock.withLock { _written }
    }

    func beginNextSegment() {
        lock.withLock {
            _segmentBase = _written
        }
    }

    func flushFromRecorder(_ recorder: AudioRecorder) {
        lock.withLock {
            let localOffset = max(0, _written - _segmentBase)
            let next = recorder.samples(from: localOffset)
            guard !next.isEmpty else { return }
            do {
                try takes.append(next[...], to: takeID)
                _written += next.count
            } catch {
                diagnostics.record(.session, "takes.append.error", fields: [
                    "phase": "periodic",
                    "written": "\(_written)",
                    "err": error.localizedDescription,
                ])
            }
        }
    }

    func flushTail(from samples: [Float]) {
        lock.withLock {
            guard _written < samples.count else { return }
            let slice = samples[_written...]
            do {
                try takes.append(slice, to: takeID)
                _written += slice.count
            } catch {
                diagnostics.record(.session, "takes.append.error", fields: [
                    "phase": "tail",
                    "written": "\(_written)",
                    "err": error.localizedDescription,
                ])
            }
        }
    }
}

/// Why a session ended without a result.
public enum SessionProblem: Codable, Equatable, Sendable {
    case microphoneDenied
    case microphoneBusy
    case speechNotAuthorized
    case noSpeech
    /// The device cannot recognise this language offline (its locale).
    case notOffline(String)
    case speech(String)
    case languageModel(String)
    /// The language model's settings to check (the core's message).
    case config(String)
    /// What the language model's setup lacks (CoreError.field).
    case missing(String)
    /// The speech service's settings to check.
    case speechConfig(String)
    case notTranslated
    case truncated
    case emptyAnswer
    case noSource
    case other(String)
}

/// A session's state, as the voice screen shows it.
public enum SessionState: Equatable, Sendable {
    case idle
    case starting
    case recording
    case paused
    case recognizing
    case composing
    case done
    case failed(SessionProblem)
}

/// What a session needs from the app: the core, the microphone, the
/// speech engine the settings choose, the keys and the history.
public struct SessionEnvironment: Sendable {
    public var core: CoreService
    public var recorder: AudioRecorder
    public var keys: KeyStore
    public var history: HistoryStore
    public var speech: @Sendable (AppSettings, KeyStore) -> SpeechEngine
    public var microphoneAllowed: @Sendable () async -> Bool
    /// The shortest recording that is speech.
    public var minimumSeconds: Double = 0.3
    /// Where takes are kept until their text is delivered; nil keeps nothing.
    public var takes: TakeStore?
    /// When true, successful recordings are archived in `takes` and linked to their
    /// `HistoryEntry.audioID` so users can replay or re-transcribe them with another model.
    public var archiveDeliveredAudio: Bool = false
    /// How often a recording is appended to its take: at most this much is lost when the app is killed.
    public var flushInterval: Duration = .seconds(2)
    /// Streams audio to the ASR engine while speaking when the engine supports live streaming.
    public var enableLiveStreaming: Bool = true
    /// How often live PCM chunks are forwarded to the active streaming ASR session.
    public var streamInterval: Duration = .milliseconds(200)
    /// Silence pause before launching a speculative background cleanup on the current partial transcript.
    public var headStartPauseDuration: Duration = .milliseconds(350)
    /// Privacy-tiered diagnostics logger (no-op when disabled).
    public var diagnostics: DiagnosticsLog = .shared
    /// Optional hook to keep the device screen awake during foreground recording and processing
    /// (prevents 30 s Low Power Mode auto-lock in the main app; nil for background sessions).
    public var setScreenAwake: (@MainActor @Sendable (Bool) -> Void)?
    /// Optional hook to claim an iOS background task while `.recognizing` / `.composing` so
    /// in-flight ASR and LLM requests survive auto-lock; returns an idempotent end closure.
    public var beginBackgroundTask: (@MainActor @Sendable (String, @escaping @Sendable () -> Void) -> (() -> Void))?
    /// When true (Main App voice/meeting sessions), a system audio interruption (phone call,
    /// alarm) pauses the active recording cleanly via `KotoSessionContinuity` instead of
    /// prematurely ending the session so the user can resume without losing captured audio.
    public var pauseOnInterruption: Bool = false

    public static var defaultBeginBackgroundTask: (@MainActor @Sendable (String, @escaping @Sendable () -> Void) -> (() -> Void))? {
        #if os(iOS)
        return { name, onExpire in
            let box = BackgroundTaskBox()
            let id = UIApplication.shared.beginBackgroundTask(withName: name) {
                onExpire()
                let expiring = box.take()
                if expiring != .invalid {
                    UIApplication.shared.endBackgroundTask(expiring)
                }
            }
            box.set(id)
            return {
                let current = box.take()
                if current != .invalid {
                    Task { @MainActor in
                        UIApplication.shared.endBackgroundTask(current)
                    }
                }
            }
        }
        #else
        return nil
        #endif
    }

    public init(core: CoreService, recorder: AudioRecorder, keys: KeyStore, history: HistoryStore,
                speech: @escaping @Sendable (AppSettings, KeyStore) -> SpeechEngine,
                microphoneAllowed: @escaping @Sendable () async -> Bool,
                setScreenAwake: (@MainActor @Sendable (Bool) -> Void)? = nil,
                beginBackgroundTask: (@MainActor @Sendable (String, @escaping @Sendable () -> Void) -> (() -> Void))? = SessionEnvironment.defaultBeginBackgroundTask) {
        self.core = core
        self.recorder = recorder
        self.keys = keys
        self.history = history
        self.speech = speech
        self.microphoneAllowed = microphoneAllowed
        self.setScreenAwake = setScreenAwake
        self.beginBackgroundTask = beginBackgroundTask
    }

    /// The engine the settings choose: Apple's on the device, or the
    /// remote service with its key.
    public static func speechEngine(core: CoreService, scratch: URL) -> @Sendable (AppSettings, KeyStore) -> SpeechEngine {
        { settings, keys in
            switch settings.speech.engine {
            case .onDevice:
                switch settings.speech.effectiveLocalModel {
                case .appleSpeech:
                    return AppleSpeechEngine(requireOffline: settings.speech.requireOffline, scratch: scratch)
                case .qwen3ASR17BANE:
                    Self.attachANEChunkCleaner(core: core)
                    return Qwen3ASRANESpeechEngine.shared
                }
            case .localANE:
                Self.attachANEChunkCleaner(core: core)
                return Qwen3ASRANESpeechEngine.shared
            case .remote:
                let canonicalPreset = SavedProviderProfile.canonicalPreset(for: settings.speech.preset)
                return RemoteSpeechEngine(core: core, preset: canonicalPreset, endpoint: settings.speech.endpoint,
                                          model: settings.speech.model, key: keys.key(KeyAccount.speech(settings.speech.preset)),
                                          appID: settings.speech.appID, scratch: scratch)
            }
        }
    }

    private static func attachANEChunkCleaner(core: CoreService) {
        Qwen3ASRANESpeechEngine.shared.setChunkCleaner { samples in
            guard !samples.isEmpty else { return (samples, nil) }
            let pcmBase64 = await Task.detached(priority: .userInitiated) {
                WAV.encodePCM16(samples[...]).base64EncodedString()
            }.value
            do {
                let res = try await core.cleanAudio(AudioCleanRequest(
                    pcmBase64: pcmBase64,
                    sampleRate: Recording.sampleRate
                ))
                let decoded: [Float]? = await Task.detached(priority: .userInitiated) {
                    guard let outData = Data(base64Encoded: res.pcmBase64), !outData.isEmpty else { return nil }
                    let s = WAV.decodePCM16(outData)
                    return s.isEmpty ? nil : s
                }.value
                return (decoded ?? samples, res.report)
            } catch {
                return (samples, nil)
            }
        }
    }
}

/// One voice session at a time, the iOS counterpart of internal/session:
/// record → recognise → the feature's language-model step (the Go core)
/// → the result, kept in the history. A Rewrite answer can be followed
/// up: the next instruction carries the turns before it.
@MainActor
public final class VoiceSession: ObservableObject {
    @Published public private(set) var state = SessionState.idle {
        didSet {
            let awake = (state == .recording || state == .recognizing || state == .composing)
            if awake != screenAwakeActive {
                screenAwakeActive = awake
                env.setScreenAwake?(awake)
            }
            let needsBackgroundTask = (state == .recognizing || state == .composing)
            if needsBackgroundTask && endBackgroundTask == nil {
                let diagnostics = env.diagnostics
                endBackgroundTask = env.beginBackgroundTask?("voxt.session.processing") {
                    diagnostics.record(.session, "session.bg_task.expired")
                }
            } else if !needsBackgroundTask, let finishTask = endBackgroundTask {
                endBackgroundTask = nil
                finishTask()
            }
        }
    }
    private var screenAwakeActive = false
    private var endBackgroundTask: (() -> Void)?
    /// The take kept for the last failure or cancel, if it was written.
    @Published public private(set) var kept: UUID?
    @Published public private(set) var level: Float = 0
    @Published public private(set) var levels: [Float] = []
    @Published public private(set) var startedAt: Date?
    @Published public private(set) var elapsedRecordedSeconds: TimeInterval = 0
    @Published public private(set) var pausedByInterruption = false
    @Published public private(set) var activeInputDevice: String?
    @Published public private(set) var liveTranscript = ""
    @Published public private(set) var speech = ""
    @Published public private(set) var result = ""
    @Published public private(set) var title = ""
    @Published public private(set) var warning = ""
    @Published public private(set) var warningField = ""
    @Published public private(set) var turns: [CoreTurn] = []
    @Published public var feature: Feature
    /// The text Translate or Rewrite works on when it is typed or pasted.
    @Published public var source = ""

    /// The settings a session starts with (read when it starts its steps).
    public var settings: () -> AppSettings
    /// Optional peer check when two sessions share one microphone.
    public var microphoneBusy: (@MainActor () -> Bool)?
    /// Called on the main actor after a new entry is written to the history store.
    public var onHistoryChange: (() -> Void)?

    /// Replaces the displayed result after inline user editing (e.g. fixing a term spelling).
    public func updateResult(_ text: String) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed != result else { return }
        result = trimmed
    }
    private let env: SessionEnvironment
    private var work: Task<Void, Never>?
    private var take: UUID?
    private var newTake = false
    private var written = 0
    private var takeWritten = false
    private var spooler: TakeSpooler?
    private var pendingTailRecording: Recording?
    private var tailFlushTask: Task<(noiseFloorDB: Double?, speechLevelDB: Double?), Never>?
    private var flushing: Task<Void, Never>?
    private var warmupTask: Task<Void, Never>?
    private var streamTask: Task<Void, Never>?
    private var liveStream: (any StreamingSpeechSession)?
    private var liveStreamFailed = false
    private var streamSent = 0
    private var speculative: SpeculativeCleaner?
    private var latestNoiseFloorDB: Double?
    private var latestSpeechLevelDB: Double?
    private var latestDspMs: Int?
    private var latestRecordingSeconds: Double?
    private var headStartTask: Task<Void, Never>?
    private var latestPartial = ""
    private var loggedFirstPartial = false
    private var started = Date()
    /// Set from a tap on record until the recording runs: the microphone's
    /// prompt and opening the audio take a while.
    private var starting: UUID?
    /// stop() came while starting: the recording stops as soon as it runs.
    private var stopRequested = false
    /// The start attempt that currently owns (or is opening) the shared recorder.
    private var recorderOwner: UUID?
    /// KotoCore continuity state machine tracking active/paused/interrupted transitions.
    private let continuity = KotoSessionContinuity()
    /// Accumulated 16 kHz mono Float32 samples across pause/resume boundaries.
    private var pausedSegments: [Float] = []
    /// Accumulated active recording seconds prior to the current active segment.
    private var pausedDuration: TimeInterval = 0
    /// Live transcript text accumulated from earlier segments prior to pause/resume.
    private var pausedLiveTranscriptPrefix = ""

    public var continuityPhase: KotoSessionContinuity.Phase {
        continuity.phase
    }

    public init(environment: SessionEnvironment, feature: Feature = .transcribe, settings: @escaping () -> AppSettings) {
        env = environment
        self.feature = feature
        self.settings = settings
    }

    public var isBusy: Bool {
        switch state {
        case .starting, .recording, .paused, .recognizing, .composing: return true
        default: return false
        }
    }

    public var isUsingMicrophone: Bool {
        state == .starting || state == .recording || recorderOwner != nil
    }

    /// Take ID currently being recorded or paused, if any (excluded from stale `.recording` recovery).
    public var activeTakeID: UUID? {
        (state == .recording || state == .paused) ? take : nil
    }

    /// Starts recording, after the microphone permission.
    public func start() async {
        guard !isBusy, starting == nil else { return }
        kept = nil
        if microphoneBusy?() == true {
            state = .failed(.microphoneBusy)
            return
        }
        let attempt = UUID()
        starting = attempt
        defer {
            if starting == attempt {
                starting = nil
            }
        }
        reset(keepTurns: feature == .rewrite)
        state = .starting
        guard await env.microphoneAllowed() else {
            if starting == attempt {
                state = .failed(.microphoneDenied)
            }
            return
        }
        guard starting == attempt else { return }
        recorderOwner = attempt
        do {
            try await env.recorder.start(onLevel: { [weak self] value in
                Task { @MainActor in
                    guard let self, self.state == .starting || self.state == .recording else { return }
                    self.level = value
                }
            }, onInterrupted: { [weak self] in
                Task { @MainActor in
                    guard let self, self.state == .starting || self.state == .recording else { return }
                    if self.env.pauseOnInterruption && self.state == .recording {
                        self.pause(byInterruption: true)
                    } else {
                        self.stop()
                    }
                }
            })
            guard starting == attempt else {
                // Release the recorder unless a newer attempt is already actively recording.
                if recorderOwner == attempt {
                    recorderOwner = nil
                }
                if state != .recording {
                    env.recorder.cancel()
                }
                return
            }
            let now = Date()
            started = now
            startedAt = now
            spooler = nil
            pendingTailRecording = nil
            tailFlushTask?.cancel()
            tailFlushTask = nil
            if let takes = env.takes {
                take = try? takes.begin(feature: feature, source: takeSource, turns: turns).id
                newTake = take != nil
                written = 0
                takeWritten = take != nil
                if let take {
                    spooler = TakeSpooler(takeID: take, takes: takes, diagnostics: env.diagnostics)
                }
            }
            activeInputDevice = env.recorder.activeInputDeviceName
            continuity.beginSession()
            state = .recording
            env.diagnostics.record(.session, "session.start", fields: [
                "feature": feature.rawValue,
                "speechEngine": settings().speech.engine.rawValue,
            ])
            if let activeSpooler = spooler, takeWritten {
                let interval = env.flushInterval
                let recorder = env.recorder
                flushing = Task.detached(priority: .utility) {
                    while !Task.isCancelled {
                        try? await Task.sleep(for: interval)
                        guard !Task.isCancelled else { return }
                        activeSpooler.flushFromRecorder(recorder)
                    }
                }
            }
            startWarmupAndLiveStream(settings: settings())
            if stopRequested {
                stopRequested = false
                stop()
            }
        } catch {
            if recorderOwner == attempt {
                recorderOwner = nil
            }
            guard starting == attempt else { return }
            switch error as? RecorderError {
            case .microphoneDenied:
                state = .failed(.microphoneDenied)
            case .busy:
                state = .failed(.microphoneBusy)
            default:
                state = .failed(.other(error.localizedDescription))
            }
        }
    }

    /// Pauses an active recording without discarding audio, preserving captured samples
    /// and accumulated elapsed duration so the user can resume or finish cleanly.
    public func pause(byInterruption: Bool = false) {
        guard state == .recording else { return }
        recorderOwner = nil
        flushing?.cancel()
        flushing = nil
        streamTask?.cancel()
        streamTask = nil
        headStartTask?.cancel()
        headStartTask = nil
        speculative?.cancelAll()
        speculative = nil
        if let active = liveStream {
            liveStream = nil
            Task { await active.cancel() }
        }
        liveStreamFailed = false
        streamSent = 0
        latestPartial = ""

        let seg = env.recorder.stop()
        if !seg.samples.isEmpty {
            pausedSegments.append(contentsOf: seg.samples)
            pausedDuration += seg.duration
            spooler?.flushTail(from: pausedSegments)
            if let activeSpooler = spooler {
                written = activeSpooler.written
            }
        }
        let currentTranscript = liveTranscript.trimmingCharacters(in: .whitespacesAndNewlines)
        if !currentTranscript.isEmpty {
            pausedLiveTranscriptPrefix = currentTranscript
        }
        elapsedRecordedSeconds = pausedDuration
        pausedByInterruption = byInterruption
        level = 0
        startedAt = nil
        if byInterruption {
            continuity.handleInterruptionBegan(reason: "audio_interruption")
        }
        env.diagnostics.record(.session, "session.pause", fields: [
            "feature": feature.rawValue,
            "byInterruption": byInterruption ? "true" : "false",
            "elapsedSec": String(format: "%.1f", pausedDuration),
        ])
        state = .paused
    }

    /// Resumes a paused recording by opening a fresh microphone segment and continuing
    /// the elapsed timer, disk spooling, and live preview seamlessly.
    public func resume() async {
        guard state == .paused, starting == nil else { return }
        if microphoneBusy?() == true {
            return
        }
        let attempt = UUID()
        starting = attempt
        defer {
            if starting == attempt {
                starting = nil
            }
        }
        recorderOwner = attempt
        do {
            try await env.recorder.start(onLevel: { [weak self] value in
                Task { @MainActor in
                    guard let self, self.state == .recording else { return }
                    self.level = value
                }
            }, onInterrupted: { [weak self] in
                Task { @MainActor in
                    guard let self, self.state == .recording else { return }
                    if self.env.pauseOnInterruption {
                        self.pause(byInterruption: true)
                    } else {
                        self.stop()
                    }
                }
            })
            guard starting == attempt, state == .paused else {
                if recorderOwner == attempt {
                    recorderOwner = nil
                }
                if state != .recording {
                    env.recorder.cancel()
                }
                return
            }
            let wasInterrupted = pausedByInterruption
            pausedByInterruption = false
            startedAt = Date().addingTimeInterval(-pausedDuration)
            activeInputDevice = env.recorder.activeInputDeviceName
            spooler?.beginNextSegment()
            if wasInterrupted {
                continuity.handleInterruptionEnded(shouldResume: true)
            } else {
                continuity.beginSession()
            }
            state = .recording
            env.diagnostics.record(.session, "session.resume", fields: [
                "feature": feature.rawValue,
                "elapsedSec": String(format: "%.1f", pausedDuration),
            ])
            if let activeSpooler = spooler, takeWritten {
                let interval = env.flushInterval
                let recorder = env.recorder
                flushing = Task.detached(priority: .utility) {
                    while !Task.isCancelled {
                        try? await Task.sleep(for: interval)
                        guard !Task.isCancelled else { return }
                        activeSpooler.flushFromRecorder(recorder)
                    }
                }
            }
            startWarmupAndLiveStream(settings: settings())
            if !pausedLiveTranscriptPrefix.isEmpty && liveTranscript.isEmpty {
                liveTranscript = pausedLiveTranscriptPrefix
            }
            if stopRequested {
                stopRequested = false
                stop()
            }
        } catch {
            if recorderOwner == attempt {
                recorderOwner = nil
            }
            env.diagnostics.record(.session, "session.resume.error", fields: [
                "err": error.localizedDescription,
            ])
        }
    }

    /// Stops recording and runs the rest of the session; while the
    /// recording is still starting, as soon as it runs.
    public func stop() {
        if state == .starting {
            stopRequested = true
            return
        }
        guard state == .recording || state == .paused else { return }
        let wasPaused = (state == .paused)
        let hadPriorPausedSegments = !pausedSegments.isEmpty
        recorderOwner = nil
        let recording: Recording
        if wasPaused {
            recording = Recording(samples: pausedSegments)
        } else {
            let currentSeg = env.recorder.stop()
            if hadPriorPausedSegments {
                var combined = pausedSegments
                combined.append(contentsOf: currentSeg.samples)
                recording = Recording(samples: combined)
            } else {
                recording = currentSeg
            }
        }
        pausedSegments = []
        pausedDuration = 0
        pausedLiveTranscriptPrefix = ""
        elapsedRecordedSeconds = 0
        pausedByInterruption = false
        continuity.endSession()
        flushing?.cancel()
        flushing = nil
        streamTask?.cancel()
        streamTask = nil
        headStartTask?.cancel()
        headStartTask = nil
        var activeLiveStream = liveStream
        let sentCount = streamSent
        var streamBroken = liveStreamFailed
        if hadPriorPausedSegments || wasPaused {
            // Live stream only saw the last resumed segment; transcribe the complete merged audio.
            if let streamToDrop = activeLiveStream {
                Task { await streamToDrop.cancel() }
            }
            activeLiveStream = nil
            streamBroken = true
        }
        let activeSpeculative = (hadPriorPausedSegments || wasPaused) ? nil : speculative
        if hadPriorPausedSegments || wasPaused {
            speculative?.cancelAll()
        }
        let stopPartial = latestPartial
        liveStream = nil
        liveStreamFailed = false
        streamSent = 0
        speculative = nil
        latestPartial = ""
        loggedFirstPartial = false
        liveTranscript = ""
        level = 0
        activeInputDevice = nil
        startedAt = nil
        guard recording.duration >= env.minimumSeconds,
              !AudioSilenceGate.isDigitalSilence(samples: recording.samples) else {
            activeSpeculative?.cancelAll()
            if let activeLiveStream {
                Task { await activeLiveStream.cancel() }
            }
            if let take { discard(take) }
            take = nil
            spooler = nil
            pendingTailRecording = nil
            state = .failed(.noSpeech)
            return
        }
        let snapshot = settings()
        latestRecordingSeconds = recording.duration
        let recordMs = Int(recording.duration * 1000)
        env.diagnostics.record(.session, "session.stop", durationMs: recordMs, fields: [
            "feature": feature.rawValue,
            "samples": "\(recording.samples.count)",
            "streaming": activeLiveStream != nil && !streamBroken ? "true" : "false",
            "partial": stopPartial,
        ])
        // Flush tail PCM to disk and run raw-audio acoustic analysis off `@MainActor`
        // so Stop transitions immediately without main-thread I/O or DSP stalls.
        pendingTailRecording = recording
        let activeSpooler = spooler
        let activeTake = take
        let activeTakeWritten = takeWritten
        let takes = env.takes
        let featureSnapshot = feature
        let sourceSnapshot = takeSource
        let turnsSnapshot = turns
        let diagnostics = env.diagnostics
        let diagEnabled = diagnostics.currentConfig().enabled
        let engineRaw = snapshot.speech.engine.rawValue
        let samplesForStopWork = recording.samples
        let flushJob = Task.detached(priority: .userInitiated) { () -> (noiseFloorDB: Double?, speechLevelDB: Double?) in
            activeSpooler?.flushTail(from: samplesForStopWork)
            if let activeTake, activeTakeWritten, (activeSpooler?.written ?? 0) > 0 {
                try? takes?.mark(activeTake, .recording, feature: featureSnapshot, source: sourceSnapshot, turns: turnsSnapshot)
            }
            let captureFields = DiagnosticsLog.analyzeRawAudio(samplesForStopWork)
            if diagEnabled {
                var fields = captureFields
                fields["engine"] = engineRaw
                diagnostics.record(.audio, "audio.capture", durationMs: recordMs, fields: fields)
                diagnostics.saveRawAudioSnapshot(samples: samplesForStopWork)
            }
            return (
                noiseFloorDB: captureFields["p10FloorDB"].flatMap(Double.init),
                speechLevelDB: captureFields["p90SpeechDB"].flatMap(Double.init)
            )
        }
        tailFlushTask = flushJob
        // Stop-time HeadStart: overlap ASR finalization with speculative LLM cleanup when we already have a partial.
        if let activeSpeculative,
           feature == .transcribe,
           snapshot.transcribe.cleanup,
           !stopPartial.isEmpty {
            env.diagnostics.record(.headstart, "headstart.stop_trigger", fields: ["partial": stopPartial])
            let req = Self.request(
                feature: .transcribe,
                speech: stopPartial,
                source: "",
                turns: [],
                settings: snapshot,
                keys: env.keys
            )
            activeSpeculative.speculate(text: stopPartial, request: req)
        }
        recognize(
            recording,
            liveStream: streamBroken ? nil : activeLiveStream,
            streamSent: sentCount,
            speculative: activeSpeculative,
            settingsSnapshot: snapshot,
            stopWork: flushJob
        )
    }

    private func recognize(
        _ recording: Recording,
        liveStream: (any StreamingSpeechSession)? = nil,
        streamSent: Int = 0,
        speculative: SpeculativeCleaner? = nil,
        settingsSnapshot: AppSettings? = nil,
        stopWork: Task<(noiseFloorDB: Double?, speechLevelDB: Double?), Never>? = nil
    ) {
        let snapshot = settingsSnapshot ?? settings()
        state = .recognizing
        // Release the recording buffer as soon as speech recognition finishes
        // instead of holding multi-MB audio across the language-model call.
        final class Box: @unchecked Sendable {
            var recording: Recording?
            init(_ recording: Recording) { self.recording = recording }
        }
        let box = Box(recording)
        work = Task { [weak self] in
            guard let self else {
                speculative?.cancelAll()
                return
            }
            let text: String?
            let stopClock = ContinuousClock.now
            let asrStart = ContinuousClock.now
            var usedPath = "batch"
            do {
                guard let audio = box.recording else {
                    speculative?.cancelAll()
                    return
                }
                box.recording = nil
                if let liveStream {
                    let (streamed, streamErr) = await self.finishLiveStream(liveStream, audio: audio, sent: streamSent)
                    if let streamed {
                        text = streamed
                        usedPath = "stream"
                    } else if !Task.isCancelled {
                        self.env.diagnostics.record(.asr, "asr.stream.fallback", fields: [
                            "reason": streamErr ?? "empty_transcript",
                        ])
                        // Seamless fallback to full saved recording so no audio is ever lost.
                        text = await self.transcribe(recording: audio, settings: snapshot, stopWork: stopWork)
                        usedPath = "batch_fallback"
                    } else {
                        text = nil
                    }
                } else {
                    text = await self.transcribe(recording: audio, settings: snapshot, stopWork: stopWork)
                }
            }
            if let stopWork {
                let acoustic = await stopWork.value
                self.latestNoiseFloorDB = acoustic.noiseFloorDB
                self.latestSpeechLevelDB = acoustic.speechLevelDB
                if let activeSpooler = self.spooler {
                    self.written = activeSpooler.written
                }
                self.pendingTailRecording = nil
                self.tailFlushTask = nil
            }
            guard let text, !Task.isCancelled else {
                speculative?.cancelAll()
                return
            }
            let asrMs = Int(asrStart.duration(to: ContinuousClock.now).components.seconds * 1000
                            + asrStart.duration(to: ContinuousClock.now).components.attoseconds / 1_000_000_000_000_000)
            self.env.diagnostics.record(.asr, "asr.done", durationMs: asrMs, fields: [
                "engine": snapshot.speech.engine.rawValue,
                "path": usedPath,
                "speech": text,
            ])
            self.speech = text
            self.state = .composing
            let pureAsrMs = max(0, asrMs - (self.latestDspMs ?? 0))
            await self.compose(
                speech: text,
                settings: snapshot,
                speculative: speculative,
                path: usedPath,
                dspMs: self.latestDspMs,
                asrMs: pureAsrMs,
                stopClock: stopClock
            )
        }
    }

    /// Translates the typed text, without speech.
    public func translateTyped() {
        guard !isBusy else { return }
        kept = nil
        let text = source.trimmingCharacters(in: .whitespacesAndNewlines)
        reset(keepTurns: false)
        guard !text.isEmpty else {
            state = .failed(.noSource)
            return
        }
        let snapshot = settings()
        started = Date()
        state = .composing
        work = Task { [weak self] in
            await self?.compose(speech: "", settings: snapshot)
        }
    }

    /// Ends the session and keeps any undelivered recording.
    public func cancel() {
        starting = nil
        stopRequested = false
        flushing?.cancel()
        flushing = nil
        tailFlushTask?.cancel()
        tailFlushTask = nil
        warmupTask?.cancel()
        warmupTask = nil
        streamTask?.cancel()
        streamTask = nil
        headStartTask?.cancel()
        headStartTask = nil
        speculative?.cancelAll()
        speculative = nil
        latestPartial = ""
        loggedFirstPartial = false
        liveTranscript = ""
        if let active = liveStream {
            liveStream = nil
            Task { await active.cancel() }
        }
        liveStreamFailed = false
        streamSent = 0
        if state == .recording {
            recorderOwner = nil
            if take != nil {
                let recording = env.recorder.stop()
                if !pausedSegments.isEmpty {
                    var combined = pausedSegments
                    combined.append(contentsOf: recording.samples)
                    spooler?.flushTail(from: combined)
                } else {
                    spooler?.flushTail(from: recording.samples)
                }
            } else {
                env.recorder.cancel()
            }
        } else if state == .paused {
            recorderOwner = nil
            if !pausedSegments.isEmpty {
                spooler?.flushTail(from: pausedSegments)
            }
        } else if let pending = pendingTailRecording {
            spooler?.flushTail(from: pending.samples)
        }
        pausedSegments = []
        pausedDuration = 0
        pausedLiveTranscriptPrefix = ""
        elapsedRecordedSeconds = 0
        pausedByInterruption = false
        continuity.endSession()
        pendingTailRecording = nil
        if let activeSpooler = spooler {
            written = activeSpooler.written
        }
        work?.cancel()
        work = nil
        level = 0
        activeInputDevice = nil
        startedAt = nil
        env.diagnostics.record(.session, "session.cancel", fields: ["feature": feature.rawValue])
        keepTake(.cancelled)
        state = .idle
    }

    /// Runs a kept take without opening the microphone.
    public func retry(_ id: UUID) async {
        guard !isBusy, let takes = env.takes, takes.claim(id) else { return }
        defer { takes.release(id) }
        let attempt = UUID()
        starting = attempt
        defer {
            if starting == attempt {
                starting = nil
            }
        }
        newTake = false
        kept = nil
        state = .recognizing
        do {
            // A long take is tens of megabytes of audio: read it off the main
            // actor so a retry does not freeze the interface while it loads,
            // and drop the local reference before awaiting work so it is freed
            // once speech recognition completes.
            let loaded: (take: Take, recording: Recording)? = await Task.detached(priority: .userInitiated) {
                guard let saved = takes.takes().first(where: { $0.id == id }),
                      let recording = try? takes.recording(id) else { return nil }
                return (take: saved, recording: recording)
            }.value
            // Cancelled while loading PCM from disk.
            guard starting == attempt, state == .recognizing else { return }
            guard let saved = loaded else {
                state = .failed(.noSpeech)
                return
            }
            reset(keepTurns: false)
            take = id
            takeWritten = true
            spooler = nil
            pendingTailRecording = nil
            written = saved.recording.samples.count
            feature = saved.take.feature
            source = saved.take.source
            turns = saved.take.turns
            started = Date().addingTimeInterval(-saved.recording.duration)
            latestRecordingSeconds = saved.recording.duration
            recognize(saved.recording)
        }
        await work?.value
    }

    /// Deletes a kept take.
    @discardableResult
    public func discard(_ id: UUID) -> Bool {
        guard env.takes?.delete(id) == true else { return false }
        forget(id)
        return true
    }

    /// Stops offering a take handled elsewhere (History), without deleting it.
    public func forget(_ id: UUID) {
        if kept == id { kept = nil }
    }

    private var takeSource: String {
        feature == .transcribe ? "" : source.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private func append(_ samples: ArraySlice<Float>) {
        guard let take, let takes = env.takes, takeWritten, !samples.isEmpty else { return }
        do {
            try takes.append(samples, to: take)
            written += samples.count
        } catch {
            env.diagnostics.record(.session, "takes.append.error", fields: [
                "phase": "direct",
                "written": "\(written)",
                "err": error.localizedDescription,
            ])
        }
    }

    private func keepTake(_ status: Take.Status, problem: SessionProblem? = nil) {
        kept = nil
        guard let id = take, let takes = env.takes else { return }
        let activeSpooler = spooler
        take = nil
        spooler = nil
        pendingTailRecording = nil
        let totalWritten = activeSpooler?.written ?? written
        guard takeWritten, Double(totalWritten) / Double(Recording.sampleRate) >= env.minimumSeconds else {
            if newTake { takes.delete(id) }
            return
        }
        if (try? takes.mark(id, status, feature: feature, source: takeSource, turns: turns, problem: problem)) != nil {
            kept = id
            onHistoryChange?()
        }
    }

    /// Forgets a Rewrite conversation.
    public func clearConversation() {
        turns = []
        if !isBusy {
            reset(keepTurns: false)
        }
    }

    /// Why the result was kept as recognised (the language model's step
    /// was skipped), nil when it was not.
    public var warningProblem: SessionProblem? {
        if !warningField.isEmpty {
            return .missing(warningField)
        }
        return warning.isEmpty ? nil : .other(warning)
    }

    private func reset(keepTurns: Bool) {
        stopRequested = false
        headStartTask?.cancel()
        headStartTask = nil
        speculative?.cancelAll()
        speculative = nil
        latestPartial = ""
        loggedFirstPartial = false
        liveTranscript = ""
        pausedSegments = []
        pausedDuration = 0
        pausedLiveTranscriptPrefix = ""
        elapsedRecordedSeconds = 0
        pausedByInterruption = false
        latestDspMs = nil
        latestRecordingSeconds = nil
        speech = ""
        result = ""
        title = ""
        warning = ""
        warningField = ""
        if !keepTurns {
            turns = []
        }
        state = .idle
    }

    /// Resolves the language hint passed to ASR:
    /// - Apple Speech cannot auto-detect, so it keeps `mainLanguage` (or `nil` for device locale).
    /// - Multilingual engines (Qwen3-ASR 1.7B ANE and remote ASR) pass `nil` whenever `otherLanguages`
    ///   is non-empty so mixed Chinese/English/Cantonese/Japanese speech auto-detects per utterance.
    public nonisolated static func speechLanguage(for settings: AppSettings, feature: Feature = .transcribe) -> String? {
        if settings.speech.engine == .onDevice && settings.speech.effectiveLocalModel == .appleSpeech {
            return settings.general.mainLanguage.isEmpty ? nil : settings.general.mainLanguage
        }
        return feature == .rewrite || settings.general.otherLanguages.isEmpty ? settings.mainLanguage() : nil
    }

    private func speechLanguage(for settings: AppSettings) -> String? {
        Self.speechLanguage(for: settings, feature: feature)
    }

    /// Compacts Markdown dictionary notes into a clean, token-bounded ASR context
    /// excerpt so models that accept context (Qwen3-ASR-Flash, OpenAI Transcribe,
    /// MOSS, etc.) recognize domain terms like `vLLM` written in custom instructions.
    public nonisolated static func compactDictionaryNotesForASR(_ raw: String?, maxChars: Int = 420) -> String? {
        guard let raw else { return nil }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        var pieces: [String] = []
        for rawLine in trimmed.split(whereSeparator: \.isNewline) {
            var line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            if line.isEmpty { continue }
            // Drop Markdown table separator rows like |---|---|
            let strippedTable = line.replacingOccurrences(of: "|", with: "")
                .replacingOccurrences(of: "-", with: "")
                .replacingOccurrences(of: ":", with: "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if strippedTable.isEmpty { continue }
            while line.hasPrefix("#") { line.removeFirst() }
            line = line.replacingOccurrences(of: "|", with: " ")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            let collapsed = line.split(whereSeparator: \.isWhitespace).joined(separator: " ")
            if !collapsed.isEmpty {
                pieces.append(collapsed)
            }
        }
        guard !pieces.isEmpty else { return nil }
        let joined = pieces.joined(separator: "; ")
        if joined.count <= maxChars { return joined }
        return String(joined.prefix(maxChars))
    }

    /// Builds the remote ASR prompt from optional `dictionary.speechContext` (active even when
    /// `dictionary.enabled == false`, matching macOS `settings.go:309`) plus a concise language/script
    /// anchor when in multilingual mode (`resolvedLanguage == nil`).
    /// NEVER forwards `dictionary.notes` to ASR (Eval 1 proved Markdown/rule notes belong strictly to LLM cleanup).
    public nonisolated static func speechPrompt(for settings: AppSettings, resolvedLanguage: String?) -> String? {
        if settings.speech.engine == .onDevice {
            guard settings.speech.effectiveLocalModel == .qwen3ASR17BANE else { return nil }
            guard let ctx = settings.activeSpeechContext else { return nil }
            return ctx.count <= 240 ? ctx : String(ctx.prefix(240))
        }
        let maxChars = 500
        let context = settings.activeSpeechContext

        var languageAnchor: String?
        if resolvedLanguage == nil {
            var langs: [String] = []
            let main = settings.mainLanguage()
            if !main.isEmpty { langs.append(main) }
            for other in settings.general.otherLanguages where !other.isEmpty && !langs.contains(other) {
                langs.append(other)
            }
            if !langs.isEmpty {
                let labels = langs.map { Self.languageScriptLabel($0) }
                languageAnchor = "Spoken languages: \(labels.joined(separator: ", "))."
            }
        }

        switch (context, languageAnchor) {
        case (nil, nil):
            return nil
        case let (ctx?, nil):
            return ctx.count <= maxChars ? ctx : String(ctx.prefix(maxChars))
        case let (nil, anchor?):
            return anchor.count <= maxChars ? anchor : String(anchor.prefix(maxChars))
        case let (ctx?, anchor?):
            let combined = "\(ctx)\n\(anchor)"
            if combined.count <= maxChars { return combined }
            let budget = maxChars - anchor.count - 1
            if budget > 0 {
                return "\(String(ctx.prefix(budget)))\n\(anchor)"
            }
            return String(combined.prefix(maxChars))
        }
    }

    /// Ordered list of user-configured languages (`mainLanguage` + `otherLanguages`) for
    /// multilingual-capable remote ASR services such as Soniox.
    public nonisolated static func speechLanguageHints(for settings: AppSettings) -> [String]? {
        guard settings.speech.engine != .onDevice else { return nil }
        var langs: [String] = []
        let main = settings.mainLanguage()
        if !main.isEmpty { langs.append(main) }
        for other in settings.general.otherLanguages where !other.isEmpty && !langs.contains(other) {
            langs.append(other)
        }
        return langs.isEmpty ? nil : langs
    }

    private nonisolated static func languageScriptLabel(_ code: String) -> String {
        let lower = code.lowercased()
        if lower == "yue" { return "粤语" }
        if lower.hasPrefix("zh-hant") || lower.hasPrefix("zh-tw") || lower.hasPrefix("zh-hk") { return "繁體中文" }
        if lower.hasPrefix("zh") { return "简体中文" }
        if lower.hasPrefix("en") { return "English" }
        if lower.hasPrefix("ja") { return "日本語" }
        if lower.hasPrefix("ko") { return "한국어" }
        return code
    }

    private func startWarmupAndLiveStream(settings snapshot: AppSettings) {
        warmupTask?.cancel()
        let provider = snapshot.languageModel.provider(keys: env.keys)
        let core = env.core
        warmupTask = Task {
            _ = try? await core.warmup(WarmupRequest(provider: provider))
        }

        streamTask?.cancel()
        headStartTask?.cancel()
        headStartTask = nil
        speculative?.cancelAll()
        speculative = nil
        latestPartial = ""
        loggedFirstPartial = false
        liveTranscript = ""
        liveStream = nil
        liveStreamFailed = false
        streamSent = 0
        guard env.enableLiveStreaming && snapshot.developer.liveStreamingEnabled,
              let streamingEngine = env.speech(snapshot, env.keys) as? StreamingSpeechEngine else {
            return
        }
        if feature == .transcribe && snapshot.transcribe.cleanup && snapshot.developer.speculativeHeadStartEnabled {
            speculative = SpeculativeCleaner(core: env.core)
        }
        let lang = speechLanguage(for: snapshot)
        let langHints = Self.speechLanguageHints(for: snapshot)
        let prompt = Self.speechPrompt(for: snapshot, resolvedLanguage: lang)
        let terms = snapshot.activeTerms
        let interval = env.streamInterval
        streamTask = Task { [weak self] in
            guard let self else { return }
            do {
                guard let session = try await streamingEngine.startStreaming(language: lang, languageHints: langHints, terms: terms, prompt: prompt) else {
                    return
                }
                guard !Task.isCancelled, self.state == .recording else {
                    await session.cancel()
                    return
                }
                session.setPartialHandler { [weak self] partial in
                    Task { @MainActor in
                        self?.handleLivePartial(partial)
                    }
                }
                self.liveStream = session
                self.env.diagnostics.record(.asr, "asr.stream.start", fields: ["engine": snapshot.speech.engine.rawValue])
                while !Task.isCancelled, self.state == .recording {
                    let next = self.env.recorder.samples(from: self.streamSent)
                    if !next.isEmpty {
                        self.streamSent += next.count
                        do {
                            try await session.append(next[...])
                        } catch {
                            self.liveStreamFailed = true
                            await session.cancel()
                            self.liveStream = nil
                            return
                        }
                    }
                    try? await Task.sleep(for: interval)
                }
            } catch {
                self.liveStreamFailed = true
            }
        }
    }

    private func finishLiveStream(
        _ stream: any StreamingSpeechSession,
        audio: Recording,
        sent: Int
    ) async -> (text: String?, error: String?) {
        do {
            if sent < audio.samples.count {
                try await stream.append(audio.samples[sent...])
            }
            let text = try await stream.finish().trimmingCharacters(in: .whitespacesAndNewlines)
            if let rep = stream.latestAudioReport {
                let dspMs = rep.processMs.map { Int($0.rounded()) }
                latestDspMs = dspMs
                env.diagnostics.record(.audio, "audio.dsp", durationMs: dspMs, fields: rep.diagnosticFields(path: "stream"))
            }
            return (text.isEmpty ? nil : text, text.isEmpty ? "empty_transcript" : nil)
        } catch {
            await stream.cancel()
            return (nil, "\(error)")
        }
    }

    private func transcribe(
        recording: Recording,
        settings: AppSettings,
        stopWork: Task<(noiseFloorDB: Double?, speechLevelDB: Double?), Never>? = nil
    ) async -> String? {
        // On-device Apple speech does not auto-detect, so keep the explicit main
        // language (or nil when "Same as this iPhone" to preserve the device locale).
        // Remote Whisper auto-detects when the user speaks other languages.
        let language = speechLanguage(for: settings)
        let languageHints = Self.speechLanguageHints(for: settings)
        let prompt = Self.speechPrompt(for: settings, resolvedLanguage: language)
        let engine = env.speech(settings, env.keys)
        let prepared = await cleanForSpeech(recording)
        do {
            return try await engine.transcribe(SpeechInput(recording: prepared, language: language, languageHints: languageHints, terms: settings.activeTerms, prompt: prompt))
        } catch {
            if let stopWork {
                let acoustic = await stopWork.value
                latestNoiseFloorDB = acoustic.noiseFloorDB
                latestSpeechLevelDB = acoustic.speechLevelDB
                if let activeSpooler = spooler {
                    written = activeSpooler.written
                }
                pendingTailRecording = nil
                tailFlushTask = nil
            }
            finish(problem: Self.problem(speech: error))
            return nil
        }
    }

    /// Applies the shared Go adaptive audio front-end (95 Hz high-pass + SNR-gated
    /// GTCRN denoiser + quiet/whisper soft gain + limiter) before ASR without altering
    /// the raw archived take on disk. Heavy PCM16/base64 encoding runs off `@MainActor`.
    private func cleanForSpeech(_ recording: Recording) async -> Recording {
        guard !recording.samples.isEmpty else { return recording }
        let rawSamples = recording.samples
        let pcmBase64: String = await Task.detached(priority: .userInitiated) {
            WAV.encodePCM16(rawSamples[...]).base64EncodedString()
        }.value
        let start = ContinuousClock.now
        do {
            let res = try await env.core.cleanAudio(AudioCleanRequest(
                pcmBase64: pcmBase64,
                sampleRate: Recording.sampleRate
            ))
            let elapsedMs = Int(start.duration(to: ContinuousClock.now).components.seconds * 1000
                                + start.duration(to: ContinuousClock.now).components.attoseconds / 1_000_000_000_000_000)
            latestDspMs = elapsedMs
            env.diagnostics.record(.audio, "audio.dsp", durationMs: elapsedMs, fields: res.report.diagnosticFields(path: "batch"))
            let diagnostics = env.diagnostics
            let cleanedB64 = res.pcmBase64
            let decoded: Recording? = await Task.detached(priority: .userInitiated) {
                guard let outData = Data(base64Encoded: cleanedB64), !outData.isEmpty else {
                    return nil
                }
                let samples = WAV.decodePCM16(outData)
                guard !samples.isEmpty else { return nil }
                diagnostics.saveCleanedAudioSnapshot(samples: samples)
                return Recording(samples: samples)
            }.value
            return decoded ?? recording
        } catch {
            env.diagnostics.record(.audio, "audio.dsp.error", fields: ["err": error.localizedDescription])
            return recording
        }
    }

    private func handleLivePartial(_ partial: String) {
        guard state == .recording else { return }
        let trimmed = partial.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed != latestPartial else { return }
        latestPartial = trimmed
        if pausedLiveTranscriptPrefix.isEmpty {
            liveTranscript = trimmed
        } else {
            liveTranscript = pausedLiveTranscriptPrefix + " " + trimmed
        }
        if !loggedFirstPartial {
            loggedFirstPartial = true
            env.diagnostics.record(.asr, "asr.stream.first_partial", durationMs: Int(Date().timeIntervalSince(started) * 1000), fields: ["partial": trimmed])
        }

        headStartTask?.cancel()
        // Cap full-document speculative HeadStart to short utterances (<= 260 chars) so
        // 5-60 min monologues never fire O(N^2) repeated full-transcript LLM calls on pauses;
        // long monologues are polished cleanly in O(1) frozen blocks by SlidingWindowPolisher.
        guard let speculative,
              feature == .transcribe,
              trimmed.count >= 6,
              trimmed.count <= 260 else {
            return
        }
        let snapshot = settings()
        guard snapshot.transcribe.cleanup && snapshot.developer.speculativeHeadStartEnabled else { return }
        let pauseDelay = env.headStartPauseDuration
        let req = Self.request(
            feature: .transcribe,
            speech: trimmed,
            source: "",
            turns: [],
            settings: snapshot,
            keys: env.keys
        )
        headStartTask = Task { [weak self] in
            try? await Task.sleep(for: pauseDelay)
            guard !Task.isCancelled, let self, self.state == .recording else { return }
            self.env.diagnostics.record(.headstart, "headstart.pause_trigger", fields: ["partial": trimmed])
            speculative.speculate(text: trimmed, request: req)
        }
    }

    private func compose(
        speech text: String,
        settings: AppSettings,
        speculative: SpeculativeCleaner? = nil,
        path: String = "batch",
        dspMs: Int? = nil,
        asrMs: Int? = nil,
        stopClock: ContinuousClock.Instant? = nil
    ) async {
        let request = Self.request(feature: feature, speech: text, source: source, turns: turns, settings: settings, keys: env.keys)
        let llmStart = ContinuousClock.now
        do {
            let answer: ProcessResult
            var usedHeadStart = false
            if feature == .transcribe, settings.transcribe.cleanup, text.count > 450 {
                speculative?.cancelAll()
                let core = env.core
                let baseRequest = request
                let polisher = SlidingWindowPolisher { block in
                    var blockReq = baseRequest
                    blockReq.text = block.rawText
                    blockReq.before = block.beforeContext.isEmpty ? nil : block.beforeContext
                    blockReq.summaryContext = block.summaryContext
                    // Keep intermediate block periods intact; apply formatting once to the joined output.
                    blockReq.feature.omitTrailingPeriod = false
                    let res = try await core.process(blockReq)
                    return res.text
                }
                await polisher.appendRaw(text)
                let polished = await polisher.finish(retryFailed: true)
                let formatted = TranscribeTextFormatter.format(
                    polished.isEmpty ? text : polished,
                    omitTrailingPeriod: settings.transcribe.omitTrailingPeriod,
                    chineseSpacing: settings.transcribe.chineseSpacing
                )
                let elapsedMs = Int(llmStart.duration(to: ContinuousClock.now).components.seconds * 1000
                                    + llmStart.duration(to: ContinuousClock.now).components.attoseconds / 1_000_000_000_000_000)
                answer = ProcessResult(text: formatted, latencyMillis: elapsedMs)
            } else if let speculative, feature == .transcribe, settings.transcribe.cleanup,
               let precomputed = await speculative.resolve(finalText: text) {
                answer = precomputed
                usedHeadStart = true
                env.diagnostics.record(.headstart, "headstart.hit", fields: ["speech": text])
            } else {
                if speculative != nil {
                    env.diagnostics.record(.headstart, "headstart.miss", fields: ["speech": text])
                }
                speculative?.cancelAll()
                answer = try await env.core.process(request)
            }
            guard !Task.isCancelled else { return }
            let llmMs = Int(llmStart.duration(to: ContinuousClock.now).components.seconds * 1000
                            + llmStart.duration(to: ContinuousClock.now).components.attoseconds / 1_000_000_000_000_000)
            env.diagnostics.record(.llm, "llm.done", durationMs: llmMs, fields: [
                "preset": settings.languageModel.preset,
                "headStart": usedHeadStart ? "hit" : "miss",
                "degraded": answer.degraded == true ? "true" : "false",
                "speech": text,
                "result": answer.text,
                "prompt": request.feature.prompt ?? "",
            ])
            let stopToDoneMs: Int
            if let stopClock {
                stopToDoneMs = Int(stopClock.duration(to: ContinuousClock.now).components.seconds * 1000
                                   + stopClock.duration(to: ContinuousClock.now).components.attoseconds / 1_000_000_000_000_000)
                var summary: [String: String] = [
                    "path": path,
                    "llmMs": "\(llmMs)",
                    "stopToDoneMs": "\(stopToDoneMs)",
                    "headStart": usedHeadStart ? "hit" : "miss",
                    "inChars": "\(text.count)",
                    "outChars": "\(answer.text.count)",
                ]
                if let asrMs {
                    summary["asrMs"] = "\(asrMs)"
                }
                if let dspMs {
                    summary["dspMs"] = "\(dspMs)"
                }
                env.diagnostics.record(.session, "session.summary", durationMs: stopToDoneMs, fields: summary)
            } else {
                stopToDoneMs = (dspMs ?? 0) + (asrMs ?? 0) + llmMs
            }
            let aneRun: Qwen3ASRANERunSummary? = (settings.speech.engine == .onDevice && settings.speech.effectiveLocalModel == .qwen3ASR17BANE)
                ? Qwen3ASRANESpeechEngine.shared.latestRunSummary()
                : nil
            let speechLabel: String = {
                if settings.speech.engine == .onDevice {
                    return settings.speech.effectiveLocalModel == .qwen3ASR17BANE ? "Qwen3-ASR 1.7B (ANE)" : "Apple Speech"
                }
                let label = settings.activeSpeechProfile.label.trimmingCharacters(in: .whitespacesAndNewlines)
                return label.isEmpty ? settings.speech.preset : label
            }()
            let llmLabel: String = {
                let label = settings.activeLanguageModelProfile.label.trimmingCharacters(in: .whitespacesAndNewlines)
                return label.isEmpty ? settings.languageModel.preset : label
            }()
            let entryMetrics = HistoryPerformanceMetrics(
                totalMs: stopToDoneMs,
                dspMs: dspMs,
                asrMs: asrMs,
                llmMs: llmMs,
                speechEngine: speechLabel,
                llmProvider: llmLabel,
                path: path,
                headStart: usedHeadStart ? "hit" : "miss",
                tokPerSec: aneRun?.tokPerSec,
                rtf: aneRun?.rtf,
                ttftMs: aneRun?.ttftMs,
                chunks: aneRun?.chunks
            )
            result = answer.text
            title = answer.title ?? ""
            warning = answer.degraded == true ? (answer.warning ?? "") : ""
            warningField = answer.degraded == true ? (answer.warningField ?? "") : ""
            var archivedAudioID: UUID?
            if env.archiveDeliveredAudio, let take, takeWritten,
               (try? env.takes?.mark(take, .archived, feature: feature, source: takeSource, turns: turns)) != nil {
                archivedAudioID = take
            }
            let savedToHistory = keep(speech: text, request: request, audioID: archivedAudioID, metrics: entryMetrics)
            if let take {
                if savedToHistory && archivedAudioID == take {
                    forget(take)
                } else {
                    discard(take)
                }
                self.take = nil
                self.spooler = nil
                self.pendingTailRecording = nil
            }
            if feature == .rewrite {
                turns.append(CoreTurn(instruction: text, source: request.text.isEmpty ? nil : request.text, title: answer.title, answer: answer.text))
                source = ""
            }
            state = .done
        } catch {
            finish(problem: Self.problem(core: error))
        }
    }

    /// Ends in problem, unless the session was cancelled meanwhile.
    private func finish(problem: SessionProblem) {
        guard !Task.isCancelled else { return }
        env.diagnostics.record(.session, "session.failed", fields: ["problem": String(describing: problem)])
        keepTake(.failed, problem: problem)
        state = .failed(problem)
    }

    /// Records a delivered answer in the history. Returns true when saved to disk.
    @discardableResult
    private func keep(speech text: String, request: ProcessRequest, audioID: UUID? = nil, metrics: HistoryPerformanceMetrics? = nil) -> Bool {
        let durationSeconds = latestRecordingSeconds ?? max(0, Date().timeIntervalSince(started))
        let entry = HistoryEntry(feature: feature, speech: text, source: feature == .transcribe ? "" : (request.typed == true || feature == .rewrite ? request.text : ""),
                                 result: result, title: title, warning: warning, seconds: durationSeconds, audioID: audioID,
                                 noiseFloorDB: latestNoiseFloorDB, speechLevelDB: latestSpeechLevelDB, metrics: metrics)
        do {
            try env.history.add(entry)
            onHistoryChange?()
            return true
        } catch {
            // The answer is on screen, so it counts as delivered: a retry
            // would type it twice. Only the history entry is lost.
            return false
        }
    }

    /// The core's request for a feature's step.
    public nonisolated static func request(feature: Feature, speech: String, source: String, turns: [CoreTurn],
                                    settings: AppSettings, keys: KeyStore) -> ProcessRequest {
        let provider = settings.languageModel.provider(keys: keys)
        var request = ProcessRequest(task: feature.rawValue, text: speech, mainLanguage: settings.mainLanguage(),
                                     otherLanguages: settings.general.otherLanguages, feature: CoreFeature(cleanup: true),
                                     notes: settings.activeNotes, terms: settings.activeTerms, provider: provider)
        let typed = source.trimmingCharacters(in: .whitespacesAndNewlines)
        switch feature {
        case .transcribe:
            let f = settings.transcribe
            let override = settings.developer.transcribeSystemPromptOverride.trimmingCharacters(in: .whitespacesAndNewlines)
            request.feature = CoreFeature(
                cleanup: f.cleanup,
                structure: f.structure,
                prompt: f.prompt,
                systemOverride: override.isEmpty ? nil : override,
                omitTrailingPeriod: f.omitTrailingPeriod,
                chineseSpacing: f.chineseSpacing.rawValue
            )
            request.snippets = settings.snippets
        case .translate:
            let f = settings.translate
            let override = settings.developer.translateSystemPromptOverride.trimmingCharacters(in: .whitespacesAndNewlines)
            request.feature = CoreFeature(cleanup: f.cleanup, prompt: f.prompt, systemOverride: override.isEmpty ? nil : override)
            request.targetLanguage = f.targetLanguage
            if speech.isEmpty {
                (request.text, request.typed) = (typed, true)
            }
        case .rewrite:
            let f = settings.rewrite
            request.feature = CoreFeature(cleanup: f.cleanup, prompt: f.prompt)
            (request.instruction, request.text) = (speech, typed)
            request.previous = turns.isEmpty ? nil : turns
        }
        return request
    }

    nonisolated static func problem(speech error: Error) -> SessionProblem {
        switch error {
        case SpeechError.notAuthorized: return .speechNotAuthorized
        case SpeechError.noSpeech: return .noSpeech
        case SpeechError.notOffline(let locale): return .notOffline(locale)
        case SpeechError.unavailable(let locale): return .speech(locale)
        case let e as CoreError where e.code == CoreError.config: return .speechConfig(e.message)
        case let e as CoreError: return .speech(e.message)
        default: return .speech(error.localizedDescription)
        }
    }

    nonisolated static func problem(core error: Error) -> SessionProblem {
        guard let e = error as? CoreError else {
            return .other(error.localizedDescription)
        }
        switch e.code {
        case CoreError.config: return e.field.map(SessionProblem.missing) ?? .config(e.message)
        case CoreError.untranslated: return .notTranslated
        case CoreError.truncated: return .truncated
        case CoreError.empty: return .emptyAnswer
        case CoreError.noText: return .noSpeech
        case CoreError.languageModel: return .languageModel(e.message)
        default: return .other(e.message)
        }
    }
}
