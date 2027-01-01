import Combine
import Foundation
import KotoSessionKit
import VoxtBridge
#if os(iOS) && canImport(CallKit)
import CallKit
#endif
#if os(iOS)
import AVFoundation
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
    /// APP-04: another app holds the microphone (a call, a recording app); the system refused to share it.
    case microphoneInUse
    /// AU2: the microphone did not start (a format or engine error); a tap tries again. The system's error goes to diagnostics only.
    case microphoneUnavailable
    /// AU2: the microphone can only open again with Voxt on screen (a keyboard retry failed in the background).
    case microphoneNeedsApp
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
    /// The local models cannot load, and what to do about it (the raw reason is in the trace).
    case localModels(PackageProblem)
    /// A local model could not be prepared: its name and the storage (bytes) it lacks.
    case noStorage(String, Int64)
    /// H4: a warning beside a local result: why it is not the full clean-up.
    case cleanupSkipped(CleanupSkip)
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
    public var flushInterval: Duration = .milliseconds(500)
    /// Streams audio to the ASR engine while speaking when the engine supports live streaming.
    public var enableLiveStreaming: Bool = true
    /// How often live PCM chunks are forwarded to the active streaming ASR session.
    public var streamInterval: Duration = .milliseconds(200)
    /// Silence pause before launching a speculative background cleanup on the current partial transcript.
    public var headStartPauseDuration: Duration = .milliseconds(350)
    /// Privacy-tiered diagnostics logger (no-op when disabled).
    public var diagnostics: DiagnosticsLog = .shared
    /// Performance run source label (`"app"` or `"keyboard_host"`).
    public var telemetrySource: String = "app"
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
    /// When true (Main App sessions), enables live speaker diarization (e.g. Soniox
    /// `enable_speaker_diarization`) and post-recording MOSS-TD chunked refinement.
    public var enableSpeakerDiarization: Bool = false
    /// Acoustic capture profile passed to `AudioRecorder.start(profile:...)`.
    /// Keyboard keeps `.closeFieldDictation`; Main App uses `.ambientMeeting`
    /// for built-in mic tabletop meetings while headsets automatically promote
    /// to `"no_vpio_close"` in DSP cleanup.
    public var captureProfile: AudioCaptureProfile = .closeFieldDictation
    /// When true (Main App sessions), resolves `settings.resolvedSpeechForLongSession()`
    /// so users can optionally route long recordings to a dedicated speech provider.
    public var useLongSessionSpeechOverride: Bool = false
    /// Observes `AVAudioSession.interruptionNotification` `.ended` events so interruption-paused
    /// sessions resume cleanly once Siri or another transient system audio owner lets go.
    public var observeInterruptionEnded: ((@escaping @Sendable (_ shouldResume: Bool) -> Void) -> (() -> Void))? = SessionEnvironment.defaultObserveInterruptionEnded
    /// Brief settle delay before re-activating `AVAudioSession` after `.ended`.
    public var interruptionResumeSettleDelay: Duration = .milliseconds(180)
    /// Bounded recovery probes used ONLY inside the short startup window after an `AudioRecordingIntent`
    /// launch, because Siri dismissal sometimes omits `.ended` or `.shouldResume`.
    public var audioIntentStartupProbeDelays: [Duration] = [.milliseconds(450), .milliseconds(1200), .milliseconds(2400)]

    public static var defaultObserveInterruptionEnded: ((@escaping @Sendable (_ shouldResume: Bool) -> Void) -> (() -> Void))? {
        #if os(iOS)
        return { callback in
            let center = NotificationCenter.default
            let session = AVAudioSession.sharedInstance()
            let token = center.addObserver(forName: AVAudioSession.interruptionNotification, object: session, queue: nil) { note in
                guard let raw = note.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt,
                      let type = AVAudioSession.InterruptionType(rawValue: raw),
                      type == .ended else {
                    return
                }
                let optionsRaw = note.userInfo?[AVAudioSessionInterruptionOptionKey] as? UInt ?? 0
                let shouldResume = AVAudioSession.InterruptionOptions(rawValue: optionsRaw).contains(.shouldResume)
                callback(shouldResume)
            }
            let lock = NSLock()
            nonisolated(unsafe) var storedToken: NSObjectProtocol? = token
            return {
                lock.lock()
                let current = storedToken
                storedToken = nil
                lock.unlock()
                if let current {
                    center.removeObserver(current)
                }
            }
        }
        #else
        return nil
        #endif
    }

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
    public static func speechEngine(
        core: CoreService,
        scratch: URL,
        isBackground: @escaping @Sendable () -> Bool = { VoxtProcessLifecycle.shared.isBackground },
        availableMemoryMB: @escaping @Sendable () -> Double? = { Qwen3ASRANEMemory.availableMemoryMB() }
    ) -> @Sendable (AppSettings, KeyStore) -> SpeechEngine {
        { settings, keys in
            func makeANEEngine() -> SpeechEngine {
                let bg = isBackground()
                let avail = availableMemoryMB()
                DiagnosticsLog.shared.record(.asr, "asr.ane.engine_selected", fields: [
                    "bg": bg ? "true" : "false",
                    "availMB": avail.map { String(format: "%.0f", $0) } ?? "nil",
                ])
                Self.attachANEChunkCleaner(core: core)
                return Qwen3ASRANESpeechEngine.shared
            }

            switch settings.speech.engine {
            case .onDevice:
                switch settings.speech.effectiveLocalModel {
                case .appleSpeech:
                    return AppleSpeechEngine(requireOffline: settings.speech.requireOffline, scratch: scratch)
                case .qwen3ASR17BANE:
                    return makeANEEngine()
                }
            case .localANE:
                return makeANEEngine()
            case .local:
                if settings.speech.uses17B || settings.speech.engine == .local { Self.attachANEChunkCleaner(core: core) }
                return LocalEngines.speech(settings.effectiveLocalSpeech)
            case .remote:
                let canonicalPreset = SavedProviderProfile.canonicalPreset(for: settings.speech.preset)
                let transport = settings.savedSpeechTransport(forSlotID: settings.speech.preset).wireValue
                return RemoteSpeechEngine(core: core, preset: canonicalPreset, endpoint: settings.speech.endpoint,
                                          model: settings.speech.model, key: keys.key(KeyAccount.speech(settings.speech.preset)),
                                          appID: settings.speech.appID, speechTransport: transport, scratch: scratch)
            }
        }
    }

    internal static func makeANEChunkCleaner(
        core: CoreService,
        profileProvider: (@Sendable () -> String)? = nil
    ) -> Qwen3ASRANEStreamingSession.ChunkCleaner {
        { samples in
            guard !samples.isEmpty else { return (samples, nil) }
            let pcmBase64 = await Task.detached(priority: .userInitiated) {
                WAV.encodePCM16(samples[...]).base64EncodedString()
            }.value
            let profile = profileProvider?()
            do {
                let res = try await core.cleanAudio(AudioCleanRequest(
                    pcmBase64: pcmBase64,
                    sampleRate: Recording.sampleRate,
                    profile: profile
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

    internal static func attachANEChunkCleaner(core: CoreService, profileProvider: (@Sendable () -> String)? = nil) {
        let cleaner = makeANEChunkCleaner(core: core, profileProvider: profileProvider)
        Qwen3ASRANESpeechEngine.shared.setChunkCleaner(cleaner)
        LocalEngines.setChunkCleaner(cleaner)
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
            switch state {
            case .done, .failed:
                resultFeature = feature
            case .idle:
                resultFeature = nil
            case .starting, .recording, .paused, .recognizing, .composing:
                break
            }
            // M2: a memory warning held back during the take lets go of the models once it ends, on every path.
            TakeLog.shared?.moved(to: state, speech: settings().speech, feature: feature, seconds: latestRecordingSeconds, outcome: local)
            if Self.busy(oldValue) && !isBusy { LocalEngines.takeEnded() }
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
    @Published public private(set) var lastResumeError: String?
    @Published public private(set) var lastResumeProblem: SessionProblem?
    @Published public private(set) var activeInputDevice: String?
    @Published public private(set) var availableInputs: [AudioInputOption] = []
    @Published public private(set) var preferredInputID: String?
    public var resolvePreferredAudioInput: (([AudioInputOption]) -> PreferredAudioInput?)?
    public var onPreferredAudioInputChanged: ((PreferredAudioInput?, [AudioInputOption]) -> Void)?
    private var telemetryStartBatteryPct: Int?
    private var telemetryStartBatteryCharging: Bool = false
    private var telemetryStartResidentMB: Double?
    private var telemetryStartEnergyMJ: Int?
    @Published public private(set) var liveTranscript = ""
    @Published public private(set) var liveSegments: [KotoSpeakerSegment] = []
    @Published public private(set) var liveNotes: [KotoSessionNote] = []
    @Published public private(set) var meetingSummary: KotoMeetingSummary?
    @Published public private(set) var isGeneratingSummary = false
    @Published public private(set) var summaryError = ""
    @Published public private(set) var latestCompletedDurationSeconds: Double = 0
    @Published public private(set) var speech = ""
    @Published public private(set) var result = ""
    @Published public private(set) var title = ""
    @Published public private(set) var warning = ""
    @Published public private(set) var warningField = ""
    /// MEAS-05: the last result's local outcome (source and clean-up times); nil off the local path.
    public private(set) var local: LocalOutcome?
    @Published public private(set) var turns: [CoreTurn] = []
    @Published public var feature: Feature
    /// Which mode produced the current `.done` or `.failed` state, so switching modes stays non-destructive.
    @Published public private(set) var resultFeature: Feature?
    /// The text Translate or Rewrite works on when it is typed or pasted.
    @Published public var source = ""
    private var draftSources: [Feature: String] = [:]

    /// The settings a session starts with (read when it starts its steps).
    public var settings: () -> AppSettings
    /// Optional peer check when two sessions share one microphone.
    public var microphoneBusy: (@MainActor () -> Bool)?
    /// Called on the main actor after a new entry is written to the history store.
    public var onHistoryChange: (() -> Void)?
    /// Called on the main actor right after a standalone summary artifact is saved.
    public var onArtifactCreated: ((HistoryArtifact) -> Void)?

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
    private var tailPersistTask: Task<Void, Never>?
    private var pauseStreamFlushTask: Task<Void, Never>?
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
    private var finalizedByUseRaw = false
    private var started = Date()
    /// Set from a tap on record until the recording runs: the microphone's
    /// prompt and opening the audio take a while.
    private var starting: UUID?
    /// stop() came while starting: the recording stops as soon as it runs.
    private var stopRequested = false
    /// Interruption arrived while starting/resuming with `pauseOnInterruption == true`.
    private var pauseAfterStart = false
    /// The start attempt that currently owns (or is opening) the shared recorder.
    private var recorderOwner: UUID?
    /// Start/resume attempts cancelled before `env.recorder.start(...)` returned.
    private var cancelledStartAttempts: Set<UUID> = []
    /// KotoCore continuity state machine tracking active/paused/interrupted transitions.
    private let continuity = KotoSessionContinuity()
    /// Accumulated 16 kHz mono Float32 samples across pause/resume boundaries.
    private var pausedSegments: [Float] = []
    /// Accumulated active recording seconds prior to the current active segment.
    private var pausedDuration: TimeInterval = 0
    /// Live transcript text accumulated from earlier segments prior to pause/resume.
    private var pausedLiveTranscriptPrefix = ""
    /// Settled diarized segments accumulated prior to the current pause/resume epoch.
    private var pausedDiarizedSegments: [KotoSpeakerSegment] = []
    /// Timeline offset (ms) applied to incoming segments in the current live-stream epoch.
    private var currentSegmentOffsetMs: Int64 = 0
    /// Monotonically increasing epoch counter so segment IDs never collide across pause/resume.
    private var streamSegmentEpoch: Int = 0
    /// Background streaming summary task (runs after `.done` so UI unlocks in <200ms).
    private var summaryStreamTask: Task<Void, Never>?
    /// Dedicated background task protecting an active streaming summary across screen lock.
    private var endSummaryBackgroundTask: (() -> Void)?
    /// Provenance tag for the current diarized segments (`"soniox"`, `"moss-td"`, etc.).
    private var latestDiarizeProvider: String?
    /// History entry ID persisted for the current completed result (updated on on-demand summary).
    private var lastSavedEntryID: UUID?
    /// Active first-class summary artifact ID linked to the current completed result.
    private var activeArtifactID: UUID?
    /// Short window after an `AudioRecordingIntent` launch during which transient Siri handoff
    /// interruptions should auto-resume even if iOS omits `.ended` or `.shouldResume`.
    private var audioIntentStartupDeadline: Date?
    private var interruptionEndedStopper: (() -> Void)?
    private var interruptionResumeTask: Task<Void, Never>?
    private var interruptionRecoveryProbeTask: Task<Void, Never>?
    private var activeResumeTask: Task<Bool, Never>?

    deinit {
        work?.cancel()
        flushing?.cancel()
        tailFlushTask?.cancel()
        tailPersistTask?.cancel()
        pauseStreamFlushTask?.cancel()
        warmupTask?.cancel()
        streamTask?.cancel()
        headStartTask?.cancel()
        summaryStreamTask?.cancel()
        interruptionResumeTask?.cancel()
        interruptionRecoveryProbeTask?.cancel()
        activeResumeTask?.cancel()
        interruptionEndedStopper?()
        endBackgroundTask?()
        endSummaryBackgroundTask?()
    }

    /// Marks the short startup grace window right after Siri / Shortcuts launches recording via
    /// `AudioRecordingIntent`, so Siri's audio dismissal never strands the session in `.paused`.
    public func markAudioIntentStartupWindow(duration: TimeInterval = 8.0) {
        audioIntentStartupDeadline = Date().addingTimeInterval(max(0, duration))
    }

    private var isWithinAudioIntentStartupWindow: Bool {
        guard let deadline = audioIntentStartupDeadline else { return false }
        return Date() < deadline
    }

    private func clearInterruptionRecovery() {
        interruptionResumeTask?.cancel()
        interruptionResumeTask = nil
        interruptionRecoveryProbeTask?.cancel()
        interruptionRecoveryProbeTask = nil
        if let stopper = interruptionEndedStopper {
            interruptionEndedStopper = nil
            stopper()
        }
    }

    private func installInterruptionRecovery() {
        clearInterruptionRecovery()
        let withinStartup = isWithinAudioIntentStartupWindow
        interruptionEndedStopper = env.observeInterruptionEnded? { [weak self] shouldResume in
            Task { @MainActor [weak self] in
                self?.handleInterruptionEnded(shouldResume: shouldResume)
            }
        }
        guard withinStartup, !env.audioIntentStartupProbeDelays.isEmpty else { return }
        let delays = env.audioIntentStartupProbeDelays
        interruptionRecoveryProbeTask = Task { @MainActor [weak self] in
            for delay in delays {
                try? await Task.sleep(for: delay)
                guard !Task.isCancelled, let self else { return }
                guard self.state == .paused, self.pausedByInterruption else { return }
                let resumed = await self.coalescedResume()
                if resumed || self.state == .recording {
                    return
                }
            }
        }
    }

    private func handleInterruptionEnded(shouldResume: Bool) {
        guard state == .paused, pausedByInterruption else { return }
        guard shouldResume || isWithinAudioIntentStartupWindow else { return }
        interruptionRecoveryProbeTask?.cancel()
        interruptionRecoveryProbeTask = nil
        interruptionResumeTask?.cancel()
        let settleDelay = env.interruptionResumeSettleDelay
        interruptionResumeTask = Task { @MainActor [weak self] in
            try? await Task.sleep(for: settleDelay)
            guard !Task.isCancelled, let self else { return }
            guard self.state == .paused, self.pausedByInterruption else { return }
            let first = await self.coalescedResume()
            if !first && self.state == .paused && self.pausedByInterruption && !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(450))
                guard !Task.isCancelled, self.state == .paused, self.pausedByInterruption else { return }
                _ = await self.coalescedResume()
            }
        }
    }

    /// Serializes interruption probes, `.ended` notifications, and explicit callers through
    /// a single coalesced task so concurrent recovery triggers await instead of bailing out.
    @discardableResult
    private func coalescedResume() async -> Bool {
        if let existing = activeResumeTask {
            return await existing.value
        }
        let task = Task { @MainActor [weak self] () -> Bool in
            guard let self else { return false }
            defer { self.activeResumeTask = nil }
            return await self.performResume()
        }
        activeResumeTask = task
        return await task.value
    }

    public var currentEntryID: UUID? { lastSavedEntryID }
    public var currentArtifactID: UUID? { activeArtifactID }

    private func effectiveSettingsSnapshot() -> AppSettings {
        var snapshot = settings()
        if env.useLongSessionSpeechOverride {
            if let longSpeech = snapshot.resolvedSpeechForLongSession() {
                snapshot.speech = longSpeech
            } else if snapshot.speechLongOverride != nil {
                var empty = AppSettings.Speech()
                empty.engine = .remote
                empty.preset = ""
                empty.endpoint = ""
                empty.model = ""
                snapshot.speech = empty
            }
        }
        return snapshot
    }

    private func currentRecordingElapsedMs() -> Int64 {
        let activeSec: TimeInterval
        if state == .recording {
            activeSec = pausedDuration + max(0, Date().timeIntervalSince(started))
        } else {
            activeSec = pausedDuration
        }
        return Int64(max(0, activeSec * 1000.0).rounded())
    }

    /// Drops a 1-tap timestamped bookmark during an active or paused recording to anchor the summary.
    public func addSessionBookmark() {
        guard state == .recording || state == .paused else { return }
        let note = KotoSessionNote(
            timestampMs: currentRecordingElapsedMs(),
            kind: .bookmark,
            text: "",
            anchorSegmentID: liveSegments.last?.id
        )
        liveNotes.append(note)
    }

    /// Captures a timestamped typed note during an active or paused recording (injected as high-priority summary anchor).
    public func addSessionNote(_ text: String) {
        guard state == .recording || state == .paused else { return }
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        let note = KotoSessionNote(
            timestampMs: currentRecordingElapsedMs(),
            kind: .note,
            text: trimmed,
            anchorSegmentID: liveSegments.last?.id
        )
        liveNotes.append(note)
    }

    public func applySentReceipt(_ receipt: KotoMCPSentReceipt) {
        var updated = meetingSummary ?? KotoMeetingSummary()
        updated.upsertReceipt(receipt)
        meetingSummary = updated
    }

    public var continuityPhase: KotoSessionContinuity.Phase {
        continuity.phase
    }

    public init(environment: SessionEnvironment, feature: Feature = .transcribe, settings: @escaping () -> AppSettings) {
        env = environment
        self.feature = feature
        self.settings = settings
        self.availableInputs = environment.recorder.availableAudioInputs
        self.preferredInputID = environment.recorder.preferredInputUID
        environment.recorder.setInputRouteChangeHandler { [weak self] deviceName, inputs in
            Task { @MainActor [weak self] in
                guard let self else { return }
                if self.availableInputs != inputs {
                    self.availableInputs = inputs
                }
                if self.state == .recording || self.state == .starting {
                    if self.activeInputDevice != deviceName {
                        self.activeInputDevice = deviceName
                    }
                    return
                }
                // Strategy A: reconcile per-external-device preference when idle so leaving
                // Tesla for AirPods automatically returns to Automatic (nil), and returning
                // to Tesla automatically re-applies the saved iPhone Microphone override.
                if let resolver = self.resolvePreferredAudioInput {
                    let desired = resolver(inputs)?.uid
                    if desired != self.preferredInputID {
                        self.preferredInputID = desired
                        _ = try? await self.env.recorder.switchInput(to: desired)
                    }
                }
            }
        }
    }

    public func refreshAudioInputs() {
        let inputs = env.recorder.availableAudioInputs
        if availableInputs != inputs {
            availableInputs = inputs
        }
        let pref = env.recorder.preferredInputUID
        if preferredInputID != pref {
            preferredInputID = pref
        }
    }

    /// Switches the active microphone input (`nil` = Automatic), including mid-recording,
    /// without dropping captured audio. Errors leave the active recording uninterrupted.
    public func selectAudioInput(_ uid: String?) async {
        let normalized = (uid?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty == false)
            ? uid?.trimmingCharacters(in: .whitespacesAndNewlines)
            : nil
        do {
            let switchedName = try await env.recorder.switchInput(to: normalized)
            preferredInputID = normalized
            availableInputs = env.recorder.availableAudioInputs
            if state == .recording || state == .starting {
                activeInputDevice = switchedName
            }
            let pref: PreferredAudioInput? = normalized.map { targetUID in
                let matched = availableInputs.first(where: { $0.id == targetUID })
                return PreferredAudioInput(
                    uid: targetUID,
                    name: matched?.name ?? switchedName,
                    isBuiltIn: matched?.isBuiltIn ?? (targetUID == "__builtin__")
                )
            }
            onPreferredAudioInputChanged?(pref, availableInputs)
            env.diagnostics.record(.session, "session.input.switched", fields: [
                "uid": normalized ?? "auto",
                "name": switchedName ?? "none",
                "recording": state == .recording ? "true" : "false",
            ])
        } catch {
            env.diagnostics.record(.session, "session.input.switch_failed", fields: [
                "uid": normalized ?? "auto",
                "err": error.localizedDescription,
            ])
            refreshAudioInputs()
        }
    }

    public var isBusy: Bool { Self.busy(state) }

    private static func busy(_ state: SessionState) -> Bool {
        switch state {
        case .starting, .recording, .paused, .recognizing, .composing: return true
        default: return false
        }
    }

    public var isUsingMicrophone: Bool {
        state == .starting || state == .recording || recorderOwner != nil
    }

    /// Take ID currently owned by an in-flight session (`.recording`, `.paused`, `.recognizing`,
    /// or `.composing`), excluded from stale `.recording` recovery until finalized or discarded.
    public var activeTakeID: UUID? {
        take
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
        reset(keepTurns: feature == .rewrite, clearStartupWindow: false)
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
            try await env.recorder.start(lease: attempt, profile: env.captureProfile, onLevel: { [weak self] value in
                Task { @MainActor in
                    guard let self, self.state == .starting || self.state == .recording else { return }
                    self.level = value
                }
            }, onInterrupted: { [weak self] in
                Task { @MainActor in
                    guard let self, self.state == .starting || self.state == .recording else { return }
                    if self.env.pauseOnInterruption {
                        if self.state == .recording {
                            self.pause(byInterruption: true)
                        } else if self.state == .starting {
                            self.pauseAfterStart = true
                        }
                    } else {
                        self.stop()
                    }
                }
            })
            guard starting == attempt else {
                // Release ONLY the lease owned by this cancelled/stale attempt, never a peer's.
                let wasOwner = (recorderOwner == attempt) || (cancelledStartAttempts.remove(attempt) != nil)
                if recorderOwner == attempt {
                    recorderOwner = nil
                }
                if wasOwner && state != .recording && microphoneBusy?() != true {
                    env.recorder.cancel(lease: attempt)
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
            tailPersistTask?.cancel()
            tailPersistTask = nil
            pauseStreamFlushTask?.cancel()
            pauseStreamFlushTask = nil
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
            let bat = TelemetryAnalytics.currentBatterySample()
            telemetryStartBatteryPct = bat.percent
            telemetryStartBatteryCharging = bat.charging
            telemetryStartResidentMB = TelemetryAnalytics.currentResidentMB()
            telemetryStartEnergyMJ = TelemetryAnalytics.currentEnergyMJ()
            let startSnapshot = effectiveSettingsSnapshot()
            env.diagnostics.record(.session, "session.start", fields: [
                "feature": feature.rawValue,
                "speechEngine": startSnapshot.speech.engine.rawValue,
                "captureProfile": env.captureProfile.rawValue,
            ])
            if stopRequested {
                stopRequested = false
                pauseAfterStart = false
                stop()
                return
            }
            if pauseAfterStart {
                pauseAfterStart = false
                pause(byInterruption: true)
                return
            }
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
            startWarmupAndLiveStream(settings: startSnapshot)
        } catch {
            if recorderOwner == attempt {
                recorderOwner = nil
            }
            _ = cancelledStartAttempts.remove(attempt)
            guard starting == attempt else { return }
            switch error as? RecorderError {
            case .microphoneDenied:
                state = .failed(.microphoneDenied)
            case .busy:
                state = .failed(.microphoneBusy)
            default:
                state = .failed(Self.microphoneTaken(error) ? .microphoneInUse : .microphoneUnavailable)
            }
        }
    }

    /// APP-04: the audio session refused because another app has the microphone: insufficient priority ('!pri',
    /// 561017449) or cannot interrupt others ('!int', 560557684). H3: or any failure, or a loss with no error, while a
    /// phone or VoIP call is in progress: the system then often reports a generic engine error instead.
    nonisolated static func microphoneTaken(_ error: Error?, inCall: Bool = callInProgress()) -> Bool {
        guard let e = error.map({ $0 as NSError }) else { return inCall }
        return inCall || e.domain == NSOSStatusErrorDomain && [561_017_449, 560_557_684].contains(e.code)
    }

    nonisolated static func callInProgress() -> Bool {
        #if os(iOS) && canImport(CallKit)
        CXCallObserver().calls.contains { !$0.hasEnded }
        #else
        false
        #endif
    }

    /// Pauses an active recording without discarding audio, preserving captured samples
    /// and accumulated elapsed duration so the user can resume or finish cleanly.
    public func pause(byInterruption: Bool = false) {
        guard state == .recording else { return }
        clearInterruptionRecovery()
        if !byInterruption {
            audioIntentStartupDeadline = nil
        }
        pauseAfterStart = false
        lastResumeError = nil
        lastResumeProblem = nil
        recorderOwner = nil
        flushing?.cancel()
        flushing = nil
        streamTask?.cancel()
        streamTask = nil
        headStartTask?.cancel()
        headStartTask = nil
        speculative?.cancelAll()
        speculative = nil
        pauseStreamFlushTask?.cancel()
        pauseStreamFlushTask = nil
        let activeStream = liveStream
        let streamWasBroken = liveStreamFailed
        let sentBeforePause = streamSent
        let pauseOffsetMs = currentSegmentOffsetMs
        let pauseEpoch = streamSegmentEpoch
        liveStream = nil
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
        if !liveSegments.isEmpty {
            let settled = liveSegments.map { s -> KotoSpeakerSegment in
                var copy = s
                copy.isFinal = true
                return copy
            }
            pausedDiarizedSegments = KotoAdaptiveTimeline.coalesce(settled)
            liveSegments = pausedDiarizedSegments
        }
        currentSegmentOffsetMs = Int64(max(0, pausedDuration * 1000.0).rounded())
        streamSegmentEpoch += 1
        let expectedEpochAfterPause = streamSegmentEpoch
        elapsedRecordedSeconds = pausedDuration
        pausedByInterruption = byInterruption
        level = 0
        startedAt = nil
        if let activeStream {
            if streamWasBroken {
                Task { await activeStream.cancel() }
            } else {
                let tailSamples: [Float] = sentBeforePause < seg.samples.count
                    ? Array(seg.samples[sentBeforePause...])
                    : []
                let priorPrefix = pausedLiveTranscriptPrefix
                let priorDiarized = pausedDiarizedSegments
                pauseStreamFlushTask = Task { @MainActor [weak self] in
                    let finishedText: String? = await withTaskGroup(of: String?.self) { group in
                        group.addTask {
                            do {
                                if !tailSamples.isEmpty {
                                    try await activeStream.append(tailSamples[...])
                                }
                                let text = try await activeStream.finish().trimmingCharacters(in: .whitespacesAndNewlines)
                                return text.isEmpty ? nil : text
                            } catch {
                                await activeStream.cancel()
                                return nil
                            }
                        }
                        group.addTask {
                            try? await Task.sleep(for: .seconds(1))
                            return nil
                        }
                        let first = await group.next() ?? nil
                        group.cancelAll()
                        if first == nil {
                            await activeStream.cancel()
                        }
                        return first
                    }
                    guard !Task.isCancelled,
                          let self,
                          self.state == .paused,
                          self.streamSegmentEpoch == expectedEpochAfterPause else {
                        return
                    }
                    if let finishedText, !finishedText.isEmpty {
                        if priorPrefix.isEmpty {
                            self.pausedLiveTranscriptPrefix = finishedText
                        } else if finishedText.count > priorPrefix.count && finishedText.hasPrefix(priorPrefix) {
                            self.pausedLiveTranscriptPrefix = finishedText
                        } else if !priorPrefix.hasSuffix(finishedText) {
                            self.pausedLiveTranscriptPrefix = priorPrefix + " " + finishedText
                        }
                        self.liveTranscript = self.pausedLiveTranscriptPrefix
                    }
                    let flushedSegs = Self.offsetSegments(
                        activeStream.latestSegments,
                        offsetMs: pauseOffsetMs,
                        epoch: pauseEpoch,
                        markFinal: true
                    )
                    if !flushedSegs.isEmpty {
                        let merged = KotoAdaptiveTimeline.coalesce(priorDiarized + flushedSegs)
                        self.pausedDiarizedSegments = merged
                        self.liveSegments = merged
                    }
                }
            }
        }
        if byInterruption {
            continuity.handleInterruptionBegan(reason: "audio_interruption")
            installInterruptionRecovery()
        }
        env.diagnostics.record(.session, "session.pause", fields: [
            "feature": feature.rawValue,
            "byInterruption": byInterruption ? "true" : "false",
            "elapsedSec": String(format: "%.1f", pausedDuration),
        ])
        state = .paused
    }

    /// Resumes a paused recording by opening a fresh microphone segment and continuing
    /// the elapsed timer, disk spooling, and live preview seamlessly. Returns `true` on success.
    @discardableResult
    public func resume() async -> Bool {
        await coalescedResume()
    }

    private func performResume() async -> Bool {
        guard state == .paused, starting == nil else { return false }
        if microphoneBusy?() == true {
            lastResumeProblem = .microphoneBusy
            lastResumeError = "microphone_busy"
            env.diagnostics.record(.session, "session.resume.error", fields: ["err": "microphone_busy"])
            return false
        }
        pauseStreamFlushTask?.cancel()
        pauseStreamFlushTask = nil
        pauseAfterStart = false
        let attempt = UUID()
        starting = attempt
        defer {
            if starting == attempt {
                starting = nil
            }
        }
        recorderOwner = attempt
        do {
            try await env.recorder.start(lease: attempt, profile: env.captureProfile, onLevel: { [weak self] value in
                Task { @MainActor in
                    guard let self, self.state == .recording else { return }
                    self.level = value
                }
            }, onInterrupted: { [weak self] in
                Task { @MainActor in
                    guard let self else { return }
                    if self.state == .recording {
                        if self.env.pauseOnInterruption {
                            self.pause(byInterruption: true)
                        } else {
                            self.stop()
                        }
                    } else if self.state == .paused && self.starting == attempt {
                        if self.env.pauseOnInterruption {
                            self.pauseAfterStart = true
                        } else {
                            self.stop()
                        }
                    }
                }
            })
            guard starting == attempt, state == .paused else {
                let wasOwner = (recorderOwner == attempt) || (cancelledStartAttempts.remove(attempt) != nil)
                if recorderOwner == attempt {
                    recorderOwner = nil
                }
                if wasOwner && state != .recording && microphoneBusy?() != true {
                    env.recorder.cancel(lease: attempt)
                }
                return false
            }
            let wasInterrupted = pausedByInterruption
            pausedByInterruption = false
            lastResumeError = nil
            lastResumeProblem = nil
            clearInterruptionRecovery()
            let now = Date()
            started = now
            startedAt = now.addingTimeInterval(-pausedDuration)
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
            if stopRequested {
                stopRequested = false
                pauseAfterStart = false
                stop()
                return false
            }
            if pauseAfterStart {
                pauseAfterStart = false
                pause(byInterruption: true)
                return false
            }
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
            let resumeSnapshot = effectiveSettingsSnapshot()
            startWarmupAndLiveStream(settings: resumeSnapshot)
            if !pausedLiveTranscriptPrefix.isEmpty && liveTranscript.isEmpty {
                liveTranscript = pausedLiveTranscriptPrefix
            }
            if !pausedDiarizedSegments.isEmpty && liveSegments.isEmpty {
                liveSegments = pausedDiarizedSegments
            }
            return true
        } catch {
            if recorderOwner == attempt {
                recorderOwner = nil
            }
            _ = cancelledStartAttempts.remove(attempt)
            let problem: SessionProblem
            switch error as? RecorderError {
            case .microphoneDenied:
                problem = .microphoneDenied
            case .busy:
                problem = .microphoneBusy
            default:
                problem = .other(error.localizedDescription)
            }
            lastResumeProblem = problem
            lastResumeError = error.localizedDescription
            env.diagnostics.record(.session, "session.resume.error", fields: [
                "err": error.localizedDescription,
            ])
            return false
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
        let preservedPausedSegments = pausedDiarizedSegments
        let preservedPausedPrefix = pausedLiveTranscriptPrefix
        let finalLegOffsetMs = currentSegmentOffsetMs
        let finalLegEpoch = streamSegmentEpoch
        let pendingOwner = recorderOwner
        if wasPaused && starting != nil {
            starting = nil
        }
        recorderOwner = nil
        if wasPaused, let pendingOwner {
            cancelledStartAttempts.insert(pendingOwner)
            env.recorder.markLeaseCancelled(pendingOwner)
        }
        pauseAfterStart = false
        lastResumeError = nil
        lastResumeProblem = nil
        pauseStreamFlushTask?.cancel()
        pauseStreamFlushTask = nil
        let currentLegRecording: Recording
        let recording: Recording
        if wasPaused {
            currentLegRecording = Recording(samples: [])
            recording = Recording(samples: pausedSegments)
        } else {
            let currentSeg = env.recorder.stop()
            currentLegRecording = currentSeg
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
        pausedDiarizedSegments = []
        currentSegmentOffsetMs = 0
        streamSegmentEpoch = 0
        elapsedRecordedSeconds = recording.duration
        pausedByInterruption = false
        audioIntentStartupDeadline = nil
        clearInterruptionRecovery()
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
        if wasPaused {
            if let streamToDrop = activeLiveStream {
                Task { await streamToDrop.cancel() }
            }
            activeLiveStream = nil
        } else if hadPriorPausedSegments && preservedPausedSegments.isEmpty && preservedPausedPrefix.isEmpty {
            // Prior paused audio had no streamed transcript; transcribe complete merged audio in batch.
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
        finalizedByUseRaw = false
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
            elapsedRecordedSeconds = 0
            state = .failed(.noSpeech)
            return
        }
        let snapshot = effectiveSettingsSnapshot()
        latestRecordingSeconds = recording.duration
        latestCompletedDurationSeconds = recording.duration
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
        // Persist 100% of spoken audio to disk FIRST before any ASR/ANE/LLM work starts,
        // so even an instant OOM kill inside speech recognition never loses a word.
        let tailPersistJob = Task.detached(priority: .userInitiated) {
            activeSpooler?.flushTail(from: samplesForStopWork)
            guard !Task.isCancelled else { return }
            if let activeTake, activeTakeWritten, (activeSpooler?.written ?? 0) > 0 {
                try? takes?.mark(activeTake, .recording, feature: featureSnapshot, source: sourceSnapshot, turns: turnsSnapshot)
            }
        }
        tailPersistTask = tailPersistJob
        let flushJob = Task.detached(priority: .userInitiated) { () -> (noiseFloorDB: Double?, speechLevelDB: Double?) in
            await tailPersistJob.value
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
        // Stop-time HeadStart: overlap ASR finalization with speculative LLM cleanup when we already have a partial,
        // unless KotoCore's adaptive policy disabled pre-polish for long (>60s) or multi-speaker sessions.
        let detectedSpeakers = KotoAdaptiveTimeline.distinctSpeakerIDs(in: liveSegments).count
        if let activeSpeculative,
           feature == .transcribe,
           snapshot.transcribe.cleanup,
           !stopPartial.isEmpty,
           stopPartial.count <= 260,
           !KotoAdaptiveTimeline.shouldDisableLivePrePolish(elapsedSeconds: recording.duration, speakerCount: detectedSpeakers) {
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
        } else {
            activeSpeculative?.cancelAll()
        }
        recognize(
            recording,
            liveStream: streamBroken ? nil : activeLiveStream,
            streamAudio: hadPriorPausedSegments ? currentLegRecording : nil,
            streamSent: sentCount,
            pausedPrefixText: preservedPausedPrefix,
            pausedDiarizedSegments: preservedPausedSegments,
            finalLegOffsetMs: finalLegOffsetMs,
            finalLegEpoch: finalLegEpoch,
            wasPausedAtStop: wasPaused,
            speculative: activeSpeculative,
            settingsSnapshot: snapshot,
            stopWork: flushJob,
            tailPersist: tailPersistJob
        )
    }

    private func recognize(
        _ recording: Recording,
        liveStream: (any StreamingSpeechSession)? = nil,
        streamAudio: Recording? = nil,
        streamSent: Int = 0,
        pausedPrefixText: String = "",
        pausedDiarizedSegments: [KotoSpeakerSegment] = [],
        finalLegOffsetMs: Int64 = 0,
        finalLegEpoch: Int = 0,
        wasPausedAtStop: Bool = false,
        speculative: SpeculativeCleaner? = nil,
        settingsSnapshot: AppSettings? = nil,
        stopWork: Task<(noiseFloorDB: Double?, speechLevelDB: Double?), Never>? = nil,
        tailPersist: Task<Void, Never>? = nil
    ) {
        let snapshot = settingsSnapshot ?? effectiveSettingsSnapshot()
        state = .recognizing
        // Release the recording buffer as soon as speech recognition finishes
        // instead of holding multi-MB audio across the language-model call.
        final class Box: @unchecked Sendable {
            var recording: Recording?
            var legRecording: Recording?
            init(_ recording: Recording, leg: Recording?) {
                self.recording = recording
                self.legRecording = leg
            }
        }
        let box = Box(recording, leg: streamAudio)
        work = Task { [weak self] in
            await tailPersist?.value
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
                let legAudio = box.legRecording ?? audio
                box.recording = nil
                box.legRecording = nil
                if let liveStream {
                    let (streamed, streamErr) = await self.finishLiveStream(liveStream, audio: legAudio, sent: streamSent)
                    if let streamed {
                        if pausedPrefixText.isEmpty {
                            text = streamed
                        } else {
                            text = pausedPrefixText + "\n" + streamed
                        }
                        usedPath = "stream"
                        let legSegs = Self.offsetSegments(
                            liveStream.latestSegments,
                            offsetMs: finalLegOffsetMs,
                            epoch: finalLegEpoch,
                            markFinal: true
                        )
                        let mergedSegs = KotoAdaptiveTimeline.coalesce(pausedDiarizedSegments + legSegs)
                        if !mergedSegs.isEmpty {
                            self.liveSegments = mergedSegs
                            self.latestDiarizeProvider = snapshot.speech.preset.isEmpty ? "soniox" : snapshot.speech.preset
                        }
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
                } else if wasPausedAtStop && (!pausedDiarizedSegments.isEmpty || !pausedPrefixText.isEmpty) {
                    // User stopped directly from `.paused`: preserve streamed transcript & diarization without re-running ASR.
                    let joinedFromSegs = KotoAdaptiveTimeline.plainTranscript(pausedDiarizedSegments, includeSpeakers: false)
                    text = !pausedPrefixText.isEmpty ? pausedPrefixText : joinedFromSegs
                    usedPath = "stream_paused"
                    if !pausedDiarizedSegments.isEmpty {
                        self.liveSegments = KotoAdaptiveTimeline.coalesce(pausedDiarizedSegments)
                    }
                } else if self.env.enableSpeakerDiarization,
                          self.feature == .transcribe,
                          Self.isMOSSDiarizeConfig(snapshot.speech),
                          audio.duration >= 5.0,
                          let diarized = await self.diarizeWithMOSS(recording: audio, settings: snapshot) {
                    text = diarized.text
                    usedPath = "diarize"
                    if !diarized.segments.isEmpty {
                        self.liveSegments = diarized.segments
                        self.latestDiarizeProvider = "moss-td"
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
                self.tailPersistTask = nil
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
        clearInterruptionRecovery()
        audioIntentStartupDeadline = nil
        finalizedByUseRaw = false
        let pendingOwner = recorderOwner
        starting = nil
        stopRequested = false
        pauseAfterStart = false
        lastResumeError = nil
        lastResumeProblem = nil
        flushing?.cancel()
        flushing = nil
        tailFlushTask?.cancel()
        tailFlushTask = nil
        tailPersistTask?.cancel()
        tailPersistTask = nil
        pauseStreamFlushTask?.cancel()
        pauseStreamFlushTask = nil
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
        finalizedByUseRaw = false
        liveTranscript = ""
        if let active = liveStream {
            liveStream = nil
            Task { await active.cancel() }
        }
        liveStreamFailed = false
        streamSent = 0
        if state == .starting {
            recorderOwner = nil
            if let pendingOwner {
                cancelledStartAttempts.insert(pendingOwner)
                env.recorder.markLeaseCancelled(pendingOwner)
            }
        } else if state == .recording {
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
            } else if let pendingOwner {
                env.recorder.cancel(lease: pendingOwner)
            } else {
                env.recorder.cancel()
            }
        } else if state == .paused {
            recorderOwner = nil
            if let pendingOwner {
                cancelledStartAttempts.insert(pendingOwner)
                env.recorder.markLeaseCancelled(pendingOwner)
            }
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

    /// Switches between Transcribe, Translate, and Rewrite without discarding an existing result or draft.
    public func switchFeature(to next: Feature) {
        guard !isBusy, next != feature else { return }
        draftSources[feature] = source
        feature = next
        source = draftSources[next] ?? ""
    }

    /// Clears draft text, turns, and any result belonging to the active mode while staying in that mode.
    public func clearCurrentMode() {
        guard !isBusy else { return }
        source = ""
        draftSources[feature] = ""
        if feature == .rewrite {
            turns = []
        }
        if resultFeature == nil || resultFeature == feature {
            clearConversation()
        }
    }

    /// Whether the current `.done` result belongs to the active mode and should be shown on screen.
    public var showsResultForCurrentFeature: Bool {
        state == .done && !result.isEmpty && (resultFeature == nil || resultFeature == feature)
    }

    /// The failure notice belonging to the active mode, if any.
    public var activeFailureForCurrentFeature: SessionProblem? {
        guard case .failed(let problem) = state,
              resultFeature == nil || resultFeature == feature else {
            return nil
        }
        return problem
    }

    /// Whether the active mode currently has a result, error, typed source, or rewrite turns to clear.
    public var hasClearableContentForCurrentFeature: Bool {
        if showsResultForCurrentFeature || activeFailureForCurrentFeature != nil {
            return true
        }
        switch feature {
        case .transcribe:
            return false
        case .translate:
            return !source.isEmpty
        case .rewrite:
            return !source.isEmpty || !turns.isEmpty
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
        if let skip = local?.skip { return .cleanupSkipped(skip) }  // the core's warning is raw ("piece 1 of 1 …")
        if !warningField.isEmpty {
            return .missing(warningField)
        }
        return warning.isEmpty ? nil : .other(warning)
    }

    private func reset(keepTurns: Bool, clearStartupWindow: Bool = true) {
        clearInterruptionRecovery()
        if clearStartupWindow {
            audioIntentStartupDeadline = nil
        }
        stopRequested = false
        pauseAfterStart = false
        lastResumeError = nil
        lastResumeProblem = nil
        pauseStreamFlushTask?.cancel()
        pauseStreamFlushTask = nil
        headStartTask?.cancel()
        headStartTask = nil
        speculative?.cancelAll()
        speculative = nil
        latestPartial = ""
        loggedFirstPartial = false
        finalizedByUseRaw = false
        liveTranscript = ""
        liveSegments = []
        liveNotes = []
        meetingSummary = nil
        isGeneratingSummary = false
        summaryError = ""
        latestDiarizeProvider = nil
        lastSavedEntryID = nil
        activeArtifactID = nil
        pausedSegments = []
        pausedDuration = 0
        pausedLiveTranscriptPrefix = ""
        pausedDiarizedSegments = []
        currentSegmentOffsetMs = 0
        streamSegmentEpoch = 0
        elapsedRecordedSeconds = 0
        latestCompletedDurationSeconds = 0
        pausedByInterruption = false
        latestDspMs = nil
        latestRecordingSeconds = nil
        speech = ""
        result = ""
        title = ""
        warning = ""
        warningField = ""
        local = nil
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
        finalizedByUseRaw = false
        liveTranscript = ""
        liveStream = nil
        liveStreamFailed = false
        streamSent = 0
        let allowLiveStream: Bool = {
            if snapshot.speech.engine == .remote {
                let transport = snapshot.savedSpeechTransport(forSlotID: snapshot.speech.preset)
                if transport == .sse || transport == .batch {
                    return false
                }
                if transport == .automatic && !snapshot.developer.liveStreamingEnabled {
                    return false
                }
                return true
            }
            return snapshot.developer.liveStreamingEnabled
        }()
        guard env.enableLiveStreaming && allowLiveStream,
              let streamingEngine = env.speech(snapshot, env.keys) as? StreamingSpeechEngine else {
            return
        }
        if snapshot.speech.uses17B || snapshot.speech.engine == .local {
            let recorder = env.recorder
            let captureProfile = env.captureProfile
            SessionEnvironment.attachANEChunkCleaner(core: env.core) {
                VoiceSession.resolvedAudioCleanProfile(
                    captureProfile: captureProfile,
                    isVoiceProcessingActive: recorder.isVoiceProcessingActive,
                    inputPortType: recorder.activeInputPortType
                )
            }
        }
        // The local clean-up runs one call to its end: a guess that misses would hold back the final one, and taking turns
        // it would push the recognition out while the user speaks.
        if feature == .transcribe && snapshot.speech.engine != .local && snapshot.transcribe.cleanup && snapshot.developer.speculativeHeadStartEnabled {
            let keys = env.keys
            let llmPreset = snapshot.languageModel.preset
            speculative = SpeculativeCleaner(core: env.core) { rotated in
                try? keys.setKey(rotated, for: KeyAccount.languageModel(llmPreset))
            }
        }
        let lang = speechLanguage(for: snapshot)
        let langHints = Self.speechLanguageHints(for: snapshot)
        let prompt = Self.speechPrompt(for: snapshot, resolvedLanguage: lang)
        let terms = snapshot.activeTerms
        let interval = env.streamInterval
        let diarize = env.enableSpeakerDiarization && feature == .transcribe
        let speechPreset = snapshot.speech.preset
        streamTask = Task { [weak self] in
            guard let self else { return }
            do {
                guard let session = try await streamingEngine.startStreaming(
                    language: lang,
                    languageHints: langHints,
                    terms: terms,
                    prompt: prompt,
                    enableSpeakerDiarization: diarize
                ) else {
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
                session.setSegmentsHandler { [weak self] segments in
                    Task { @MainActor in
                        self?.handleLiveSegments(segments, provider: speechPreset)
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
                            self.env.diagnostics.record(.asr, "asr.stream.error", fields: [
                                "phase": "push",
                                "preset": speechPreset,
                                "model": snapshot.speech.model,
                                "err": "\(error)",
                            ])
                            await session.cancel()
                            self.liveStream = nil
                            return
                        }
                    }
                    try? await Task.sleep(for: interval)
                }
            } catch {
                self.liveStreamFailed = true
                self.env.diagnostics.record(.asr, "asr.stream.error", fields: [
                    "phase": "start",
                    "preset": speechPreset,
                    "model": snapshot.speech.model,
                    "err": "\(error)",
                ])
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
                tailPersistTask = nil
            }
            finish(problem: Self.problem(speech: error))
            return nil
        }
    }

    /// Maps capture intent and actual hardware VoiceProcessingIO state to the Go DSP profile name.
    /// - Close-field with VPIO active (built-in mic): `"default"` (preserves Build 100 KTV & whisper tuning).
    /// - Close-field without VPIO (AirPods HFP, Bluetooth, wired mic): `"no_vpio_close"` (140 Hz HPF + wider SNR gate + 0.60 max wet).
    /// - Far-field meeting capture: `"ambient_meeting"` (110 Hz HPF + 0.45 max wet).
    public nonisolated static func resolvedAudioCleanProfile(
        captureProfile: AudioCaptureProfile,
        isVoiceProcessingActive: Bool,
        inputPortType: String? = nil
    ) -> String {
        if MicRecorder.isCloseFieldHeadsetPort(inputPortType) {
            return isVoiceProcessingActive ? "default" : "no_vpio_close"
        }
        switch captureProfile {
        case .ambientMeeting:
            return "ambient_meeting"
        case .closeFieldDictation:
            return isVoiceProcessingActive ? "default" : "no_vpio_close"
        }
    }

    private func currentAudioCleanProfile() -> String {
        Self.resolvedAudioCleanProfile(
            captureProfile: env.captureProfile,
            isVoiceProcessingActive: env.recorder.isVoiceProcessingActive,
            inputPortType: env.recorder.activeInputPortType
        )
    }

    /// Applies the shared Go adaptive audio front-end (route-aware HPF + SNR-gated
    /// GTCRN denoiser + quiet/whisper soft gain + limiter) before ASR without altering
    /// the raw archived take on disk. Heavy PCM16/base64 encoding runs off `@MainActor`.
    private func cleanForSpeech(_ recording: Recording) async -> Recording {
        guard !recording.samples.isEmpty else { return recording }
        let rawSamples = recording.samples
        let profile = currentAudioCleanProfile()
        let pcmBase64: String = await Task.detached(priority: .userInitiated) {
            WAV.encodePCM16(rawSamples[...]).base64EncodedString()
        }.value
        let start = ContinuousClock.now
        do {
            let res = try await env.core.cleanAudio(AudioCleanRequest(
                pcmBase64: pcmBase64,
                sampleRate: Recording.sampleRate,
                profile: profile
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

    private nonisolated static func offsetSegments(
        _ segments: [KotoSpeakerSegment],
        offsetMs: Int64,
        epoch: Int,
        markFinal: Bool = false
    ) -> [KotoSpeakerSegment] {
        segments.map { seg in
            KotoSpeakerSegment(
                id: epoch > 0 ? "e\(epoch)-\(seg.id)" : seg.id,
                speaker: seg.speaker,
                startMs: seg.startMs + max(0, offsetMs),
                endMs: seg.endMs + max(0, offsetMs),
                text: seg.text,
                revisedText: seg.revisedText,
                isFinal: markFinal ? true : seg.isFinal,
                committed: seg.committed
            )
        }
    }

    private func handleLiveSegments(_ segments: [KotoSpeakerSegment], provider: String) {
        guard state == .recording else { return }
        let shifted = Self.offsetSegments(segments, offsetMs: currentSegmentOffsetMs, epoch: streamSegmentEpoch)
        let coalesced = KotoAdaptiveTimeline.coalesce(pausedDiarizedSegments + shifted)
        guard !coalesced.isEmpty else { return }
        liveSegments = coalesced
        if !provider.isEmpty {
            latestDiarizeProvider = provider
        }
        let elapsed = pausedDuration + max(0, Date().timeIntervalSince(started))
        let speakerCount = KotoAdaptiveTimeline.distinctSpeakerIDs(in: coalesced).count
        if KotoAdaptiveTimeline.shouldDisableLivePrePolish(elapsedSeconds: elapsed, speakerCount: speakerCount) {
            headStartTask?.cancel()
            headStartTask = nil
            speculative?.cancelAll()
            speculative = nil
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
        let currentElapsed = pausedDuration + max(0, Date().timeIntervalSince(started))
        let detectedSpeakers = KotoAdaptiveTimeline.distinctSpeakerIDs(in: liveSegments).count
        if KotoAdaptiveTimeline.shouldDisableLivePrePolish(elapsedSeconds: currentElapsed, speakerCount: detectedSpeakers) {
            speculative?.cancelAll()
            speculative = nil
            return
        }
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
        let durationSeconds = latestRecordingSeconds ?? max(0, Date().timeIntervalSince(started))
        latestCompletedDurationSeconds = durationSeconds
        let coalescedSegments = KotoAdaptiveTimeline.coalesce(liveSegments)
        let notesSnapshot = liveNotes
        let speakerCount = KotoAdaptiveTimeline.distinctSpeakerIDs(in: coalescedSegments).count
        let trimmedSpeech = text.trimmingCharacters(in: .whitespacesAndNewlines)
        let isMeetingSession = !trimmedSpeech.isEmpty
            && (speakerCount >= 2
                || !notesSnapshot.isEmpty
                || KotoAdaptiveTimeline.shouldAutoSummarize(
                    durationSeconds: durationSeconds,
                    segments: coalescedSegments,
                    transcript: text,
                    noteCount: notesSnapshot.count
                ))
        let shouldAutoSummarize = feature == .transcribe
            && isMeetingSession
            && settings.hasConfiguredSummaryModel(keys: env.keys)
        do {
            let answer: ProcessResult
            var usedHeadStart = false
            if shouldAutoSummarize {
                // Skip blocking 20-call SlidingWindowPolisher for meeting/long sessions:
                // save formatted transcript & enter `.done` immediately (<200ms), then
                // stream the structured summary in the background.
                speculative?.cancelAll()
                let formatted = TranscribeTextFormatter.format(
                    text,
                    omitTrailingPeriod: settings.transcribe.omitTrailingPeriod,
                    chineseSpacing: settings.transcribe.chineseSpacing
                )
                answer = ProcessResult(text: formatted.isEmpty ? text : formatted, latencyMillis: 0)
            } else if feature == .transcribe, settings.speech.engine != .local, settings.transcribe.cleanup, text.count > 450 {  // the local core cuts a long text into parts itself
                speculative?.cancelAll()
                let core = env.core
                let keys = env.keys
                let llmPreset = settings.languageModel.preset
                let baseRequest = request
                let polisher = SlidingWindowPolisher { block in
                    var blockReq = baseRequest
                    blockReq.text = block.rawText
                    blockReq.before = block.beforeContext.isEmpty ? nil : block.beforeContext
                    blockReq.summaryContext = block.summaryContext
                    // Keep intermediate block periods intact; apply formatting once to the joined output.
                    blockReq.feature.omitTrailingPeriod = false
                    let res = try await core.process(blockReq)
                    if let rotated = res.rotatedKey, !rotated.isEmpty {
                        try? keys.setKey(rotated, for: KeyAccount.languageModel(llmPreset))
                    }
                    return res.text
                }
                await polisher.appendRaw(text)
                let polished = await polisher.finish(retryFailed: true)
                let snapshots = await polisher.snapshots()
                let failedBlocks = snapshots.filter(\.failed)
                let formatted = TranscribeTextFormatter.format(
                    polished.isEmpty ? text : polished,
                    omitTrailingPeriod: settings.transcribe.omitTrailingPeriod,
                    chineseSpacing: settings.transcribe.chineseSpacing
                )
                let elapsedMs = Int(llmStart.duration(to: ContinuousClock.now).components.seconds * 1000
                                    + llmStart.duration(to: ContinuousClock.now).components.attoseconds / 1_000_000_000_000_000)
                let polishWarning: String?
                if failedBlocks.isEmpty {
                    polishWarning = nil
                } else {
                    let firstReason = failedBlocks.compactMap { $0.failureReason?.trimmingCharacters(in: .whitespacesAndNewlines) }.first { !$0.isEmpty }
                    if let firstReason {
                        polishWarning = "\(failedBlocks.count)/\(snapshots.count) blocks kept raw: \(firstReason)"
                    } else {
                        polishWarning = "\(failedBlocks.count)/\(snapshots.count) blocks kept raw"
                    }
                }
                answer = ProcessResult(
                    text: formatted,
                    degraded: failedBlocks.isEmpty ? nil : true,
                    warning: polishWarning,
                    latencyMillis: elapsedMs
                )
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
                answer = try await LocalSwitchCore.$speech.withValue(settings.speech) { try await env.core.process(request) }
            }
            guard !Task.isCancelled, !finalizedByUseRaw else { return }
            if let rotated = answer.rotatedKey, !rotated.isEmpty {
                try? env.keys.setKey(rotated, for: KeyAccount.languageModel(settings.languageModel.preset))
            }
            let llmMs = Int(llmStart.duration(to: ContinuousClock.now).components.seconds * 1000
                            + llmStart.duration(to: ContinuousClock.now).components.attoseconds / 1_000_000_000_000_000)
            let uses08B = settings.speech.engine == .local
                && settings.speech.localCleanup
                && settings.speech.localCleanupModel == .qwen35_08B
            let promptMode: String = {
                guard settings.speech.engine == .local else { return "remote" }
                if !settings.speech.localCleanup { return "none" }
                return uses08B ? "line_fixed_no_rules" : "instruct"
            }()
            let hasCustomRules = !settings.transcribe.prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                || settings.transcribe.structure
            let customRulesDropped = uses08B && hasCustomRules
            var llmFields: [String: String] = [
                "preset": settings.languageModel.preset,
                "headStart": usedHeadStart ? "hit" : "miss",
                "degraded": answer.degraded == true ? "true" : "false",
                "speech": text,
                "result": answer.text,
                "prompt": request.feature.prompt ?? "",
                "promptMode": promptMode,
                "customRulesDropped": customRulesDropped ? "true" : "false",
            ]
            if let localSource = answer.local?.source {
                llmFields["localSource"] = localSource
            }
            if let localSkip = answer.local?.skip {
                llmFields["localSkip"] = String(describing: localSkip)
            }
            let llmRan: Bool = {
                if feature != .transcribe { return true }
                if !settings.transcribe.cleanup || shouldAutoSummarize { return false }
                if settings.speech.engine == .local {
                    guard settings.speech.localCleanup else { return false }
                    if let src = answer.local?.source, ["not_called", "raw_only", "not_attached"].contains(src) {
                        return false
                    }
                }
                return true
            }()
            let reportedLlmMs: Int? = llmRan ? llmMs : nil
            llmFields["llmRan"] = llmRan ? "true" : "false"
            env.diagnostics.record(.llm, "llm.done", durationMs: reportedLlmMs, fields: llmFields)
            let localRunDetail: String? = {
                guard settings.speech.engine == .local else { return nil }
                var parts = [
                    "promptMode=\(promptMode)",
                    "customRulesDropped=\(customRulesDropped ? "true" : "false")",
                ]
                if let localSource = answer.local?.source {
                    parts.append("localSource=\(localSource)")
                }
                if let localSkip = answer.local?.skip {
                    parts.append("localSkip=\(localSkip)")
                }
                return parts.joined(separator: " ")
            }()
            let stopToDoneMs: Int
            if let stopClock {
                stopToDoneMs = Int(stopClock.duration(to: ContinuousClock.now).components.seconds * 1000
                                   + stopClock.duration(to: ContinuousClock.now).components.attoseconds / 1_000_000_000_000_000)
                var summary: [String: String] = [
                    "path": path,
                    "stopToDoneMs": "\(stopToDoneMs)",
                    "headStart": usedHeadStart ? "hit" : "miss",
                    "inChars": "\(text.count)",
                    "outChars": "\(answer.text.count)",
                ]
                if let reportedLlmMs {
                    summary["llmMs"] = "\(reportedLlmMs)"
                }
                if let asrMs {
                    summary["asrMs"] = "\(asrMs)"
                }
                if let dspMs {
                    summary["dspMs"] = "\(dspMs)"
                }
                env.diagnostics.record(.session, "session.summary", durationMs: stopToDoneMs, fields: summary)
            } else {
                stopToDoneMs = (dspMs ?? 0) + (asrMs ?? 0) + (reportedLlmMs ?? 0)
            }
            let aneRun: Qwen3ASRANERunSummary? = settings.speech.uses17B
                ? Qwen3ASRANESpeechEngine.shared.latestRunSummary()
                : nil
            let speechLabel: String = {
                if settings.speech.engine == .onDevice {
                    return settings.speech.effectiveLocalModel == .qwen3ASR17BANE ? "Qwen3-ASR 1.7B (ANE)" : "Apple Speech"
                }
                if settings.speech.engine == .local { return settings.speech.localRecognition.name }
                let label = settings.activeSpeechProfile.label.trimmingCharacters(in: .whitespacesAndNewlines)
                return label.isEmpty ? settings.speech.preset : label
            }()
            let llmLabel: String = {
                if let model = settings.speech.localCleanupName(for: feature) { return model }
                let label = settings.activeLanguageModelProfile.label.trimmingCharacters(in: .whitespacesAndNewlines)
                return label.isEmpty ? settings.languageModel.preset : label
            }()
            let reportedLlmProvider: String = llmRan ? llmLabel : ""
            let reportedLlmModel: String? = {
                guard llmRan else { return nil }
                if let localModel = settings.speech.localCleanupName(for: feature) { return localModel }
                let configured = settings.languageModel.model.trimmingCharacters(in: .whitespacesAndNewlines)
                return configured.isEmpty ? llmLabel : configured
            }()
            let breakdownPathKind: PerformancePathKind = (settings.speech.engine == .local || settings.speech.engine == .onDevice) ? .local : .remote
            let breakdownASRSubStages: [PerformanceSubStageMetric] = {
                guard let aneRun else { return [] }
                var rows: [PerformanceSubStageMetric] = []
                if let loadMs = aneRun.loadMs, loadMs > 0 {
                    rows.append(PerformanceSubStageMetric(kind: .asrLoad, ms: loadMs, state: aneRun.wasColdLoad ? nil : "warm"))
                } else if !aneRun.wasColdLoad {
                    rows.append(PerformanceSubStageMetric(kind: .asrLoad, ms: 0, state: "warm"))
                }
                if let encodeMs = aneRun.encodeMs {
                    rows.append(PerformanceSubStageMetric(kind: .asrAcousticEncode, ms: encodeMs))
                }
                if let prefillMs = aneRun.prefillMs {
                    rows.append(PerformanceSubStageMetric(kind: .asrPrefill, ms: prefillMs))
                }
                if let decodeMs = aneRun.decodeMs {
                    rows.append(PerformanceSubStageMetric(kind: .asrDecode, ms: decodeMs))
                }
                return rows
            }()
            let breakdown = PerformanceStageBreakdown(
                pathKind: breakdownPathKind,
                dspEngine: dspMs != nil ? "go_rnnoise" : nil,
                dspMs: dspMs,
                asrMs: asrMs,
                llmMs: reportedLlmMs,
                asrSubStages: breakdownASRSubStages,
                llmSubStages: [],
                asrColdLoad: aneRun?.wasColdLoad,
                tokPerSec: aneRun?.tokPerSec,
                rtf: aneRun?.rtf
            )
            let entryMetrics = HistoryPerformanceMetrics(
                totalMs: stopToDoneMs,
                dspMs: dspMs,
                asrMs: asrMs,
                llmMs: reportedLlmMs,
                speechEngine: speechLabel,
                llmProvider: reportedLlmProvider,
                llmModel: reportedLlmModel,
                path: path,
                headStart: usedHeadStart ? "hit" : "miss",
                tokPerSec: aneRun?.tokPerSec,
                rtf: aneRun?.rtf,
                ttftMs: aneRun?.ttftMs,
                chunks: aneRun?.chunks,
                breakdown: breakdown
            )
            let endBat = TelemetryAnalytics.currentBatterySample()
            let endResident = TelemetryAnalytics.currentResidentMB()
            let energyDelta = TelemetryAnalytics.energyDeltaMJ(start: telemetryStartEnergyMJ, end: TelemetryAnalytics.currentEnergyMJ())
            let batDelta: Double? = {
                guard let before = telemetryStartBatteryPct, let after = endBat.percent, !telemetryStartBatteryCharging, !endBat.charging else { return nil }
                return Double(max(0, before - after))
            }()
            let peakMB: Double? = {
                let value = max(telemetryStartResidentMB ?? 0, endResident ?? 0)
                return value > 0 ? value : nil
            }()
            env.diagnostics.recordTelemetryRun(DiagnosticsStore.TelemetryRun(
                source: env.telemetrySource,
                stage: "utterance",
                speechProvider: speechLabel,
                llmProvider: reportedLlmProvider,
                audioDurationMs: Int((latestRecordingSeconds ?? 0) * 1000.0),
                totalMs: stopToDoneMs,
                dspMs: dspMs,
                asrMs: asrMs,
                llmMs: reportedLlmMs,
                success: true,
                batteryBeforePct: telemetryStartBatteryPct,
                batteryAfterPct: endBat.percent,
                batteryDeltaPct: batDelta,
                batteryCharging: telemetryStartBatteryCharging || endBat.charging,
                residentMB: endResident,
                peakResidentMB: peakMB,
                thermalState: TelemetryAnalytics.currentThermalState(),
                modelLoadMs: aneRun?.loadMs,
                wasColdLoad: aneRun?.wasColdLoad ?? false,
                memoryMode: Self.telemetryMemoryMode(for: settings.speech),
                idleUnloadSec: Self.telemetryIdleUnloadSec(for: settings.speech),
                detail: localRunDetail,
                energyMJ: energyDelta,
                breakdown: breakdown
            ))
            result = answer.text
            title = answer.title ?? ""
            warning = answer.degraded == true ? (answer.warning ?? "") : ""
            warningField = answer.degraded == true ? (answer.warningField ?? "") : ""
            local = answer.local

            if shouldAutoSummarize || speakerCount >= 2 || !notesSnapshot.isEmpty {
                meetingSummary = KotoMeetingSummary(
                    title: title,
                    body: "",
                    takeaways: [],
                    todos: [],
                    generatedAt: nil,
                    refinedBy: latestDiarizeProvider,
                    segments: coalescedSegments,
                    notes: notesSnapshot
                )
            } else {
                meetingSummary = nil
            }

            var archivedAudioID: UUID?
            if env.archiveDeliveredAudio, let take, takeWritten,
               (try? env.takes?.mark(take, .archived, feature: feature, source: takeSource, turns: turns)) != nil {
                archivedAudioID = take
            }
            let savedToHistory = keep(speech: text, request: request, audioID: archivedAudioID, metrics: entryMetrics, meeting: meetingSummary)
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
            elapsedRecordedSeconds = 0
            state = .done

            if shouldAutoSummarize {
                let targetEntryID = lastSavedEntryID
                let fallbackText = result.isEmpty ? text : result
                startStreamingSummary(
                    entryID: targetEntryID,
                    segments: coalescedSegments,
                    fallbackTranscript: fallbackText,
                    durationSeconds: durationSeconds,
                    notes: notesSnapshot,
                    roster: meetingSummary?.roster ?? KotoSpeakerRoster(),
                    templateID: "default",
                    instruction: "",
                    overrideSlotID: nil,
                    overrideAccountID: nil,
                    overrideModel: nil,
                    settings: settings
                )
            }
        } catch {
            guard !finalizedByUseRaw else { return }
            finish(problem: Self.problem(core: error))
        }
    }

    /// Cancels in-flight LLM cleanup and delivers the raw ASR transcript immediately.
    /// Safe against races with `compose(...)` via `finalizedByUseRaw`.
    public func useRawSpeechNow() {
        guard state == .composing
                || (state == .recognizing && !liveTranscript.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty) else {
            return
        }
        let candidate = !speech.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? speech : liveTranscript
        let trimmed = candidate.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }

        finalizedByUseRaw = true
        work?.cancel()
        work = nil
        speculative?.cancelAll()
        speculative = nil
        headStartTask?.cancel()
        headStartTask = nil
        streamTask?.cancel()
        streamTask = nil
        if let active = liveStream {
            liveStream = nil
            Task { await active.cancel() }
        }

        let snap = effectiveSettingsSnapshot()
        let formatted = TranscribeTextFormatter.format(
            trimmed,
            omitTrailingPeriod: snap.transcribe.omitTrailingPeriod,
            chineseSpacing: snap.transcribe.chineseSpacing
        )
        let finalOut = formatted.isEmpty ? trimmed : formatted
        let durationSeconds = latestRecordingSeconds ?? max(0, Date().timeIntervalSince(started))
        latestCompletedDurationSeconds = durationSeconds

        let speechLabel: String = {
            if snap.speech.engine == .onDevice {
                return snap.speech.effectiveLocalModel == .qwen3ASR17BANE ? "Qwen3-ASR 1.7B (ANE)" : "Apple Speech"
            }
            if snap.speech.engine == .local { return snap.speech.localRecognition.name }
            let label = snap.activeSpeechProfile.label.trimmingCharacters(in: .whitespacesAndNewlines)
            return label.isEmpty ? snap.speech.preset : label
        }()
        let entryMetrics = HistoryPerformanceMetrics(
            totalMs: Int(durationSeconds * 1000.0),
            dspMs: latestDspMs,
            asrMs: nil,
            llmMs: nil,
            speechEngine: speechLabel,
            llmProvider: "",
            path: "use_raw",
            headStart: "skipped"
        )
        env.diagnostics.record(.llm, "llm.skipped_use_raw", fields: [
            "rawChars": "\(trimmed.count)",
            "outChars": "\(finalOut.count)",
        ])

        speech = trimmed
        result = finalOut
        title = ""
        warning = ""
        warningField = ""
        local = nil
        kept = nil

        var archivedAudioID: UUID?
        if env.archiveDeliveredAudio, let take, takeWritten,
           (try? env.takes?.mark(take, .archived, feature: feature, source: takeSource, turns: turns)) != nil {
            archivedAudioID = take
        }
        let dummyReq = Self.request(feature: feature, speech: trimmed, source: source, turns: turns, settings: snap, keys: env.keys)
        let savedToHistory = keep(speech: trimmed, request: dummyReq, audioID: archivedAudioID, metrics: entryMetrics, meeting: nil)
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
        elapsedRecordedSeconds = 0
        state = .done
    }

    /// Re-runs LLM cleanup on the raw transcript of the last degraded result and publishes
    /// the refreshed output through `.done` without overwriting the user's text field.
    public func repolishLastResult() {
        let raw = speech.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !isBusy, !raw.isEmpty else { return }
        let snap = effectiveSettingsSnapshot()
        let currentFeature = feature
        let request = Self.request(feature: currentFeature, speech: raw, source: source, turns: turns, settings: snap, keys: env.keys)
        state = .composing
        work = Task { [weak self] in
            guard let self else { return }
            do {
                let answer = try await LocalSwitchCore.$speech.withValue(snap.speech) {
                    try await self.env.core.process(request)
                }
                guard !Task.isCancelled else { return }
                if let rotated = answer.rotatedKey, !rotated.isEmpty {
                    try? self.env.keys.setKey(rotated, for: KeyAccount.languageModel(snap.languageModel.preset))
                }
                let trimmed = answer.text.trimmingCharacters(in: .whitespacesAndNewlines)
                self.result = trimmed.isEmpty ? raw : trimmed
                self.warning = answer.degraded == true ? (answer.warning ?? "") : ""
                self.warningField = answer.degraded == true ? (answer.warningField ?? "") : ""
                self.local = answer.local
                self.state = .done
            } catch {
                guard !Task.isCancelled else { return }
                self.result = raw
                self.warning = error.localizedDescription
                self.warningField = ""
                self.local = nil
                self.state = .done
            }
        }
    }

    /// Ends in problem, unless the session was cancelled meanwhile.
    private func finish(problem: SessionProblem) {
        guard !Task.isCancelled else { return }
        env.diagnostics.record(.session, "session.failed", fields: ["problem": String(describing: problem)])
        let snap = effectiveSettingsSnapshot()
        let speechLabel: String = {
            if snap.speech.engine == .onDevice {
                return snap.speech.effectiveLocalModel == .qwen3ASR17BANE ? "Qwen3-ASR 1.7B (ANE)" : "Apple Speech"
            }
            if snap.speech.engine == .local { return snap.speech.localRecognition.name }
            let label = snap.activeSpeechProfile.label.trimmingCharacters(in: .whitespacesAndNewlines)
            return label.isEmpty ? snap.speech.preset : label
        }()
        let llmLabel: String = {
            if let model = snap.speech.localCleanupName(for: feature) { return model }
            let label = snap.activeLanguageModelProfile.label.trimmingCharacters(in: .whitespacesAndNewlines)
            return label.isEmpty ? snap.languageModel.preset : label
        }()
        let errCat: String = {
            switch problem {
            case .noSpeech, .speechNotAuthorized, .notOffline, .speech, .speechConfig: return "asr"
            case .languageModel, .config, .missing, .notTranslated, .truncated, .emptyAnswer: return "llm"
            default: return "session"
            }
        }()
        let endBat = TelemetryAnalytics.currentBatterySample()
        let endResident = TelemetryAnalytics.currentResidentMB()
        let energyDelta = TelemetryAnalytics.energyDeltaMJ(start: telemetryStartEnergyMJ, end: TelemetryAnalytics.currentEnergyMJ())
        let batDelta: Double? = {
            guard let before = telemetryStartBatteryPct, let after = endBat.percent, !telemetryStartBatteryCharging, !endBat.charging else { return nil }
            return Double(max(0, before - after))
        }()
        let peakMB: Double? = {
            let value = max(telemetryStartResidentMB ?? 0, endResident ?? 0)
            return value > 0 ? value : nil
        }()
        env.diagnostics.recordTelemetryRun(DiagnosticsStore.TelemetryRun(
            source: env.telemetrySource,
            stage: "utterance",
            speechProvider: speechLabel,
            llmProvider: llmLabel,
            audioDurationMs: latestRecordingSeconds.map { Int($0 * 1000.0) },
            success: false,
            errorCategory: errCat,
            batteryBeforePct: telemetryStartBatteryPct,
            batteryAfterPct: endBat.percent,
            batteryDeltaPct: batDelta,
            batteryCharging: telemetryStartBatteryCharging || endBat.charging,
            residentMB: endResident,
            peakResidentMB: peakMB,
            thermalState: TelemetryAnalytics.currentThermalState(),
            memoryMode: Self.telemetryMemoryMode(for: snap.speech),
            idleUnloadSec: Self.telemetryIdleUnloadSec(for: snap.speech),
            energyMJ: energyDelta
        ))
        keepTake(.failed, problem: problem)
        elapsedRecordedSeconds = 0
        state = .failed(problem)
    }

    private static func telemetryMemoryMode(for speech: AppSettings.Speech) -> String {
        if speech.engine == .local {
            if !speech.localCleanup { return "single_asr" }
            return speech.memoryMode == .turns ? "turns" : "together"
        }
        if speech.engine == .onDevice && speech.effectiveLocalModel == .qwen3ASR17BANE {
            return "single_asr"
        }
        return "remote"
    }

    private static func telemetryIdleUnloadSec(for speech: AppSettings.Speech) -> Int? {
        let usesANE = speech.engine == .local || (speech.engine == .onDevice && speech.effectiveLocalModel == .qwen3ASR17BANE)
        guard usesANE else { return nil }
        return Int(Qwen3ASRANEDeviceCapability.recommendedIdleUnloadSeconds(
            physicalMemoryGB: Qwen3ASRANEModelStore.physicalMemoryGB()
        ).rounded())
    }

    /// Records a delivered answer in the history. Returns true when saved to disk.
    @discardableResult
    private func keep(speech text: String, request: ProcessRequest, audioID: UUID? = nil, metrics: HistoryPerformanceMetrics? = nil, meeting: KotoMeetingSummary? = nil) -> Bool {
        let durationSeconds = latestRecordingSeconds ?? max(0, Date().timeIntervalSince(started))
        let entry = HistoryEntry(feature: feature, speech: text, source: feature == .transcribe ? "" : (request.typed == true || feature == .rewrite ? request.text : ""),
                                 result: result, title: title, warning: warning, cleanupSkip: local?.skip, seconds: durationSeconds, audioID: audioID,
                                 noiseFloorDB: latestNoiseFloorDB, speechLevelDB: latestSpeechLevelDB, metrics: metrics, meeting: meeting)
        do {
            try env.history.add(entry)
            lastSavedEntryID = entry.id
            onHistoryChange?()
            return true
        } catch {
            // The answer is on screen, so it counts as delivered: a retry
            // would type it twice. Only the history entry is lost.
            return false
        }
    }

    /// On-demand or regenerated meeting summary for the active completed result.
    /// Streams progressive drafts (`Title -> Summary -> Takeaways -> Todos`) and appends
    /// an immutable `KotoSummaryVersion` on completion.
    public func generateMeetingSummary(
        templateID: String = "default",
        instruction: String = "",
        overrideSlotID: String? = nil,
        overrideAccountID: String? = nil,
        overrideModel: String? = nil
    ) async {
        guard !isBusy else { return }
        let baseText = result.trimmingCharacters(in: .whitespacesAndNewlines)
        let fallback = baseText.isEmpty ? speech.trimmingCharacters(in: .whitespacesAndNewlines) : baseText
        guard !fallback.isEmpty else { return }
        let snapshot = settings()
        let durationSeconds = latestRecordingSeconds ?? latestCompletedDurationSeconds
        let coalesced = KotoAdaptiveTimeline.coalesce(meetingSummary?.segments ?? liveSegments)
        let notes = meetingSummary?.notes ?? liveNotes
        let roster = meetingSummary?.roster ?? KotoSpeakerRoster()
        let task = startStreamingSummary(
            entryID: lastSavedEntryID,
            segments: coalesced,
            fallbackTranscript: fallback,
            durationSeconds: durationSeconds,
            notes: notes,
            roster: roster,
            templateID: templateID,
            instruction: instruction,
            overrideSlotID: overrideSlotID,
            overrideAccountID: overrideAccountID,
            overrideModel: overrideModel,
            settings: snapshot
        )
        await task.value
    }

    /// Switches the active displayed summary version (`v1` / `v2` / ...) without deleting other versions.
    public func selectSummaryVersion(id: String) {
        if let aid = activeArtifactID, var artifact = env.history.artifact(id: aid) {
            guard artifact.summary.selectVersion(id: id) else { return }
            artifact.updatedAt = Date()
            if (try? env.history.saveArtifact(artifact)) != nil {
                onHistoryChange?()
            }
            let merged = artifact.summary.mergingRecordingMetadata(from: meetingSummary)
            meetingSummary = merged
            if !merged.title.isEmpty {
                title = merged.title
            }
            return
        }
        guard var current = meetingSummary, current.selectVersion(id: id) else { return }
        meetingSummary = current
        if !current.title.isEmpty {
            title = current.title
        }
    }

    /// Deletes the active summary artifact (never touching the saved recording) and clears live
    /// summary fields while preserving transcript, diarization, speaker names, notes, and receipts.
    public func deleteMeetingSummary() {
        let doomedID = activeArtifactID
        activeArtifactID = nil
        if let doomedID {
            try? env.history.deleteArtifacts([doomedID])
        }
        let previousTitle = clearLiveSummaryState()
        if let entryID = lastSavedEntryID,
           var existing = env.history.entry(id: entryID) {
            var changed = false
            if var recMeeting = existing.meeting, recMeeting.hasSummaryContent {
                recMeeting.clearSummary()
                existing.meeting = recMeeting.hasNonSummaryData ? recMeeting : nil
                changed = true
            }
            if !previousTitle.isEmpty && existing.title.trimmingCharacters(in: .whitespacesAndNewlines) == previousTitle {
                existing.title = ""
                changed = true
            }
            if changed {
                _ = try? env.history.replace(existing)
            }
        }
        onHistoryChange?()
    }

    /// Synchronizes live session state when a summary artifact is deleted from History.
    public func clearSummaryIfMatching(artifactID: UUID) {
        guard activeArtifactID == artifactID else { return }
        activeArtifactID = nil
        _ = clearLiveSummaryState()
    }

    private func clearLiveSummaryState() -> String {
        summaryStreamTask?.cancel()
        summaryStreamTask = nil
        if let end = endSummaryBackgroundTask {
            endSummaryBackgroundTask = nil
            end()
        }
        isGeneratingSummary = false
        summaryError = ""
        let previousTitle = meetingSummary?.title.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        if var current = meetingSummary {
            current.clearSummary()
            meetingSummary = current.hasNonSummaryData ? current : nil
        }
        if !previousTitle.isEmpty && title.trimmingCharacters(in: .whitespacesAndNewlines) == previousTitle {
            title = ""
        }
        return previousTitle
    }

    private func persistRecordingMetadata(_ source: KotoMeetingSummary, entryID: UUID?) {
        guard let entryID,
              var existing = env.history.entry(id: entryID) else { return }
        var meta = existing.meeting ?? KotoMeetingSummary()
        meta.clearSummary()
        if !source.segments.isEmpty { meta.segments = source.segments }
        if !source.roster.bindings.isEmpty { meta.roster = source.roster }
        if !source.notes.isEmpty { meta.notes = source.notes }
        if source.refinedBy?.isEmpty == false { meta.refinedBy = source.refinedBy }
        if !source.sentReceipts.isEmpty {
            let existingIDs = Set(meta.sentReceipts.map(\.id))
            meta.sentReceipts.append(contentsOf: source.sentReceipts.filter { !existingIDs.contains($0.id) })
        }
        existing.meeting = meta.hasNonSummaryData ? meta : nil
        if (try? env.history.replace(existing)) != nil {
            onHistoryChange?()
        }
    }

    /// Binds a human-confirmed display name for a speaker in the active session and persists it to SQLite.
    public func renameSpeaker(speakerID: String, displayName: String) {
        var current = meetingSummary ?? KotoMeetingSummary(segments: KotoAdaptiveTimeline.coalesce(liveSegments))
        current.roster.bind(speakerID: speakerID, displayName: displayName)
        meetingSummary = current
        persistRecordingMetadata(current, entryID: lastSavedEntryID)
    }

    /// Asks a grounded follow-up question over the active session's transcript and summary.
    public func askFollowUp(
        question: String,
        history: [MeetingFollowUpMessage] = []
    ) async throws -> MeetingFollowUpResult {
        let snapshot = settings()
        guard let resolved = snapshot.resolvedLLMForSummary(keys: env.keys) else {
            throw CoreError(code: CoreError.config, message: "No language model is configured.")
        }
        let segments = meetingSummary?.segments ?? KotoAdaptiveTimeline.coalesce(liveSegments)
        let fallback = result.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? speech : result
        let req = MeetingFollowUpRequest(
            segments: segments.isEmpty ? nil : segments,
            transcript: segments.isEmpty ? fallback : nil,
            speakerNames: meetingSummary?.roster.confirmedNames,
            summaryTitle: meetingSummary?.title,
            summaryBody: meetingSummary?.body,
            takeaways: meetingSummary?.takeaways,
            todos: meetingSummary?.todos,
            history: history.isEmpty ? nil : history,
            question: question,
            mainLanguage: snapshot.mainLanguage(),
            provider: resolved.provider
        )
        let res = try await env.core.followUpMeeting(req)
        if let rotated = res.rotatedKey, !rotated.isEmpty {
            try? env.keys.setKey(rotated, for: resolved.keyAccount)
        }
        return res
    }

    private func persistMeetingUpdate(_ updated: KotoMeetingSummary, entryID: UUID?) {
        persistRecordingMetadata(updated, entryID: entryID)
    }

    @discardableResult
    private func startStreamingSummary(
        entryID: UUID?,
        segments: [KotoSpeakerSegment],
        fallbackTranscript: String,
        durationSeconds: Double,
        notes: [KotoSessionNote],
        roster: KotoSpeakerRoster,
        templateID: String,
        instruction: String,
        overrideSlotID: String?,
        overrideAccountID: String?,
        overrideModel: String?,
        settings snapshot: AppSettings
    ) -> Task<Void, Never> {
        summaryStreamTask?.cancel()
        if let prevEnd = endSummaryBackgroundTask {
            endSummaryBackgroundTask = nil
            prevEnd()
        }
        let resolved: (provider: CoreProvider, keyAccount: String, modelLabel: String)
        if let slotID = overrideSlotID,
           let custom = snapshot.resolvedLanguageProvider(
               slotID: slotID,
               accountID: overrideAccountID,
               modelOverride: overrideModel,
               keys: env.keys
           ) {
            resolved = custom
        } else if let fallback = snapshot.resolvedLLMForSummary(keys: env.keys) {
            resolved = fallback
        } else {
            if lastSavedEntryID == entryID {
                isGeneratingSummary = false
                summaryError = "No language model is configured."
            }
            return Task {}
        }
        let wireNotes = notes.map(CoreSessionNote.init(from:))
        let cleanTemplate = templateID.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanInstruction = instruction.trimmingCharacters(in: .whitespacesAndNewlines)
        let req = MeetingSummaryRequest(
            segments: segments.isEmpty ? nil : segments,
            transcript: segments.isEmpty ? fallbackTranscript : nil,
            speakerNames: roster.confirmedNames.isEmpty ? nil : roster.confirmedNames,
            durationMS: Int64(max(0, durationSeconds) * 1000),
            mainLanguage: snapshot.mainLanguage(),
            templateID: cleanTemplate.isEmpty || cleanTemplate == "default" ? nil : cleanTemplate,
            instruction: cleanInstruction.isEmpty ? nil : cleanInstruction,
            notes: wireNotes.isEmpty ? nil : wireNotes,
            provider: resolved.provider
        )
        let diagnostics = env.diagnostics
        let finishBG = env.beginBackgroundTask?("voxt.meeting.summary") {
            diagnostics.record(.session, "session.summary_bg_task.expired")
        }
        endSummaryBackgroundTask = finishBG
        if lastSavedEntryID == entryID {
            isGeneratingSummary = true
            summaryError = ""
        }
        let baseMeeting = meetingSummary ?? KotoMeetingSummary(
            title: title,
            refinedBy: latestDiarizeProvider,
            segments: segments,
            roster: roster,
            notes: notes
        )
        let task = Task { [weak self] in
            guard let self else {
                finishBG?()
                return
            }
            defer {
                if self.lastSavedEntryID == entryID {
                    self.isGeneratingSummary = false
                }
                if let end = self.endSummaryBackgroundTask {
                    self.endSummaryBackgroundTask = nil
                    end()
                }
            }
            do {
                for try await event in self.env.core.streamMeetingSummary(req) {
                    if Task.isCancelled { return }
                    switch event {
                    case .draft(let draft):
                        guard self.lastSavedEntryID == entryID else { continue }
                        var live = self.meetingSummary ?? baseMeeting
                        if let t = draft.title, !t.isEmpty { live.title = t }
                        if let b = draft.body, !b.isEmpty { live.body = b }
                        if let tk = draft.takeaways, !tk.isEmpty { live.takeaways = tk }
                        if let td = draft.todos, !td.isEmpty { live.todos = td }
                        self.meetingSummary = live
                    case .completed(let res):
                        if let rotated = res.rotatedKey, !rotated.isEmpty {
                            try? self.env.keys.setKey(rotated, for: resolved.keyAccount)
                        }
                        var recordingMeta = (entryID.flatMap { id in self.env.history.entry(id: id)?.meeting })
                            ?? (self.lastSavedEntryID == entryID ? self.meetingSummary : nil)
                            ?? baseMeeting
                        recordingMeta.clearSummary()
                        if recordingMeta.segments.isEmpty && !segments.isEmpty {
                            recordingMeta.segments = segments
                        }
                        if recordingMeta.notes.isEmpty && !notes.isEmpty {
                            recordingMeta.notes = notes
                        }
                        if recordingMeta.refinedBy == nil {
                            recordingMeta.refinedBy = baseMeeting.refinedBy
                        }
                        if recordingMeta.hasNonSummaryData {
                            self.persistRecordingMetadata(recordingMeta, entryID: entryID)
                        }

                        var artifact: HistoryArtifact
                        if let existingID = self.activeArtifactID,
                           self.lastSavedEntryID == entryID,
                           let existingArtifact = self.env.history.artifact(id: existingID) {
                            artifact = existingArtifact
                        } else {
                            artifact = HistoryArtifact(
                                kind: .summary,
                                sourceRecordingIDs: entryID.map { [$0] } ?? [],
                                seconds: durationSeconds,
                                summary: KotoMeetingSummary()
                            )
                        }
                        artifact.seconds = max(artifact.seconds, durationSeconds)
                        artifact.updatedAt = Date()
                        artifact.summary.recordVersion(
                            title: res.title,
                            body: res.body,
                            takeaways: res.takeaways ?? [],
                            todos: res.todos ?? [],
                            templateID: cleanTemplate.isEmpty ? "default" : cleanTemplate,
                            modelLabel: resolved.modelLabel,
                            instruction: cleanInstruction
                        )
                        try? self.env.history.saveArtifact(artifact)
                        if self.lastSavedEntryID == entryID {
                            self.activeArtifactID = artifact.id
                            self.meetingSummary = artifact.summary.mergingRecordingMetadata(from: recordingMeta)
                            if self.title.isEmpty && !artifact.summary.title.isEmpty {
                                self.title = artifact.summary.title
                            }
                        }
                        self.onArtifactCreated?(artifact)
                        self.onHistoryChange?()
                    }
                }
            } catch {
                if !Task.isCancelled && self.lastSavedEntryID == entryID {
                    self.summaryError = error.localizedDescription
                }
            }
        }
        summaryStreamTask = task
        return task
    }

    private static func isMOSSDiarizeConfig(_ speech: AppSettings.Speech) -> Bool {
        guard speech.engine == .remote else { return false }
        let preset = SavedProviderProfile.canonicalPreset(for: speech.preset)
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        let model = speech.model.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let endpoint = speech.endpoint.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return preset == "moss" || model.contains("moss-transcribe-diarize") || endpoint.contains("mosi.cn")
    }

    private func diarizeWithMOSS(recording: Recording, settings snapshot: AppSettings) async -> (text: String, segments: [KotoSpeakerSegment])? {
        let prepared = await cleanForSpeech(recording)
        let wavURL = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-diarize-\(UUID().uuidString).wav")
        defer { try? FileManager.default.removeItem(at: wavURL) }
        do {
            try await Task.detached(priority: .userInitiated) {
                try WAV.encode(prepared.samples, sampleRate: Recording.sampleRate).write(to: wavURL)
            }.value
            let canonicalPreset = SavedProviderProfile.canonicalPreset(for: snapshot.speech.preset)
            let transport = snapshot.savedSpeechTransport(forSlotID: snapshot.speech.preset).wireValue
            let req = SpeechRequest(
                path: wavURL.path,
                preset: canonicalPreset.isEmpty ? nil : canonicalPreset,
                endpoint: snapshot.speech.endpoint.isEmpty ? nil : snapshot.speech.endpoint,
                model: snapshot.speech.model.isEmpty ? nil : snapshot.speech.model,
                key: env.keys.key(KeyAccount.speech(snapshot.speech.preset)),
                appID: snapshot.speech.appID.isEmpty ? nil : snapshot.speech.appID,
                language: speechLanguage(for: snapshot),
                languageHints: Self.speechLanguageHints(for: snapshot),
                prompt: Self.speechPrompt(for: snapshot, resolvedLanguage: speechLanguage(for: snapshot)),
                terms: snapshot.activeTerms,
                speechTransport: transport
            )
            let res = try await env.core.diarize(req)
            let text = res.text.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !text.isEmpty else { return nil }
            let coalesced = KotoAdaptiveTimeline.coalesce(res.segments ?? [])
            return (text, coalesced)
        } catch {
            env.diagnostics.record(.asr, "asr.diarize.fallback", fields: ["err": error.localizedDescription])
            return nil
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
                basicCleanup: f.basicCleanup,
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
        case LocalEngineError.unavailable(let why): return problem(local: why)
        default: return .speech(error.localizedDescription)
        }
    }

    private nonisolated static func problem(local why: String) -> SessionProblem {
        PackageProblem.shortage(why).map { .noStorage($0.model, $0.bytes) } ?? .localModels(PackageProblem(why))
    }

    nonisolated static func problem(core error: Error) -> SessionProblem {
        if case LocalEngineError.unavailable(let why) = error { return problem(local: why) }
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
