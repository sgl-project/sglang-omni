import Foundation
import VoxtBridge

/// What the keyboard types into: the other app's text field (the
/// extension's UITextDocumentProxy).
@MainActor
public protocol TextInput: AnyObject {
    var isReadyForInput: Bool { get }
    var documentIdentifier: UUID? { get }
    var documentContextBeforeInput: String? { get }
    var documentContextAfterInput: String? { get }
    var selectedText: String? { get }
    func insertText(_ text: String)
    func deleteBackward()
}

public extension TextInput {
    var isReadyForInput: Bool { true }
}

/// Safely reads Objective-C `UITextDocumentProxy.documentIdentifier` without crashing when
/// `_UITextDocumentInterface` returns `nil` at runtime despite UIKit's `nonnull NSUUID *` header
/// (which otherwise traps in `UUID._unconditionallyBridgeFromObjectiveC(nil)` during `viewWillAppear`).
public enum SafeDocumentIdentifier {
    private static let selector = Selector(("documentIdentifier"))

    public static func read(from proxy: AnyObject?) -> UUID? {
        guard let proxy,
              proxy.responds(to: selector),
              let unmanaged = proxy.perform(selector) else {
            return nil
        }
        return (unmanaged.takeUnretainedValue() as? NSUUID) as UUID?
    }
}

/// The keyboard's side of the dictation: it asks the app (VoxtKit's
/// DictationHost) through the channel, shows the app's state and types
/// each answer once.
///
/// Pressing the button starts recording at once for the selected mode
/// (defaulting to transcribe); while the finger is down it can also slide
/// left to transcribe or right to translate. Recording continues after the
/// finger lifts until the user finishes or cancels. Without a live session
/// in the app, a press opens the app, which turns one on.
@MainActor
public final class KeyboardModel: ObservableObject {
    public enum Status: Equatable {
        /// The keyboard has no full access, so no shared container.
        case needsFullAccess
        /// No session in the app: a press opens it.
        case off
        case ready
        case recording(Float)
        case processing(translating: Bool)
        case failed(String)
    }

    /// Where a recording for this keyboard is.
    public enum Stage: Equatable {
        /// The finger is on the button choosing the feature.
        case choosing
        /// The finger lifted; a tap finishes.
        case listening
    }

    /// What the caption under the hero shows. A warning keeps the Undo
    /// pill beside it: an answer the app had to warn about is one the
    /// user is likelier to take back.
    public enum Caption: Equatable {
        /// What releasing the button will do.
        case choosing(DictationFeature)
        /// The app's words, with the Undo pill when the last answer can
        /// still be taken back.
        case warning(String, undo: Bool)
        /// The pill that takes back the last answer.
        case undo
        /// The idle hint.
        case speak
    }

    private struct Field: Equatable {
        let id: UUID?
        let before: String?
        let after: String?
        let selected: String?

        @MainActor init(_ input: TextInput) {
            id = input.documentIdentifier
            before = input.documentContextBeforeInput
            after = input.documentContextAfterInput
            selected = input.selectedText
        }
    }

    private struct Insertion {
        let text: String
        var replaced: String?
        var after: Field
    }

    private struct PendingUndoCandidate {
        let text: String
        var replaced: String?
        let documentID: UUID?
        let insertedAt: Date
    }

    private var insertion: Insertion? {
        didSet { canUndo = insertion != nil }
    }
    private var pendingUndoCandidate: PendingUndoCandidate?
    @Published public private(set) var canUndo = false
    @Published public private(set) var status: Status = .off
    /// A warning beside the last answer typed (the app's words).
    @Published public private(set) var note = ""
    /// The local model the take being processed waits for, in the app's language; "" when none.
    @Published public private(set) var waitingMessage = ""
    /// A completed transcript that arrived after the user moved to a different text field,
    /// offered as a one-tap Copy pill so it is never lost or typed into the wrong app.
    @Published public private(set) var recoveryText: String?
    /// The take saved for this failure, or for a cancel just now.
    @Published public private(set) var saved: UUID?
    /// Recording for this keyboard, nil when not.
    @Published public private(set) var stage: Stage?
    /// The feature the recording is for (the view sets it as the finger slides).
    @Published public var choice = DictationFeature.transcribe
    /// The default feature selected in the mode pill before recording starts.
    @Published public private(set) var preferredChoice = DictationFeature.transcribe
    /// The UI language preference synced from the app ("", "en", "zh-Hans").
    @Published public private(set) var language = ""
    /// The recent levels, oldest first, for the waveform.
    @Published public private(set) var levels: [Float] = []
    /// When the recording started, for its timer.
    @Published public private(set) var startedAt: Date?
    /// Live streaming partial transcript mirrored from the host while recording.
    @Published public private(set) var liveTranscript = ""
    /// True strictly when the configured ASR transport streams real-time partials (never flipped by partial arrival).
    @Published public private(set) var asrStreamsPartials = false
    /// Computed so partial arrival emits at most ONE structural invalidation (`UIPerfIsolationTests`).
    public var supportsRealtimeLiveCaptions: Bool {
        asrStreamsPartials || !liveTranscript.isEmpty
    }
    /// True once non-empty live partials arrived during the current take (guards MOSS processing from 0.3s flashes).
    @Published public private(set) var hadLiveTranscriptInCurrentTake = false
    @Published public private(set) var rawSpeech = ""
    /// Private UI Lab experiment flags synced from the container app through the App Group.
    @Published public private(set) var uiLab: UILabConfig = .classic
    /// True once LLM polish exceeds `slowPolishDelay` while `uiLab.slowPolishSkipEnabled` is on.
    @Published public private(set) var showSlowPolishSkip = false
    /// Raw ASR text preserved after a degraded polish run so the user can trigger a safe non-overwriting re-polish.
    @Published public private(set) var failedPolishRawText: String?
    /// True while a user-initiated re-polish request is in flight.
    @Published public private(set) var isRepolishing = false
    /// Monotonic counter incremented when a user-initiated re-polish fails again so the UI triggers tactile + shake feedback without extra text.
    @Published public private(set) var repolishFailureToken: Int = 0
    /// Delay before offering the slow-polish "Use raw text" escape hatch.
    public var slowPolishDelay: Duration = .milliseconds(2500)
    /// Injectable clock so race-condition cooldown tests advance deterministically.
    public var currentDate: () -> Date = Date.init
    private static let undoPostSkipCooldown: TimeInterval = 0.85
    private var slowPolishTimer: Task<Void, Never>?
    private var lastSlowPolishSkipDismissedAt: Date?
    private var undoArmedAfter: Date?

    /// True while processing can be interrupted to insert the raw ASR transcript immediately.
    public var canUseRawNow: Bool {
        guard case .processing = status else { return false }
        if usingInKeyboardBackend || inKeyboardProcessing {
            return !rawSpeech.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        }
        return !rawSpeech.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            || !liveTranscript.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }
    /// Active microphone display label while recording (e.g. "AirPods Pro" or "iPhone Microphone").
    @Published public private(set) var activeInputDevice: String?
    /// Currently available hardware microphone inputs for live switching.
    @Published public private(set) var availableInputs: [AudioInputOption] = []
    /// Explicitly chosen microphone port UID, or nil when Automatic.
    @Published public private(set) var preferredInputID: String?
    /// True only if in-keyboard mic startup takes > 150 ms (cold start / Bluetooth handoff) so
    /// users know not to speak into an unready mic; stays false on warm ~50 ms starts.
    @Published public private(set) var isConnectingMic = false
    /// True during in-keyboard recording when sustained loud ambient noise drowns speech
    /// while the container app host is offline, nudging the user to open Voxt without hijacking the screen.
    @Published public private(set) var noisyEnvironmentNudge = false
    /// True once the user has held the mic orb past `holdToTalkThreshold`, indicating
    /// releasing the finger will immediately finish recording (WeChat-style push-to-talk).
    @Published public private(set) var isHoldToTalkActive = false
    /// Suggested dictionary term detected when the user edits freshly inserted text.
    @Published public private(set) var dictionarySuggestion: DictionarySuggestion?
    /// Brief confirmation showing the term just added to the dictionary.
    @Published public private(set) var learnedDictionaryTerm: String?
    /// Non-nil when an update is available and should be subtly hinted in the bottom-left idle dock.
    /// Populated by a completely decoupled, low-priority probe that never blocks dictation.
    @Published public private(set) var availableUpdateBuild: Int?
    /// Shown briefly after a dismiss-paused Route B recording finishes so users know the mic paused
    /// while closed and can 1-tap straight to Settings -> Voxt keyboard mic toggle (`voxt://settings/mic`).
    @Published public private(set) var showPausedWhileClosedPill = false
    /// Non-nil when the active local model is downloaded but not yet compiled in the foreground.
    @Published public private(set) var compileNeededModel: String? = nil
    /// Configured background mic standby timeout in minutes (0 = after each take, 5 = default, 30 = extended).
    @Published public private(set) var idleTimeoutMinutes: Int = 5
    /// True strictly when the host explicitly closed due to its idle timeout.
    @Published public private(set) var closedByIdleTimeout: Bool = false
    /// True when in-keyboard capture is opted in while an on-device/local speech engine is active.
    @Published public private(set) var inKeyboardMicPausedForLocalSpeech: Bool = false
    private var sessionWasResumedAfterDismiss = false

    public var isRecording: Bool { stage != nil }

    /// The caption under the hero, as the view shows it: a warning does
    /// not hide the Undo pill.
    public var caption: Caption {
        if stage == .choosing { return .choosing(choice) }
        if let alert = alertMessage { return .warning(alert, undo: canUndo) }
        return canUndo ? .undo : .speak
    }

    /// The app's words for the caption: the failure it just reported, or
    /// the warning that came with the last answer.
    private var alertMessage: String? {
        switch status {
        case .failed(let message):
            return message.isEmpty ? nil : message
        case .ready:
            return note.isEmpty ? nil : note
        default:
            return nil
        }
    }

    static let levelCount = 24
    /// How long a saved take is shown after a cancel.
    var keptNotice: TimeInterval = 4
    private var cancelled: (command: Int, at: Date)?

    private let channel: DictationChannel?
    private let input: TextInput
    private let openApp: (URL) -> Void
    /// Optional decoupled in-keyboard capture backend (default nil = 100% Route A).
    private let inKeyboardBackend: InKeyboardVoiceBackend?
    /// True while the current recording/processing is handled by `inKeyboardBackend`.
    private var usingInKeyboardBackend = false
    private var inKeyboardProcessing = false
    /// True when the current in-keyboard transcription was triggered because the keyboard dismissed.
    private var inKeyboardStoppedByDismiss = false
    /// True when `.transcribe` LLM polish failed and degraded to raw ASR text during the active run.
    private var inKeyboardPolishDegraded = false
    /// True when awaiting a Route A `.repolish` response so it lands in the safe non-overwriting recovery pill.
    private var awaitingRepolishResult = false
    /// Result completed while the keyboard was temporarily dismissed during in-keyboard processing.
    private var pendingInKeyboardResult: (text: String, documentID: UUID?, note: String?, polishFailed: Bool)?
    /// Persisted failed Route B take available for unified in-keyboard Retry across reloads.
    private var retryableInKeyboardTake: RetryableInKeyboardTake?
    /// Sticky error from the most recent failed in-keyboard dictation so the 1s poll never wipes it.
    private var inKeyboardError: String?
    /// Prevents repeated failed attempts if the experimental backend errored in this session.
    private var inKeyboardDisabledUntilRefresh = false
    /// When automatic noise escalation switches to Route A, keep using Route A
    /// while the container host remains alive, then automatically return to
    /// fast in-keyboard capture once the host expires.
    private var preferRouteAWhileHostAlive = false
    var connectingHintDelay: Duration = .milliseconds(150)
    private var connectingHintTask: Task<Void, Never>?
    /// Hold duration threshold separating a short tap (tap-to-start/stop) from
    /// WeChat-style hold-to-talk (hold to speak, release to finish).
    public var holdToTalkThreshold: TimeInterval = 0.55
    private var pressStartedAt: Date?
    private var holdHintTask: Task<Void, Never>?
    /// How often the keyboard reads the state when no notification comes
    /// (the app's heartbeat running out, a missed notification).
    var poll: Duration = .seconds(1)
    private var lastTyped: Int
    /// The start sent for this recording: the app's state after it tells
    /// whether the recording ended on the app's side.
    private var started = 0
    /// The stop sent, until the app has handled it: the keyboard shows the
    /// answer being written meanwhile.
    private var awaitingStop: Int?
    private var observation: DarwinObservation?
    private var polling: Task<Void, Never>?
    private let updateHintStore: AppUpdateHintStore?
    private let updateProbe: IsolatedUpdateProbe
    private let currentBuildNumber: Int
    private var updateProbeTask: Task<Void, Never>?
    var updateProbeIdleDelay: Duration = .milliseconds(2500)
    var insertionVerifyDelay: Duration = .milliseconds(120)
    private var verifyInsertionTask: Task<Void, Never>?
    var learnedNoticeDuration: Duration = .milliseconds(2500)
    private var learnedNoticeTask: Task<Void, Never>?
    private var localTrackedInsertion: TrackedInsertion?
    /// Between appear and disappear: a notification that comes later
    /// types nothing.
    private var onScreen = false
    private var pendingReturnCheck = false
    /// Document identifier where the current or most recent dictation started,
    /// so returning to the same field after a brief dismiss auto-inserts at the caret.
    private var recordingDocumentID: UUID?
    /// Avoids re-reading language.json on 100 ms recording level ticks.
    private static let languageRefreshInterval: TimeInterval = 5
    private var lastPhase: DictationState.Phase?
    private var lastLanguageCheck = Date.distantPast
    private var lastAppearedWriteAt = Date.distantPast
    #if DEBUG
    private var isVisualAuditLocked = false
    #endif

    public init(
        channel: DictationChannel?,
        input: TextInput,
        openApp: @escaping (URL) -> Void,
        inKeyboardBackend: InKeyboardVoiceBackend? = nil,
        updateHintStore: AppUpdateHintStore? = nil,
        updateProbe: IsolatedUpdateProbe = IsolatedUpdateProbe(),
        currentBuildNumber: Int = Int((Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String) ?? "0") ?? 0
    ) {
        self.channel = channel
        self.input = input
        self.openApp = openApp
        self.inKeyboardBackend = inKeyboardBackend
        self.updateHintStore = updateHintStore ?? channel.map(AppUpdateHintStore.forChannel)
        self.updateProbe = updateProbe
        self.currentBuildNumber = currentBuildNumber
        // A keyboard recreated after an extension reload does not blindly auto-type
        // into an unknown field, but surfaces any unacknowledged answer from the last
        // 24 hours for 1-tap Insert so dictated text is never silently lost (nor resurrected
        // indefinitely after a multi-day crash).
        let now = Date()
        if let state = channel?.state() {
            lastTyped = state.resultID
            let withinRecoveryWindow = state.isAlive(at: now)
                || (state.aliveUntil != .distantPast && now.timeIntervalSince(state.aliveUntil) <= 24 * 60 * 60)
            if state.resultID > (channel?.acknowledgedResultID() ?? 0),
               !state.result.isEmpty,
               withinRecoveryWindow {
                recoveryText = state.result
            }
        } else {
            lastTyped = 0
        }
        syncLanguageIfNeeded(now: now, force: true)
        if recoveryText == nil, let pending = channel?.peekPendingInKeyboardResult(now: now) {
            recoveryText = pending.text
            if let pendingNote = pending.note, !pendingNote.isEmpty {
                note = pendingNote
            }
            if pending.polishFailed {
                failedPolishRawText = pending.text
            }
        }
        if recoveryText == nil {
            syncRetryableInKeyboardTake(now: now)
        }
        inKeyboardBackend?.setAvailableInputsHandler { [weak self] inputs in
            guard let self else { return }
            if self.availableInputs != inputs {
                self.availableInputs = inputs
            }
            let persisted = self.channel?.resolvedPreferredAudioInput(for: inputs)?.uid
            let nextPref = persisted ?? self.channel?.state()?.preferredInputID
            if self.preferredInputID != nextPref {
                self.preferredInputID = nextPref
            }
        }
        syncAudioInputSelection(state: channel?.state())
        inKeyboardBackend?.setAvailabilityChangeHandler { [weak self] in
            guard let self else { return }
            self.follow()
            if self.onScreen {
                self.finishOrRescueInterruptedInKeyboardRecording(now: Date())
            }
            self.prewarmInKeyboardIfNeeded()
        }
        inKeyboardBackend?.setRawSpeechHandler { [weak self] text in
            guard let self else { return }
            if self.rawSpeech != text {
                self.rawSpeech = text
            }
            self.scheduleSlowPolishSkipIfNeeded()
        }
        inKeyboardBackend?.setPolishDegradedHandler { [weak self] _ in
            guard let self else { return }
            self.inKeyboardPolishDegraded = true
        }
        inKeyboardBackend?.setPartialHandler { [weak self] partial in
            guard let self, self.usingInKeyboardBackend, self.stage != nil || self.inKeyboardProcessing else { return }
            let trimmed = partial.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty, self.noisyEnvironmentNudge {
                self.noisyEnvironmentNudge = false
            }
            if !trimmed.isEmpty, !self.hadLiveTranscriptInCurrentTake {
                self.hadLiveTranscriptInCurrentTake = true
            }
            if self.liveTranscript != trimmed {
                self.liveTranscript = trimmed
            }
        }
        refresh(checkLanguage: true)
    }

    deinit {
        polling?.cancel()
        verifyInsertionTask?.cancel()
        learnedNoticeTask?.cancel()
        connectingHintTask?.cancel()
        updateProbeTask?.cancel()
        slowPolishTimer?.cancel()
    }

    /// The keyboard is on screen: follows the app's state, re-attaches to any
    /// ongoing host recording/processing, and inserts an answer that finished
    /// while briefly dismissed if the user returned to the same text field.
    public func appear() {
        #if DEBUG
        if isVisualAuditLocked { return }
        #endif
        onScreen = true
        let now = Date()
        syncLanguageIfNeeded(now: now, force: true)
        if let channel {
            let nextLab = channel.uiLabConfig()
            if uiLab != nextLab { uiLab = nextLab }
            updateRealtimeCapability(channel: channel)
        }
        syncAudioInputSelection(state: channel?.state())
        if now.timeIntervalSince(lastAppearedWriteAt) >= 0.25 {
            lastAppearedWriteAt = now
            try? channel?.keyboardAppeared(at: now)
        }
        if usingInKeyboardBackend && inKeyboardProcessing {
            show(.processing(translating: choice == .translate))
        } else if input.isReadyForInput, let pending = peekPendingInKeyboardResult() {
            if pending.polishFailed {
                persistRecovery(pending.text, documentID: nil, note: nil, polishFailed: true)
                failedPolishRawText = pending.text
                note = ""
            } else {
                let sameField = pending.documentID != nil && input.documentIdentifier?.uuidString == pending.documentID
                if sameField {
                    insert(pending.text, at: Field(input), acknowledgeOnSuccess: true)
                } else {
                    persistRecovery(pending.text, documentID: nil, note: pending.note, polishFailed: false)
                }
                failedPolishRawText = nil
                if let pendingNote = pending.note, !pendingNote.isEmpty {
                    note = pendingNote
                }
            }
            show(.ready)
        } else if let persisted = channel?.peekInKeyboardProcessing(now: now) {
            waitingMessage = Self.K("Finishing previous…", language: language)
            if !persisted.rawSpeech.isEmpty && rawSpeech != persisted.rawSpeech {
                rawSpeech = persisted.rawSpeech
            }
            show(.processing(translating: persisted.feature == .translate))
        }
        if stage == nil && !inKeyboardProcessing && input.isReadyForInput {
            finishOrRescueInterruptedInKeyboardRecording(now: now)
        }
        if let state = channel?.state() {
            let alive = state.isAlive(at: now)
            if alive && state.phase == .recording {
                if stage == nil {
                    stage = .listening
                    choice = state.feature
                    if startedAt == nil { startedAt = now }
                }
            } else if alive && state.phase == .processing && (recordingDocumentID == nil || recordingDocumentID != input.documentIdentifier) {
                pendingReturnCheck = true
            } else if pendingReturnCheck && state.resultID > lastTyped && !state.result.isEmpty {
                if !input.isReadyForInput {
                    // Wait for viewDidAppear / live textDocumentProxy before consuming.
                } else {
                    pendingReturnCheck = false
                    let sameField = recordingDocumentID != nil && input.documentIdentifier == recordingDocumentID
                    if sameField {
                        // Let refresh() insert the answer at the caret immediately.
                    } else {
                        persistRecovery(
                            state.result,
                            documentID: nil,
                            note: state.message.isEmpty ? nil : state.message
                        )
                        lastTyped = max(lastTyped, state.resultID)
                        recordingDocumentID = nil
                    }
                }
            } else if pendingReturnCheck && state.resultID > lastTyped {
                pendingReturnCheck = false
                lastTyped = max(lastTyped, state.resultID)
                if !state.result.isEmpty {
                    try? channel?.acknowledge(state.resultID)
                }
            } else if input.isReadyForInput && !(alive && state.phase == .processing) {
                pendingReturnCheck = false
            }
            if !alive || state.phase != .processing {
                awaitingStop = nil
            }
        } else {
            awaitingStop = nil
        }
        refresh(checkLanguage: true)
        checkForDictionaryCorrection()
        maybeAutoStartAfterWake(now: now)
        scheduleDecoupledUpdateHintCheck()
        guard let channel, observation == nil else { return }
        observation = channel.observe(.state) { [weak self] in
            Task { @MainActor in self?.follow() }
        }
        let poll = self.poll
        polling = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                let isBusy = self.stage != nil || self.inKeyboardProcessing
                let interval: Duration = (poll >= .seconds(1) && !isBusy) ? max(poll, .seconds(3)) : poll
                try? await Task.sleep(for: interval)
                guard !Task.isCancelled else { return }
                self.follow()
            }
        }
    }

    /// The keyboard left the screen: pause local observers and polling while
    /// letting any active host recording continue uninterrupted (just like
    /// screen-lock background recording), so returning to the keyboard resumes seamlessly.
    public func disappear() {
        onScreen = false
        lastAppearedWriteAt = .distantPast
        pendingReturnCheck = true
        observation = nil
        polling?.cancel()
        polling = nil
        verifyInsertionTask?.cancel()
        verifyInsertionTask = nil
        updateProbeTask?.cancel()
        updateProbeTask = nil
        insertion = nil
        pendingUndoCandidate = nil
        if usingInKeyboardBackend {
            if inKeyboardProcessing {
                // Mic is already released; keep in-flight ASR/LLM processing alive across
                // keyboard dismiss/reopen just like Route A!
                return
            }
            // Extension-hosted WebKit mic capture cannot record while the keyboard is dismissed
            // because iOS denies background audio to keyboard extensions.
            // Pause cleanly, release the mic, and durably persist the captured PCM prefix so
            // reopening the keyboard automatically resumes and stitches into ONE continuous
            // recording (with an explicit notice that audio pauses while dismissed).
            if stage != nil {
                let capturedSoFar = inKeyboardBackend?.snapshotCapturedPCM() ?? Data()
                if capturedSoFar.count >= DictationChannel.minimumRescuablePCMBytes {
                    let record = InterruptedInKeyboardRecording(
                        feature: choice,
                        documentID: recordingDocumentID?.uuidString,
                        startedAt: startedAt ?? Date(),
                        interruptedAt: Date(),
                        liveTranscript: liveTranscript
                    )
                    channel?.saveInterruptedInKeyboardRecording(record, pcm16: capturedSoFar)
                    channel?.appendKeyboardDiagnostic(
                        event: "kb.webkit.pause_on_dismiss",
                        detail: "prefixBytes=\(capturedSoFar.count)"
                    )
                } else {
                    channel?.clearInterruptedInKeyboardRecording()
                    channel?.clearActiveInKeyboardSpool()
                }
            } else {
                channel?.clearInterruptedInKeyboardRecording()
                channel?.clearActiveInKeyboardSpool()
            }
            inKeyboardBackend?.cancel()
            inKeyboardBackend?.onKeyboardDismiss()
            connectingHintTask?.cancel()
            connectingHintTask = nil
            isConnectingMic = false
            usingInKeyboardBackend = false
            inKeyboardProcessing = false
            inKeyboardStoppedByDismiss = false
            stage = nil
            liveTranscript = ""
            activeInputDevice = nil
            startedAt = nil
            if !levels.isEmpty { levels = [] }
            return
        }
        // Close any idle reused WebKit AudioContext on dismiss so iOS backgrounding
        // never leaves a stale 'interrupted' context across keyboard hide/show cycles.
        inKeyboardBackend?.onKeyboardDismiss()
        if stage == .choosing {
            // Finger lifted or keyboard closed while choosing: keep listening in host.
            stage = .listening
        }
    }

    /// Called on `NSExtensionHostWillResignActive` (e.g., taking a screenshot or pulling
    /// down Control Center): durably flushes any active in-keyboard PCM prefix WITHOUT
    /// cancelling the live recording or tearing down `stage`.
    public func willResignActive() {
        guard usingInKeyboardBackend, stage != nil, !inKeyboardProcessing else { return }
        let capturedSoFar = inKeyboardBackend?.snapshotCapturedPCM() ?? Data()
        if capturedSoFar.count >= DictationChannel.minimumRescuablePCMBytes {
            let record = InterruptedInKeyboardRecording(
                feature: choice,
                documentID: recordingDocumentID?.uuidString,
                startedAt: startedAt ?? Date(),
                interruptedAt: Date(),
                liveTranscript: liveTranscript
            )
            channel?.saveInterruptedInKeyboardRecording(record, pcm16: capturedSoFar)
        }
    }

    /// Called on `NSExtensionHostDidBecomeActive` so the keyboard refreshes immediately
    /// after temporary system overlays (screenshots, Control Center, notifications).
    public func didBecomeActive() {
        if onScreen {
            refresh(checkLanguage: false)
        }
    }

    /// Releases any idle in-keyboard WebKit resources when iOS signals memory pressure.
    public func handleMemoryWarning() {
        channel?.appendKeyboardDiagnostic(event: "kb.lifecycle", detail: "memory_warning active=\(usingInKeyboardBackend)")
        if !usingInKeyboardBackend {
            inKeyboardBackend?.teardown()
        }
    }

    /// Pre-warms the in-keyboard WebKit backend once the keyboard is visible with a valid
    /// window and frame (called asynchronously after `viewDidAppear`, never in `viewDidLoad`).
    public func prewarmInKeyboardIfNeeded() {
        guard onScreen, !usingInKeyboardBackend, let backend = inKeyboardBackend, backend.isAvailable else {
            return
        }
        backend.prewarmIfNeeded()
    }

    /// A finger on the button: starts recording, cancels an answer being
    /// written, or opens the app without a session. While listening, the
    /// touch is the tap that finishes (on release).
    public func press(at now: Date = Date()) {
        guard let channel else {
            show(.needsFullAccess)
            return
        }
        guard stage == nil else { return }
        if inKeyboardProcessing {
            inKeyboardBackend?.cancel()
            channel.clearInterruptedInKeyboardRecording()
            channel.clearActiveInKeyboardSpool()
            channel.clearInKeyboardProcessing()
            usingInKeyboardBackend = false
            inKeyboardProcessing = false
            inKeyboardStoppedByDismiss = false
            inKeyboardPolishDegraded = false
            inKeyboardError = nil
            refresh()
            return
        }
        inKeyboardPolishDegraded = false
        failedPolishRawText = nil
        awaitingRepolishResult = false
        hadLiveTranscriptInCurrentTake = false
        resetSlowPolishSkip()
        undoArmedAfter = nil
        lastSlowPolishSkipDismissedAt = nil
        inKeyboardError = nil
        noisyEnvironmentNudge = false
        updateProbeTask?.cancel()
        updateProbeTask = nil
        clearPersistedRecovery(acknowledgeHost: true)
        retryableInKeyboardTake = nil
        channel.clearRetryableInKeyboardTake()
        _ = channel.rescueInterruptedRecordingToPendingHistory(now: now, forceEvenIfFresh: true)
        channel.clearInterruptedInKeyboardRecording()
        channel.clearActiveInKeyboardSpool()
        // Prefer experimental in-keyboard capture ONLY when explicitly enabled & available
        // AND no container-app recording/processing is already active; otherwise Route A.
        let hostState = channel.state()
        let hostAlive = hostState?.isAlive(at: now) == true
        let hostAgeMs = hostState.map { Int(now.timeIntervalSince($0.aliveUntil) * 1000) } ?? -1
        if !hostAlive {
            preferRouteAWhileHostAlive = false
        }
        let hostBusy = hostAlive && (hostState?.phase == .recording || hostState?.phase == .processing)
        let mainAppBusy = channel.mainAppRecording || (hostAlive && hostState?.mainAppRecording == true)
        let backendAvail = inKeyboardBackend?.isAvailable == true
        channel.appendKeyboardDiagnostic(
            event: "kb.press",
            detail: "hostAlive=\(hostAlive) hostPhase=\(hostState?.phase.rawValue ?? "none") mainAppBusy=\(mainAppBusy) expireDeltaMs=\(hostAgeMs) preferRouteA=\(preferRouteAWhileHostAlive) ikbAvail=\(backendAvail)"
        )
        if mainAppBusy {
            let busyMessage = Self.K("Another recording is already in progress.", language: language)
            channel.appendKeyboardDiagnostic(event: "kb.press.blocked", detail: "reason=main_app_recording")
            inKeyboardError = busyMessage
            show(.failed(busyMessage))
            return
        }
        if !hostBusy, !preferRouteAWhileHostAlive, !inKeyboardDisabledUntilRefresh, let backend = inKeyboardBackend, backend.isAvailable {
            if startInKeyboardCapture(using: backend, pressedAt: now) {
                return
            }
            channel.appendKeyboardDiagnostic(event: "kb.webkit.start_refused")
            // Start refused: fall through immediately to Route A below.
        }
        guard let state = hostState, hostAlive else {
            let reason = (hostState == nil || hostState?.phase == .off) ? "host_off" : "host_expired"
            channel.appendKeyboardDiagnostic(event: "kb.wake_app", detail: "reason=\(reason) expireDeltaMs=\(hostAgeMs)")
            channel.setPendingAutoRecord(PendingAutoRecord(feature: preferredChoice))
            openApp(DictationChannel.startURL)
            return
        }
        if awaitingStop != nil {
            awaitingStop = nil
            send(.cancel)
            show(.ready)
            return
        }
        switch state.phase {
        case .processing:
            send(.cancel)
        case .recording:
            // Re-attach to an already-active host recording (e.g. after keyboard
            // extension reload while recording continued in the background).
            stage = .listening
            choice = state.feature
            if startedAt == nil { startedAt = now }
            if recordingDocumentID == nil { recordingDocumentID = input.documentIdentifier }
            show(.recording(state.level))
        default:
            guard let id = send(.start) else { return }
            insertion = nil
            pendingUndoCandidate = nil
            recoveryText = nil
            clearDictionaryLearningState(clearTracked: true)
            saved = nil
            cancelled = nil
            recordingDocumentID = input.documentIdentifier
            started = id
            stage = .choosing
            armHoldToTalk(pressedAt: now)
            choice = preferredChoice
            note = ""
            liveTranscript = ""
            levels = []
            startedAt = now
            show(.recording(0))
        }
    }

    private func armHoldToTalk(pressedAt: Date) {
        pressStartedAt = pressedAt
        isHoldToTalkActive = false
        holdHintTask?.cancel()
        let delayMs = max(50, Int((holdToTalkThreshold * 1000).rounded()))
        holdHintTask = Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(delayMs))
            guard let self, !Task.isCancelled, self.stage == .choosing else { return }
            self.isHoldToTalkActive = true
        }
    }

    private func disarmHoldToTalk() {
        holdHintTask?.cancel()
        holdHintTask = nil
        pressStartedAt = nil
        if isHoldToTalkActive {
            isHoldToTalkActive = false
        }
    }

    /// Selects the active feature from the mode switcher, applying immediately
    /// when idle or while listening.
    public func select(_ feature: DictationFeature) {
        preferredChoice = feature
        if stage != .choosing {
            choice = feature
        }
    }

    /// The finger lifted:
    /// - Short tap (< `holdToTalkThreshold`): stays in `.listening` (tap again to finish).
    /// - Long hold (>= `holdToTalkThreshold`): finishes recording immediately (hold-to-talk).
    /// - While `.listening`: finishes recording.
    public func release(at now: Date = Date()) {
        switch stage {
        case .choosing:
            let held = pressStartedAt.map { now.timeIntervalSince($0) } ?? 0
            let holdMs = max(0, Int((held * 1000).rounded()))
            let thresholdMs = max(1, Int((holdToTalkThreshold * 1000).rounded()))
            let isHold = holdMs >= thresholdMs
            disarmHoldToTalk()
            channel?.appendKeyboardDiagnostic(
                event: "kb.gesture",
                detail: "mode=\(isHold ? "hold" : "tap") holdMs=\(holdMs) feature=\(choice.rawValue)"
            )
            if isHold {
                finish()
            } else {
                stage = .listening
            }
        case .listening:
            finish()
        case nil:
            break
        }
    }

    /// Stops recording and has the app run the chosen feature.
    public func finish() {
        guard stage != nil else { return }
        stage = nil
        disarmHoldToTalk()
        activeInputDevice = nil
        connectingHintTask?.cancel()
        connectingHintTask = nil
        isConnectingMic = false
        noisyEnvironmentNudge = false
        if usingInKeyboardBackend, let backend = inKeyboardBackend {
            inKeyboardProcessing = true
            inKeyboardPolishDegraded = false
            rawSpeech = ""
            note = ""
            let selected = choice
            channel?.saveInKeyboardProcessing(InKeyboardProcessingState(
                feature: selected,
                documentID: recordingDocumentID?.uuidString,
                startedAt: Date(),
                rawSpeech: ""
            ))
            show(.processing(translating: selected == .translate))
            backend.finish(feature: selected) { [weak self] outcome in
                guard let self, self.usingInKeyboardBackend else { return }
                let wasStoppedByDismiss = self.inKeyboardStoppedByDismiss
                let wasResumedAfterDismiss = self.sessionWasResumedAfterDismiss
                let wasPolishDegraded = self.inKeyboardPolishDegraded
                self.usingInKeyboardBackend = false
                self.inKeyboardProcessing = false
                self.inKeyboardStoppedByDismiss = false
                self.inKeyboardPolishDegraded = false
                self.resetSlowPolishSkip()
                self.sessionWasResumedAfterDismiss = false
                self.rawSpeech = ""
                self.liveTranscript = ""
                self.channel?.clearInKeyboardProcessing()
                self.channel?.clearInterruptedInKeyboardRecording()
                self.channel?.clearActiveInKeyboardSpool()
                if !self.onScreen {
                    self.inKeyboardBackend?.onKeyboardDismiss()
                }
                switch outcome {
                case .success(let text):
                    let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
                    let dismissNote = wasStoppedByDismiss ? Self.dismissStoppedNote(language: self.language) : ""
                    if trimmed.isEmpty {
                        self.channel?.clearPendingInKeyboardResult()
                        self.channel?.appendKeyboardDiagnostic(event: "kb.webkit.empty")
                        let emptyMessage = Self.friendlyFailureMessage(for: "No speech was heard.", language: self.language)
                        self.inKeyboardError = emptyMessage
                        self.show(.failed(emptyMessage))
                    } else if wasPolishDegraded {
                        // Never auto-insert unpolished raw text; stash it so the user can retry Re-polish repeatedly or tap Insert Raw.
                        self.channel?.appendKeyboardDiagnostic(event: "kb.webkit.polish_degraded", detail: "chars=\(trimmed.count)")
                        self.inKeyboardError = nil
                        self.persistRecovery(trimmed, documentID: nil, note: nil, polishFailed: true)
                        self.failedPolishRawText = trimmed
                        self.note = ""
                        if wasResumedAfterDismiss || wasStoppedByDismiss {
                            self.showPausedWhileClosedPill = true
                        }
                        self.show(.ready)
                    } else if self.onScreen && self.input.isReadyForInput {
                        let sameField = !wasStoppedByDismiss
                            || (self.recordingDocumentID != nil && self.input.documentIdentifier == self.recordingDocumentID)
                        self.inKeyboardError = nil
                        if sameField {
                            self.channel?.clearPendingInKeyboardResult()
                            self.channel?.appendKeyboardDiagnostic(event: "kb.webkit.delivered", detail: "chars=\(trimmed.count)")
                            self.insert(trimmed, at: Field(self.input))
                        } else {
                            self.channel?.appendKeyboardDiagnostic(event: "kb.webkit.recovery", detail: "chars=\(trimmed.count) reason=field_changed")
                            let noteOpt = dismissNote.isEmpty ? nil : dismissNote
                            self.persistRecovery(trimmed, documentID: nil, note: noteOpt)
                        }
                        if wasResumedAfterDismiss || wasStoppedByDismiss {
                            self.showPausedWhileClosedPill = true
                        }
                        if !dismissNote.isEmpty && !wasResumedAfterDismiss && !wasStoppedByDismiss {
                            self.note = dismissNote
                        }
                        self.show(.ready)
                    } else {
                        self.channel?.appendKeyboardDiagnostic(event: "kb.webkit.recovery", detail: "chars=\(trimmed.count)")
                        self.inKeyboardError = nil
                        let noteOpt = dismissNote.isEmpty ? nil : dismissNote
                        self.persistRecovery(
                            trimmed,
                            documentID: self.recordingDocumentID?.uuidString,
                            note: noteOpt,
                            polishFailed: false
                        )
                        self.show(.ready)
                    }
                case .failure(let error):
                    let rawMessage = error.localizedDescription.isEmpty ? "Transcription failed." : error.localizedDescription
                    let message = Self.friendlyFailureMessage(for: rawMessage, language: self.language)
                    self.channel?.appendKeyboardDiagnostic(event: "kb.webkit.finish_error", detail: rawMessage)
                    self.syncRetryableInKeyboardTake(now: Date())
                    if self.retryableInKeyboardTake == nil,
                       let fallbackPCM = self.inKeyboardBackend?.snapshotCapturedPCM(),
                       !fallbackPCM.isEmpty {
                        let take = RetryableInKeyboardTake(
                            feature: selected,
                            documentID: self.recordingDocumentID?.uuidString,
                            errorMessage: message,
                            liveTranscript: self.liveTranscript
                        )
                        self.channel?.saveRetryableInKeyboardTake(take, pcm16: fallbackPCM)
                        self.retryableInKeyboardTake = take
                        self.saved = take.id
                    }
                    self.inKeyboardError = message
                    self.show(.failed(message))
                }
            }
            return
        }
        show(.processing(translating: choice == .translate))
        awaitingStop = send(.stop, feature: choice)
    }

    /// Cancels an active recording with its chosen feature.
    public func cancel() {
        guard stage != nil else { return }
        stage = nil
        disarmHoldToTalk()
        liveTranscript = ""
        rawSpeech = ""
        hadLiveTranscriptInCurrentTake = false
        activeInputDevice = nil
        connectingHintTask?.cancel()
        connectingHintTask = nil
        isConnectingMic = false
        noisyEnvironmentNudge = false
        recordingDocumentID = nil
        channel?.clearInterruptedInKeyboardRecording()
        channel?.clearActiveInKeyboardSpool()
        if usingInKeyboardBackend {
            inKeyboardBackend?.cancel()
            usingInKeyboardBackend = false
            inKeyboardProcessing = false
            refresh()
            return
        }
        cancelled = send(.cancel, feature: choice).map { ($0, Date()) }
        show(.ready)
    }

    /// Clears the recovery pill and removes persisted recovery state (and any failed-polish raw stash).
    public func dismissRecovery() {
        failedPolishRawText = nil
        note = ""
        clearPersistedRecovery(acknowledgeHost: true)
    }

    /// Inserts the recovered transcript (or stashed raw ASR text) at the current caret; keeps persisted recovery
    /// intact until insertion is confirmed (or re-persists if the host silently rejects).
    public func insertRecovery() {
        guard let text = recoveryText, !text.isEmpty, input.isReadyForInput else { return }
        recoveryText = nil
        failedPolishRawText = nil
        note = ""
        insert(text, at: Field(input), allowRetryAndRecovery: true, acknowledgeOnSuccess: true)
    }

    /// Runs the saved take again: uses in-keyboard `transcribeInterruptedPCM` for Route B
    /// failures, or sends `.retry` to the container app for Route A failures.
    public func retry() {
        if let persisted = channel?.peekRetryableInKeyboardTake() {
            let take = retryableInKeyboardTake ?? persisted.take
            guard let backend = inKeyboardBackend, backend.isAvailable else {
                return
            }
            retryableInKeyboardTake = take
            inKeyboardError = nil
            saved = nil
            rawSpeech = ""
            liveTranscript = ""
            usingInKeyboardBackend = true
            inKeyboardProcessing = true
            inKeyboardStoppedByDismiss = false
            inKeyboardPolishDegraded = false
            choice = take.feature
            recordingDocumentID = take.documentID.flatMap(UUID.init(uuidString:))
            channel?.saveInKeyboardProcessing(InKeyboardProcessingState(
                feature: take.feature,
                documentID: take.documentID,
                startedAt: Date(),
                rawSpeech: take.liveTranscript
            ))
            show(.processing(translating: take.feature == .translate))
            let started = backend.transcribeInterruptedPCM(
                persisted.pcm16,
                feature: take.feature,
                liveTranscript: take.liveTranscript
            ) { [weak self] outcome in
                guard let self, self.usingInKeyboardBackend else { return }
                let wasPolishDegraded = self.inKeyboardPolishDegraded
                self.usingInKeyboardBackend = false
                self.inKeyboardProcessing = false
                self.inKeyboardPolishDegraded = false
                self.rawSpeech = ""
                self.liveTranscript = ""
                self.channel?.clearInKeyboardProcessing()
                switch outcome {
                case .success(let text):
                    self.channel?.clearRetryableInKeyboardTake()
                    self.retryableInKeyboardTake = nil
                    let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
                    if trimmed.isEmpty {
                        self.channel?.clearPendingInKeyboardResult()
                        let emptyMessage = Self.friendlyFailureMessage(for: "No speech was heard.", language: self.language)
                        self.inKeyboardError = emptyMessage
                        self.show(.failed(emptyMessage))
                    } else if wasPolishDegraded {
                        self.inKeyboardError = nil
                        self.persistRecovery(trimmed, documentID: nil, note: nil, polishFailed: true)
                        self.failedPolishRawText = trimmed
                        self.note = ""
                        self.show(.ready)
                    } else if self.onScreen && self.input.isReadyForInput {
                        self.inKeyboardError = nil
                        let sameField = take.documentID == nil
                            || self.input.documentIdentifier?.uuidString == take.documentID
                        if sameField {
                            self.channel?.clearPendingInKeyboardResult()
                            self.insert(trimmed, at: Field(self.input))
                        } else {
                            self.persistRecovery(trimmed, documentID: nil, note: nil, polishFailed: false)
                        }
                        self.show(.ready)
                    } else {
                        self.inKeyboardError = nil
                        self.persistRecovery(
                            trimmed,
                            documentID: take.documentID,
                            note: nil,
                            polishFailed: false
                        )
                        self.show(.ready)
                    }
                case .failure(let error):
                    let rawMessage = error.localizedDescription.isEmpty ? "Transcription failed." : error.localizedDescription
                    let message = Self.friendlyFailureMessage(for: rawMessage, language: self.language)
                    let updated = RetryableInKeyboardTake(
                        id: take.id,
                        feature: take.feature,
                        documentID: take.documentID,
                        errorMessage: message,
                        liveTranscript: take.liveTranscript,
                        createdAt: take.createdAt
                    )
                    self.channel?.saveRetryableInKeyboardTake(updated, pcm16: persisted.pcm16)
                    self.retryableInKeyboardTake = updated
                    self.saved = updated.id
                    self.inKeyboardError = message
                    self.show(.failed(message))
                }
            }
            if !started {
                usingInKeyboardBackend = false
                inKeyboardProcessing = false
                retryableInKeyboardTake = take
                saved = take.id
                let friendly = Self.friendlyFailureMessage(for: take.errorMessage, language: language)
                inKeyboardError = friendly
                show(.failed(friendly))
            }
            return
        }
        guard let take = saved else { return }
        saved = nil
        show(.processing(translating: false))
        awaitingStop = send(.retry, take: take)
    }

    /// Deletes the saved take (either a persisted Route B take or a Route A host take).
    public func discardSaved() {
        if retryableInKeyboardTake != nil {
            retryableInKeyboardTake = nil
            channel?.clearRetryableInKeyboardTake()
            inKeyboardError = nil
            saved = nil
            cancelled = nil
            refresh()
            return
        }
        guard let take = saved else { return }
        saved = nil
        cancelled = nil
        send(.discard, take: take)
    }

    /// Opens the main Voxt app directly (from the top-left shortcut button).
    public func openMainApp() {
        openApp(DictationChannel.appURL)
    }

    /// Opens History in the app.
    public func openHistory() { openApp(DictationChannel.historyURL) }

    /// Opens the What's New / Update sheet directly in the main Voxt app.
    public func openUpdateInMainApp() {
        openApp(AppUpdateHintStore.updateURL)
    }

    /// Reads the cached 80-byte local hint (< 0.05 ms, zero network) and schedules a
    /// completely decoupled, lowest-priority (`.background`) 24h-throttled probe after the
    /// keyboard has remained idle for `updateProbeIdleDelay`. Any mic tap cancels it immediately.
    private func scheduleDecoupledUpdateHintCheck() {
        updateProbeTask?.cancel()
        updateProbeTask = nil
        guard let store = updateHintStore, currentBuildNumber > 0 else { return }

        let cachedVisible = store.load()?.visibleBuild(forCurrentBuild: currentBuildNumber)
        if availableUpdateBuild != cachedVisible {
            availableUpdateBuild = cachedVisible
        }
        guard channel != nil, stage == nil, !inKeyboardProcessing else { return }

        let probe = updateProbe
        let build = currentBuildNumber
        let idleDelay = updateProbeIdleDelay
        updateProbeTask = Task.detached(priority: .background) { [weak self] in
            try? await Task.sleep(for: idleDelay)
            guard !Task.isCancelled else { return }
            let stillIdle = await MainActor.run { [weak self] () -> Bool in
                guard let self else { return false }
                return self.onScreen && self.stage == nil && !self.inKeyboardProcessing
            }
            guard stillIdle, !Task.isCancelled else { return }
            let visible = await probe.probeIfStale(store: store, currentBuild: build)
            guard !Task.isCancelled else { return }
            await MainActor.run { [weak self] in
                guard let self, self.onScreen, self.stage == nil else { return }
                if self.availableUpdateBuild != visible {
                    self.availableUpdateBuild = visible
                }
            }
        }
    }

    /// Responds when sustained loud ambient noise drowns raw in-keyboard capture with
    /// zero live transcript:
    /// - If the container app host is already alive in the background, silently switches
    ///   to Route A (hardware VoiceProcessingIO) in place with zero app jump.
    /// - If the host is offline, shows a non-intrusive early nudge instead of hijacking
    ///   the user out of their current app mid-thought.
    private func escalateNoisyInKeyboardCapture() {
        guard usingInKeyboardBackend,
              stage != nil,
              liveTranscript.isEmpty,
              let channel else {
            return
        }
        if let state = channel.state(), state.isAlive(at: Date()) {
            let currentChoice = choice
            inKeyboardError = nil
            noisyEnvironmentNudge = false
            preferRouteAWhileHostAlive = true
            inKeyboardBackend?.cancel()
            inKeyboardBackend?.onKeyboardDismiss()
            usingInKeyboardBackend = false
            inKeyboardProcessing = false
            connectingHintTask?.cancel()
            connectingHintTask = nil
            isConnectingMic = false
            channel.clearInterruptedInKeyboardRecording()
            channel.clearActiveInKeyboardSpool()
            channel.appendKeyboardDiagnostic(event: "kb.webkit.auto_escalate_noisy", detail: "host_alive")
            if let id = send(.start) {
                insertion = nil
                recoveryText = nil
                clearDictionaryLearningState(clearTracked: true)
                saved = nil
                cancelled = nil
                recordingDocumentID = input.documentIdentifier
                started = id
                stage = .listening
                choice = currentChoice
                note = ""
                liveTranscript = ""
                activeInputDevice = nil
                levels = []
                startedAt = Date()
                show(.recording(0))
            } else {
                stage = nil
                refresh()
            }
        } else if !noisyEnvironmentNudge {
            noisyEnvironmentNudge = true
            channel.appendKeyboardDiagnostic(event: "kb.webkit.noisy_nudge")
        }
    }

    /// Invoked when the user taps the early noise nudge to open Voxt and activate
    /// hardware VoiceProcessingIO (Route A).
    public func acceptNoisyNudge() {
        guard let channel else {
            show(.needsFullAccess)
            return
        }
        let currentChoice = stage != nil ? choice : preferredChoice
        noisyEnvironmentNudge = false
        inKeyboardError = nil
        preferRouteAWhileHostAlive = true
        inKeyboardBackend?.cancel()
        inKeyboardBackend?.onKeyboardDismiss()
        usingInKeyboardBackend = false
        inKeyboardProcessing = false
        connectingHintTask?.cancel()
        connectingHintTask = nil
        isConnectingMic = false
        channel.clearInterruptedInKeyboardRecording()
        channel.clearActiveInKeyboardSpool()

        if let state = channel.state(), state.isAlive(at: Date()) {
            channel.appendKeyboardDiagnostic(event: "kb.webkit.noisy_nudge_accepted", detail: "host_alive")
            if let id = send(.start) {
                insertion = nil
                recoveryText = nil
                clearDictionaryLearningState(clearTracked: true)
                saved = nil
                cancelled = nil
                recordingDocumentID = input.documentIdentifier
                started = id
                stage = .listening
                choice = currentChoice
                note = ""
                liveTranscript = ""
                activeInputDevice = nil
                levels = []
                startedAt = Date()
                show(.recording(0))
            } else {
                stage = nil
                refresh()
            }
        } else {
            channel.appendKeyboardDiagnostic(event: "kb.webkit.noisy_nudge_accepted", detail: "open_app")
            stage = nil
            liveTranscript = ""
            activeInputDevice = nil
            channel.setPendingAutoRecord(PendingAutoRecord(feature: currentChoice, preferHostMic: true))
            show(.off)
            openApp(DictationChannel.startURL)
        }
    }

    /// Cancels an in-flight stop or processing request without ever starting a
    /// new recording or opening the app if processing already finished.
    public func cancelProcessing() {
        // Always clear persisted Route B processing state so a lock-screen restart
        // never traps the user on "Finishing previous…" with a dead cancel button.
        channel?.clearInterruptedInKeyboardRecording()
        channel?.clearActiveInKeyboardSpool()
        channel?.clearInKeyboardProcessing()
        resetSlowPolishSkip()
        waitingMessage = ""
        rawSpeech = ""
        liveTranscript = ""
        hadLiveTranscriptInCurrentTake = false
        awaitingRepolishResult = false
        if isRepolishing {
            isRepolishing = false
            show(.ready)
            return
        }
        if usingInKeyboardBackend || inKeyboardProcessing {
            inKeyboardBackend?.cancel()
            usingInKeyboardBackend = false
            inKeyboardProcessing = false
            inKeyboardStoppedByDismiss = false
            inKeyboardPolishDegraded = false
            stage = nil
            refresh()
            return
        }
        if awaitingStop != nil {
            awaitingStop = nil
            send(.cancel)
            show(.ready)
            return
        }
        guard let channel, let state = channel.state(), state.isAlive(at: Date()) else {
            show(.ready)
            refresh()
            return
        }
        if state.phase == .processing {
            send(.cancel)
            show(.ready)
        } else {
            show(.ready)
            refresh()
        }
    }

    /// Cancels slow in-flight LLM cleanup and inserts the raw ASR transcript immediately.
    public func useRawNow() {
        resetSlowPolishSkip()
        if usingInKeyboardBackend || inKeyboardProcessing {
            let handled = inKeyboardBackend?.useRawNow() ?? false
            if handled {
                rawSpeech = ""
                liveTranscript = ""
            }
            return
        }
        guard case .processing = status else { return }
        send(.useRaw)
    }

    /// Re-runs LLM polish on the stashed raw text after a failed polish run. Repeatable:
    /// if a retry fails again, keeps both `Re-polish` and `Insert Raw` available and bumps
    /// `repolishFailureToken` for physical error shake + haptic feedback.
    public func repolishFailedTake() {
        guard let raw = failedPolishRawText, !isRepolishing else { return }
        if let backend = inKeyboardBackend, backend.isAvailable {
            isRepolishing = true
            note = ""
            show(.processing(translating: choice == .translate))
            let started = backend.repolishRawText(raw) { [weak self] outcome in
                guard let self else { return }
                self.isRepolishing = false
                switch outcome {
                case .success(let polished):
                    let trimmed = polished.trimmingCharacters(in: .whitespacesAndNewlines)
                    guard !trimmed.isEmpty else {
                        self.failedPolishRawText = raw
                        self.persistRecovery(raw, documentID: nil, note: nil, polishFailed: true)
                        self.note = ""
                        self.repolishFailureToken &+= 1
                        self.show(.ready)
                        return
                    }
                    self.deliverRepolishedText(trimmed)
                    self.show(.ready)
                case .failure:
                    self.failedPolishRawText = raw
                    self.persistRecovery(raw, documentID: nil, note: nil, polishFailed: true)
                    self.note = ""
                    self.repolishFailureToken &+= 1
                    self.show(.ready)
                }
            }
            if started { return }
            isRepolishing = false
            show(.ready)
        }
        if let channel, let state = channel.state(), state.isAlive(at: Date()), send(.repolish) != nil {
            isRepolishing = true
            awaitingRepolishResult = true
            note = ""
            show(.processing(translating: choice == .translate))
        }
    }

    private func updateRealtimeCapability(channel: DictationChannel) {
        let micCfg = channel.experimentalMicConfig()
        let nextSupports: Bool
        if inKeyboardBackend?.isAvailable == true {
            nextSupports = micCfg.map {
                KeyboardRealtimeStreamer.supports(config: $0, apiKey: "probe")
            } ?? false
        } else {
            nextSupports = (micCfg?.speechEngine != "remote")
                || (micCfg.map {
                    KeyboardRealtimeStreamer.supports(config: $0, apiKey: "probe")
                } ?? false)
        }
        if asrStreamsPartials != nextSupports {
            asrStreamsPartials = nextSupports
        }
    }

    private func scheduleSlowPolishSkipIfNeeded() {
        guard uiLab.slowPolishSkipEnabled,
              case .processing(translating: false) = status,
              canUseRawNow,
              !showSlowPolishSkip,
              slowPolishTimer == nil else {
            return
        }
        let delay = slowPolishDelay
        slowPolishTimer = Task { [weak self] in
            try? await Task.sleep(for: delay)
            guard !Task.isCancelled, let self else { return }
            self.slowPolishTimer = nil
            if case .processing(translating: false) = self.status,
               self.uiLab.slowPolishSkipEnabled,
               self.canUseRawNow {
                self.showSlowPolishSkip = true
            }
        }
    }

    private func resetSlowPolishSkip() {
        slowPolishTimer?.cancel()
        slowPolishTimer = nil
        if showSlowPolishSkip {
            lastSlowPolishSkipDismissedAt = currentDate()
            showSlowPolishSkip = false
        }
    }

    /// Maps raw transport/proxy exceptions and pipeline error strings into concise
    /// localized copy for the keyboard surface while diagnostics keep the verbatim string.
    public static func friendlyFailureMessage(for raw: String, language: String) -> String {
        let lower = raw.lowercased()
        let droppedMarkers = [
            "peer closed connection",
            "incomplete chunked read",
            "connection reset",
            "broken pipe",
            "unexpected eof",
            "network connection was lost",
            "connection aborted",
        ]
        if droppedMarkers.contains(where: { lower.contains($0) }) {
            return K("Connection dropped. Tap Retry.", language: language)
        }
        let unreachableMarkers = [
            "cannot connect to host",
            "could not connect to the server",
            "connection refused",
        ]
        if unreachableMarkers.contains(where: { lower.contains($0) }) {
            return K("Couldn't reach server. Tap Retry.", language: language)
        }
        let timeoutMarkers = [
            "the request timed out",
            "request timed out",
            "timed out",
            "etimedout",
            "socket timeout",
            "gateway timeout",
            "deadline exceeded",
        ]
        if timeoutMarkers.contains(where: { lower.contains($0) }) {
            return K("Request timed out. Tap Retry.", language: language)
        }
        let noSpeechMarkers = [
            "no speech was heard",
            "no speech detected",
            "no voice detected",
            "speech not detected",
            "no valid audio",
            "no valid fragment",
            "empty audio",
            "empty transcript",
        ]
        if noSpeechMarkers.contains(where: { lower.contains($0) }) {
            return K("No speech was heard.", language: language)
        }
        let noisyMarkers = [
            "too noisy here",
            "open voxt for noise cancel",
        ]
        if noisyMarkers.contains(where: { lower.contains($0) }) {
            return K("Too noisy — open Voxt for noise cancel", language: language)
        }
        let missingKeyMarkers = [
            "missing language model api key",
            "missing api key",
            "api key is missing",
        ]
        if missingKeyMarkers.contains(where: { lower.contains($0) }) {
            return K("Add the API key in Settings → Language models.", language: language)
        }
        let genericFailureMarkers = [
            "transcription failed",
            "in-keyboard capture is not configured",
            "invalid speech service endpoint",
            "speech service error",
        ]
        if genericFailureMarkers.contains(where: { lower.contains($0) }) {
            return K("Transcription failed.", language: language)
        }
        return raw
    }

    /// Formats a failure alert with an optional localized "Your recording is saved." suffix
    /// using one single language source and natural CJK/Latin punctuation spacing.
    public static func formattedSavedAlert(_ alert: String, saved: Bool, language: String) -> String {
        let localized = friendlyFailureMessage(for: alert, language: language)
        guard saved else { return localized }
        let suffix = K("Your recording is saved.", language: language)
        if let last = localized.last, "。！？".contains(last) {
            return localized + suffix
        }
        return localized + " " + suffix
    }

    private func syncLanguageIfNeeded(now: Date, force: Bool) {
        guard let channel else { return }
        guard force || now.timeIntervalSince(lastLanguageCheck) >= Self.languageRefreshInterval else { return }
        lastLanguageCheck = now
        guard let synced = channel.resolvedLanguage() else { return }
        if language != synced {
            language = synced
        }
    }

    /// Opens the Voxt app when no session is alive; otherwise refreshes state
    /// without starting an orphaned recording.
    public func activateApp() {
        guard let channel else {
            show(.needsFullAccess)
            return
        }
        if let backend = inKeyboardBackend, backend.isAvailable {
            refresh()
            return
        }
        if let state = channel.state(), state.isAlive(at: Date()) {
            refresh()
            return
        }
        channel.setPendingAutoRecord(PendingAutoRecord(feature: preferredChoice))
        openApp(DictationChannel.startURL)
    }

    /// Starts recording immediately when the user returns to the keyboard after
    /// tapping Speak while offline, eliminating the redundant second tap.
    private func maybeAutoStartAfterWake(now: Date) {
        guard onScreen,
              input.isReadyForInput,
              stage == nil,
              !inKeyboardProcessing,
              awaitingStop == nil,
              let channel,
              let state = channel.state(),
              state.isAlive(at: now),
              state.phase == .ready || state.phase == .done || state.phase == .failed,
              let pending = channel.consumePendingAutoRecord(now: now) else {
            return
        }
        guard let id = send(.start) else { return }
        if pending.preferHostMic {
            preferRouteAWhileHostAlive = true
        }
        insertion = nil
        undoArmedAfter = nil
        clearPersistedRecovery(acknowledgeHost: true)
        retryableInKeyboardTake = nil
        channel.clearRetryableInKeyboardTake()
        showPausedWhileClosedPill = false
        sessionWasResumedAfterDismiss = false
        clearDictionaryLearningState(clearTracked: true)
        saved = nil
        cancelled = nil
        preferredChoice = pending.feature
        choice = pending.feature
        recordingDocumentID = input.documentIdentifier
        started = id
        stage = .listening
        note = ""
        liveTranscript = ""
        levels = []
        startedAt = now
        show(.recording(0))
    }

    /// Inserts the newly polished result once cleanly (since failed runs never auto-insert raw text),
    /// or stores it in the recovery strip when the keyboard is off-screen.
    private func deliverRepolishedText(_ polished: String) {
        failedPolishRawText = nil
        note = ""
        clearPersistedRecovery(acknowledgeHost: false)
        if onScreen && input.isReadyForInput {
            insert(polished, at: Field(input), allowRetryAndRecovery: true, acknowledgeOnSuccess: true)
        } else {
            persistRecovery(polished, documentID: nil, note: nil, polishFailed: false)
        }
    }

    /// Reads a pending in-keyboard result from memory or persisted App Group storage
    /// WITHOUT deleting it from disk until explicitly inserted, dismissed, or replaced.
    private func peekPendingInKeyboardResult() -> PendingInKeyboardResult? {
        if let mem = pendingInKeyboardResult {
            return PendingInKeyboardResult(
                text: mem.text,
                documentID: mem.documentID?.uuidString,
                note: mem.note,
                polishFailed: mem.polishFailed
            )
        }
        return channel?.peekPendingInKeyboardResult()
    }

    private func persistRecovery(_ text: String, documentID: String?, note: String? = nil, polishFailed: Bool = false) {
        let docUUID = documentID.flatMap(UUID.init(uuidString:))
        pendingInKeyboardResult = (text: text, documentID: docUUID, note: note, polishFailed: polishFailed)
        channel?.savePendingInKeyboardResult(
            PendingInKeyboardResult(text: text, documentID: documentID, note: note, polishFailed: polishFailed)
        )
        recoveryText = text
    }

    private func clearPersistedRecovery(acknowledgeHost: Bool) {
        recoveryText = nil
        pendingInKeyboardResult = nil
        channel?.clearPendingInKeyboardResult()
        if acknowledgeHost && lastTyped > 0 {
            try? channel?.acknowledge(lastTyped)
        }
    }

    private func syncRetryableInKeyboardTake(now: Date) {
        guard let persisted = channel?.peekRetryableInKeyboardTake(now: now) else {
            retryableInKeyboardTake = nil
            return
        }
        retryableInKeyboardTake = persisted.take
        saved = persisted.take.id
        inKeyboardError = persisted.take.errorMessage
    }

    public enum ReturnKeyLabel: Sendable {
        case send
        case search
        case go
        case done
        case next
    }

    public static func returnKeyTitle(for label: ReturnKeyLabel, language: String) -> String {
        switch label {
        case .send:
            return K("Send", language: language)
        case .search:
            return K("Search", language: language)
        case .go:
            return K("Go", language: language)
        case .done:
            return K("Done", language: language)
        case .next:
            return K("Next", language: language)
        }
    }

    private static func K(_ key: String, language: String) -> String {
        AppLocalization.string(key, in: Bundle.module, language: language)
    }

    private static func dismissResumedNote(language: String) -> String {
        K("Paused while closed", language: language)
    }

    public func dismissPausedWhileClosedPill() {
        showPausedWhileClosedPill = false
    }

    public func openKeyboardMicSettings() {
        showPausedWhileClosedPill = false
        openApp(DictationChannel.keyboardMicSettingsURL)
    }

    public func openLocalModelsToCompile() {
        openApp(DictationChannel.localModelsCompileURL)
    }

    private static func dismissStoppedNote(language: String) -> String {
        K("Recording stopped when keyboard closed.", language: language)
    }

    private static func dismissSavedToHistoryNote(language: String) -> String {
        K("Recording stopped when keyboard closed — saved in History.", language: language)
    }

    /// Transcribes (or rescues to History) pre-dismiss PCM audio left on disk when iOS killed
    /// Auto-resumes and stitches any paused pre-dismiss Route B recording into ONE continuous
    /// recording when the keyboard reopens (regardless of short or long pause), showing an honest
    /// notice that the mic pauses while dismissed. If starting the mic fails, falls back cleanly
    /// to transcribing or rescuing the captured pre-dismiss PCM so zero speech is ever lost.
    private func finishOrRescueInterruptedInKeyboardRecording(now: Date) {
        guard stage == nil, !inKeyboardProcessing, input.isReadyForInput else { return }
        guard let interrupted = channel?.peekInterruptedInKeyboardRecording(now: now, maxAge: 3600) else {
            return
        }
        guard interrupted.pcm16.count >= DictationChannel.minimumRescuablePCMBytes else {
            channel?.commitInterruptedInKeyboardRecordingConsumed()
            return
        }
        guard let backend = inKeyboardBackend, backend.isAvailable else {
            // Keep files intact on disk while Keychain finishes loading asynchronously.
            return
        }
        let feature = interrupted.recording.feature
        let originalDocumentID = interrupted.recording.documentID
        preferredChoice = feature

        // Unified auto-resume & stitch: prepend captured PCM + live transcript and resume capture.
        backend.prependPrefixPCM(interrupted.pcm16)
        backend.prependPrefixTranscript(interrupted.recording.liveTranscript)
        let resumedOK = startInKeyboardCapture(
            using: backend,
            resumedFrom: interrupted.recording,
            pressedAt: now,
            initialSpoolPCM: interrupted.pcm16
        )
        if resumedOK {
            channel?.commitInterruptedInKeyboardRecordingConsumed()
            sessionWasResumedAfterDismiss = true
            note = Self.dismissResumedNote(language: language)
            let gapMs = max(0, Int(now.timeIntervalSince(interrupted.recording.interruptedAt) * 1000))
            channel?.appendKeyboardDiagnostic(
                event: "kb.webkit.auto_resume",
                detail: "prefixBytes=\(interrupted.pcm16.count) gapMs=\(gapMs)"
            )
            return
        }

        // Mic start refused -> clear prefix and fall back cleanly to offline transcribe or History rescue.
        backend.prependPrefixPCM(Data())
        backend.prependPrefixTranscript("")
        choice = feature
        recordingDocumentID = originalDocumentID.flatMap(UUID.init(uuidString:))
        usingInKeyboardBackend = true
        inKeyboardProcessing = true
        inKeyboardStoppedByDismiss = true
        inKeyboardError = nil
        insertion = nil
        recoveryText = nil
        show(.processing(translating: feature == .translate))

        let started = backend.transcribeInterruptedPCM(
            interrupted.pcm16,
            feature: feature,
            liveTranscript: interrupted.recording.liveTranscript
        ) { [weak self] outcome in
            guard let self, self.usingInKeyboardBackend else { return }
            self.usingInKeyboardBackend = false
            self.inKeyboardProcessing = false
            self.inKeyboardStoppedByDismiss = false
            self.channel?.clearInKeyboardProcessing()
            self.channel?.clearActiveInKeyboardSpool()
            if !self.onScreen {
                self.inKeyboardBackend?.onKeyboardDismiss()
            }
            switch outcome {
            case .success(let text):
                self.channel?.commitInterruptedInKeyboardRecordingConsumed()
                let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
                let stoppedNote = Self.dismissStoppedNote(language: self.language)
                if trimmed.isEmpty {
                    self.channel?.appendKeyboardDiagnostic(event: "kb.webkit.interrupted_empty")
                    let emptyMessage = Self.friendlyFailureMessage(for: "No speech was heard.", language: self.language)
                    self.inKeyboardError = emptyMessage
                    self.show(.failed(emptyMessage))
                } else if self.onScreen && self.input.isReadyForInput {
                    let sameField = originalDocumentID == nil
                        || self.input.documentIdentifier?.uuidString == originalDocumentID
                    self.inKeyboardError = nil
                    if sameField {
                        self.channel?.appendKeyboardDiagnostic(event: "kb.webkit.interrupted_delivered", detail: "chars=\(trimmed.count)")
                        self.insert(trimmed, at: Field(self.input))
                    } else {
                        self.channel?.appendKeyboardDiagnostic(event: "kb.webkit.interrupted_recovery", detail: "chars=\(trimmed.count) reason=field_changed")
                        self.persistRecovery(trimmed, documentID: nil, note: stoppedNote)
                    }
                    self.note = stoppedNote
                    self.show(.ready)
                } else {
                    self.channel?.appendKeyboardDiagnostic(event: "kb.webkit.interrupted_recovery", detail: "chars=\(trimmed.count)")
                    self.inKeyboardError = nil
                    self.persistRecovery(trimmed, documentID: originalDocumentID, note: stoppedNote)
                    self.show(.ready)
                }
            case .failure(let error):
                let rescued = self.channel?.rescueInterruptedRecordingToPendingHistory(now: Date(), forceEvenIfFresh: true) ?? false
                let rawMessage = error.localizedDescription.isEmpty ? "Transcription failed." : error.localizedDescription
                let message = Self.friendlyFailureMessage(for: rawMessage, language: self.language)
                self.channel?.appendKeyboardDiagnostic(
                    event: "kb.webkit.interrupted_failed",
                    detail: "rescued=\(rescued) err=\(rawMessage)"
                )
                self.note = Self.dismissSavedToHistoryNote(language: self.language)
                self.inKeyboardError = message
                self.show(.failed(message))
            }
        }

        if started {
            channel?.appendKeyboardDiagnostic(
                event: "kb.webkit.transcribe_interrupted",
                detail: "bytes=\(interrupted.pcm16.count) feature=\(feature.rawValue)"
            )
        } else {
            usingInKeyboardBackend = false
            inKeyboardProcessing = false
            inKeyboardStoppedByDismiss = false
            let rescued = channel?.rescueInterruptedRecordingToPendingHistory(now: now, forceEvenIfFresh: true) ?? false
            if rescued {
                note = Self.dismissSavedToHistoryNote(language: language)
            }
            channel?.appendKeyboardDiagnostic(
                event: "kb.webkit.interrupted_rescued",
                detail: "bytes=\(interrupted.pcm16.count) rescued=\(rescued)"
            )
            show(.ready)
        }
    }

    /// Starts an experimental in-keyboard recording session with automatic fallback to Route A.
    private func startInKeyboardCapture(
        using backend: InKeyboardVoiceBackend,
        resumedFrom interrupted: InterruptedInKeyboardRecording? = nil,
        pressedAt now: Date = Date(),
        initialSpoolPCM: Data = Data()
    ) -> Bool {
        insertion = nil
        undoArmedAfter = nil
        clearPersistedRecovery(acknowledgeHost: true)
        retryableInKeyboardTake = nil
        channel?.clearRetryableInKeyboardTake()
        if interrupted == nil {
            showPausedWhileClosedPill = false
            sessionWasResumedAfterDismiss = false
        }
        clearDictionaryLearningState(clearTracked: true)
        saved = nil
        cancelled = nil
        note = ""
        liveTranscript = interrupted?.liveTranscript ?? ""
        activeInputDevice = nil
        isConnectingMic = false
        noisyEnvironmentNudge = false
        connectingHintTask?.cancel()
        let hintDelay = connectingHintDelay
        connectingHintTask = Task { [weak self] in
            try? await Task.sleep(for: hintDelay)
            guard let self, !Task.isCancelled, self.usingInKeyboardBackend, self.stage != nil else { return }
            self.isConnectingMic = true
        }
        if !levels.isEmpty { levels = [] }
        startedAt = interrupted?.startedAt ?? Date()
        recordingDocumentID = input.documentIdentifier ?? interrupted?.documentID.flatMap(UUID.init(uuidString:))
        choice = interrupted?.feature ?? preferredChoice
        stage = interrupted != nil ? .listening : .choosing
        if interrupted == nil {
            armHoldToTalk(pressedAt: now)
        } else {
            disarmHoldToTalk()
        }
        usingInKeyboardBackend = true
        inKeyboardProcessing = false
        show(.recording(0))

        channel?.appendKeyboardDiagnostic(event: "kb.webkit.start")
        backend.setStartedHandler { [weak self] in
            guard let self, self.usingInKeyboardBackend else { return }
            self.connectingHintTask?.cancel()
            self.connectingHintTask = nil
            if self.isConnectingMic {
                self.isConnectingMic = false
            }
        }
        backend.setPartialHandler { [weak self] partial in
            guard let self, self.usingInKeyboardBackend, self.stage != nil || self.inKeyboardProcessing else { return }
            let trimmed = partial.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty, self.noisyEnvironmentNudge {
                self.noisyEnvironmentNudge = false
            }
            if !trimmed.isEmpty, !self.hadLiveTranscriptInCurrentTake {
                self.hadLiveTranscriptInCurrentTake = true
            }
            if self.liveTranscript != trimmed {
                self.liveTranscript = trimmed
            }
        }
        backend.setInputDeviceHandler { [weak self] device in
            guard let self, self.usingInKeyboardBackend, self.stage != nil else { return }
            let trimmed = device?.trimmingCharacters(in: .whitespacesAndNewlines)
            let resolved = (trimmed?.isEmpty == false) ? trimmed : nil
            if self.activeInputDevice != resolved {
                self.activeInputDevice = resolved
            }
        }
        backend.setNoisyEnvironmentHandler { [weak self] in
            self?.escalateNoisyInKeyboardCapture()
        }
        let startedOK = backend.start(
            onLevel: { [weak self] level in
                guard let self, self.usingInKeyboardBackend, self.stage != nil else { return }
                self.connectingHintTask?.cancel()
                self.connectingHintTask = nil
                if self.isConnectingMic {
                    self.isConnectingMic = false
                }
                self.show(.recording(level))
            },
            onFailure: { [weak self] reason in
                guard let self, self.usingInKeyboardBackend else { return }
                self.connectingHintTask?.cancel()
                self.connectingHintTask = nil
                self.isConnectingMic = false
                self.noisyEnvironmentNudge = false
                self.usingInKeyboardBackend = false
                self.inKeyboardProcessing = false
                self.inKeyboardDisabledUntilRefresh = true
                self.stage = nil
                self.liveTranscript = ""
                self.activeInputDevice = nil
                self.note = reason
                _ = self.channel?.rescueInterruptedRecordingToPendingHistory(now: Date(), forceEvenIfFresh: true)
                self.channel?.appendKeyboardDiagnostic(event: "kb.webkit.error", detail: reason)
                // Automatic fallback to Route A: if the container app is alive, start
                // normal recording immediately; otherwise open Voxt to activate Route A cleanly.
                if let state = self.channel?.state(), state.isAlive(at: Date()) {
                    self.channel?.appendKeyboardDiagnostic(event: "kb.webkit.fallback_route_a", detail: "host_alive")
                    if let id = self.send(.start) {
                        self.recordingDocumentID = self.input.documentIdentifier
                        self.started = id
                        self.stage = .listening
                        self.choice = self.preferredChoice
                        if !self.levels.isEmpty { self.levels = [] }
                        self.startedAt = Date()
                        self.show(.recording(0))
                    } else {
                        self.refresh()
                    }
                } else {
                    self.channel?.appendKeyboardDiagnostic(event: "kb.webkit.fallback_route_a", detail: "open_app")
                    self.show(.off)
                    self.openApp(DictationChannel.startURL)
                }
            }
        )
        if !startedOK {
            usingInKeyboardBackend = false
            stage = nil
            return false
        }
        let spoolMeta = InterruptedInKeyboardRecording(
            feature: choice,
            documentID: recordingDocumentID?.uuidString,
            startedAt: startedAt ?? now,
            interruptedAt: now,
            liveTranscript: liveTranscript
        )
        channel?.beginActiveInKeyboardSpool(metadata: spoolMeta, initialPCM: initialSpoolPCM)
        return true
    }

    public func type(_ text: String) {
        verifyInsertionTask?.cancel()
        verifyInsertionTask = nil
        updateProbeTask?.cancel()
        updateProbeTask = nil
        insertion = nil
        pendingUndoCandidate = nil
        input.insertText(text)
    }

    public func deleteBackward() {
        verifyInsertionTask?.cancel()
        verifyInsertionTask = nil
        updateProbeTask?.cancel()
        updateProbeTask = nil
        insertion = nil
        pendingUndoCandidate = nil
        input.deleteBackward()
    }

    /// The host can report our own insertion as a change, or echo delayed read-back asynchronously.
    public func fieldChanged(now: Date = Date()) {
        let current = Field(input)
        if var active = insertion {
            if current != active.after {
                let transientEmptyReadBack = current.id == active.after.id
                    && current.before == nil
                    && current.after == nil
                    && current.selected == nil
                let hostTrimmedSameCaret = current.id == active.after.id
                    && current.selected?.isEmpty != false
                    && current.after == active.after.after
                    && Self.answerAtCaret(readBack: current.before, answer: active.text)
                if transientEmptyReadBack {
                    // Ignore transient empty proxy read-back during keyboard layout transitions.
                } else if hostTrimmedSameCaret {
                    active.after = current
                    insertion = active
                } else {
                    self.insertion = nil
                }
            }
        } else if let candidate = pendingUndoCandidate {
            if now.timeIntervalSince(candidate.insertedAt) > 3.0 || current.id != candidate.documentID {
                pendingUndoCandidate = nil
            } else if current.selected?.isEmpty != false,
                      Self.answerAtCaret(readBack: current.before, answer: candidate.text) {
                insertion = Insertion(text: candidate.text, replaced: candidate.replaced, after: current)
                pendingUndoCandidate = nil
            }
        }
        checkForDictionaryCorrection(now: now)
    }

    /// Saves the currently suggested edit-to-dictionary correction and queues it
    /// to the container app so the very next dictation uses the learned term.
    public func acceptDictionarySuggestion() {
        guard let suggestion = dictionarySuggestion else { return }
        channel?.appendLearnedTerm(suggestion)
        channel?.clearDeferredCorrection(term: suggestion.term)
        dictionarySuggestion = nil
        clearTrackedInsertion()
        learnedNoticeTask?.cancel()
        learnedDictionaryTerm = suggestion.term
        let duration = learnedNoticeDuration
        learnedNoticeTask = Task { [weak self] in
            try? await Task.sleep(for: duration)
            guard let self, !Task.isCancelled else { return }
            if self.learnedDictionaryTerm == suggestion.term {
                self.learnedDictionaryTerm = nil
            }
        }
    }

    /// Dismisses the current dictionary suggestion without adding it.
    public func dismissDictionarySuggestion() {
        if let suggestion = dictionarySuggestion {
            channel?.clearDeferredCorrection(term: suggestion.term)
        }
        dictionarySuggestion = nil
        clearTrackedInsertion()
    }

    /// Inspects the current text field against the most recent tracked insertion
    /// using the 3-tier dictionary filter (proper nouns/OOV immediately, CJK homophones
    /// immediately, ordinary words only after repeated corrections).
    public func checkForDictionaryCorrection(now: Date = Date()) {
        guard stage == nil, !inKeyboardProcessing, input.isReadyForInput else { return }
        guard let tracked = channel?.trackedInsertion() ?? localTrackedInsertion else { return }
        if now.timeIntervalSince(tracked.insertedAt) > 300 {
            clearTrackedInsertion()
            if dictionarySuggestion != nil { dictionarySuggestion = nil }
            return
        }
        let currentDocID = input.documentIdentifier?.uuidString
        let decision = DictionaryLearner.evaluateCorrectionInField(
            tracked: tracked,
            beforeCaret: input.documentContextBeforeInput,
            afterCaret: input.documentContextAfterInput,
            currentDocumentID: currentDocID,
            now: now,
            knownTerms: channel?.knownTerms() ?? [],
            priorRepeatCount: { [weak self] key in
                self?.channel?.correctionCount(for: key, now: now) ?? 0
            }
        )
        switch decision {
        case .suggest(let suggestion):
            if dictionarySuggestion != suggestion {
                learnedNoticeTask?.cancel()
                learnedDictionaryTerm = nil
                dictionarySuggestion = suggestion
            }
        case .deferUntilRepeated(let suggestion):
            // Record silently once and clear tracked insertion so cursor moves
            // in the same dictation never double-count the same edit.
            channel?.recordDeferredCorrection(term: suggestion.term, now: now)
            clearTrackedInsertion()
        case .ignore:
            break
        }
    }

    private func recordTrackedInsertion(text: String, beforeInsertion: String?, documentID: UUID?) {
        let tracked = TrackedInsertion(
            text: text,
            prefixAnchor: DictionaryLearner.makePrefixAnchor(from: beforeInsertion),
            documentID: documentID?.uuidString
        )
        localTrackedInsertion = tracked
        channel?.saveTrackedInsertion(tracked)
        dictionarySuggestion = nil
    }

    private func clearTrackedInsertion() {
        localTrackedInsertion = nil
        channel?.clearTrackedInsertion()
    }

    private func clearDictionaryLearningState(clearTracked: Bool) {
        dictionarySuggestion = nil
        learnedNoticeTask?.cancel()
        learnedDictionaryTerm = nil
        if clearTracked {
            clearTrackedInsertion()
        }
    }

    /// Rechecks the caret because the host may not report a change.
    /// Restores replaced text, but the keyboard cannot reselect it.
    public func undo() {
        if let armedAfter = undoArmedAfter, currentDate() < armedAfter {
            return
        }
        undoArmedAfter = nil
        guard let insertion else { return }
        self.insertion = nil
        pendingUndoCandidate = nil
        failedPolishRawText = nil
        clearDictionaryLearningState(clearTracked: true)
        let field = Field(input)
        guard field.id == insertion.after.id, Self.answerAtCaret(readBack: field.before, answer: insertion.text),
              field.selected?.isEmpty != false else { return }
        for _ in 0..<insertion.text.count { input.deleteBackward() }
        if let replaced = insertion.replaced { input.insertText(replaced) }
    }

    private func insert(
        _ answer: String,
        at now: Field,
        allowRetryAndRecovery: Bool = true,
        acknowledgeOnSuccess: Bool = false
    ) {
        let text = answer
        verifyInsertionTask?.cancel()
        verifyInsertionTask = nil
        input.insertText(text)
        // Always record tracked insertion immediately so edit-to-dictionary works even
        // when the host app updates `documentContextBeforeInput` asynchronously (or when
        // starting from an empty field where `now.before == nil`).
        recordTrackedInsertion(text: text, beforeInsertion: now.before, documentID: now.id)
        let post = Field(input)
        if post.id == now.id, Self.answerAtCaret(readBack: post.before, answer: text), post.selected?.isEmpty != false {
            insertion = Insertion(text: text, replaced: now.selected?.isEmpty == false ? now.selected : nil, after: post)
            armUndoCooldownIfSkipRecentlyShown()
            pendingUndoCandidate = nil
            if acknowledgeOnSuccess {
                clearPersistedRecovery(acknowledgeHost: true)
            }
            return
        }
        insertion = nil
        pendingUndoCandidate = PendingUndoCandidate(
            text: text,
            replaced: now.selected?.isEmpty == false ? now.selected : nil,
            documentID: now.id,
            insertedAt: Date()
        )
        let hostUnchanged = (post == now) && !Self.answerAtCaret(readBack: post.before, answer: text)
        guard allowRetryAndRecovery, hostUnchanged else {
            if acknowledgeOnSuccess {
                clearPersistedRecovery(acknowledgeHost: true)
            }
            return
        }
        if now.before == nil && acknowledgeOnSuccess {
            clearPersistedRecovery(acknowledgeHost: true)
            return
        }
        let delay = insertionVerifyDelay
        verifyInsertionTask = Task { [weak self] in
            try? await Task.sleep(for: delay)
            guard let self, !Task.isCancelled else { return }
            let settled = Field(self.input)
            if settled.id == now.id, Self.answerAtCaret(readBack: settled.before, answer: text), settled.selected?.isEmpty != false {
                self.insertion = Insertion(text: text, replaced: now.selected?.isEmpty == false ? now.selected : nil, after: settled)
                self.armUndoCooldownIfSkipRecentlyShown()
                self.pendingUndoCandidate = nil
                if acknowledgeOnSuccess {
                    self.clearPersistedRecovery(acknowledgeHost: true)
                }
                return
            }
            // Only retry/recover when the host reported a readable non-nil context that
            // stayed identical (hosts with nil context can still accept text without read-back).
            guard now.before != nil, settled.before != nil else { return }
            if settled == now, self.onScreen, self.input.isReadyForInput {
                self.input.insertText(text)
                let retried = Field(self.input)
                if retried.id == now.id, Self.answerAtCaret(readBack: retried.before, answer: text), retried.selected?.isEmpty != false {
                    self.insertion = Insertion(text: text, replaced: now.selected?.isEmpty == false ? now.selected : nil, after: retried)
                    self.armUndoCooldownIfSkipRecentlyShown()
                    self.pendingUndoCandidate = nil
                    if acknowledgeOnSuccess {
                        self.clearPersistedRecovery(acknowledgeHost: true)
                    }
                    return
                }
                if retried == now {
                    self.clearTrackedInsertion()
                    self.channel?.appendKeyboardDiagnostic(event: "kb.insert.recovery", detail: "host_rejected_after_retry")
                    self.persistRecovery(text, documentID: now.id?.uuidString, note: nil)
                }
            } else if settled == now {
                self.clearTrackedInsertion()
                self.channel?.appendKeyboardDiagnostic(event: "kb.insert.recovery", detail: "not_on_screen_or_not_ready")
                self.persistRecovery(text, documentID: now.id?.uuidString, note: nil)
            }
        }
    }

    private func armUndoCooldownIfSkipRecentlyShown() {
        let now = currentDate()
        if let dismissedAt = lastSlowPolishSkipDismissedAt,
           now.timeIntervalSince(dismissedAt) < 1.5 {
            undoArmedAfter = now.addingTimeInterval(Self.undoPostSkipCooldown)
            lastSlowPolishSkipDismissedAt = nil
        } else {
            undoArmedAfter = nil
        }
    }

    /// True when the read-back puts the answer immediately before the
    /// caret. A host often reports only the text after the last sentence
    /// end or line break, so the read-back can be shorter than the
    /// answer: the shorter of the two strings must be a suffix of the
    /// longer one. A nil or empty read-back proves nothing and offers no
    /// Undo.
    static func answerAtCaret(readBack: String?, answer: String) -> Bool {
        guard let readBack, !readBack.isEmpty else { return false }
        if readBack.count >= answer.count {
            return readBack.hasSuffix(answer)
        }
        return answer.hasSuffix(readBack)
    }

    private func syncAudioInputSelection(state: DictationState?) {
        let backendInputs = inKeyboardBackend?.availableAudioInputs() ?? []
        let nextInputs = !backendInputs.isEmpty ? backendInputs : (state?.availableInputs ?? [])
        if availableInputs != nextInputs {
            availableInputs = nextInputs
        }
        let persisted = channel?.resolvedPreferredAudioInput(for: nextInputs)?.uid
        let nextPref = persisted ?? state?.preferredInputID
        if preferredInputID != nextPref {
            preferredInputID = nextPref
        }
    }

    /// Selects a microphone input (`nil` = Automatic) across BOTH Route B (in-keyboard WebKit
    /// make-before-break hot-swap) and Route A (host AVAudioSession hot-swap), preserving
    /// any active recording and live transcript on both success and failure.
    public func selectAudioInput(_ option: AudioInputOption?) {
        let pref = option.map {
            PreferredAudioInput(uid: $0.id, name: $0.name, isBuiltIn: $0.isBuiltIn)
        }
        try? channel?.setPreferredAudioInput(pref, for: availableInputs)
        if preferredInputID != option?.id {
            preferredInputID = option?.id
        }
        if usingInKeyboardBackend && stage != nil {
            inKeyboardBackend?.switchAudioInput(to: option) { [weak self] result in
                guard let self, self.usingInKeyboardBackend, self.stage != nil else { return }
                if case .success(let label) = result {
                    let trimmed = label?.trimmingCharacters(in: .whitespacesAndNewlines)
                    let resolved = (trimmed?.isEmpty == false) ? trimmed : nil
                    if self.activeInputDevice != resolved {
                        self.activeInputDevice = resolved
                    }
                }
            }
            return
        }
        if let state = channel?.state(), state.isAlive(at: Date()) {
            _ = send(.selectInput, inputID: option?.id)
        }
    }

    @discardableResult
    private func send(_ action: DictationCommand.Action, feature: DictationFeature? = nil, take: UUID? = nil, inputID: String? = nil) -> Int? {
        guard let channel else { return nil }
        let id = max(channel.command()?.id ?? 0, channel.state()?.command ?? 0) + 1
        // The app's heartbeat lasts 10 s: a start it reads later is one this keyboard already dropped.
        let deadline = action == .start ? Date().addingTimeInterval(10) : nil
        guard (try? channel.send(DictationCommand(id: id, action: action, feature: feature, take: take, deadline: deadline, inputID: inputID))) != nil else { return nil }
        return id
    }

    private func follow() {
        if onScreen {
            refresh(checkLanguage: false)
        }
    }

    /// Publishes a status only when it changes: the view is not redrawn
    /// on every poll.
    private func show(_ new: Status) {
        if status != new {
            status = new
        }
        if case .processing(translating: false) = new {
            scheduleSlowPolishSkipIfNeeded()
        } else {
            resetSlowPolishSkip()
        }
    }

    /// Reads the app's state: types a new answer, then shows the state.
    func refresh(checkLanguage: Bool = true) {
        guard let channel else {
            show(.needsFullAccess)
            return
        }
        let now = Date()
        syncLanguageIfNeeded(now: now, force: checkLanguage)
        if usingInKeyboardBackend {
            return
        }
        if let err = inKeyboardError {
            show(.failed(Self.friendlyFailureMessage(for: err, language: language)))
            return
        }
        if let backend = inKeyboardBackend, !backend.isAvailable {
            backend.teardown()
            inKeyboardDisabledUntilRefresh = false
        }
        if stage == nil && !inKeyboardProcessing {
            if recoveryText == nil, let pending = channel.peekPendingInKeyboardResult(now: now) {
                recoveryText = pending.text
                if let pendingNote = pending.note, !pendingNote.isEmpty {
                    note = pendingNote
                }
            }
            if let persisted = channel.peekInKeyboardProcessing(now: now) {
                waitingMessage = Self.K("Finishing previous…", language: language)
                if !persisted.rawSpeech.isEmpty && rawSpeech != persisted.rawSpeech {
                    rawSpeech = persisted.rawSpeech
                }
                show(.processing(translating: persisted.feature == .translate))
                return
            } else if waitingMessage == Self.K("Finishing previous…", language: language) {
                waitingMessage = ""
            }
        }
        let nextLab = channel.uiLabConfig()
        if uiLab != nextLab { uiLab = nextLab }
        updateRealtimeCapability(channel: channel)
        let state = channel.state()
        syncAudioInputSelection(state: state)
        let phase = state?.phase
        let phaseChanged = phase != lastPhase
        lastPhase = phase
        if phaseChanged {
            syncLanguageIfNeeded(now: now, force: true)
        }
        let waiting = state.map { $0.phase == .processing && $0.isAlive(at: now) ? $0.message : "" } ?? ""
        if waitingMessage != waiting { waitingMessage = waiting }
        let nextCompileNeeded: String? = {
            guard let state, stage == nil, state.phase != .recording, state.phase != .processing else { return nil }
            let trimmed = state.compileNeededModel?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            return trimmed.isEmpty ? nil : trimmed
        }()
        if compileNeededModel != nextCompileNeeded { compileNeededModel = nextCompileNeeded }
        if let state, idleTimeoutMinutes != state.idleTimeoutMinutes {
            idleTimeoutMinutes = state.idleTimeoutMinutes
        }
        let micCfg = channel.experimentalMicConfig()
        let nextPausedForLocal = (micCfg?.enabled == true) && (micCfg?.speechEngine != "remote")
        if inKeyboardMicPausedForLocalSpeech != nextPausedForLocal {
            inKeyboardMicPausedForLocalSpeech = nextPausedForLocal
        }
        let nextClosedByIdle = (state?.phase == .off) ? (state?.closedByIdleTimeout ?? false) : false
        if closedByIdleTimeout != nextClosedByIdle {
            closedByIdleTimeout = nextClosedByIdle
        }
        guard let state else {
            if retryableInKeyboardTake == nil, saved != nil { saved = nil }
            show((inKeyboardBackend?.isAvailable == true || recoveryText != nil) ? .ready : .off)
            return
        }
        if state.resultID < lastTyped {
            lastTyped = state.resultID // the app's state started over
        }
        if state.resultID > lastTyped {
            if awaitingRepolishResult && !state.result.isEmpty {
                awaitingRepolishResult = false
                isRepolishing = false
                lastTyped = state.resultID
                if state.polishFailed {
                    failedPolishRawText = state.result
                    persistRecovery(state.result, documentID: nil, note: nil, polishFailed: true)
                    note = ""
                    repolishFailureToken &+= 1
                } else {
                    deliverRepolishedText(state.result)
                }
                try? channel.acknowledge(state.resultID)
                recordingDocumentID = nil
                show(.ready)
            } else if !state.result.isEmpty && !input.isReadyForInput {
                // Defer consumption until textDocumentProxy is attached (e.g. viewDidAppear).
            } else if !state.result.isEmpty && pendingReturnCheck {
                pendingReturnCheck = false
                lastTyped = state.resultID
                if state.polishFailed {
                    persistRecovery(state.result, documentID: nil, note: nil, polishFailed: true)
                    failedPolishRawText = state.result
                    note = ""
                } else {
                    let sameField = recordingDocumentID != nil && input.documentIdentifier == recordingDocumentID
                    if sameField {
                        clearPersistedRecovery(acknowledgeHost: false)
                        let field = Field(input)
                        insert(state.result, at: field)
                        note = state.message
                    } else {
                        persistRecovery(
                            state.result,
                            documentID: nil,
                            note: state.message.isEmpty ? nil : state.message
                        )
                    }
                    failedPolishRawText = nil
                }
                try? channel.acknowledge(state.resultID)
                recordingDocumentID = nil
            } else {
                lastTyped = state.resultID
                if !state.result.isEmpty {
                    if state.polishFailed {
                        persistRecovery(state.result, documentID: nil, note: nil, polishFailed: true)
                        failedPolishRawText = state.result
                        note = ""
                    } else {
                        clearPersistedRecovery(acknowledgeHost: false)
                        let field = Field(input)
                        insert(state.result, at: field)
                        failedPolishRawText = nil
                        note = state.message
                    }
                    try? channel.acknowledge(state.resultID)
                } else {
                    failedPolishRawText = nil
                    note = state.message
                }
                recordingDocumentID = nil
            }
        }
        guard state.isAlive(at: now) else {
            if retryableInKeyboardTake == nil, saved != nil { saved = nil }
            stage = nil
            liveTranscript = ""
            rawSpeech = ""
            activeInputDevice = nil
            awaitingStop = nil
            recordingDocumentID = nil
            if inKeyboardBackend?.isAvailable == true {
                show(.ready)
                return
            }
            show(state.phase == .off && !state.message.isEmpty ? .failed(state.message) : .off)
            return
        }
        if stage == nil && awaitingStop == nil && state.phase == .recording {
            // Re-attach seamlessly if the host is actively recording (e.g. after a
            // temporary keyboard dismissal or extension process restart).
            stage = .listening
            choice = state.feature
            if startedAt == nil { startedAt = now }
            if recordingDocumentID == nil { recordingDocumentID = input.documentIdentifier }
            started = state.command
        }
        if stage != nil {
            let ended = state.command >= started && [.processing, .done, .failed, .ready].contains(state.phase)
            if !ended {
                // The app may not have started yet: the recording shows from the press.
                if state.phase == .recording {
                    if levels.count >= Self.levelCount {
                        levels.removeFirst(levels.count - Self.levelCount + 1)
                    }
                    levels.append(state.level)
                    let nextPartial = state.partial ?? ""
                    if !nextPartial.isEmpty, !hadLiveTranscriptInCurrentTake {
                        hadLiveTranscriptInCurrentTake = true
                    }
                    if liveTranscript != nextPartial {
                        liveTranscript = nextPartial
                    }
                    let nextDevice = state.inputDevice?.trimmingCharacters(in: .whitespacesAndNewlines)
                    let resolvedDevice = (nextDevice?.isEmpty == false) ? nextDevice : nil
                    if activeInputDevice != resolvedDevice {
                        activeInputDevice = resolvedDevice
                    }
                    show(.recording(state.level))
                } else {
                    if !liveTranscript.isEmpty { liveTranscript = "" }
                    if activeInputDevice != nil { activeInputDevice = nil }
                    show(.recording(0))
                }
                return
            }
            stage = nil // the app ended it (an interruption, a failure): show what it says
            if state.phase != .processing && !liveTranscript.isEmpty { liveTranscript = "" }
            if activeInputDevice != nil { activeInputDevice = nil }
        }
        if state.phase == .processing {
            if let nextPartial = state.partial, !nextPartial.isEmpty, liveTranscript != nextPartial {
                liveTranscript = nextPartial
            }
            let nextRaw = state.rawSpeech ?? ""
            if rawSpeech != nextRaw {
                rawSpeech = nextRaw
            }
        } else {
            if !liveTranscript.isEmpty { liveTranscript = "" }
            if !rawSpeech.isEmpty { rawSpeech = "" }
            if hadLiveTranscriptInCurrentTake { hadLiveTranscriptInCurrentTake = false }
            if awaitingRepolishResult && (state.phase == .failed || state.phase == .off) {
                awaitingRepolishResult = false
                isRepolishing = false
            }
        }
        if let id = awaitingStop {
            if state.command < id {
                return // the app has not handled the stop: still shown as written
            }
            awaitingStop = nil
        }
        let showTake = state.phase == .failed || (state.phase == .ready && cancelled.map {
            state.command >= $0.command && now.timeIntervalSince($0.at) < keptNotice
        } == true)
        let take = showTake ? state.take : retryableInKeyboardTake?.id
        if saved != take { saved = take }
        switch state.phase {
        case .off: show(inKeyboardBackend?.isAvailable == true ? .ready : .off)
        case .ready, .done: show(.ready)
        case .recording: show(.recording(state.level))
        case .processing: show(.processing(translating: state.feature == .translate))
        case .failed: show(.failed(state.message))
        }
    }

    #if DEBUG
    /// Configures deterministic visual-audit state strictly for simulator screenshot/geometry tests.
    public func configureForVisualAudit(
        uiLab: UILabConfig = .dreamPreset,
        language: String = "zh-Hans",
        status: Status = .ready,
        stage: Stage? = nil,
        asrStreamsPartials: Bool = true,
        liveTranscript: String = "",
        rawSpeech: String = "",
        hadLiveTranscript: Bool = false,
        showPausedWhileClosed: Bool = false,
        canUndo: Bool = false,
        recoveryText: String? = nil,
        startedAt: Date? = nil
    ) {
        self.isVisualAuditLocked = true
        self.uiLab = uiLab
        self.language = language
        self.status = status
        self.stage = stage
        self.asrStreamsPartials = asrStreamsPartials
        self.liveTranscript = liveTranscript
        self.rawSpeech = rawSpeech
        self.hadLiveTranscriptInCurrentTake = hadLiveTranscript
        self.showPausedWhileClosedPill = showPausedWhileClosed
        self.canUndo = canUndo
        self.recoveryText = recoveryText
        self.startedAt = startedAt
    }
    #endif
}
