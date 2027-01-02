import Combine
import Foundation
import VoxtBridge

/// The app's side of the Voxt keyboard. A keyboard extension cannot
/// record, so the app holds the microphone in the background from the
/// moment it is opened (or the keyboard opens it, voxt://dictation) until
/// the user turns it off or the system ends the app. Meanwhile the
/// keyboard works in any app: the host runs each of its commands with its
/// own voice session (the same Go core steps as the Voice screen, which
/// has another) and publishes its state for the keyboard to show, and the
/// answer for it to type.
@MainActor
public final class DictationHost: ObservableObject {
    /// Whether the keyboard's session is on (the app holds the microphone).
    @Published public private(set) var active = false
    /// A keyboard take is recording or being processed.
    public var isBusy: Bool { session.isBusy }
    /// Human-readable reason if the most recent activation failed; nil once active.
    @Published public private(set) var lastError: String?
    /// Invoked whenever the keyboard extension queues one or more learned dictionary suggestions.
    public var onLearnedTerms: (([DictionarySuggestion]) -> Void)?
    /// Invoked whenever the keyboard extension queues completed in-keyboard dictations for History.
    public var onPendingHistory: (([(item: PendingKeyboardHistoryItem, pcm16: Data?)]) -> Void)?

    /// Take ID currently being recorded by the host's keyboard session, if any.
    public var activeTakeID: UUID? {
        session.activeTakeID
    }

    private let channel: DictationChannel
    /// The keyboard's: every change of it is the keyboard's.
    private let session: VoiceSession
    private let microphone: MicrophoneHolder
    private let microphoneAllowed: @Sendable () async -> Bool
    /// The app's message for a problem, in the app's language.
    private let describe: (SessionProblem) -> String
    /// Optional check for whether another Main App recording session is actively using the mic.
    private let isExternalRecordingActive: @MainActor () -> Bool
    private var explicitMainAppRecording: Bool? = nil
    /// The app's words for the local model a take waits for, "" when it waits for none.
    public var waitingMessage: () -> String = { "" }
    /// Name of the active downloaded local model that still needs foreground compilation, or nil.
    public var compileNeededModelProvider: () -> String? = { nil }
    /// Publishes an updated `compileNeededModel` state immediately to the keyboard.
    public func refreshCompileNeeded() {
        publish()
    }
    /// The microphone was let go after idleTimeout: iOS suspends an app in the background soon after.
    public var onIdleEnd: () -> Void = {}
    /// The keyboard came on screen while the session is on.
    public var onKeyboardAppeared: () -> Void = {}
    /// How often the app tells the keyboard it is there, how long each beat
    /// counts, how long an idle held session stays open, and how long an
    /// unacknowledged answer stays on disk.
    var beat: Duration = .seconds(2)
    var idleBeat: Duration = .seconds(8)
    var effectiveIdleBeat: Duration { min(idleBeat, beat * 4) }
    var beatLife: TimeInterval { max(10, Double(effectiveIdleBeat.components.seconds) * 3 + 2) }
    public var idleTimeout: Duration = .seconds(300)
    var preFirstUseGrace: Duration = .seconds(300)
    var resultRetention: Duration = .seconds(15)
    /// The longest recording for the keyboard: iOS may end the keyboard while it is away, and then nobody stops it.
    var maxRecordingDuration: Duration = .seconds(600)
    /// Short backoff before retrying a transient non-permission `hold()` failure
    /// (e.g. a previous foreground app like Codex still releasing its audio session
    /// during the app-switch animation).
    var holdRetryDelay: Duration = .milliseconds(150)

    private var state: DictationState
    private var lastCommand: Int
    private var lastAppeared: Date
    private var lastLevel = Date.distantPast
    private var resultPublishedAt: ContinuousClock.Instant?
    private var observation: DarwinObservation?
    private var heartbeat: Task<Void, Never>?
    private var turningOn: Task<Void, Never>?
    private var activationGeneration: UInt = 0
    private var pendingStart: Task<Void, Never>?
    private var pendingStopAfterStart = false
    private var watching: Set<AnyCancellable> = []

    deinit {
        heartbeat?.cancel()
        turningOn?.cancel()
        pendingStart?.cancel()
    }

    public init(channel: DictationChannel, session: VoiceSession, microphone: MicrophoneHolder,
                microphoneAllowed: @escaping @Sendable () async -> Bool, describe: @escaping (SessionProblem) -> String,
                isExternalRecordingActive: @escaping @MainActor () -> Bool = { false }) {
        self.channel = channel
        self.session = session
        self.microphone = microphone
        self.microphoneAllowed = microphoneAllowed
        self.describe = describe
        self.isExternalRecordingActive = isExternalRecordingActive
        // Commands and answers from before this launch are not run or typed again.
        lastCommand = channel.command()?.id ?? 0
        lastAppeared = channel.appeared() ?? .distantPast
        state = DictationState(phase: .off, resultID: channel.state()?.resultID ?? 0, command: lastCommand)
        session.$state.sink { [weak self] in self?.sessionChanged($0) }.store(in: &watching)
        session.$level.sink { [weak self] in self?.levelChanged($0) }.store(in: &watching)
        session.$liveTranscript.sink { [weak self] in self?.partialChanged($0) }.store(in: &watching)
        session.$activeInputDevice.sink { [weak self] device in
            self?.audioInputsChanged(device: .some(device), inputs: self?.session.availableInputs, preferredID: nil)
        }.store(in: &watching)
        session.$availableInputs.sink { [weak self] inputs in
            self?.audioInputsChanged(device: nil, inputs: inputs, preferredID: nil)
        }.store(in: &watching)
        session.$preferredInputID.sink { [weak self] prefID in
            self?.audioInputsChanged(device: nil, inputs: nil, preferredID: .some(prefID))
        }.store(in: &watching)
        publish()
    }

    /// Handles the keyboard's link: turns the session on. False when url
    /// is not the keyboard's.
    private var activityNonce: Int = 0

    @discardableResult
    public func open(_ url: URL) async -> Bool {
        guard DictationChannel.isStart(url) else { return false }
        await activate()
        return true
    }

    /// Turns the keyboard's session on: holds the microphone and listens
    /// for commands. The app opening and the keyboard's link can ask
    /// together: they share one turning on. If already marked active, re-verifies
    /// the held microphone engine and immediately publishes a fresh heartbeat so
    /// switching straight back to the keyboard never sees a stale state.
    private func holdWithTransientRetry() async throws {
        do {
            try await microphone.hold(onLost: { [weak self] in
                Task { @MainActor in self?.end() }
            })
        } catch {
            if (error as? RecorderError) == .microphoneDenied {
                throw error
            }
            let ns = error as NSError
            DiagnosticsLog.shared.record(.keyboard, "keyboard.host.hold_retry", fields: [
                "osStatus": String(ns.code),
                "err": String(error.localizedDescription.prefix(160)),
            ])
            microphone.release()
            try? await Task.sleep(for: holdRetryDelay)
            try await microphone.hold(onLost: { [weak self] in
                Task { @MainActor in self?.end() }
            })
        }
    }

    public func activate() async {
        if let existing = turningOn {
            await existing.value
            return
        }
        if active {
            let gen = activationGeneration
            do {
                try await holdWithTransientRetry()
                guard gen == activationGeneration && active else {
                    microphone.release()
                    return
                }
                lastError = nil
                activityNonce &+= 1
                state.closedByIdleTimeout = false
                if heartbeat == nil {
                    startHeartbeat()
                }
                publish()
                handleCommand()
            } catch {
                guard gen == activationGeneration && active else { return }
                end()
                fail(error as? RecorderError == .microphoneDenied ? .microphoneDenied : .other(error.localizedDescription))
            }
            return
        }
        let gen = activationGeneration
        let turning = Task { [weak self] in
            guard let self else { return }
            defer { self.turningOn = nil }
            await self.turnOn(generation: gen)
        }
        turningOn = turning
        await turning.value
    }

    private func turnOn(generation: UInt) async {
        guard await microphoneAllowed() else {
            guard generation == activationGeneration else { return }
            fail(.microphoneDenied)
            return
        }
        guard generation == activationGeneration else { return }
        do {
            try await holdWithTransientRetry()
        } catch {
            guard generation == activationGeneration else { return }
            fail(error as? RecorderError == .microphoneDenied ? .microphoneDenied : .other(error.localizedDescription))
            return
        }
        guard generation == activationGeneration else {
            microphone.release()
            return
        }
        active = true
        lastError = nil
        activityNonce &+= 1
        DiagnosticsLog.shared.record(.keyboard, "keyboard.host.active")
        observation = channel.observe(.command) { [weak self] in
            Task { @MainActor in self?.handleCommand() }
        }
        startHeartbeat()
        state.phase = .ready
        state.closedByIdleTimeout = false
        state.message = ""
        publish()
        handleCommand()
    }

    /// Turns the keyboard's session off and lets the microphone go.
    public func end(idleTimedOut: Bool = false) {
        activationGeneration &+= 1
        turningOn?.cancel()
        turningOn = nil
        pendingStart?.cancel()
        pendingStart = nil
        pendingStopAfterStart = false
        guard active else { return }
        DiagnosticsLog.shared.record(.keyboard, "keyboard.host.end", fields: [
            "phase": state.phase.rawValue,
            "idleTimedOut": idleTimedOut ? "true" : "false",
        ])
        active = false
        if session.state == .starting || session.state == .recording {
            session.cancel()
        }
        heartbeat?.cancel()
        heartbeat = nil
        observation = nil
        microphone.release()
        state.phase = .off
        state.closedByIdleTimeout = idleTimedOut
        state.level = 0
        state.partial = nil
        state.inputDevice = nil
        state.result = ""
        resultPublishedAt = nil
        state.message = "" // a last failure is not why it is off
        publish()
    }

    /// Publishes whether the Main App's own VoiceSession is actively recording/busy so the
    /// keyboard extension refuses competing WebKit `getUserMedia` capture.
    public func setMainAppRecording(_ recording: Bool) {
        // Combine `@Published` emits in `willSet`, so `isExternalRecordingActive()` may still read
        // the previous session state here; trust the explicit state pushed by `AppModel`.
        explicitMainAppRecording = recording
        channel.setMainAppRecording(recording)
        if state.mainAppRecording != recording {
            state.mainAppRecording = recording
            if active {
                publish()
            }
        }
    }

    /// Removes any lingering answer text from state.json plus persisted keyboard recovery
    /// and retry files (e.g. when clearing history or resetting all data).
    public func clearResult() {
        channel.clearPendingInKeyboardResult()
        channel.clearRetryableInKeyboardTake()
        guard !state.result.isEmpty || !(channel.state()?.result.isEmpty ?? true) else { return }
        state.result = ""
        resultPublishedAt = nil
        publish()
    }

    /// Stops offering a take handled in History or discarded by the keyboard.
    public func forget(_ id: UUID) {
        session.forget(id)
        if state.take == id {
            state.take = nil
            publish()
        }
    }

    /// Runs the keyboard's latest command, once, and drops acknowledged results from disk.
    func handleCommand() {
        let learned = channel.drainLearnedTerms()
        if !learned.isEmpty {
            onLearnedTerms?(learned)
        }
        let queuedHistory = channel.drainPendingHistory()
        if !queuedHistory.isEmpty {
            onPendingHistory?(queuedHistory)
        }
        if active, let at = channel.appeared(), at > lastAppeared {
            lastAppeared = at
            onKeyboardAppeared()
        }
        var changed = false
        if !state.result.isEmpty && channel.acknowledgedResultID() >= state.resultID {
            state.result = ""
            resultPublishedAt = nil
            changed = true
        }
        guard let command = channel.command(), command.id > lastCommand else {
            if changed {
                publish()
            }
            return
        }
        lastCommand = command.id
        state.command = command.id
        DiagnosticsLog.shared.record(.keyboard, "keyboard.command", fields: [
            "id": "\(command.id)",
            "action": command.action.rawValue,
            "feature": command.feature?.rawValue ?? "none",
        ])
        guard active else {
            publish()
            return
        }
        switch command.action {
        case .start where command.expired(at: Date()):
            DiagnosticsLog.shared.record(.keyboard, "keyboard.command.expired", fields: ["id": "\(command.id)"])
        case .start:
            if !session.isBusy && pendingStart == nil {
                session.feature = .transcribe // until the stop names it
                // Recording from now on: the keyboard must not read this
                // command's id beside the last answer's phase.
                state.phase = .recording
                state.take = nil
                state.result = ""
                resultPublishedAt = nil
                state.message = ""
                pendingStopAfterStart = false
                pendingStart = Task { [weak self] in
                    guard let self else { return }
                    defer { self.pendingStart = nil }
                    guard !Task.isCancelled else { return }
                    await self.session.start()
                    if self.pendingStopAfterStart {
                        self.pendingStopAfterStart = false
                        self.session.stop()
                    }
                }
            }
        case .stop:
            // The session reads the feature once the recording is recognised;
            // a stop before the recording runs stops it as soon as it does.
            let feature = command.feature ?? .transcribe
            session.feature = feature == .translate ? .translate : .transcribe
            state.feature = feature
            if pendingStart != nil && !session.isBusy {
                pendingStopAfterStart = true
            } else {
                session.stop()
            }
        case .cancel:
            if let feature = command.feature {
                session.feature = feature == .translate ? .translate : .transcribe
                state.feature = feature
            }
            pendingStart?.cancel()
            pendingStart = nil
            pendingStopAfterStart = false
            state.result = ""
            resultPublishedAt = nil
            session.cancel() // back to ready, through sessionChanged
        case .retry:
            if !session.isBusy, let id = command.take {
                state.phase = .processing
                state.take = nil
                state.result = ""
                resultPublishedAt = nil
                state.message = ""
                Task { await session.retry(id) }
            }
        case .discard:
            if let id = command.take, session.discard(id) {
                forget(id)
            }
        case .useRaw:
            session.useRawSpeechNow()
        case .repolish:
            if !session.isBusy {
                state.phase = .processing
                state.polishFailed = false
                state.result = ""
                resultPublishedAt = nil
                state.message = ""
                session.repolishLastResult()
            }
        case .selectInput:
            let inputID = command.inputID
            Task { @MainActor [weak self] in
                await self?.session.selectAudioInput(inputID)
                self?.audioInputsChanged()
            }
        }
        publish()
    }

    private func audioInputsChanged(
        device: String?? = nil,
        inputs: [AudioInputOption]? = nil,
        preferredID: String?? = nil
    ) {
        if let inputs {
            state.availableInputs = inputs
        } else {
            state.availableInputs = session.availableInputs
        }
        if let preferredID {
            state.preferredInputID = preferredID
        } else {
            state.preferredInputID = session.preferredInputID
        }
        if state.phase == .recording {
            if let device {
                state.inputDevice = device
            } else {
                state.inputDevice = session.activeInputDevice
            }
        }
        if active {
            publish(
                overrideInputs: state.availableInputs,
                overridePreferredID: .some(state.preferredInputID)
            )
        }
    }

    /// Mirrors the session into the keyboard's state.
    private func sessionChanged(_ new: SessionState) {
        guard active else { return }
        switch new {
        case .idle:
            state.phase = .ready
            state.take = session.kept
            state.partial = nil
            state.rawSpeech = nil
            state.inputDevice = nil
            state.polishFailed = false
        case .starting, .recording, .paused:
            state.phase = .recording
            state.take = nil
            state.rawSpeech = nil
            state.inputDevice = session.activeInputDevice
            state.polishFailed = false
        case .recognizing:
            state.phase = .processing
            state.take = nil
            // Keep existing live transcript visible while recognizing finishes.
            state.rawSpeech = nil
            state.inputDevice = nil
            state.result = ""
            state.polishFailed = false
            resultPublishedAt = nil
            state.feature = session.feature == .translate ? .translate : .transcribe
            state.level = 0
        case .composing:
            state.phase = .processing
            state.take = nil
            // Keep existing live transcript visible and publish raw ASR speech so the user can skip LLM cleanup.
            state.rawSpeech = session.speech.isEmpty ? state.partial : session.speech
            state.inputDevice = nil
            state.result = ""
            state.polishFailed = false
            resultPublishedAt = nil
            state.feature = session.feature == .translate ? .translate : .transcribe
            state.level = 0
        case .done:
            state.take = nil
            state.partial = nil
            state.rawSpeech = nil
            state.inputDevice = nil
            // The session sets its result before its state.
            state.result = session.result
            state.resultID += 1
            resultPublishedAt = state.result.isEmpty ? nil : ContinuousClock().now
            let warn = session.warningProblem
            state.message = warn.map(describe) ?? ""
            state.polishFailed = (warn != nil && !state.result.isEmpty)
            state.phase = .done
        case .failed(let problem):
            state.take = session.kept
            state.partial = nil
            state.rawSpeech = nil
            state.inputDevice = nil
            state.polishFailed = false
            state.message = describe(problem)
            state.phase = .failed
        }
        if state.phase != .done && state.phase != .failed {
            state.message = state.phase == .ready ? "" : waitingMessage()
        }
        publish()
    }

    /// A local model started or finished loading: the take in progress says so.
    public func localReadinessChanged() {
        guard active, state.phase == .recording || state.phase == .processing else { return }
        let message = waitingMessage()
        guard state.message != message else { return }
        state.message = message
        publish()
    }

    private static let maxPublishedPartialChars = 240

    /// Passes the live streaming partial transcript on while recording,
    /// capped to the trailing 240 characters so `state.json` stays tiny.
    private func partialChanged(_ text: String) {
        guard active, state.phase == .recording else { return }
        let next: String?
        if text.isEmpty {
            next = nil
        } else if text.count > Self.maxPublishedPartialChars {
            next = String(text.suffix(Self.maxPublishedPartialChars))
        } else {
            next = text
        }
        guard state.partial != next else { return }
        state.partial = next
        publish()
    }

    /// Minimum interval between Route A level publishes (10 Hz) so the keyboard
    /// waveform breathes smoothly without excessive `state.json` disk rewrites.
    public static let levelPublishInterval: TimeInterval = 0.10

    private func levelChanged(_ level: Float) {
        guard active, state.phase == .recording else { return }
        let clamped = min(max(level.isFinite ? level : 0, 0), 1)
        let quantized = (clamped * 50).rounded() / 50
        guard quantized != state.level else { return }
        let time = Date()
        guard time.timeIntervalSince(lastLevel) >= Self.levelPublishInterval || (quantized == 0 && state.level != 0) else { return }
        lastLevel = time
        state.level = quantized
        publish()
    }

    private func fail(_ problem: SessionProblem) {
        let message = describe(problem)
        lastError = message
        state.phase = .off
        state.closedByIdleTimeout = false
        state.message = message
        publish()
    }

    /// Beats while the session is on: the keyboard sees the app is there,
    /// clears acknowledged or expired result text from disk, and releases the
    /// microphone after idleTimeout without activity.
    private func startHeartbeat() {
        heartbeat?.cancel()
        let beat = self.beat
        let idleBeat = self.effectiveIdleBeat
        let preFirstUseGrace = self.preFirstUseGrace
        let resultRetention = self.resultRetention
        let maxRecordingDuration = self.maxRecordingDuration
        heartbeat = Task { [weak self] in
            let clock = ContinuousClock()
            var idleSince = clock.now
            var seenCommand = self?.lastCommand ?? 0
            var seenAppeared = self?.lastAppeared
            var seenActivityNonce = self?.activityNonce ?? 0
            var sawActivity = false
            var recordingSince: ContinuousClock.Instant?
            while !Task.isCancelled {
                let sleepDuration: Duration = {
                    guard let self else { return beat }
                    if self.idleTimeout == .zero && !self.state.result.isEmpty {
                        return min(beat, .milliseconds(250))
                    }
                    if self.active && !self.session.isBusy && self.state.result.isEmpty && self.state.phase == .ready {
                        return idleBeat
                    }
                    return beat
                }()
                try? await Task.sleep(for: sleepDuration)
                guard let self, !Task.isCancelled else { return }
                // Poll command.json on each heartbeat so a coalesced/dropped Darwin
                // notification can never leave the keyboard stuck in Transcribing.
                self.handleCommand()
                guard self.active else { return }
                let externalActive = self.explicitMainAppRecording ?? self.isExternalRecordingActive()
                if self.state.mainAppRecording != externalActive {
                    self.state.mainAppRecording = externalActive
                    self.channel.setMainAppRecording(externalActive)
                }
                recordingSince = self.session.state == .recording ? recordingSince ?? clock.now : nil
                if let since = recordingSince, since.duration(to: clock.now) >= maxRecordingDuration {
                    DiagnosticsLog.shared.record(.keyboard, "keyboard.host.recording_limit")
                    self.session.cancel() // its audio stays in History
                }
                if self.session.isBusy || externalActive || self.lastCommand != seenCommand || self.lastAppeared != seenAppeared || self.activityNonce != seenActivityNonce {
                    if self.session.isBusy || self.lastCommand != seenCommand {
                        sawActivity = true
                    }
                    idleSince = clock.now
                    seenCommand = self.lastCommand
                    seenAppeared = self.lastAppeared
                    seenActivityNonce = self.activityNonce
                }
                if !self.state.result.isEmpty {
                    let acked = self.channel.acknowledgedResultID() >= self.state.resultID
                    let expired = self.resultPublishedAt.map { $0.duration(to: clock.now) >= resultRetention } ?? true
                    if acked || expired {
                        self.state.result = ""
                        self.resultPublishedAt = nil
                    }
                }
                let currentIdleTimeout = self.idleTimeout
                if !self.session.isBusy && !externalActive {
                    if currentIdleTimeout == .zero {
                        if sawActivity && self.state.result.isEmpty {
                            self.end(idleTimedOut: true)
                            self.onIdleEnd()
                            return
                        } else if !sawActivity && idleSince.duration(to: clock.now) >= preFirstUseGrace {
                            self.end(idleTimedOut: true)
                            self.onIdleEnd()
                            return
                        }
                    } else if idleSince.duration(to: clock.now) >= currentIdleTimeout {
                        self.end(idleTimedOut: true)
                        self.onIdleEnd()
                        return
                    }
                }
                self.publish()
            }
        }
    }

    private func publish(
        overrideInputs: [AudioInputOption]? = nil,
        overridePreferredID: String?? = nil
    ) {
        state.mainAppRecording = explicitMainAppRecording ?? isExternalRecordingActive()
        state.availableInputs = overrideInputs ?? session.availableInputs
        if let overridePreferredID {
            state.preferredInputID = overridePreferredID
        } else {
            state.preferredInputID = session.preferredInputID
        }
        state.compileNeededModel = compileNeededModelProvider()
        state.idleTimeoutMinutes = Int(max(0, idleTimeout.components.seconds) / 60)
        state.aliveUntil = active ? Date().addingTimeInterval(beatLife) : .distantPast
        try? channel.publish(state) // the keyboard reads it again on its next beat
    }
}
