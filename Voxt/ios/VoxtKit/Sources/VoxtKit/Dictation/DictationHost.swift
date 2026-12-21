import Combine
import Foundation
#if os(iOS)
import os
#endif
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

    private let channel: DictationChannel
    /// The keyboard's: every change of it is the keyboard's.
    private let session: VoiceSession
    private let microphone: MicrophoneHolder
    private let microphoneAllowed: @Sendable () async -> Bool
    /// The app's message for a problem, in the app's language.
    private let describe: (SessionProblem) -> String
    /// How often the app tells the keyboard it is there, how long each beat
    /// counts, how long an unused session holds the microphone before it lets
    /// it go (idle), and how long an unacknowledged answer stays on disk.
    var beat: Duration = .seconds(2)
    /// A take is in progress anywhere in the app (the loader's `LocalEngines.dictating`, set by the one AppModel); a
    /// test's host answers for itself, since app models of tests running beside it set that global too.
    var appDictating: @MainActor () -> Bool = { LocalEngines.dictating?() == true }
    private let beatLife: TimeInterval = 6
    var idleTimeout: Duration = .seconds(300)
    var resultRetention: Duration = .seconds(15)
    /// How soon a 4B memory backoff must end for an appearance to restore the 4B then: the host never learns that the
    /// keyboard left, so a longer wait could load the 4B in the background with no keyboard up.
    var restoreWindow: TimeInterval = 30
    /// Hard upper bound on a single background keyboard recording so the host
    /// microphone cannot stay hot indefinitely if the keyboard extension is killed
    /// by iOS while dismissed.
    var maxRecordingDuration: Duration = .seconds(600)
    /// Now, for a press's deadline (tests move it past the deadline instead of sleeping).
    var clock: () -> Date = Date.init
    /// Now on the monotonic clock, for the idle period, the recording limit and the answer's retention.
    var uptime: () -> ContinuousClock.Instant = { .now }

    private var state: DictationState
    private var lastCommand: Int
    private var lastLevel = Date.distantPast
    private var resultPublishedAt: ContinuousClock.Instant?
    private var observation: DarwinObservation?
    private var heartbeat: Task<Void, Never>?
    private var turningOn: Task<Void, Never>?
    private var activationGeneration: UInt = 0
    private(set) var pendingStart: Task<Void, Never>?
    /// Which start pendingStart is: a cancelled one ending later leaves a newer one in place.
    private var startGeneration: UInt = 0
    /// Since when the session has been unused: the heartbeat lets the microphone go once it is idleTimeout old.
    private var idleSince = ContinuousClock.now
    private var recordingSince: ContinuousClock.Instant?
    /// The last command a beat saw: a new one is use.
    private var seenCommand = 0
    private var pendingStopAfterStart = false
    /// The request (DictationCommand.request) the session is working for: the answer it gives is named for it.
    private var work: String?
    /// The deadline of the press work is for (nil for a retry), and whether its recording began only after it: a press its
    /// keyboard gave up is never advertised as listening, and the start that finds it so cancels it.
    private var workDeadline: Date?
    private var startedLate = false
    private var watching: Set<AnyCancellable> = []
    /// AU2: whether the microphone is held; false after it could not open or was lost, so the next start opens it again
    /// first (mixable, as a hold is) instead of reporting a ready that cannot record.
    private var holding = false
    /// P0 LOAD: the app's words for a 4B coming back after a release (AppModel sets them), shown while a keyboard take
    /// that chose the 4B at its press records or waits for it.
    public var restoringMessage = ""
    /// The app's words for the speech model loading, shown while a keyboard take on the local engine records or waits for it.
    public var loadingMessage = ""
    /// Whether the current take chose the local engine (and the 4B) at its press, whether the speech model is loading
    /// and whether the 4B is coming back.
    private var takeChoseLocal = false
    private var takeChoseCleanup = false
    private var asrLoading = LocalEngines.readiness.asr == .loading
    private var cleanupRestoring = LocalEngines.readiness.restoringCleanup
    /// The keyboard's last appearance this host has handled (DictationChannel.appeared).
    private var lastAppeared: Date
    /// P0: when (process uptime) the last keyboard appearance asked the loader for a restore; readiness lines since say how long after it.
    private var restoreAskedAt: TimeInterval?

    deinit {
        heartbeat?.cancel()
        turningOn?.cancel()
        pendingStart?.cancel()
    }

    public init(channel: DictationChannel, session: VoiceSession, microphone: MicrophoneHolder,
                microphoneAllowed: @escaping @Sendable () async -> Bool, describe: @escaping (SessionProblem) -> String) {
        self.channel = channel
        self.session = session
        self.microphone = microphone
        self.microphoneAllowed = microphoneAllowed
        self.describe = describe
        // Commands and answers from before this launch are not run or typed again.
        lastCommand = channel.command()?.id ?? 0
        lastAppeared = channel.appeared() ?? .distantPast  // a launch preloads anyway
        state = DictationState(phase: .off, resultID: channel.state()?.resultID ?? 0, command: lastCommand)
        session.$state.sink { [weak self] in self?.sessionChanged($0) }.store(in: &watching)
        session.$level.sink { [weak self] in self?.levelChanged($0) }.store(in: &watching)
        session.$liveTranscript.sink { [weak self] in self?.partialChanged($0) }.store(in: &watching)
        attachDiagnostics()
        publish()
    }

    /// The diagnostics switch (Settings → Voxt keyboard, off by default): this process's event file and the
    /// microphone's stage lines. The keyboard reads the same switch when it loads.
    public var diagnostics: Bool {
        get { eventStream != nil }
        set {
            channel.diagnostics = newValue
            attachDiagnostics()
        }
    }

    /// The files the switch keeps, for the user to share.
    public var eventFiles: [URL] { channel.eventFiles }

    /// What a shared log needs to be read without asking its sender: the phone, its memory and storage, the versions.
    private var device: [String: Any] {
        var name = utsname()
        uname(&name)
        let info = ProcessInfo.processInfo
        return ["model": withUnsafeBytes(of: &name.machine) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) },
                "memory_mb": info.physicalMemory >> 20, "os": info.operatingSystemVersionString,
                "build": Bundle.main.infoDictionary?["CFBundleVersion"] ?? NSNull(), "free_mb": freeMB]
    }
    private var freeMB: Any { LocalEngines.freeStorage().map { $0 >> 20 } ?? NSNull() }

    private func attachDiagnostics() {
        eventStream = channel.events("app")
        // AU2: the recorder's lines come from its queue; the main queue keeps them in order with the host's own
        let trace: @Sendable (String, [String: any Sendable]) -> Void = { [weak self] event, fields in
            DispatchQueue.main.async { MainActor.assumeIsolated { self?.audioEvent(event, fields) } }
        }
        (microphone as? MicRecorder)?.trace = eventStream == nil ? nil : trace
        // the device clock at launch: each later line's "m" minus this is how long the process had run
        eventStream?.append("launch", id: state.command, device.merging(["uptime": launched]) { $1 })
    }

    /// Handles the keyboard's link: turns the session on. False when url
    /// is not the keyboard's.
    @discardableResult
    public func open(_ url: URL) async -> Bool {
        guard DictationChannel.isStart(url) else { return false }
        await activate()
        return true
    }

    /// Turns the keyboard's session on: holds the microphone and listens
    /// for commands. The app opening and the keyboard's link can ask
    /// together: they share one turning on.
    public func activate() async {
        eventStream?.append("activate", id: state.command, ["phase": state.phase.rawValue])  // Voxt opened or back on screen
        guard !active else {
            if state.phase == .idle && pendingStart == nil { await wake() }
            return
        }
        if let existing = turningOn {
            await existing.value
            return
        }
        lastCommand = max(lastCommand, channel.command()?.id ?? 0)  // sent to the session that was off: not this one's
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
            try await holdMicrophone()
        } catch {
            guard generation == activationGeneration else { return }
            let problem = Self.problem(error)
            // AU2: a microphone that did not start keeps the session on with the retry prompt, so a tap in the keyboard tries again
            guard problem == .microphoneUnavailable else {
                fail(problem)
                return
            }
            audioEvent("mic_prompt", ["problem": "unavailable", "from": "hold"])
        }
        guard generation == activationGeneration else {
            holding = false
            microphone.release()
            return
        }
        active = true
        state.session = UUID().uuidString  // a keyboard's request to an earlier session is not this one's
        state.command = lastCommand  // the commands it skipped: a keyboard waiting for one stops waiting
        state.offReason = nil
        observation = channel.observe(.command) { [weak self] in
            Task { @MainActor in self?.handleCommand() }
        }
        startHeartbeat()
        state.phase = holding ? .ready : .failed
        state.message = holding ? "" : describe(.microphoneUnavailable)
        publish()
        handleCommand()
    }

    /// Voxt opened again after an automatic idle: holds the microphone for the background again. lastCommand stays (the
    /// same session), so a press still within its deadline runs once and an older start does not.
    private func wake() async {
        do {
            try await holdMicrophone()
        } catch {
            reopenFailed(error)
            return
        }
        guard active, state.phase == .idle else { return }
        audioEvent("woke", [:])
        state.phase = .ready
        publish()
        handleCommand()
    }

    /// Automatic idle: lets the microphone go (no audio kept alive) but keeps the session and its command entry, so a
    /// press while iOS still runs the app takes the microphone again in place. Only end() turns the session off.
    private func rest() {
        holding = false
        microphone.release()
        audioEvent("idle", [:])
        state.phase = .idle
        state.level = 0
        publish()
    }

    private func holdMicrophone() async throws {
        try await microphone.hold(onLost: { [weak self] error in
            Task { @MainActor in self?.lost(error) }
        })
        holding = true
        idleSince = uptime()  // a hold is use: a wake (Voxt opened, a press) gets a whole idle period before rest() lets go again
    }

    private static func problem(_ error: Error) -> SessionProblem {
        error as? RecorderError == .microphoneDenied ? .microphoneDenied
            : VoiceSession.microphoneTaken(error) ? .microphoneInUse : .microphoneUnavailable
    }

    /// The held microphone could not open again: the session stays on with the retry prompt (a recording or answer in
    /// progress finishes first) and the next start reopens it. APP-03: a call says so; once it ends, the next start
    /// records without opening Voxt.
    private func lost(_ error: Error?) {
        holding = false
        let problem: SessionProblem = VoiceSession.microphoneTaken(error) ? .microphoneInUse : .microphoneUnavailable
        guard active, !session.isBusy else { return }
        audioEvent("mic_prompt", ["problem": problem == .microphoneInUse ? "in_use" : "unavailable", "from": "lost"])
        state.phase = .failed
        state.take = nil
        state.message = describe(problem)
        publish()
    }

    /// AU2: a start after the microphone was lost opens it again. Commands come from the keyboard in another app, so
    /// Voxt is in the background: when that fails, only Voxt on screen can open it, and the keyboard's tap opens Voxt.
    private func reopenFailed(_ error: Error) {
        let problem = Self.problem(error)
        audioEvent("mic_prompt", ["problem": problem == .microphoneUnavailable ? "needs_app" : "\(problem)", "from": "start"])
        guard problem == .microphoneInUse else {
            end(because: problem == .microphoneUnavailable ? .microphoneNeedsApp : problem)
            return
        }
        // APP-03: a call still holds the microphone; the session stays on so the first start after it records.
        state.phase = .failed
        state.message = describe(problem)
        publish()
    }

    /// AU2: an audio diagnostics line (MicRecorder.trace) in this process's event file, under the current command.
    public func audioEvent(_ event: String, _ fields: [String: any Sendable]) {
        var fields: [String: Any] = fields
        fields["request"] = work ?? NSNull()  // the take it happened under (the last one between takes)
        eventStream?.append(event, id: state.command, fields)
    }

    /// Turns the keyboard's session off and lets the microphone go.
    public func end() { end(because: nil) }

    /// Ends the session; `problem`, when given, is the message the keyboard shows for why it went off.
    private func end(because problem: SessionProblem?) {
        activationGeneration &+= 1
        pendingRestore?.cancel()
        pendingRestore = nil
        turningOn?.cancel()
        turningOn = nil
        pendingStart?.cancel()
        pendingStart = nil
        pendingStopAfterStart = false
        guard active else { return }
        active = false
        holding = false
        if session.isBusy {
            session.cancel()
        }
        heartbeat?.cancel()
        heartbeat = nil
        observation = nil
        microphone.release()
        state.phase = .off
        state.level = 0
        state.partial = nil
        if !state.result.isEmpty { eventStream?.append("cleared", id: state.resultID, ["reason": "off"]) }
        state.result = ""
        resultPublishedAt = nil
        state.message = problem.map(describe) ?? "" // a last failure is not why it is off
        state.offReason = switch problem {
        case nil: .user
        case .microphoneDenied: .denied
        case .microphoneNeedsApp: .refused
        default: .failed
        }
        publish()
    }

    /// A start, cancel or retry drops the last answer only once the keyboard has acknowledged it (A3): a keyboard that
    /// missed "done" still finds the answer to type or offer. A newer answer replaces it as before.
    private func dropDeliveredResult() {
        guard channel.acknowledgedResultID() >= state.resultID else { return }
        if !state.result.isEmpty { eventStream?.append("cleared", id: state.resultID, ["reason": "acknowledged"]) }
        state.result = ""
        resultPublishedAt = nil
    }

    /// Removes any lingering answer or partial text from state.json (e.g. when clearing history).
    public func clearResult() {
        let disk = channel.state()
        let hasText = !state.result.isEmpty || state.partial != nil || !(disk?.result.isEmpty ?? true) || disk?.partial != nil
        guard hasText else { return }
        if !state.result.isEmpty { eventStream?.append("cleared", id: state.resultID, ["reason": "history"]) }
        state.result = ""
        state.partial = nil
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
        if let at = channel.appeared(), at > lastAppeared {
            lastAppeared = at
            keyboardAppeared(at)
        }
        var changed = false
        if !state.result.isEmpty && channel.acknowledgedResultID() >= state.resultID {
            eventStream?.append("cleared", id: state.resultID, ["reason": "acknowledged"])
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
        guard active else {
            publish()
            return
        }
        if command.action == .start && session.state == .recording && pendingStart == nil {
            // A newer press, even one past its deadline, while another take records: that take's cancel may never come
            // (this start replaced it in the one command slot), so the newest press wins and the take is kept as a cancel
            // keeps it.
            eventStream?.append("superseded", id: command.id, ["request": command.request ?? NSNull(), "work": work ?? NSNull()])
            session.cancel()
        }
        switch command.action {
        case .start where command.expired(at: clock()):
            // The keyboard gave up on this press (and cancels it): recording now would be for nobody.
            eventStream?.append("expired", id: command.id, ["request": command.request ?? NSNull(), "from": state.phase.rawValue])
        case .start:
            eventStream?.append("work_started", id: command.id, ["app_state": appState(), "request": command.request ?? NSNull(),
                                                                 "from": state.phase.rawValue])  // D7: id is the command id
            if !session.isBusy && pendingStart == nil {
                let speech = session.settings().speech
                takeChoseLocal = speech.engine == .local
                takeChoseCleanup = takeChoseLocal && speech.cleansLocally
                session.feature = .transcribe // until the stop names it
                work = command.request
                workDeadline = command.deadline
                // Recording from now on: the keyboard must not read this
                // command's id beside the last answer's phase.
                state.phase = .recording
                state.take = nil
                state.partial = nil
                dropDeliveredResult()
                state.message = ""
                pendingStopAfterStart = false
                startGeneration &+= 1
                let generation = startGeneration
                pendingStart = Task { [weak self] in
                    guard let self else { return }
                    defer { if self.startGeneration == generation { self.pendingStart = nil } }
                    let reopens = !self.holding
                    if reopens {
                        do {
                            try await self.holdMicrophone()
                        } catch {
                            if !Task.isCancelled { self.reopenFailed(error) }
                            return
                        }
                    }
                    guard !Task.isCancelled else {
                        // Cancelled while the microphone opened: the state already says idle (or off), so let it go
                        // again, unless a newer press is opening it or Voxt woke meanwhile and holds it (ready).
                        self.eventStream?.append("cancelled", id: command.id, ["request": command.request ?? NSNull(), "from": "hold"])
                        if reopens && self.pendingStart == nil && self.state.phase != .ready {
                            self.holding = false
                            self.microphone.release()
                        }
                        return
                    }
                    guard !command.expired(at: self.clock()) else {
                        self.eventStream?.append("expired", id: command.id, ["request": command.request ?? NSNull(), "from": "hold"])
                        self.sessionChanged(self.session.state)  // ready, holding the microphone again
                        return
                    }
                    await self.session.start()
                    if self.pendingStopAfterStart {
                        self.pendingStopAfterStart = false
                        self.session.stop()
                    } else if self.startedLate, self.startGeneration == generation, self.session.state == .recording {
                        // Recording only after the press's deadline: its keyboard gave up, and may be gone, so no cancel comes.
                        self.eventStream?.append("expired", id: command.id, ["request": command.request ?? NSNull(), "from": "start"])
                        self.session.cancel()
                    }
                }
            }
        case .stop where command.request != nil && work != nil && command.request != work:
            // A stale keyboard's Finish for an earlier take: the take under way is another request's.
            eventStream?.append("stop_stale", id: command.id, ["request": command.request ?? NSNull(), "work": work ?? NSNull()])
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
        case .cancel where command.request != nil && work != nil && command.request != work:
            // A stale keyboard's cancel for an earlier take: the take under way (or its answer) is another request's.
            eventStream?.append("cancel_stale", id: command.id, ["request": command.request ?? NSNull(), "work": work ?? NSNull()])
        case .cancel:
            eventStream?.append("cancel", id: command.id, ["request": command.request ?? NSNull(), "from": state.phase.rawValue])
            if let feature = command.feature {
                session.feature = feature == .translate ? .translate : .transcribe
                state.feature = feature
            }
            pendingStart?.cancel()
            pendingStart = nil
            pendingStopAfterStart = false
            state.partial = nil
            dropDeliveredResult()
            if command.request != nil && command.request == state.resultFor && !state.result.isEmpty {
                // this dictation's own answer, not read yet: the user cancelled it, so no keyboard types it
                eventStream?.append("cleared", id: state.resultID, ["reason": "cancelled"])
                state.result = ""
                resultPublishedAt = nil
            }
            session.cancel() // back to ready, through sessionChanged
        case .retry:
            if !session.isBusy, let id = command.take {
                work = command.request
                workDeadline = nil
                state.phase = .processing
                state.take = nil
                dropDeliveredResult()
                state.message = ""
                Task { await session.retry(id) }
            }
        case .discard:
            if let id = command.take, session.discard(id) {
                forget(id)
            }
        }
        publish()
    }

    /// P0: the keyboard came on screen. With the local engine chosen and a model let go (or not loaded yet), the
    /// foreground's preload brings it back now: the ASR first, then the 4B by the loader's memory and backoff rules, so
    /// the press that follows records at once and overlaps the load. Models ready or a load in flight start nothing.
    private func keyboardAppeared(_ at: Date, retry: Bool = false) {
        pendingRestore?.cancel()
        pendingRestore = nil
        let r = LocalEngines.readiness, s = session.settings().speech
        let missing = r.asr != .ready || s.cleansLocally && r.cleanup != .ready
        var restore = !LocalEngines.available || s.engine != .local || !missing ? "none"
            : r.asr == .loading || r.cleanup == .loading ? "in_flight" : "asked"
        // what the keyboard found: models let go (asr/cleanup), the microphone let go after idling (mic), both or neither
        var fields: [String: Any] = ["asr": r.asr.logKey, "cleanup": r.cleanup.logKey, "mic": holding ? "held" : "idle",
                                     "ms": Int(Date().timeIntervalSince(at) * 1000)]
        if retry { fields["retry"] = true }  // asked again when the 4B's memory backoff ended
        let busy = isBusy || appDictating()
        if restore == "asked" && LocalEngines.asrReleasedForMemoryLately {
            restore = "skipped"  // let go for low memory just now: the press loads it, if one comes
            fields["why"] = "asr released:memory"
        } else if restore == "asked" {
            if let task = LocalEngines.preload(s, busy: busy) {
                appearing = (r, ProcessInfo.processInfo.systemUptime, fields)
                restoreAskedAt = nil
                Task { [weak self] in
                    _ = try? await task.value
                    self?.appearSettled(LocalEngines.readiness, ended: true)
                }
                return
            }
            restore = "skipped"
            fields["why"] = busy ? "busy" : LocalEngines.loading ? "load_running" : "installing"
        }
        restoreAskedAt = restore == "in_flight" ? ProcessInfo.processInfo.systemUptime : nil
        fields["restore"] = restore
        eventStream?.append("kb_appear", id: state.command, fields)
    }

    /// P0: a keyboard appearance whose preload has not shown yet whether it loads anything: the readiness before it,
    /// when it was asked and its `kb_appear` fields. The loader may start nothing (a backoff, an install, a damaged 4B).
    private var appearing: (before: LocalReadiness, at: TimeInterval, fields: [String: Any])?
    /// P0: the one restore an appearance left for when the 4B's memory backoff ends; a new appearance or the end of
    /// the session cancels it.
    private var pendingRestore: Task<Void, Never>?

    /// Logs `kb_appear` once the preload shows a model loading or back (started), or ends with none (skipped, with
    /// what the missing models say).
    private func appearSettled(_ now: LocalReadiness, ended: Bool) {
        guard var a = appearing else { return }
        func loads(_ was: LocalReadiness.Model, _ is: LocalReadiness.Model) -> Bool { was != `is` && (`is` == .loading || `is` == .ready) }
        let started = loads(a.before.asr, now.asr) || loads(a.before.cleanup, now.cleanup)
        guard started || ended else { return }
        appearing = nil
        a.fields["restore"] = started ? "started" : "skipped"
        if started {
            restoreAskedAt = a.at
        } else {
            a.fields["why"] = [("asr", now.asr), ("cleanup", now.cleanup)].filter { $0.1 != .ready }.map { "\($0.0) \($0.1.logKey)" }.joined(separator: ", ")
            if now.cleanup == .released(.memory), let retry = now.cleanupRetryAt, retry > Date(),
               retry.timeIntervalSinceNow <= restoreWindow {
                // the 4B waits out a short memory backoff; the keyboard may stay on screen with no other trigger, so ask
                // once more when the backoff ends (that appearance rechecks the engine, the choice and a take)
                pendingRestore = Task { [weak self] in
                    try? await Task.sleep(for: .seconds(retry.timeIntervalSinceNow))
                    guard !Task.isCancelled, let self, self.active else { return }
                    self.keyboardAppeared(Date(), retry: true)
                }
            }
        }
        eventStream?.append("kb_appear", id: state.command, a.fields)
    }

    /// Mirrors the session into the keyboard's state.
    private func sessionChanged(_ new: SessionState) {
        guard active else { return }
        if new == .recording { startedLate = workDeadline.map { $0 <= clock() } ?? false }
        let listening = new == .recording && !startedLate
        state.listening = listening ? work : nil
        if listening { eventStream?.append("listening", id: state.command, ["request": work ?? NSNull()]) }
        switch new {
        case .idle:
            state.phase = holding ? .ready : .idle  // a cancel at idle leaves the microphone let go: the next press wakes it
            state.take = session.kept
            state.partial = nil
        case .starting, .recording:
            state.phase = .recording
            state.take = nil
        case .recognizing, .composing:
            if new == .composing { eventStream?.append("asr_done", id: state.command) }  // MEAS-01: recognition finished
            state.phase = .processing
            state.take = nil
            state.partial = nil
            dropDeliveredResult()
            state.feature = session.feature == .translate ? .translate : .transcribe
            state.level = 0
        case .done:
            state.take = nil
            state.partial = nil
            // The session sets its result before its state.
            state.result = session.result
            state.resultID += 1
            state.resultFor = work
            resultLocal = session.local
            resultPublishedAt = state.result.isEmpty ? nil : uptime()
            state.message = session.warningProblem.map(describe) ?? ""
            state.phase = .done
        case .failed(let problem):
            eventStream?.append("take_failed", id: state.command, ["request": work ?? NSNull(), "why": "\(problem)"])
            state.take = session.kept
            state.partial = nil
            state.message = describe(problem)
            state.phase = .failed
        }
        if state.phase != .done && state.phase != .failed {
            state.message = waitingMessage
        }
        publish()
    }

    /// The loader's readiness changed (AppModel passes each change on): the take's "restoring" text follows it.
    public func localReadinessChanged(_ readiness: LocalReadiness) {
        var fields: [String: Any] = ["asr": readiness.asr.logKey, "cleanup": readiness.cleanup.logKey,
                                     "age": ProcessInfo.processInfo.systemUptime - launched]
        // a "failed" with no reason left the 12-20 relaunch's 4B failure undecidable
        fields["asr_why"] = readiness.asr.reason
        fields["cleanup_why"] = readiness.cleanup.reason
        appearSettled(readiness, ended: false)
        fields["since_appear_ms"] = restoreAskedAt.map { Int((ProcessInfo.processInfo.systemUptime - $0) * 1000) }
        #if os(iOS)
        fields["avail_mb"] = os_proc_available_memory() >> 20  // headroom before the app's memory limit
        #endif
        if readiness.asr == .ready || readiness.cleanup == .ready { fields["free_mb"] = freeMB }  // what the compile took
        eventStream?.append("readiness", id: state.command, fields)
        asrLoading = readiness.asr == .loading
        cleanupRestoring = readiness.restoringCleanup
        guard active, state.phase == .recording || state.phase == .processing else { return }
        let text = waitingMessage
        guard state.message != text else { return }
        state.message = text
        publish()
    }

    /// What the take waits for while it records or is processed: the speech model loading, or the 4B coming back.
    private var waitingMessage: String {
        guard state.phase == .recording || state.phase == .processing else { return "" }
        if takeChoseLocal && asrLoading { return loadingMessage }
        return takeChoseCleanup && cleanupRestoring ? restoringMessage : ""
    }

    /// Passes the live streaming partial transcript on while recording.
    private func partialChanged(_ text: String) {
        guard active, state.phase == .recording else { return }
        let next = text.isEmpty ? nil : text
        guard state.partial != next else { return }
        state.partial = next
        publish()
    }

    /// Passes the level on, ten times a second at most (and silence once).
    private func levelChanged(_ level: Float) {
        guard active, state.phase == .recording else { return }
        if level > 0, firstLevelFor != work {  // the take's first audio reached the session
            firstLevelFor = work
            eventStream?.append("first_level", id: state.command, ["request": work ?? NSNull()])
        }
        let time = Date()
        guard time.timeIntervalSince(lastLevel) >= 0.1 || (level == 0 && state.level != 0) else { return }
        lastLevel = time
        state.level = level
        publish()
    }

    private func fail(_ problem: SessionProblem) {
        state.phase = .off
        state.offReason = problem == .microphoneDenied ? .denied : .failed
        state.message = describe(problem)
        publish()
    }

    /// Beats while the session is on: the keyboard sees the app is there,
    /// clears acknowledged or expired result text from disk, and releases the
    /// microphone after idleTimeout without activity.
    private func startHeartbeat() {
        heartbeat?.cancel()
        let beat = self.beat
        idleSince = uptime()
        recordingSince = nil
        seenCommand = lastCommand
        heartbeat = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: beat)
                guard let self, !Task.isCancelled else { return }
                self.beatOnce()
            }
        }
    }

    /// One heartbeat (tests call it with uptime moved instead of sleeping).
    func beatOnce() {
        // Poll command.json on each heartbeat so a coalesced/dropped Darwin
        // notification can never leave the keyboard stuck in Transcribing.
        handleCommand()
        guard active else { return }
        let now = uptime()
        if session.state == .recording {
            let startedAt = recordingSince ?? now
            recordingSince = startedAt
            if startedAt.duration(to: now) >= maxRecordingDuration {
                recordingSince = nil
                session.cancel()
            }
        } else {
            recordingSince = nil
        }
        if session.isBusy || lastCommand != seenCommand {
            idleSince = now
            seenCommand = lastCommand
        } else if holding && idleSince.duration(to: now) >= idleTimeout {
            rest()
        }
        if state.phase != .recording && state.partial != nil {
            state.partial = nil
        }
        if !state.result.isEmpty {
            let acked = channel.acknowledgedResultID() >= state.resultID
            let expired = resultPublishedAt.map { $0.duration(to: now) >= resultRetention } ?? true
            if acked || expired {
                eventStream?.append("cleared", id: state.resultID, ["reason": acked ? "acknowledged" : "expired"])
                state.result = ""
                state.partial = nil
                resultPublishedAt = nil
            }
        }
        publish()
    }

    private func publish() {
        state.aliveUntil = active ? clock().addingTimeInterval(beatLife) : .distantPast
        do {
            try channel.publish(state) // the keyboard reads it again on its next beat
            if !state.result.isEmpty && loggedPublish != state.resultID {
                loggedPublish = state.resultID
                // MEAS-05: the source of this answer; "unknown" off the local path
                eventStream?.append("published", id: state.resultID, ["chars": state.result.count, "command": state.command,
                                                                      "source": resultLocal?.source ?? "unknown", "skip": resultLocal?.skip?.logKey ?? NSNull(),
                                                                      "cleanup": resultLocal?.cleanup ?? NSNull(),
                                                                      "for": state.resultFor ?? NSNull()])
            }
        } catch {
            eventStream?.append("publish_failed", id: state.resultID)
        }
    }
    /// D7: "background", "inactive" or "active" when a start command arrives; the app sets it (VoxtKit has no UIApplication).
    public var appState: () -> String = { "unknown" }
    /// E2: when set, publishing and clearing an answer are appended to this file (`diagnostics`, off by default).
    public var eventStream: EventStream?
    private let launched = ProcessInfo.processInfo.systemUptime
    private var loggedPublish = 0
    private var firstLevelFor: String?
    private var resultLocal: LocalOutcome?
}
