import Foundation
import VoxtBridge

/// UITextDocumentProxy.documentIdentifier is typed UUID, but iOS hands back nil while focus moves to another field, and
/// reading it through Swift's bridge then traps (the keyboard crashed on a device, 12-19). Key-value coding gives nil.
public func proxyDocumentIdentifier(_ proxy: AnyObject?) -> UUID? {
    guard let object = proxy as? NSObject, object.responds(to: NSSelectorFromString("documentIdentifier")) else { return nil }
    return object.value(forKey: "documentIdentifier") as? UUID
}

/// What the keyboard types into: the other app's text field (the
/// extension's UITextDocumentProxy).
@MainActor
public protocol TextInput: AnyObject {
    /// False when the keyboard view is not yet attached to a window or has no
    /// live textDocumentProxy, so callers must defer insertion instead of
    /// silently dropping and acknowledging a result.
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
        /// No session in the app (or it did not answer): Open Voxt shows, and only its tap switches apps.
        case off
        case ready
        /// A press asked an idle or late app to record: listening shows once the app says it records.
        case waking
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
        /// The app is taking the microphone again for the press.
        case waking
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
        let replaced: String?
        let after: Field
    }

    private var insertion: Insertion? {
        didSet { canUndo = insertion != nil }
    }
    @Published public private(set) var canUndo = false
    @Published public private(set) var status: Status = .off
    /// A warning beside the last answer typed (the app's words).
    @Published public private(set) var note = ""
    /// The app's words while it records or works on the answer (the 4B coming back), shown in place of "Transcribing…".
    @Published public private(set) var progressMessage = ""
    /// Why the app's session is off, in the app's words, shown above Open Voxt; empty when it does not say.
    @Published public private(set) var offMessage = ""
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

    /// A/E: what happened to each answer, oldest first, at most 64. Lengths and times only, never text, so a failed
    /// insert shows the last step it reached.
    public struct InsertEvent: Equatable, Sendable {
        public enum Kind: String, Sendable { case received, inserted, typed, offered, acknowledged, late }
        public let kind: Kind, resultID: Int, chars: Int
        /// inserted: whether the read-back changed; nil when the host gives none.
        public let readBackChanged: Bool?
        public let at: Date
    }
    public private(set) var events: [InsertEvent] = []
    /// Now, for the events and for a press's deadline (tests move it past the deadline instead of sleeping).
    var clock: () -> Date = Date.init
    /// E2: when set, each event is also appended to this file (the app's diagnostics switch, off by default).
    public var eventStream: EventStream?

    private func log(_ kind: InsertEvent.Kind, chars: Int, changed: Bool? = nil, reason: String? = nil) {
        events.append(InsertEvent(kind: kind, resultID: lastTyped, chars: chars, readBackChanged: changed, at: clock()))
        let attempt = events.filter { $0.kind == .inserted && $0.resultID == lastTyped }.count  // 0 until the first insert call
        eventStream?.append(kind.rawValue, id: lastTyped, ["chars": chars, "changed": changed.map { $0 as Any } ?? NSNull(), "attempt": attempt,
                                                           "request": lastFor ?? NSNull(), "reason": reason ?? NSNull()], at: events.last!.at)
        if events.count > 64 { events.removeFirst(events.count - 64) }
    }

    /// Seconds from receiving each answer to its verdict (typed or offered), recomputed from the events alone.
    public static func insertSeconds(_ events: [InsertEvent]) -> [Int: TimeInterval] {
        var received: [Int: Date] = [:], out: [Int: TimeInterval] = [:]
        for e in events {
            switch e.kind {
            case .received: received[e.resultID] = e.at
            case .typed, .offered: if let r = received[e.resultID], out[e.resultID] == nil { out[e.resultID] = e.at.timeIntervalSince(r) }
            default: break
            }
        }
        return out
    }
    /// The recent levels, oldest first, for the waveform.
    @Published public private(set) var levels: [Float] = []
    /// When the recording started, for its timer.
    @Published public private(set) var startedAt: Date?
    /// Live streaming partial transcript mirrored from the host while recording.
    @Published public private(set) var liveTranscript = ""

    public var isRecording: Bool { stage != nil }

    /// The caption under the hero, as the view shows it: a warning does
    /// not hide the Undo pill.
    public var caption: Caption {
        if stage == .choosing { return .choosing(choice) }
        if status == .waking { return .waking }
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
    /// How often the keyboard reads the state when no notification comes
    /// (the app's heartbeat running out, a missed notification).
    var poll: Duration = .seconds(1)
    private var lastTyped: Int
    /// The request the answer lastTyped is for.
    private var lastFor: String?
    /// The answer recoveryText holds: lastTyped may move on while it is still offered.
    private var offered: (id: Int, request: String?) = (0, nil)
    /// The start sent for this recording: the app's state after it tells
    /// whether the recording ended on the app's side.
    private var started = 0
    /// The stop sent, until the app has handled it: the keyboard shows the
    /// answer being written meanwhile.
    private var awaitingStop: Int?
    private var observation: DarwinObservation?
    private var polling: Task<Void, Never>?
    private var disappearTimeout: Task<Void, Never>?
    /// How long a recording keeps running after the keyboard leaves the screen
    /// before auto-cancelling (the audio is kept as a take in History).
    var disappearGrace: Duration = .seconds(45)
    /// How long to wait before re-checking a field whose read-back did not
    /// immediately reflect `insertText(_:)` (some web/custom hosts update asynchronously).
    var insertionVerifyDelay: Duration = .milliseconds(120)
    private var verifyInsertionTask: Task<Void, Never>?
    private var warmQuietTask: Task<Void, Never>?
    /// Between appear and disappear: a notification that comes later
    /// types nothing.
    private var onScreen = false
    /// Set on disappear() and cleared once appear() runs with a live proxy,
    /// so viewWillAppear (window == nil) -> viewDidAppear (window != nil)
    /// neither drops on-screen results nor skips off-screen field checks.
    private var pendingReturnCheck = false
    /// Document identifier where the current or most recent dictation started,
    /// so returning to the same field after a brief dismiss auto-inserts at the caret.
    private var recordingDocumentID: UUID?
    /// The request (a UUID string) of the dictation this keyboard waits for: an answer named for another is not typed.
    private var working: String?
    /// The app's session that request went to: a newer session never heard of it.
    private var workingSession: String?
    /// The take shown that another press started (re-attached to the app's recording): Cancel and Stop name it, but
    /// its answer is not this keyboard's to type (working, set only by this keyboard's press or retry, says that).
    private var attached: String?
    /// Requests given up (cancelled, or their app session is gone): a late answer for one is not typed.
    private var retired: Set<String> = []
    /// The id the next command had at the last cancel: work started by an earlier command was cancelled.
    private var cancelledBefore = 0
    /// A press the app did not take: Open Voxt shows, and its tap opens Voxt, until the app holds the microphone again.
    private var unanswered = false
    /// The press waiting for an idle or late app to record: past deadline it is given up; lifted, the finger is up;
    /// before quietUntil the press on a warm app shows ready, not waking.
    private var waking: (deadline: Date, lifted: Bool, quietUntil: Date)?
    /// The last request whose recording was logged as confirmed.
    private var confirmed: String?
    /// How long after the app's last heartbeat a press still tries the app before opening Voxt (the app may be busy,
    /// such as loading a model, rather than gone), and how long that press waits for the app to take it.
    var staleGrace: TimeInterval = 30
    var handshakeTimeout: TimeInterval = 6
    /// How long a press on a ready app shows no waking: its listening comes in tens of ms, so waking would only flash.
    static let warmQuiet: TimeInterval = 0.3
    /// Avoids re-reading language.json on 100 ms recording level ticks.
    private static let languageRefreshInterval: TimeInterval = 5
    private var lastPhase: DictationState.Phase?
    private var lastLanguageCheck = Date.distantPast

    public init(channel: DictationChannel?, input: TextInput, openApp: @escaping (URL) -> Void, clock: @escaping () -> Date = Date.init) {
        self.channel = channel
        self.input = input
        self.openApp = openApp
        self.clock = clock
        eventStream = channel?.events("keyboard")  // the app's diagnostics switch, read once per keyboard load
        Self.made += 1
        // n 1 with a new pid: the extension process started again (it crashed or iOS ended it); n 2 or more: the
        // controller rebuilt the keyboard in the same process
        eventStream?.append("loaded", id: channel?.command()?.id ?? 0, ["pid": Int(getpid()), "n": Self.made, "mem_mb": memoryFootprintMB() ?? NSNull()])
        // A keyboard recreated after an extension reload does not blindly auto-type
        // into an unknown field, but surfaces any fresh unacknowledged answer for
        // 1-tap Insert/Copy so dictated text is never silently lost.
        let pending = channel?.pendingRequest()
        working = pending?.request
        workingSession = pending?.session
        recordingDocumentID = pending?.document
        if let state = channel?.state() {
            let acknowledged = channel?.acknowledgedResultID() ?? 0
            if let pending, state.resultFor == pending.request, state.resultID > acknowledged {
                lastTyped = acknowledged  // its own answer, never taken: refresh types it if the field is the same
            } else {
                lastTyped = state.resultID
                if state.resultID > acknowledged, !state.result.isEmpty, state.isAlive(at: clock()) {
                    recoveryText = state.result
                    offered = (state.resultID, state.resultFor)
                }
            }
        } else {
            lastTyped = 0
        }
        let state = channel?.state()
        if let command = channel?.command(), command.action == .start, !command.expired(at: clock()), command.deadline != nil,
           (state?.command ?? 0) < command.id || state?.phase == .recording && state?.listening != command.request {
            // A keyboard rebuilt while the app woke for its press (the app has not read the start, or still opens the
            // microphone for it): nobody shows that press any more. A take that already ended is not cancelled.
            working = command.request
            started = command.id  // the cancel's guard: another keyboard's newer start is not replaced
            eventStream?.append("wake_end", id: command.id, ["request": command.request ?? NSNull(), "reason": "rebuilt"])
            send(.cancel)
        }
        refresh(checkLanguage: true)
    }

    /// How many keyboards this process made.
    private static var made = 0

    deinit {
        polling?.cancel()
        disappearTimeout?.cancel()
        verifyInsertionTask?.cancel()
        warmQuietTask?.cancel()
    }

    /// The keyboard is on screen: follows the app's state, re-attaches to any
    /// ongoing host recording/processing, and inserts an answer that finished
    /// while briefly dismissed if the user returned to the same text field.
    public func appear() {
        onScreen = true
        disappearTimeout?.cancel()
        disappearTimeout = nil
        let now = clock()
        if let channel {
            // P0: the app restores the models a release let go before the press. "host" tells a phone run apart:
            // ready/recording/..., idle (microphone let go after idling), off, or gone (no heartbeat: suspended or ended)
            let state = channel.state()
            try? channel.keyboardAppeared(at: now)
            eventStream?.append("appeared", id: state?.command ?? 0,
                                ["host": state.map { $0.isAlive(at: now) ? $0.phase.rawValue : $0.phase == .off ? "off" : "gone" } ?? "none",
                                 "mem_mb": memoryFootprintMB() ?? NSNull()])
        }
        if let state = channel?.state() {
            let alive = state.isAlive(at: now)
            if alive && state.phase == .recording && waking == nil {
                // refresh() below attaches to the app's recording, the one path for appearing, polling and a press
            } else if pendingReturnCheck && state.resultID > lastTyped && !state.result.isEmpty {
                if !input.isReadyForInput {
                    // Wait for viewDidAppear / live textDocumentProxy before
                    // checking documentIdentifier or consuming the result.
                } else {
                    pendingReturnCheck = false
                    let sameField = recordingDocumentID != nil && input.documentIdentifier == recordingDocumentID
                    if sameField {
                        // Let refresh() insert the answer at the caret immediately.
                    } else {
                        if recordingDocumentID != nil || awaitingStop != nil {
                            offer(state.result, (state.resultID, state.resultFor))
                        }
                        lastTyped = max(lastTyped, state.resultID)
                        acknowledge(state.resultID, request: state.resultFor)
                        recordingDocumentID = nil
                    }
                }
            } else if pendingReturnCheck && state.resultID > lastTyped {
                pendingReturnCheck = false
                lastTyped = max(lastTyped, state.resultID)
                if !state.result.isEmpty {
                    acknowledge(state.resultID, request: state.resultFor)
                }
            } else if input.isReadyForInput {
                pendingReturnCheck = false
            }
            if !alive || state.phase != .processing {
                awaitingStop = nil
            }
        } else {
            awaitingStop = nil
        }
        refresh(checkLanguage: true)
        guard let channel, observation == nil else { return }
        observation = channel.observe(.state) { [weak self] in
            Task { @MainActor in self?.follow() }
        }
        let poll = self.poll
        polling = Task { [weak self] in
            var polls = 0
            while !Task.isCancelled {
                try? await Task.sleep(for: poll)
                guard let self, !Task.isCancelled else { return }
                self.follow()
                polls += 1
                // on screen a minute more: a keyboard that stops logging without disappearing was ended by iOS or crashed
                if polls % 60 == 0 { self.eventStream?.append("on_screen", id: self.lastTyped, ["polls": polls, "mem_mb": memoryFootprintMB() ?? NSNull()]) }
            }
        }
    }

    /// The keyboard left the screen: pause local observers and polling while
    /// letting any active host recording continue for `disappearGrace` so brief
    /// dismissals resume seamlessly, then cancel (keeping the take in History)
    /// if the keyboard does not return.
    public func disappear() {
        eventStream?.append("disappeared", id: lastTyped, ["stage": stage.map { "\($0)" } ?? NSNull(), "mem_mb": memoryFootprintMB() ?? NSNull()])
        onScreen = false
        pendingReturnCheck = true
        observation = nil
        polling?.cancel()
        polling = nil
        verifyInsertionTask?.cancel()
        verifyInsertionTask = nil
        warmQuietTask?.cancel()
        warmQuietTask = nil
        insertion = nil
        if waking != nil { endWaking("leave") }  // the keyboard left before the app recorded: the press is given up
        if stage == .choosing {
            // Finger lifted or keyboard closed while choosing: keep listening in host.
            stage = .listening
        }
        disappearTimeout?.cancel()
        disappearTimeout = nil
        if stage != nil {
            let grace = disappearGrace
            disappearTimeout = Task { [weak self] in
                try? await Task.sleep(for: grace)
                guard let self, !Task.isCancelled, !self.onScreen, self.stage != nil else { return }
                self.cancel()
            }
        }
    }

    /// A finger on the button: starts recording, cancels an answer being
    /// written, or opens the app without a session. While listening, the
    /// touch is the tap that finishes (on release).
    public func press() {
        guard let channel else {
            show(.needsFullAccess)
            return
        }
        guard stage == nil else { return }
        guard waking == nil else { return }  // a second tap keeps the press: Cancel gives it up, the deadline still runs
        let now = clock()
        guard let state = channel.state(), state.isAlive(at: now) || recoverable(state, at: now),
              !unanswered || state.isAlive(at: now) && state.phase != .idle else {
            refresh()  // shows Open Voxt: only its tap switches apps
            return
        }
        if awaitingStop != nil {
            awaitingStop = nil
            send(.cancel)
            show(.ready)
            return
        }
        // A stale state's phase is old news: the press asks the app for a new dictation.
        switch state.isAlive(at: now) ? state.phase : .ready {
        case .processing:
            send(.cancel)
        case .recording:
            // Re-attach to an already-active host recording (e.g. after keyboard
            // extension reload while recording continued in the background).
            refresh()
        default:
            // Every press has a deadline and shows listening only once the app says it records: a ready app can still
            // stall in its recorder start while it keeps beating.
            let deadline = now.addingTimeInterval(handshakeTimeout)
            guard let id = send(.start, deadline: deadline) else { return }
            // alive_ms: how long the app's last beat still counts (negative: stale by that much)
            eventStream?.append("pressed", id: id, ["request": working ?? NSNull(),  // D7: id is the command id, not an answer's
                                                    "from": state.isAlive(at: now) ? state.phase.rawValue : "late",
                                                    "alive_ms": Int(state.aliveUntil.timeIntervalSince(now) * 1000)])
            insertion = nil
            recoveryText = nil
            saved = nil
            cancelled = nil
            recordingDocumentID = input.documentIdentifier
            if let working { try? channel.setPendingRequest(PendingRequest(request: working, session: workingSession, document: recordingDocumentID)) }
            started = id
            choice = preferredChoice
            note = ""
            liveTranscript = ""
            levels = []
            startedAt = Date()
            let warm = state.isAlive(at: now) && (state.phase == .ready || state.phase == .done)
            waking = (deadline, false, warm ? now.addingTimeInterval(Self.warmQuiet) : now)
            show(warm ? .ready : .waking)
            if warm {  // no notification may come at the window's end: look again then
                warmQuietTask?.cancel()
                let delay = Self.warmQuiet
                warmQuietTask = Task { [weak self] in
                    var remaining = delay
                    for _ in 0..<2 {
                        try? await Task.sleep(for: .seconds(remaining))
                        guard !Task.isCancelled, let next = self?.remainingWarmQuiet() else { return }
                        if next <= 0 {
                            self?.follow()
                            return
                        }
                        remaining = min(next, delay)
                    }
                    if !Task.isCancelled {
                        self?.follow()
                    }
                }
            }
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

    /// The finger lifted: after choosing, recording goes on for choice;
    /// after the tap while listening, the recording finishes.
    public func release() {
        switch stage {
        case .choosing: stage = .listening
        case .listening: finish()
        case nil: waking?.lifted = true
        }
    }

    /// Stops recording and has the app run the chosen feature.
    public func finish() {
        guard stage != nil else { return }
        stage = nil
        liveTranscript = ""
        show(.processing(translating: choice == .translate))
        awaitingStop = send(.stop, feature: choice)
        // MEAS-01: the Finish tap, under the stop command's id (the one "published" names); start links it to its press
        if let id = awaitingStop { eventStream?.append("released", id: id, ["start": started]) }
    }

    /// Cancels an active recording with its chosen feature, or the press the app has not recorded yet.
    public func cancel() {
        if waking != nil {
            endWaking("cancel")
            return
        }
        guard stage != nil else { return }
        stage = nil
        liveTranscript = ""
        recordingDocumentID = nil
        cancelled = send(.cancel, feature: choice).map { ($0, clock()) }
        show(.ready)
    }

    /// Clears the recovery banner after the user copies or dismisses it.
    public func dismissRecovery() {
        guard recoveryText != nil else { return }
        recoveryText = nil
        _ = settleOffer()
    }

    /// Inserts the recovered transcript at the current caret and clears the banner.
    public func insertRecovery() {
        guard let text = recoveryText, !text.isEmpty, input.isReadyForInput else { return }
        recoveryText = nil
        if settleOffer() { insert(text, at: Field(input), allowRetryAndRecovery: false) }
    }

    private func offer(_ text: String, _ answer: (id: Int, request: String?)) {
        recoveryText = text
        offered = answer
    }

    /// The user decided on the offer: takes its request, so that the keyboard it belongs to does not type it as well, and
    /// acknowledges it, so that no rebuilt keyboard offers it again. False when another keyboard already handled it.
    private func settleOffer() -> Bool {
        guard let channel, offered.id > 0 else { return true }
        // refresh acknowledged this keyboard's own answer when it offered it
        guard channel.acknowledgedResultID() < offered.id else { return isOwn(offered.request) }
        // Not there: its keyboard gave the request up or a newer press replaced it, so the text is still inserted.
        // shortcut: a keyboard between taking the request and acknowledging it (one insertText) looks the same.
        if let request = offered.request { _ = channel.takePendingRequest(request) }
        try? channel.acknowledge(offered.id, request: offered.request)
        return true
    }

    /// An answer for a request this keyboard waits for or gave up, or one named for no request.
    private func isOwn(_ request: String?) -> Bool {
        request.map { $0 == working || retired.contains($0) } ?? true
    }

    /// Acknowledges an answer unless it is another keyboard's take (named for a request this keyboard neither waits for
    /// nor gave up): the app clears an acknowledged answer, so that one stays until its owner reads it or it expires.
    /// For the automatic paths only: an Insert or Dismiss of an offer acknowledges whoever owns it.
    @discardableResult
    private func acknowledge(_ resultID: Int, request: String?) -> Bool {
        guard isOwn(request) else { return false }
        return (try? channel?.acknowledge(resultID, request: request)) != nil
    }

    /// Asks the app to run the saved take again.
    public func retry() {
        guard let take = saved else { return }
        saved = nil
        show(.processing(translating: false))
        awaitingStop = send(.retry, take: take)
        recordingDocumentID = recordingDocumentID ?? input.documentIdentifier  // the answer goes only into this field
        if let working { try? channel?.setPendingRequest(PendingRequest(request: working, session: workingSession, document: recordingDocumentID)) }
    }

    /// Asks the app to delete the saved take.
    public func discardSaved() {
        guard let take = saved else { return }
        saved = nil
        cancelled = nil
        send(.discard, take: take)
    }

    /// Opens History in the app.
    public func openHistory() { openApp(DictationChannel.historyURL) }

    /// Cancels an in-flight stop or processing request without ever starting a
    /// new recording or opening the app if processing already finished.
    public func cancelProcessing() {
        if awaitingStop != nil {
            awaitingStop = nil
            send(.cancel)
            show(.ready)
            return
        }
        guard let channel, let state = channel.state(), state.isAlive(at: clock()) else {
            refresh()
            return
        }
        if state.phase == .processing {
            send(.cancel)
        } else {
            cancelledBefore = nextID(channel)  // the answer may be on disk unread: the user still cancelled it
            eventStream?.append("cancelled", id: cancelledBefore, ["for": working ?? NSNull()])
            retire()
            refresh()
        }
    }

    /// Opens the Voxt app when no session is alive; otherwise refreshes state
    /// without starting an orphaned recording.
    public func activateApp() {
        guard let channel else {
            show(.needsFullAccess)
            return
        }
        if let state = channel.state(), state.isAlive(at: clock()), !unanswered {
            refresh()
            return
        }
        openVoxt(channel.state())
    }

    /// Whether a state past its heartbeat may still have the app behind it: an app that turned the session off said
    /// so, and one that did not take the last press is gone.
    private func recoverable(_ state: DictationState, at now: Date) -> Bool {
        state.phase != .off && !unanswered && now.timeIntervalSince(state.aliveUntil) < staleGrace
    }

    /// Opens Voxt: the only way back to a session that is off or gone. Logged as needs_app, a dictation that could
    /// not stay in this app.
    private func openVoxt(_ state: DictationState?) {
        let reason = unanswered ? "no_answer" : state.map { $0.phase == .off ? $0.offReason?.rawValue ?? "off" : "lost" } ?? "lost"
        eventStream?.append("needs_app", id: state?.command ?? 0, ["reason": reason])
        openApp(DictationChannel.startURL)
    }

    private func remainingWarmQuiet() -> TimeInterval? {
        waking?.quietUntil.timeIntervalSince(clock())
    }

    /// Gives up the press an idle or late app has not recorded yet; reason says who gave it up.
    private func endWaking(_ reason: String) {
        eventStream?.append("wake_end", id: started, ["request": working ?? NSNull(), "reason": reason])
        waking = nil
        warmQuietTask?.cancel()
        warmQuietTask = nil
        recordingDocumentID = nil
        send(.cancel, feature: choice)
        show(.ready)
    }

    /// Gives up the request waited for: a late answer for it is dropped.
    private func retire() {
        if let attached { retired.insert(attached) }
        attached = nil
        if let working {
            retired.insert(working)
            _ = channel?.takePendingRequest(working)  // false when already taken or replaced by a newer press
        }
        working = nil
        workingSession = nil
    }

    public func type(_ text: String) {
        verifyInsertionTask?.cancel()
        verifyInsertionTask = nil
        insertion = nil
        input.insertText(text)
    }

    public func deleteBackward() {
        verifyInsertionTask?.cancel()
        verifyInsertionTask = nil
        insertion = nil
        input.deleteBackward()
    }

    /// The host can report our own insertion as a change.
    public func fieldChanged() {
        if let insertion, Field(input) != insertion.after {
            self.insertion = nil
        }
    }

    /// Rechecks the caret because the host may not report a change.
    /// Restores replaced text, but the keyboard cannot reselect it.
    public func undo() {
        guard let insertion else { return }
        self.insertion = nil
        let field = Field(input)
        guard field.id == insertion.after.id, Self.answerAtCaret(readBack: field.before, answer: insertion.text),
              field.selected?.isEmpty != false else { return }
        for _ in 0..<insertion.text.count { input.deleteBackward() }
        if let replaced = insertion.replaced { input.insertText(replaced) }
    }

    /// An English answer after English text ("failing." then "Can you") gets one space, so two dictations in a row do
    /// not run together; Chinese, and English after Chinese, go in as they are.
    static func spaced(_ text: String, after before: String?) -> String {
        func latin(_ c: Character?) -> Bool { c.map { $0.isASCII && ($0.isLetter || $0.isNumber) } ?? false }
        guard let last = before?.last, latin(text.first), latin(last) || ".,!?;:".contains(last) else { return text }
        return " " + text
    }

    private func insert(_ text: String, at now: Field, allowRetryAndRecovery: Bool = true) {
        verifyInsertionTask?.cancel()
        verifyInsertionTask = nil
        let answer = (id: lastTyped, request: lastFor)
        input.insertText(text)
        let post = Field(input)
        // A read-back that already ended with the answer proves nothing: it must have changed (A3).
        let changed = now.before == nil || post.before != now.before
        log(.inserted, chars: text.count, changed: now.before == nil || post.before == nil ? nil : changed)
        if post.id == now.id, changed, Self.answerAtCaret(readBack: post.before, answer: text), post.selected?.isEmpty != false {
            insertion = Insertion(text: text, replaced: now.selected?.isEmpty == false ? now.selected : nil, after: post)
            log(.typed, chars: text.count)
            return
        }
        insertion = nil
        guard allowRetryAndRecovery, now.before != nil, post.before != nil, post.id == now.id else { return }
        // Changed but not to the answer (part of it landed), or unchanged in a field that already ended with it
        // (dropped, or landed past a short read-back): a retry could type it twice, so offer it instead.
        if post != now || Self.answerAtCaret(readBack: post.before, answer: text) {
            offer(text, answer)
            log(.offered, chars: text.count)
            return
        }
        // Nothing changed at all: the host may have dropped it or not show it yet. Recheck after a brief XPC settle
        // window; still unknown, offer it, never type it again (a second insert could land twice).
        let delay = insertionVerifyDelay
        verifyInsertionTask = Task { [weak self] in
            try? await Task.sleep(for: delay)
            guard let self, !Task.isCancelled else { return }
            let settled = Field(self.input)
            if settled.id == now.id, Self.answerAtCaret(readBack: settled.before, answer: text), settled.selected?.isEmpty != false {
                self.insertion = Insertion(text: text, replaced: now.selected?.isEmpty == false ? now.selected : nil, after: settled)
                self.log(.typed, chars: text.count)
                return
            }
            if settled == now {
                self.offer(text, answer)
                self.log(.offered, chars: text.count)
            }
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

    @discardableResult
    private func send(_ action: DictationCommand.Action, feature: DictationFeature? = nil, take: UUID? = nil,
                      deadline: Date? = nil) -> Int? {
        guard let channel else { return nil }
        let starts = action == .start || action == .retry
        let request = starts ? UUID().uuidString : action == .discard ? nil : attached ?? working
        let command = DictationCommand(id: nextID(channel), action: action, feature: feature, take: take, request: request, deadline: deadline)
        let written: Int?
        do {
            written = action == .cancel ? try channel.cancel(command, start: started) : try channel.send(command)
        } catch {
            return nil
        }
        guard let id = written else {
            // another keyboard's newer command replaced this press's start before the app read it: nothing to cancel
            eventStream?.append("cancel_skipped", id: command.id, ["request": request ?? NSNull()])
            retire()
            return nil
        }
        // D7/MEAS-01: a cancel or retry names the dictation it ends or starts, so a tool can tell a late or retried answer
        if action == .cancel || action == .retry { eventStream?.append(action == .cancel ? "cancelled" : "retry", id: id, ["for": working ?? NSNull(), "request": request ?? NSNull()]) }
        switch action {
        case .start, .retry:
            working = request
            workingSession = channel.state()?.session
            attached = nil
        case .cancel:
            cancelledBefore = id
            retire()
        case .stop, .discard: break
        }
        return id
    }

    private func nextID(_ channel: DictationChannel) -> Int {
        max(channel.command()?.id ?? 0, channel.state()?.command ?? 0) + 1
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
    }

    /// Reads the app's state: types a new answer, then shows the state.
    func refresh(checkLanguage: Bool = true) {
        guard let channel else {
            show(.needsFullAccess)
            return
        }
        let now = clock()
        let state = channel.state()
        let phase = state?.phase
        let phaseChanged = phase != lastPhase
        lastPhase = phase
        if checkLanguage || phaseChanged || now.timeIntervalSince(lastLanguageCheck) >= Self.languageRefreshInterval {
            lastLanguageCheck = now
            let preferredLanguage = channel.language()
            if language != preferredLanguage {
                language = preferredLanguage
            }
        }
        guard let state else {
            if saved != nil { saved = nil }
            show(.off)
            return
        }
        // Session first: an answer for a request whose session is gone is late, never typed.
        if let session = state.session, let sent = workingSession, session != sent {
            // The app was relaunched or turned on again: the request went to a session that is gone.
            eventStream?.append("retired", id: state.command, ["request": working ?? NSNull(), "reason": "session"])
            // The new session may have taken the start after all: cancel it only when the request is still ours there (its
            // command is the last one, or the app listens to it), never over another keyboard's newer command.
            let last = channel.command()
            if stage != nil || awaitingStop != nil || waking != nil, let shown = attached ?? working,
               last?.request == shown || state.command >= last?.id ?? 0 && state.listening == shown {
                send(.cancel)
            } else {
                retire()
            }
            stage = nil
            awaitingStop = nil
            waking = nil
            recordingDocumentID = nil
        }
        if state.resultID < lastTyped {
            lastTyped = state.resultID // the app's state started over
        }
        if state.resultID > lastTyped {
            if !state.result.isEmpty && !input.isReadyForInput {
                // Defer consumption until the textDocumentProxy is attached (e.g. viewDidAppear)
                // so the answer is never silently swallowed and acknowledged while window == nil.
            } else {
                lastTyped = state.resultID
                lastFor = state.resultFor
                // Only an answer named for this keyboard's request is its own; an unnamed one (an older build's, left
                // on disk across an update) is of unknown owner and only offered.
                let own = state.resultFor != nil && state.resultFor == working
                if !state.result.isEmpty {
                    let field = Field(input)
                    log(.received, chars: state.result.count)
                    if let request = state.resultFor, retired.contains(request) {
                        log(.late, chars: state.result.count)  // the user cancelled it, or its session is gone
                    } else if state.resultFor != nil, channel.acknowledgedRequest() == state.resultFor {
                        log(.late, chars: state.result.count, reason: "handled")  // inserted or dismissed in another keyboard
                    } else if let why = !own ? "owner" : recordingDocumentID != nil && field.id != recordingDocumentID ? "field"
                                : !channel.takePendingRequest(state.resultFor ?? "") ? "taken" : nil {
                        // another dictation's (or one this keyboard cannot place), the user left the field, or another
                        // keyboard took it or it could not be taken (a rebuilt keyboard could type it again): offer it
                        offer(state.result, (state.resultID, state.resultFor))
                        log(.offered, chars: state.result.count, reason: why)
                    } else {
                        recoveryText = nil  // before the insert, which may offer this answer
                        insert(Self.spaced(state.result, after: field.before), at: field)
                    }
                    if acknowledge(state.resultID, request: state.resultFor) { log(.acknowledged, chars: state.result.count) }
                } else if own {
                    recoveryText = nil
                }
                if own {
                    recordingDocumentID = nil
                    note = state.message
                    retire()
                } else if state.resultFor != nil && state.resultFor == attached {
                    attached = nil  // offered above: the take shown is over
                }
            }
        }
        let alive = state.isAlive(at: now)
        // Late beats with no dictation under way, or a press the app has not taken yet: the app may only be busy.
        if let working, state.listening == working, confirmed != working {
            confirmed = working  // press to recording confirmed, per press
            eventStream?.append("confirmed", id: started, ["request": working, "ms": Int(now.timeIntervalSince(startedAt ?? now) * 1000),
                                                           "woke": waking != nil])
        }
        let idle = stage == nil && awaitingStop == nil && waking == nil
        guard alive || recoverable(state, at: now) && (idle || waking != nil) else {
            if waking != nil {  // the app went off (iOS refused the microphone in the background) or away
                waking = nil
                eventStream?.append("unanswered", id: started, ["request": working ?? NSNull(), "phase": state.phase.rawValue,
                                                                "off": state.offReason?.rawValue ?? NSNull()])
            } else if let working {  // the app turned off or stopped beating under a take (ended by iOS, or stalled)
                eventStream?.append("host_lost", id: started, ["request": working, "phase": state.phase.rawValue,
                                                               "off": state.offReason?.rawValue ?? NSNull(),
                                                               "stale_ms": Int(max(0, now.timeIntervalSince(state.aliveUntil)) * 1000)])
            }
            if saved != nil { saved = nil }
            // Not retired: an app that only stalled (a model load) may still answer, and that answer is offered.
            if let working { _ = channel.takePendingRequest(working) }
            working = nil
            workingSession = nil
            attached = nil
            stage = nil
            awaitingStop = nil
            recordingDocumentID = nil
            offMessage = state.phase == .off ? state.message : ""
            show(.off)
            return
        }
        let progress = state.phase == .recording || state.phase == .processing ? state.message : ""
        if progressMessage != progress { progressMessage = progress }
        if alive && state.phase != .idle {
            unanswered = false  // the app holds the microphone again
        } else if unanswered && waking == nil {
            offMessage = ""
            show(.off)
            return
        }
        if let wait = waking {
            // The field first: a listening that lands on the same read as a field switch is for the field the user left.
            if input.isReadyForInput, recordingDocumentID != nil, input.documentIdentifier != recordingDocumentID {
                endWaking("field")
                return
            } else if state.listening == working {
                waking = nil
                stage = wait.lifted ? .listening : .choosing
                startedAt = now
            } else if now >= wait.deadline {
                // Nobody took the press: Open Voxt shows once. The cancel keeps an app that wakes later from recording.
                waking = nil
                unanswered = true
                eventStream?.append("unanswered", id: started, ["request": working ?? NSNull(), "phase": state.phase.rawValue])
                recordingDocumentID = nil
                send(.cancel, feature: choice)
                offMessage = ""
                show(.off)
                return
            } else if alive && state.command >= started && state.phase != .recording {
                // the app took it but did not record (a call holds the microphone): show what it says
                eventStream?.append("wake_end", id: started, ["request": working ?? NSNull(), "reason": "declined", "phase": state.phase.rawValue])
                waking = nil
            } else {
                show(now < wait.quietUntil ? .ready : .waking)
                return
            }
        }
        if !alive && idle {
            show(.ready)  // a press tries the app before opening Voxt
            return
        }
        if stage == nil && awaitingStop == nil && state.phase == .recording && state.command >= cancelledBefore,
           let take = state.listening, !retired.contains(take) {
            // Re-attach seamlessly if the host is actively recording (e.g. after a
            // temporary keyboard dismissal or extension process restart): only a take the app confirms it records (a
            // press still opening the microphone may be given up) that this keyboard has not given up.
            stage = .listening
            choice = state.feature
            if startedAt == nil { startedAt = now }
            started = state.command
            if take == working {  // its own press (a rebuilt keyboard's pending request): the answer types here
                if recordingDocumentID == nil { recordingDocumentID = input.documentIdentifier }
                workingSession = state.session
            } else {
                attached = take
            }
        }
        if stage != nil {
            // ready or idle: the take was cancelled (by another keyboard, the app's limit), with no answer to wait for
            let ended = state.command >= started && [.processing, .done, .failed, .ready, .idle].contains(state.phase)
            if !ended {
                // The app may not have started yet: the recording shows from the press.
                if state.phase == .recording {
                    if levels.count >= Self.levelCount {
                        levels.removeFirst(levels.count - Self.levelCount + 1)
                    }
                    levels.append(state.level)
                    let partial = state.partial ?? ""
                    if liveTranscript != partial { liveTranscript = partial }
                    show(.recording(state.level))
                } else {
                    if !liveTranscript.isEmpty { liveTranscript = "" }
                    show(.recording(0))
                }
                return
            }
            stage = nil // the app ended it (an interruption, a failure): show what it says
            if !liveTranscript.isEmpty { liveTranscript = "" }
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
        let take = showTake ? state.take : nil
        if saved != take { saved = take }
        switch state.phase {
        case .off: show(.off)
        case .ready, .idle, .done: show(.ready)
        case .recording: show(state.command < cancelledBefore ? .ready : .recording(state.level))  // not taken the cancel yet
        case .processing: show(.processing(translating: state.feature == .translate))
        case .failed: show(.failed(state.message))
        }
    }
}

/// This process's memory footprint in MB, the figure iOS holds a keyboard extension's memory limit against; nil when the
/// kernel does not say.
func memoryFootprintMB() -> Double? {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
    let result = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count) }
    }
    return result == KERN_SUCCESS ? (Double(info.phys_footprint) / 104_857.6).rounded() / 10 : nil
}
