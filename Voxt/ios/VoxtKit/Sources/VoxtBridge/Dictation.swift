import Foundation

// The keyboard and the app talk through the App Group's container: the
// keyboard writes a command, the app writes its state, and each posts a
// Darwin notification so that the other reads the file at once. A keyboard
// extension cannot record, so the app holds the microphone in the
// background and runs the session; the keyboard only asks and types.

/// What the keyboard does with speech (VoxtKit's Feature of the same names).
public enum DictationFeature: String, Codable, Sendable {
    case transcribe
    case translate
}

/// What the keyboard asks the app.
public struct DictationCommand: Codable, Equatable, Sendable {
    public enum Action: String, Codable, Sendable {
        /// Start recording (the button pressed).
        case start
        /// Stop recording and run the rest of the session for feature (the
        /// tap that finishes; the feature was chosen when the finger slid).
        case stop
        /// Cancel the recording or the answer in progress.
        case cancel
        /// Runs the kept take again (take).
        case retry
        /// Deletes the kept take (take).
        case discard
    }

    /// Increases with every command, so that the app handles each once.
    public var id: Int
    public var action: Action
    /// For stop or cancel.
    public var feature: DictationFeature?
    /// For retry and discard.
    public var take: UUID?
    /// The dictation the command belongs to: a UUID string made at the press (start) or the retry and repeated by its
    /// stop and cancel. The answer names it (DictationState.resultFor) and the keyboard's receipt repeats it.
    public var request: String?
    /// For a start that has to wake the app (idle or late beats): past it the keyboard gave up, so the app does not record.
    public var deadline: Date?

    public init(id: Int, action: Action, feature: DictationFeature? = nil, take: UUID? = nil, request: String? = nil,
                deadline: Date? = nil) {
        self.id = id
        self.action = action
        self.feature = feature
        self.take = take
        self.request = request
        self.deadline = deadline
    }

    /// A start whose keyboard has given up waiting for it.
    public func expired(at now: Date) -> Bool {
        deadline.map { $0 <= now } ?? false
    }
}

/// What the app tells the keyboard.
public struct DictationState: Codable, Equatable, Sendable {
    public enum Phase: String, Codable, Sendable {
        /// No session: the keyboard opens the app to start one (offReason says why).
        case off
        /// The app holds the microphone and waits for a command.
        case ready
        /// The app let the microphone go after a while without use and still listens: a start takes it again in place.
        case idle
        case recording
        /// Recognising the speech, then the language model's step.
        case processing
        /// result holds the answer to type.
        case done
        /// message says why.
        case failed
    }

    /// Why the session is off.
    public enum OffReason: String, Codable, Sendable {
        /// The user turned it off: only the user turns it on again.
        case user
        /// No microphone permission.
        case denied
        /// iOS would not open the microphone in the background: only Voxt on screen can.
        case refused
        /// Another problem the message names.
        case failed
    }

    public var phase: Phase
    /// The feature the answer in progress, or the last one, is for.
    public var feature: DictationFeature
    /// The input's level while recording (0...1).
    public var level: Float
    /// The answer, for done.
    public var result: String
    /// Increases with every answer, so that the keyboard types each once.
    public var resultID: Int
    /// Why it failed, or a warning beside a result, in the app's language.
    public var message: String
    /// The last command the app handled.
    public var command: Int
    /// The app's heartbeat: past this the session is gone (the app was
    /// closed or the system stopped it).
    public var aliveUntil: Date
    /// The take the app kept on disk for the last failure or cancel; nil when it was not written.
    public var take: UUID?
    /// Live streaming partial transcript while recording (optional, backwards-compatible).
    public var partial: String?
    /// The request (DictationCommand.request) the answer is for, so the keyboard types only its own dictation's
    /// answer; nil from an app that does not say. On disk as "for".
    public var resultFor: String?
    /// The app's keyboard session: a new UUID string each time the app turns it on, so a keyboard can tell that its
    /// request went to a session that is gone (the app was relaunched or turned the session off and on).
    public var session: String?
    /// For off.
    public var offReason: OffReason?
    /// The request whose audio the microphone is taking now: the keyboard says it listens only once this names its press.
    public var listening: String?

    enum CodingKeys: String, CodingKey {
        case phase, feature, level, result, resultID, message, command, aliveUntil, take, partial, session, offReason, listening
        case resultFor = "for"
    }

    public init(phase: Phase, feature: DictationFeature = .transcribe, level: Float = 0, result: String = "", resultID: Int = 0,
                message: String = "", command: Int = 0, aliveUntil: Date = .distantPast, take: UUID? = nil, partial: String? = nil,
                resultFor: String? = nil, session: String? = nil, offReason: OffReason? = nil, listening: String? = nil) {
        self.phase = phase
        self.feature = feature
        self.level = level
        self.result = result
        self.resultID = resultID
        self.message = message
        self.command = command
        self.aliveUntil = aliveUntil
        self.take = take
        self.partial = partial
        self.resultFor = resultFor
        self.session = session
        self.offReason = offReason
        self.listening = listening
    }

    /// Whether the app is there to answer a command at now.
    public func isAlive(at now: Date) -> Bool {
        phase != .off && aliveUntil > now
    }
}

/// The dictation a keyboard waits for: its request, the app's session that took it, and the field it started in.
public struct PendingRequest: Codable, Equatable, Sendable {
    public var request: String
    public var session: String?
    public var document: UUID?

    public init(request: String, session: String?, document: UUID?) {
        self.request = request
        self.session = session
        self.document = document
    }
}

/// The files and notifications between the keyboard and the app.
public final class DictationChannel: @unchecked Sendable {
    public enum Signal: String, Sendable {
        case command
        case state
    }

    /// The app's link that turns the keyboard's session on (the keyboard
    /// opens it when no session is alive).
    public static let startURL = URL(string: "voxt://dictation")!
    /// The keyboard's link that opens History.
    public static let historyURL = URL(string: "voxt://history")!

    /// Whether url is the keyboard's History link.
    public static func isHistory(_ url: URL) -> Bool {
        url.scheme == "voxt" && url.host == "history"
    }

    /// Whether url is the keyboard's link.
    public static func isStart(_ url: URL) -> Bool {
        url.scheme == "voxt" && url.host == "dictation"
    }

    /// The App Group both targets name in their Info.plist (VoxtAppGroup),
    /// set from the build setting VOXT_APP_GROUP.
    public static var appGroup: String? {
        guard let group = Bundle.main.object(forInfoDictionaryKey: "VoxtAppGroup") as? String, !group.isEmpty else { return nil }
        return group
    }

    /// The channel in the App Group's container; nil when the container
    /// cannot be opened (a keyboard without full access, or no group).
    public static func shared(group: String? = appGroup) -> DictationChannel? {
        guard let group, let container = FileManager.default.containerURL(forSecurityApplicationGroupIdentifier: group) else { return nil }
        return DictationChannel(directory: container.appendingPathComponent("Dictation", isDirectory: true), name: group)
    }

    let directory: URL
    /// Prefixes the Darwin notifications, which are system-wide.
    let name: String
    private let lock = NSLock()

    public init(directory: URL, name: String) {
        self.directory = directory
        self.name = name
    }

    private var commandURL: URL { directory.appendingPathComponent("command.json") }
    private var stateURL: URL { directory.appendingPathComponent("state.json") }
    private var ackURL: URL { directory.appendingPathComponent("ack.json") }
    private var languageURL: URL { directory.appendingPathComponent("language.json") }
    /// One file per pending request, so taking one never touches another: two keyboards hold separate channels
    /// (shared() makes a new one each time), and this instance's lock does not guard the other's.
    private var requestsURL: URL { directory.appendingPathComponent("requests", isDirectory: true) }

    private struct ResultAck: Codable {
        var resultID: Int
        var request: String?
    }

    private struct LanguagePreference: Codable {
        var language: String
    }

    func notificationName(_ signal: Signal) -> String { "\(name).dictation.\(signal.rawValue)" }

    /// Writes command and returns the id it went under (see commit).
    @discardableResult
    public func send(_ command: DictationCommand) throws -> Int {
        let id = try withCommandLock { try commit(command) }
        post(.command)
        return id
    }

    /// Writes a cancel for the dictation whose start had id `start`, unless the app never read that start and another
    /// dictation's newer command replaced it: the cancel would destroy that command, and the app never runs the
    /// replaced start. Returns the id written, or nil when it is not written.
    public func cancel(_ command: DictationCommand, start: Int) throws -> Int? {
        let id = try withCommandLock { () -> Int? in
            if let latest = self.command(), latest.request != command.request, (state()?.command ?? 0) < start { return nil }
            return try commit(command)
        }
        if id != nil { post(.command) }
        return id
    }

    /// Under the command lock: another keyboard process may have written, and the app read, the id this one prepared,
    /// and the app drops an id it has seen. The command goes under the next id the file and the app's state leave.
    private func commit(_ command: DictationCommand) throws -> Int {
        var command = command
        command.id = max(command.id, (self.command()?.id ?? 0) + 1, (state()?.command ?? 0) + 1)
        try write(command, to: commandURL)
        return command.id
    }

    /// Two keyboard processes (one rebuilt, or not yet gone) write the one command file: a cancel's check and its write
    /// must not interleave with another keyboard's start. flock serializes them across processes.
    private func withCommandLock<T>(_ body: () throws -> T) throws -> T {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let fd = open(directory.appendingPathComponent("command.lock").path, O_CREAT | O_RDWR, 0o600)
        guard fd >= 0 else { throw CocoaError(.fileWriteUnknown) }
        defer { close(fd) }  // closing drops the lock
        flock(fd, LOCK_EX)
        return try body()
    }

    public func command() -> DictationCommand? {
        read(DictationCommand.self, from: commandURL)
    }

    public func publish(_ state: DictationState) throws {
        try write(state, to: stateURL)
        published?(state)
        post(.state)
    }

    /// Tests only: sees every state the app publishes, which a later read of state.json may have replaced already.
    var published: ((DictationState) -> Void)?

    public func state() -> DictationState? {
        read(DictationState.self, from: stateURL)
    }

    /// Tells the app that the keyboard has handled resultID, the answer for request, so the app can
    /// remove the answer text from state.json without racing command.json.
    public func acknowledge(_ resultID: Int, request: String? = nil) throws {
        try write(ResultAck(resultID: resultID, request: request), to: ackURL)
        post(.command)
    }

    /// The keyboard's own record of the dictation it waits for, kept here so that a keyboard rebuilt meanwhile types
    /// its answer. The app never reads it. A newer press supersedes the older ones: their answers are only offered.
    public func setPendingRequest(_ pending: PendingRequest) throws {
        let file = requestFile(pending.request)
        try FileManager.default.createDirectory(at: requestsURL, withIntermediateDirectories: true)
        try write(pending, to: file)
        beforePrune?()
        // Only strictly older records go: a keyboard that wrote earlier but prunes later must not remove a newer press.
        let written = modified(file)
        for other in requestFiles() where modified(other) < written {
            try? FileManager.default.removeItem(at: other)  // gone already: another keyboard took or superseded it
        }
    }

    /// Tests only: runs inside setPendingRequest between the write and the prune, so a test can put another keyboard's press there.
    var beforePrune: (() -> Void)?

    /// The newest pending request.
    public func pendingRequest() -> PendingRequest? {
        let newest = requestFiles().max { modified($0) < modified($1) }
        return newest.flatMap { read(PendingRequest.self, from: $0) }
    }

    /// Removes request's record: true for the one caller, in any process, whose unlink removed it, so of two keyboards
    /// (one rebuilt, one not yet gone) only one types the answer, and no request is removed for another.
    public func takePendingRequest(_ request: String) -> Bool {
        beforeTake?()
        return (try? FileManager.default.removeItem(at: requestFile(request))) != nil
    }

    /// Tests only: runs inside takePendingRequest before the record goes, so a test can put another keyboard's write there.
    var beforeTake: (() -> Void)?

    private func requestFile(_ request: String) -> URL {
        let name = request.addingPercentEncoding(withAllowedCharacters: .alphanumerics) ?? "request"
        return requestsURL.appendingPathComponent("\(name).json")
    }

    private func requestFiles() -> [URL] {
        (try? FileManager.default.contentsOfDirectory(at: requestsURL, includingPropertiesForKeys: [.contentModificationDateKey])) ?? []
    }

    private func modified(_ url: URL) -> Date {
        (try? url.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
    }

    private var appearedURL: URL { directory.appendingPathComponent("appeared.json") }
    private struct Appeared: Codable { var at: Date }

    /// The keyboard came on screen: the app restores the local models a release let go, so the press after it does
    /// not wait for them. Posted as a command signal; the app's heartbeat reads it too, as it does commands.
    public func keyboardAppeared(at: Date = Date()) throws {
        try write(Appeared(at: at), to: appearedURL)
        post(.command)
    }

    /// When the keyboard last came on screen, or nil.
    public func appeared() -> Date? {
        read(Appeared.self, from: appearedURL)?.at
    }

    /// The highest resultID acknowledged by the keyboard, or 0 when none.
    public func acknowledgedResultID() -> Int {
        read(ResultAck.self, from: ackURL)?.resultID ?? 0
    }

    /// The request the last acknowledged answer was for. Unlike its number, it stays unique when the app's count starts over.
    public func acknowledgedRequest() -> String? {
        read(ResultAck.self, from: ackURL)?.request
    }

    /// Stores the app's UI language preference ("", "en", "zh-Hans") so the
    /// keyboard extension follows it immediately, even when dictation is off.
    public func setLanguage(_ tag: String) throws {
        try write(LanguagePreference(language: tag), to: languageURL)
        post(.state)
    }

    /// Reads the app's UI language preference, or "" when unset.
    public func language() -> String {
        read(LanguagePreference.self, from: languageURL)?.language ?? ""
    }

    private var diagnosticsURL: URL { directory.appendingPathComponent("events-on") }

    /// The diagnostics switch (Settings → Voxt keyboard, off by default), one marker file both processes read, so a
    /// shipped build turns event files on only when the user does. Off deletes the event files.
    public var diagnostics: Bool {
        get { FileManager.default.fileExists(atPath: diagnosticsURL.path) }
        set {
            if newValue {
                try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
                FileManager.default.createFile(atPath: diagnosticsURL.path, contents: nil)
            } else {  // off also deletes what was kept: the marker first, so a writer past its check sees it gone afterwards
                try? FileManager.default.removeItem(at: diagnosticsURL)
                eventFiles.forEach { try? FileManager.default.removeItem(at: $0) }
            }
        }
    }

    /// Both processes' event files, for the user to share.
    public var eventFiles: [URL] {
        let names = (try? FileManager.default.contentsOfDirectory(atPath: directory.path)) ?? []
        return names.filter { $0.hasPrefix("events-") && $0 != diagnosticsURL.lastPathComponent }.sorted().map(directory.appendingPathComponent)
    }

    /// This process's event file ("app", "keyboard") while diagnostics are on, else nil.
    public func events(_ process: String) -> EventStream? {
        diagnostics ? EventStream(url: directory.appendingPathComponent("events-\(process).jsonl"), marker: diagnosticsURL) : nil
    }

    /// Calls handler, on the main queue, whenever the other side posts
    /// signal, until the observation is released.
    public func observe(_ signal: Signal, handler: @escaping @Sendable () -> Void) -> DarwinObservation {
        DarwinObservation(name: notificationName(signal), handler: handler)
    }

    private func write<T: Encodable>(_ value: T, to url: URL) throws {
        let data = try JSONEncoder().encode(value)
        lock.lock()
        defer { lock.unlock() }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        #if os(iOS)
        try data.write(to: url, options: [.atomic, .completeFileProtectionUntilFirstUserAuthentication])
        #else
        try data.write(to: url, options: .atomic)
        #endif
    }

    private func read<T: Decodable>(_ type: T.Type, from url: URL) -> T? {
        lock.lock()
        let data = try? Data(contentsOf: url)
        lock.unlock()
        return data.flatMap { try? JSONDecoder().decode(type, from: $0) }
    }

    /// Tests only: posts nothing, so a test decides when each side reads.
    var muted = false

    private func post(_ signal: Signal) {
        guard !muted else { return }
        CFNotificationCenterPostNotification(CFNotificationCenterGetDarwinNotifyCenter(),
                                             CFNotificationName(notificationName(signal) as CFString), nil, nil, true)
    }
}

/// A Darwin notification observer, removed when released.
/// Uses a locked token table instead of an unretained raw object pointer so
/// callbacks arriving concurrently with `deinit` can never dereference freed memory.
public final class DarwinObservation: @unchecked Sendable {
    private static let lock = NSLock()
    private static var nextToken: UInt = 1
    private static var handlers: [UInt: @Sendable () -> Void] = [:]

    private let token: UInt
    private let name: String

    init(name: String, handler: @escaping @Sendable () -> Void) {
        self.name = name
        let token: UInt = Self.lock.withLock {
            let current = Self.nextToken
            Self.nextToken = current &+ 1
            if Self.nextToken == 0 { Self.nextToken = 1 }
            Self.handlers[current] = handler
            return current
        }
        self.token = token
        let observer = UnsafeRawPointer(bitPattern: token)
        CFNotificationCenterAddObserver(CFNotificationCenterGetDarwinNotifyCenter(), observer, { _, observer, _, _, _ in
            guard let observer else { return }
            let token = UInt(bitPattern: observer)
            let handler = DarwinObservation.lock.withLock { DarwinObservation.handlers[token] }
            guard let handler else { return }
            DispatchQueue.main.async { handler() }
        }, name as CFString, nil, .deliverImmediately)
    }

    deinit {
        Self.lock.withLock {
            _ = Self.handlers.removeValue(forKey: token)
        }
        CFNotificationCenterRemoveObserver(
            CFNotificationCenterGetDarwinNotifyCenter(),
            UnsafeRawPointer(bitPattern: token),
            CFNotificationName(name as CFString),
            nil
        )
    }
}
