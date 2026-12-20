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

    public init(id: Int, action: Action, feature: DictationFeature? = nil, take: UUID? = nil) {
        self.id = id
        self.action = action
        self.feature = feature
        self.take = take
    }
}

/// What the app tells the keyboard.
public struct DictationState: Codable, Equatable, Sendable {
    public enum Phase: String, Codable, Sendable {
        /// No session: the keyboard opens the app to start one.
        case off
        /// The app holds the microphone and waits for a command.
        case ready
        case recording
        /// Recognising the speech, then the language model's step.
        case processing
        /// result holds the answer to type.
        case done
        /// message says why.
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
    /// The start or retry command whose work the answer is, so the keyboard types only its own dictation's answer;
    /// nil from an app that does not say.
    public var resultFor: Int?

    public init(phase: Phase, feature: DictationFeature = .transcribe, level: Float = 0, result: String = "", resultID: Int = 0,
                message: String = "", command: Int = 0, aliveUntil: Date = .distantPast, take: UUID? = nil, partial: String? = nil,
                resultFor: Int? = nil) {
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
    }

    /// Whether the app is there to answer a command at now.
    public func isAlive(at now: Date) -> Bool {
        phase != .off && aliveUntil > now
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

    /// E2/D7: one process's event file in the shared container ("app", "keyboard"), or nil until a local test build
    /// called turnEventsOn(), so a shipped build writes none. Ids, kinds, lengths, hashes and times only.
    public func events(_ process: String) -> EventStream? {
        guard FileManager.default.fileExists(atPath: directory.appendingPathComponent("events-on").path) else { return nil }
        return EventStream(url: directory.appendingPathComponent("events-\(process).jsonl"))
    }

    public func turnEventsOn() {
        try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        FileManager.default.createFile(atPath: directory.appendingPathComponent("events-on").path, contents: nil)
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

    private struct ResultAck: Codable {
        var resultID: Int
    }

    private struct LanguagePreference: Codable {
        var language: String
    }

    func notificationName(_ signal: Signal) -> String { "\(name).dictation.\(signal.rawValue)" }

    public func send(_ command: DictationCommand) throws {
        try write(command, to: commandURL)
        post(.command)
    }

    public func command() -> DictationCommand? {
        read(DictationCommand.self, from: commandURL)
    }

    public func publish(_ state: DictationState) throws {
        try write(state, to: stateURL)
        post(.state)
    }

    public func state() -> DictationState? {
        read(DictationState.self, from: stateURL)
    }

    /// Tells the app that the keyboard has handled resultID, so the app can
    /// remove the answer text from state.json without racing command.json.
    public func acknowledge(_ resultID: Int) throws {
        try write(ResultAck(resultID: resultID), to: ackURL)
        post(.command)
    }

    /// The highest resultID acknowledged by the keyboard, or 0 when none.
    public func acknowledgedResultID() -> Int {
        read(ResultAck.self, from: ackURL)?.resultID ?? 0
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

    private func post(_ signal: Signal) {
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
