import Foundation
import Testing
import VoxtBridge
@testable import VoxtKeyboard
@testable import VoxtKit

final class FakeRecorder: AudioRecorder, MicrophoneHolder, @unchecked Sendable {
    var seconds: Double = 2
    var recordedSoFar: [Float]?
    var stopSamples: [Float]?
    var startError: Error?
    private(set) var started = 0
    private(set) var cancelled = 0

    /// When set, start waits in the middle until finishStart().
    var holds = false
    private let lock = NSLock()
    private var running = false
    private var waiting: CheckedContinuation<Void, Never>?
    private var interrupted: (@Sendable () -> Void)?

    func start(onLevel: @escaping @Sendable (Float) -> Void, onInterrupted: @escaping @Sendable () -> Void) async throws {
        if let startError {
            throw startError
        }
        if lock.withLock({ running }) {
            throw RecorderError.busy
        }
        started += 1
        if holds {
            await withCheckedContinuation { continuation in
                lock.withLock { waiting = continuation }
            }
        }
        lock.withLock {
            running = true
            interrupted = onInterrupted
        }
        onLevel(0.5)
    }

    func triggerInterruption() {
        let cb = lock.withLock { interrupted }
        cb?()
    }

    var isHolding: Bool { lock.withLock { waiting != nil } }

    /// Lets a held start (holds) go on.
    func finishStart() {
        lock.withLock {
            waiting?.resume()
            waiting = nil
        }
    }

    private var samples: [Float] {
        recordedSoFar ?? [Float](repeating: 0.1, count: Int(seconds * Double(Recording.sampleRate)))
    }

    func samples(from index: Int) -> [Float] {
        lock.withLock { running ? Array(samples.dropFirst(index)) : [] }
    }

    func stop() -> Recording {
        lock.withLock { running = false }
        return Recording(samples: stopSamples ?? samples)
    }

    func cancel() {
        lock.withLock { running = false }
        cancelled += 1
    }

    // MicrophoneHolder: the keyboard's session.
    var holdError: Error?
    private var completedHolds = 0
    var heldCount: Int { lock.withLock { completedHolds } }
    private(set) var releases = 0
    private var lost: (@Sendable (Error?) -> Void)?
    var isHeld: Bool { heldCount > releases }

    /// When set, each hold waits until openHold(), first come first served.
    var gatesHold = false
    private var holdWaiters: [CheckedContinuation<Void, Never>] = []
    var waitingHolds: Int { lock.withLock { holdWaiters.count } }

    func openHold() {
        lock.withLock { holdWaiters.removeFirst() }.resume()
    }

    func hold(onLost: @escaping @Sendable (Error?) -> Void) async throws {
        if let holdError {
            throw holdError
        }
        if gatesHold {
            await withCheckedContinuation { continuation in
                lock.withLock { holdWaiters.append(continuation) }
            }
        }
        lock.withLock {
            completedHolds += 1
            lost = onLost
        }
    }

    func release() { releases += 1 }

    func loseMicrophone(_ error: Error? = nil) {
        let cb = lock.withLock { lost }
        cb?(error)
    }
}

final class FakeSpeech: SpeechEngine, @unchecked Sendable {
    var text: String
    var error: Error?
    private(set) var inputs: [SpeechInput] = []

    init(_ text: String, error: Error? = nil) {
        self.text = text
        self.error = error
    }

    func transcribe(_ input: SpeechInput) async throws -> String {
        inputs.append(input)
        if let error {
            throw error
        }
        return text
    }
}

final class FakeCore: CoreService, @unchecked Sendable {
    var answer = ProcessResult(text: "done", latencyMillis: 1)
    var error: Error?
    /// When set, process waits until the task is cancelled.
    var hang = false
    private let lock = NSLock()
    private var received: [ProcessRequest] = []
    private var receivedSpeech: [SpeechRequest] = []
    /// What process got; the session calls it off the main actor.
    var requests: [ProcessRequest] { lock.withLock { received } }
    /// What transcribe got.
    var speechRequests: [SpeechRequest] { lock.withLock { receivedSpeech } }

    func process(_ request: ProcessRequest) async throws -> ProcessResult {
        lock.withLock { received.append(request) }
        if hang {
            while !Task.isCancelled {
                await Task.yield()
            }
            throw CoreError(code: CoreError.cancelled, message: "cancelled")
        }
        if let error {
            throw error
        }
        return answer
    }

    func transcribe(_ request: SpeechRequest) async throws -> SpeechResult {
        lock.withLock { receivedSpeech.append(request) }
        return SpeechResult(text: "remote", latencyMillis: 1)
    }

    func testProvider(_ provider: CoreProvider) async throws -> TestResult { TestResult(latencyMillis: 1) }
    func testSpeech(_ provider: SpeechProvider) async throws -> TestResult { TestResult(latencyMillis: 1) }
    func presets() async throws -> [Preset] { [] }
    func speechPresets() async throws -> [SpeechPreset] { [] }
    func languages() async throws -> [Language] { [] }
}

func scratchDirectory() -> URL {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("voxtkit-tests-\(UUID().uuidString)")
    try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    return url
}

/// Moves a take's metadata date back in time, as a launch weeks later would see it.
func ageTake(_ id: UUID, in directory: URL, by seconds: TimeInterval) throws {
    let url = directory.appendingPathComponent(id.uuidString).appendingPathExtension("json")
    var take = try JSONDecoder().decode(Take.self, from: Data(contentsOf: url))
    take.date -= seconds
    try JSONEncoder().encode(take).write(to: url)
}

struct Harness {
    let recorder = FakeRecorder()
    let speech: FakeSpeech
    let core = FakeCore()
    let keys = MemoryKeyStore([KeyAccount.languageModel("openai"): "sk-test"])
    let history: HistoryStore
    let takes: TakeStore?
    var allowed = true
    var microphoneAllowed: (@Sendable () async -> Bool)?

    init(speech: String = "hello there", takes: TakeStore? = nil, history: HistoryStore = HistoryStore(directory: scratchDirectory())) {
        self.speech = FakeSpeech(speech)
        self.takes = takes
        self.history = history
    }

    @MainActor
    func session(_ feature: Feature, settings: AppSettings = AppSettings()) -> VoiceSession {
        let speech = self.speech
        let allowed = self.allowed
        let micCheck = self.microphoneAllowed ?? { allowed }
        var env = SessionEnvironment(core: core, recorder: recorder, keys: keys, history: history,
                                     speech: { _, _ in speech }, microphoneAllowed: micCheck)
        env.takes = takes
        env.flushInterval = .milliseconds(20)
        return VoiceSession(environment: env, feature: feature, settings: { settings })
    }
}

extension VoiceSession {
    /// Waits for the session to leave its busy states.
    func settled() async {
        await waitUntil { !isBusy }
    }
}

/// Yields until done() or gives up (the session's steps run in tasks).
@MainActor
func waitUntil(_ done: () -> Bool) async {
    for _ in 0..<10_000 where !done() {
        await Task.yield()
    }
}

/// Waits for done() however long a busy machine takes: there is no deadline to miss, and the suite's
/// time limit bounds a run where it never holds. The 1 ms pause only keeps the loop from spinning.
@MainActor
func eventually(_ done: () -> Bool) async {
    while !done() && !Task.isCancelled {
        try? await Task.sleep(for: .milliseconds(1))
    }
}

/// Waits in real time, for the timers (heartbeat, polling).
@MainActor
func waitUntil(seconds: Double, _ done: () -> Bool) async {
    let deadline = Date().addingTimeInterval(seconds)
    while !done() && Date() < deadline {
        try? await Task.sleep(for: .milliseconds(5))
    }
}

/// A keyboard for tests. Every press waits for the app's listening until its deadline; 30 s here, so parallel tests that
/// hold the main actor for seconds do not run out the app's copy of it. Tests about the deadline set their own.
@MainActor
func testKeyboard(channel: DictationChannel?, input: TextInput, openApp: @escaping (URL) -> Void) -> KeyboardModel {
    let keyboard = KeyboardModel(channel: channel, input: input, openApp: openApp)
    keyboard.handshakeTimeout = 30
    return keyboard
}

/// Waits up to seconds for done(), then requires it: a step that never comes fails the test instead of hanging it.
@MainActor
func require(within seconds: Double = 10, _ done: () -> Bool, sourceLocation: SourceLocation = #_sourceLocation) async throws {
    await waitUntil(seconds: seconds, done)
    try #require(done(), sourceLocation: sourceLocation)
}

/// The keyboard's channel in a scratch directory, with its own notifications.
func testChannel() -> DictationChannel {
    DictationChannel(directory: scratchDirectory(), name: "dev.voxt.tests.\(UUID().uuidString)")
}

/// Keys in memory.
final class MemoryKeyStore: KeyStore, @unchecked Sendable {
    private var keys: [String: String]
    private let lock = NSLock()

    init(_ keys: [String: String] = [:]) {
        self.keys = keys
    }

    func key(_ account: String) -> String? {
        lock.lock()
        defer { lock.unlock() }
        return keys[account]
    }

    func setKey(_ key: String?, for account: String) throws {
        lock.lock()
        defer { lock.unlock() }
        keys[account] = key?.isEmpty == false ? key : nil
    }
}

extension DictationCommand {
    /// The command without its request, a UUID the keyboard makes at random.
    var unnamed: DictationCommand { DictationCommand(id: id, action: action, feature: feature, take: take) }
}

extension KeyboardModel {
    /// For stubs that play the app: the press and the Finish tap a user makes, so the answer published next can name
    /// this keyboard's own request (a real UUID). An answer that names none is of unknown owner and only offered.
    func ask(_ channel: DictationChannel) -> DictationCommand? {
        press()
        listened(channel)
        release()
        release()
        return channel.command()
    }
}

extension KeyboardModel {
    /// For stubs that play the app: it took the keyboard's last start and records for it (the listening a press waits for).
    func listened(_ channel: DictationChannel) {
        guard let start = channel.command(), start.action == .start, var state = channel.state() else { return }
        state.phase = .recording
        state.command = start.id
        state.listening = start.request
        try? channel.publish(state)
        refresh()
    }
}

extension DictationState {
    /// This answer, named for the request of asked (the keyboard's last command) and past it.
    func named(_ asked: DictationCommand?) -> DictationState {
        var state = self
        state.resultFor = asked?.request
        state.command = max(command, asked?.id ?? 0)
        return state
    }
}
