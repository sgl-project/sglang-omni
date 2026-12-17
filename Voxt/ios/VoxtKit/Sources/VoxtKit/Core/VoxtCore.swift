import CVoxtCore
import Foundation
import VoxtBridge

/// Request to compile a deterministic, secret-free `ResolvedASRPlan` via Go's `speech.plan` RPC.
/// Matches `voxtcore.ASRPlanRequest` (`Voxt/ios/voxtcore/plan.go`).
public struct SpeechPlanRequest: Codable, Equatable, Sendable {
    public var preset: String?
    public var endpoint: String?
    public var model: String?
    public var appID: String?
    public var language: String?
    public var languageHints: [String]?
    public var prompt: String?
    public var terms: [Term]?
    /// Accepted for request-shape compatibility; Go NEVER copies `key` into the returned plan.
    public var key: String?

    public init(
        preset: String? = nil,
        endpoint: String? = nil,
        model: String? = nil,
        appID: String? = nil,
        language: String? = nil,
        languageHints: [String]? = nil,
        prompt: String? = nil,
        terms: [Term]? = nil,
        key: String? = nil
    ) {
        self.preset = preset
        self.endpoint = endpoint
        self.model = model
        self.appID = appID
        self.language = language
        self.languageHints = languageHints
        self.prompt = prompt
        self.terms = terms
        self.key = key
    }
}

/// A failed core call: a code to tell failures apart by
/// (ios/voxtcore/call.go's Code* constants) and a message for the log.
public struct CoreError: Error, Equatable, Sendable, Decodable, LocalizedError {
    public var code: String
    public var message: String
    /// What a language model's setup lacks, for a config error
    /// (call.go's Field* constants); the message is then for the log.
    public var field: String?

    public init(code: String, message: String, field: String? = nil) {
        self.code = code
        self.message = message
        self.field = field
    }

    public var errorDescription: String? { message }

    public static let cancelled = "cancelled"
    public static let config = "config"
    public static let noText = "no_text"
    public static let empty = "empty"
    public static let untranslated = "untranslated"
    public static let truncated = "truncated"
    public static let languageModel = "language_model"
    public static let speech = "speech"
}

/// What the app asks of the Go core; VoxtCore is the real one, tests use
/// fakes.
public protocol CoreService: Sendable {
    func process(_ request: ProcessRequest) async throws -> ProcessResult
    func transcribe(_ request: SpeechRequest) async throws -> SpeechResult
    func testProvider(_ provider: CoreProvider) async throws -> TestResult
    func testSpeech(_ provider: SpeechProvider) async throws -> TestResult
    func presets() async throws -> [Preset]
    func speechPresets() async throws -> [SpeechPreset]
    func languages() async throws -> [Language]
    func warmup(_ request: WarmupRequest) async throws -> WarmupResult
    func streamStart(_ request: StreamStartRequest) async throws -> StreamStartResult
    func streamPush(_ request: StreamPushRequest) async throws -> StreamPushResult
    func streamFinish(_ request: StreamFinishRequest) async throws -> SpeechResult
    func streamCancel(_ request: StreamCancelRequest) async throws -> StreamCancelResult
    func cleanAudio(_ request: AudioCleanRequest) async throws -> AudioCleanResult
    func composePrompts(_ request: ComposePromptsRequest) async throws -> ComposePromptsResult
    func resolveASRPlan(_ request: SpeechPlanRequest) async throws -> ResolvedASRPlan
    /// Reads the library file at path (ios/voxtcore/library.go); a file
    /// snippet whose trigger is one of snippets' to dictation takes its spelling.
    func readLibrary(at path: String, snippets: [Snippet]) async throws -> Library
    /// Writes library as a library file at path.
    func writeLibrary(_ library: Library, to path: String) async throws
}

public extension CoreService {
    func warmup(_ request: WarmupRequest) async throws -> WarmupResult {
        WarmupResult(warmed: false, latencyMillis: 0)
    }

    func streamStart(_ request: StreamStartRequest) async throws -> StreamStartResult {
        StreamStartResult(streaming: false, streamID: nil)
    }

    func streamPush(_ request: StreamPushRequest) async throws -> StreamPushResult {
        StreamPushResult(bytesSent: 0, partial: nil)
    }

    func streamFinish(_ request: StreamFinishRequest) async throws -> SpeechResult {
        throw CoreError(code: CoreError.speech, message: "streaming not supported")
    }

    func streamCancel(_ request: StreamCancelRequest) async throws -> StreamCancelResult {
        StreamCancelResult(closed: false)
    }

    func cleanAudio(_ request: AudioCleanRequest) async throws -> AudioCleanResult {
        AudioCleanResult(pcmBase64: request.pcmBase64)
    }

    func composePrompts(_ request: ComposePromptsRequest) async throws -> ComposePromptsResult {
        ComposePromptsResult()
    }

    func resolveASRPlan(_ request: SpeechPlanRequest) async throws -> ResolvedASRPlan {
        throw CoreError(code: CoreError.config, message: "speech plan not supported")
    }

    func readLibrary(at path: String, snippets: [Snippet]) async throws -> Library {
        throw CoreError(code: CoreError.config, message: "library files not supported")
    }

    func writeLibrary(_ library: Library, to path: String) async throws {
        throw CoreError(code: CoreError.config, message: "library files not supported")
    }
}

/// The Go core over its C ABI. A call runs on a background queue (the C
/// call blocks) and is cancelled with the task that awaits it.
public struct VoxtCore: CoreService {
    private static let queue = DispatchQueue(label: "voxt.core", qos: .userInitiated, attributes: .concurrent)

    public init() {}

    public func process(_ request: ProcessRequest) async throws -> ProcessResult {
        try await call("process", request)
    }

    public func transcribe(_ request: SpeechRequest) async throws -> SpeechResult {
        try await call("speech.transcribe", request)
    }

    public func testProvider(_ provider: CoreProvider) async throws -> TestResult {
        try await call("provider.test", provider)
    }

    public func testSpeech(_ provider: SpeechProvider) async throws -> TestResult {
        try await call("speech.test", provider)
    }

    public func presets() async throws -> [Preset] {
        try await call("presets", Empty())
    }

    public func speechPresets() async throws -> [SpeechPreset] {
        try await call("speech.presets", Empty())
    }

    public func languages() async throws -> [Language] {
        try await call("languages", Empty())
    }

    public func warmup(_ request: WarmupRequest) async throws -> WarmupResult {
        try await call("warmup", request)
    }

    public func streamStart(_ request: StreamStartRequest) async throws -> StreamStartResult {
        try await call("speech.stream.start", request)
    }

    public func streamPush(_ request: StreamPushRequest) async throws -> StreamPushResult {
        try await call("speech.stream.push", request)
    }

    public func composePrompts(_ request: ComposePromptsRequest) async throws -> ComposePromptsResult {
        try await call("compose.prompts", request)
    }

    public func resolveASRPlan(_ request: SpeechPlanRequest) async throws -> ResolvedASRPlan {
        try await call("speech.plan", request)
    }

    public func streamFinish(_ request: StreamFinishRequest) async throws -> SpeechResult {
        try await call("speech.stream.finish", request)
    }

    public func streamCancel(_ request: StreamCancelRequest) async throws -> StreamCancelResult {
        try await call("speech.stream.cancel", request)
    }

    public func cleanAudio(_ request: AudioCleanRequest) async throws -> AudioCleanResult {
        try await call("audio.clean", request)
    }

    public func readLibrary(at path: String, snippets: [Snippet]) async throws -> Library {
        try await call("library.read", LibraryPath(path: path, snippets: snippets))
    }

    public func writeLibrary(_ library: Library, to path: String) async throws {
        let _: Done = try await call("library.write", LibraryWrite(path: path, library: library))
    }

    struct LibraryPath: Encodable {
        var path: String
        var snippets: [Snippet]
    }

    struct LibraryWrite: Encodable {
        var path: String
        var library: Library
    }

    struct Done: Decodable {}

    struct Empty: Encodable {}

    private struct Reply<R: Decodable>: Decodable {
        var result: R?
        var error: CoreError?
    }

    /// Runs method with params; the reply's result, or its error thrown.
    func call<P: Encodable, R: Decodable>(_ method: String, _ params: P) async throws -> R {
        try Task.checkCancellation()
        let data = try JSONEncoder().encode(params)
        let id = UUID().uuidString
        let gate = CallGate()
        let reply: Data = try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                Self.queue.async {
                    guard gate.begin() else {
                        continuation.resume(throwing: CancellationError())
                        return
                    }
                    let out = Self.rawCall(id: id, method: method, params: data)
                    gate.finish()
                    continuation.resume(returning: out)
                }
            }
        } onCancel: {
            if gate.cancel() {
                _ = id.withCString { VoxtCoreCancel($0) }
            }
        }
        let decoded = try JSONDecoder().decode(Reply<R>.self, from: reply)
        if let error = decoded.error {
            throw error
        }
        guard let result = decoded.result else {
            throw CoreError(code: "reply", message: "the core's reply to \(method) has no result")
        }
        return result
    }

    /// The blocking C call.
    static func rawCall(id: String, method: String, params: Data) -> Data {
        let json = String(decoding: params, as: UTF8.self)
        guard let reply = VoxtCoreCall(id, method, json) else {
            return Data(#"{"error":{"code":"reply","message":"no reply"}}"#.utf8)
        }
        defer { VoxtCoreFree(reply) }
        return Data(bytes: reply, count: strlen(reply))
    }
}

/// Synchronizes task cancellation with the background queue running VoxtCoreCall.
private final class CallGate: @unchecked Sendable {
    private enum State { case pending, started, finished, cancelled }
    private let lock = NSLock()
    private var state = State.pending

    func begin() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard state == .pending else { return false }
        state = .started
        return true
    }

    func finish() {
        lock.lock()
        if state == .started {
            state = .finished
        }
        lock.unlock()
    }

    /// Returns true when VoxtCoreCall has already been entered and needs VoxtCoreCancel.
    func cancel() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        switch state {
        case .pending:
            state = .cancelled
            return false
        case .started:
            state = .cancelled
            return true
        case .finished, .cancelled:
            return false
        }
    }
}
