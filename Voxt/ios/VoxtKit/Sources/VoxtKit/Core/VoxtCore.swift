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
    public var speechTransport: String?
    public var liveStreaming: Bool?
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
        speechTransport: String? = nil,
        liveStreaming: Bool? = nil,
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
        self.speechTransport = speechTransport
        self.liveStreaming = liveStreaming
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
    /// Optional rotated OAuth session blob propagated even when the downstream RPC failed.
    public let rotatedKey: String?

    public init(code: String, message: String, field: String? = nil, rotatedKey: String? = nil) {
        self.code = code
        self.message = message
        self.field = field
        self.rotatedKey = rotatedKey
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
    func diarize(_ request: SpeechRequest) async throws -> SpeechResult
    func summarizeMeeting(_ request: MeetingSummaryRequest) async throws -> MeetingSummaryResult
    func meetingSummarizeStart(_ request: MeetingSummaryRequest) async throws -> MeetingSummaryStartResult
    func meetingSummarizePoll(_ request: MeetingSummaryPollRequest) async throws -> MeetingSummaryPollResult
    func meetingSummarizeCancel(_ request: MeetingSummaryCancelRequest) async throws -> MeetingSummaryCancelResult
    func followUpMeeting(_ request: MeetingFollowUpRequest) async throws -> MeetingFollowUpResult
    func testProvider(_ provider: CoreProvider) async throws -> TestResult
    func testSpeech(_ provider: SpeechProvider) async throws -> TestResult
    func presets() async throws -> [Preset]
    func speechPresets() async throws -> [SpeechPreset]
    func speechTransports(_ request: SpeechTransportsRequest) async throws -> SpeechTransportsResult
    func languages() async throws -> [Language]
    func warmup(_ request: WarmupRequest) async throws -> WarmupResult
    func streamStart(_ request: StreamStartRequest) async throws -> StreamStartResult
    func streamPush(_ request: StreamPushRequest) async throws -> StreamPushResult
    func streamFinish(_ request: StreamFinishRequest) async throws -> SpeechResult
    func streamCancel(_ request: StreamCancelRequest) async throws -> StreamCancelResult
    func cleanAudio(_ request: AudioCleanRequest) async throws -> AudioCleanResult
    func composePrompts(_ request: ComposePromptsRequest) async throws -> ComposePromptsResult
    func resolveASRPlan(_ request: SpeechPlanRequest) async throws -> ResolvedASRPlan
    func resolveLLMPlan(_ request: LLMPlanRequest) async throws -> ResolvedLLMPlan
    /// Reads the library file at path (ios/voxtcore/library.go); a file
    /// snippet whose trigger is one of snippets' to dictation takes its spelling.
    func readLibrary(at path: String, snippets: [Snippet]) async throws -> Library
    /// Writes library as a library file at path.
    func writeLibrary(_ library: Library, to path: String) async throws

    // OpenAI (Codex / SIWC) OAuth
    func codexAuthStart() async throws -> CodexAuthStartResult
    func codexAuthStart(_ request: CodexAuthStartRequest) async throws -> CodexAuthStartResult
    func codexAuthWait(_ request: CodexAuthWaitRequest) async throws -> CodexAuthResult
    func codexAuthExchange(_ request: CodexAuthExchangeRequest) async throws -> CodexAuthResult
    func codexAuthCancel(_ request: CodexAuthCancelRequest) async throws
    func codexAuthStatus(_ request: CodexAuthStatusRequest) async throws -> CodexAuthStatusResult

    // Generic Provider OAuth PKCE (OpenRouter, OpenAI SIWC)
    func providerAuthStart(_ request: ProviderAuthStartRequest) async throws -> ProviderAuthStartResult
    func providerAuthWait(_ request: ProviderAuthWaitRequest) async throws -> ProviderAuthResult
    func providerAuthExchange(_ request: ProviderAuthExchangeRequest) async throws -> ProviderAuthResult
    func providerAuthCancel(_ request: ProviderAuthCancelRequest) async throws

    // Generic MCP OAuth 2.1 + Streamable-HTTP
    func mcpOAuthStart(_ request: MCPOAuthStartRequest) async throws -> MCPOAuthStartResult
    func mcpOAuthWait(_ request: MCPOAuthWaitRequest) async throws -> MCPOAuthTokenBundle
    func mcpOAuthExchange(_ request: MCPOAuthExchangeRequest) async throws -> MCPOAuthTokenBundle
    func mcpOAuthRefresh(_ request: MCPOAuthRefreshRequest) async throws -> MCPOAuthTokenBundle
    func mcpOAuthCancel(_ request: MCPOAuthCancelRequest) async throws
    func mcpToolsList(_ request: MCPToolsListRequest) async throws -> MCPToolsListResult
    func mcpToolsCall(_ request: MCPToolsCallRequest) async throws -> MCPToolsCallResult
}

public extension CoreService {
    func diarize(_ request: SpeechRequest) async throws -> SpeechResult {
        try await transcribe(request)
    }

    func summarizeMeeting(_ request: MeetingSummaryRequest) async throws -> MeetingSummaryResult {
        throw CoreError(code: CoreError.languageModel, message: "meeting summary not supported")
    }

    func meetingSummarizeStart(_ request: MeetingSummaryRequest) async throws -> MeetingSummaryStartResult {
        throw CoreError(code: "unsupported", message: "streaming meeting summary not supported")
    }

    func meetingSummarizePoll(_ request: MeetingSummaryPollRequest) async throws -> MeetingSummaryPollResult {
        throw CoreError(code: "unsupported", message: "streaming meeting summary not supported")
    }

    func meetingSummarizeCancel(_ request: MeetingSummaryCancelRequest) async throws -> MeetingSummaryCancelResult {
        MeetingSummaryCancelResult(cancelled: false)
    }

    func followUpMeeting(_ request: MeetingFollowUpRequest) async throws -> MeetingFollowUpResult {
        throw CoreError(code: CoreError.languageModel, message: "meeting follow-up not supported")
    }

    /// Streams incremental `MeetingSummaryDraft` updates followed by the final `MeetingSummaryResult`.
    /// Falls back transparently to one-shot `summarizeMeeting(_:)` when backed by a non-streaming fake.
    func streamMeetingSummary(_ request: MeetingSummaryRequest) -> AsyncThrowingStream<MeetingSummaryStreamEvent, Error> {
        AsyncThrowingStream { continuation in
            let runner = Task {
                var startedJobID: String?
                do {
                    let startRes: MeetingSummaryStartResult
                    do {
                        startRes = try await self.meetingSummarizeStart(request)
                    } catch let err as CoreError where err.code == "unsupported" {
                        let fallback = try await self.summarizeMeeting(request)
                        continuation.yield(.completed(fallback))
                        continuation.finish()
                        return
                    }
                    startedJobID = startRes.jobID
                    var seq: UInt64 = 0
                    while !Task.isCancelled {
                        let poll = try await self.meetingSummarizePoll(
                            MeetingSummaryPollRequest(jobID: startRes.jobID, afterSeq: seq, waitMS: 1200)
                        )
                        if poll.seq > seq {
                            seq = poll.seq
                        }
                        if let draft = poll.draft, !poll.done {
                            continuation.yield(.draft(draft))
                        }
                        if poll.done {
                            startedJobID = nil
                            if let errMsg = poll.error, !errMsg.isEmpty {
                                let code = (poll.errorCode?.isEmpty == false) ? poll.errorCode! : CoreError.languageModel
                                throw CoreError(code: code, message: errMsg, field: poll.errorField)
                            }
                            if let finalResult = poll.result {
                                continuation.yield(.completed(finalResult))
                                continuation.finish()
                                return
                            }
                            throw CoreError(code: CoreError.empty, message: "empty meeting summary result")
                        }
                    }
                    if let jobID = startedJobID {
                        _ = try? await self.meetingSummarizeCancel(MeetingSummaryCancelRequest(jobID: jobID))
                    }
                    continuation.finish(throwing: CancellationError())
                } catch {
                    if let jobID = startedJobID {
                        _ = try? await self.meetingSummarizeCancel(MeetingSummaryCancelRequest(jobID: jobID))
                    }
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { @Sendable _ in
                runner.cancel()
            }
        }
    }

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

    func speechTransports(_ request: SpeechTransportsRequest) async throws -> SpeechTransportsResult {
        SpeechTransportsResult(supported: ["batch"], defaultLive: "batch", defaultBatch: "batch")
    }

    func resolveASRPlan(_ request: SpeechPlanRequest) async throws -> ResolvedASRPlan {
        throw CoreError(code: CoreError.config, message: "speech plan not supported")
    }

    func resolveLLMPlan(_ request: LLMPlanRequest) async throws -> ResolvedLLMPlan {
        throw CoreError(code: CoreError.config, message: "llm plan not supported")
    }

    func readLibrary(at path: String, snippets: [Snippet]) async throws -> Library {
        throw CoreError(code: CoreError.config, message: "library files not supported")
    }

    func writeLibrary(_ library: Library, to path: String) async throws {
        throw CoreError(code: CoreError.config, message: "library files not supported")
    }

    func codexAuthStart() async throws -> CodexAuthStartResult {
        try await codexAuthStart(CodexAuthStartRequest(promptLogin: false))
    }

    func codexAuthStart(_ request: CodexAuthStartRequest) async throws -> CodexAuthStartResult {
        throw CoreError(code: CoreError.config, message: "codex auth not supported")
    }

    func codexAuthWait(_ request: CodexAuthWaitRequest) async throws -> CodexAuthResult {
        throw CoreError(code: CoreError.config, message: "codex auth not supported")
    }

    func codexAuthExchange(_ request: CodexAuthExchangeRequest) async throws -> CodexAuthResult {
        throw CoreError(code: CoreError.config, message: "codex auth not supported")
    }

    func codexAuthCancel(_ request: CodexAuthCancelRequest) async throws {}

    func codexAuthStatus(_ request: CodexAuthStatusRequest) async throws -> CodexAuthStatusResult {
        CodexAuthStatusResult(signedIn: false, email: nil)
    }

    func providerAuthStart(_ request: ProviderAuthStartRequest) async throws -> ProviderAuthStartResult {
        throw CoreError(code: CoreError.config, message: "provider auth not supported")
    }

    func providerAuthWait(_ request: ProviderAuthWaitRequest) async throws -> ProviderAuthResult {
        throw CoreError(code: CoreError.config, message: "provider auth not supported")
    }

    func providerAuthExchange(_ request: ProviderAuthExchangeRequest) async throws -> ProviderAuthResult {
        throw CoreError(code: CoreError.config, message: "provider auth not supported")
    }

    func providerAuthCancel(_ request: ProviderAuthCancelRequest) async throws {}

    func mcpOAuthStart(_ request: MCPOAuthStartRequest) async throws -> MCPOAuthStartResult {
        throw CoreError(code: CoreError.config, message: "MCP OAuth not supported")
    }

    func mcpOAuthWait(_ request: MCPOAuthWaitRequest) async throws -> MCPOAuthTokenBundle {
        throw CoreError(code: CoreError.config, message: "MCP OAuth not supported")
    }

    func mcpOAuthExchange(_ request: MCPOAuthExchangeRequest) async throws -> MCPOAuthTokenBundle {
        throw CoreError(code: CoreError.config, message: "MCP OAuth not supported")
    }

    func mcpOAuthRefresh(_ request: MCPOAuthRefreshRequest) async throws -> MCPOAuthTokenBundle {
        throw CoreError(code: CoreError.config, message: "MCP OAuth not supported")
    }

    func mcpOAuthCancel(_ request: MCPOAuthCancelRequest) async throws {}

    func mcpToolsList(_ request: MCPToolsListRequest) async throws -> MCPToolsListResult {
        MCPToolsListResult(tools: [])
    }

    func mcpToolsCall(_ request: MCPToolsCallRequest) async throws -> MCPToolsCallResult {
        throw CoreError(code: CoreError.config, message: "MCP tool call not supported")
    }
}

/// The Go core over its C ABI. A call runs on a background queue (the C
/// call blocks) and is cancelled with the task that awaits it.
public struct VoxtCore: CoreService {
    private static let queue = DispatchQueue(label: "voxt.core", qos: .userInitiated, attributes: .concurrent)

    /// Optional hook invoked whenever Go returns a non-empty top-level `rotatedKey`
    /// on either a success or error reply envelope so rotated single-use OAuth tokens are never lost.
    public var onRotatedCodexKey: (@Sendable (String) -> Void)?

    public init(onRotatedCodexKey: (@Sendable (String) -> Void)? = nil) {
        self.onRotatedCodexKey = onRotatedCodexKey
    }

    public func process(_ request: ProcessRequest) async throws -> ProcessResult {
        try await call("process", request)
    }

    public func transcribe(_ request: SpeechRequest) async throws -> SpeechResult {
        try await call("speech.transcribe", request)
    }

    public func diarize(_ request: SpeechRequest) async throws -> SpeechResult {
        try await call("speech.diarize", request)
    }

    public func summarizeMeeting(_ request: MeetingSummaryRequest) async throws -> MeetingSummaryResult {
        try await call("meeting.summarize", request)
    }

    public func meetingSummarizeStart(_ request: MeetingSummaryRequest) async throws -> MeetingSummaryStartResult {
        try await call("meeting.summarize.start", request)
    }

    public func meetingSummarizePoll(_ request: MeetingSummaryPollRequest) async throws -> MeetingSummaryPollResult {
        try await call("meeting.summarize.poll", request)
    }

    public func meetingSummarizeCancel(_ request: MeetingSummaryCancelRequest) async throws -> MeetingSummaryCancelResult {
        try await call("meeting.summarize.cancel", request, allowWhenCancelled: true)
    }

    public func followUpMeeting(_ request: MeetingFollowUpRequest) async throws -> MeetingFollowUpResult {
        try await call("meeting.followup", request)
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

    public func speechTransports(_ request: SpeechTransportsRequest) async throws -> SpeechTransportsResult {
        try await call("speech.transports", request)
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

    public func resolveLLMPlan(_ request: LLMPlanRequest) async throws -> ResolvedLLMPlan {
        try await call("llm.plan", request)
    }

    public func streamFinish(_ request: StreamFinishRequest) async throws -> SpeechResult {
        try await call("speech.stream.finish", request)
    }

    public func streamCancel(_ request: StreamCancelRequest) async throws -> StreamCancelResult {
        try await call("speech.stream.cancel", request, allowWhenCancelled: true)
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

    public func codexAuthStart() async throws -> CodexAuthStartResult {
        try await codexAuthStart(CodexAuthStartRequest(promptLogin: false))
    }

    public func codexAuthStart(_ request: CodexAuthStartRequest) async throws -> CodexAuthStartResult {
        try await call("auth.codex.start", request)
    }

    public func codexAuthWait(_ request: CodexAuthWaitRequest) async throws -> CodexAuthResult {
        try await call("auth.codex.wait", request)
    }

    public func codexAuthExchange(_ request: CodexAuthExchangeRequest) async throws -> CodexAuthResult {
        try await call("auth.codex.exchange", request)
    }

    public func codexAuthCancel(_ request: CodexAuthCancelRequest) async throws {
        let _: Done = try await call("auth.codex.cancel", request, allowWhenCancelled: true)
    }

    public func codexAuthStatus(_ request: CodexAuthStatusRequest) async throws -> CodexAuthStatusResult {
        try await call("auth.codex.status", request)
    }

    public func providerAuthStart(_ request: ProviderAuthStartRequest) async throws -> ProviderAuthStartResult {
        try await call("auth.provider.start", request)
    }

    public func providerAuthWait(_ request: ProviderAuthWaitRequest) async throws -> ProviderAuthResult {
        try await call("auth.provider.wait", request)
    }

    public func providerAuthExchange(_ request: ProviderAuthExchangeRequest) async throws -> ProviderAuthResult {
        try await call("auth.provider.exchange", request)
    }

    public func providerAuthCancel(_ request: ProviderAuthCancelRequest) async throws {
        let _: Done = try await call("auth.provider.cancel", request, allowWhenCancelled: true)
    }

    public func mcpOAuthStart(_ request: MCPOAuthStartRequest) async throws -> MCPOAuthStartResult {
        try await call("mcp.oauth.start", request)
    }

    public func mcpOAuthWait(_ request: MCPOAuthWaitRequest) async throws -> MCPOAuthTokenBundle {
        try await call("mcp.oauth.wait", request)
    }

    public func mcpOAuthExchange(_ request: MCPOAuthExchangeRequest) async throws -> MCPOAuthTokenBundle {
        try await call("mcp.oauth.exchange", request)
    }

    public func mcpOAuthRefresh(_ request: MCPOAuthRefreshRequest) async throws -> MCPOAuthTokenBundle {
        try await call("mcp.oauth.refresh", request)
    }

    public func mcpOAuthCancel(_ request: MCPOAuthCancelRequest) async throws {
        let _: Done = try await call("mcp.oauth.cancel", request, allowWhenCancelled: true)
    }

    public func mcpToolsList(_ request: MCPToolsListRequest) async throws -> MCPToolsListResult {
        try await call("mcp.tools.list", request)
    }

    public func mcpToolsCall(_ request: MCPToolsCallRequest) async throws -> MCPToolsCallResult {
        try await call("mcp.tools.call", request)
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

    internal struct WireReply<R: Decodable>: Decodable {
        var result: R?
        var error: CoreError?
        var rotatedKey: String?
    }

    /// Runs method with params; the reply's result, or its error thrown.
    /// Pass `allowWhenCancelled: true` for cleanup/cancel RPCs so they still reach Go
    /// when invoked from an already-cancelled Swift `Task`.
    func call<P: Encodable, R: Decodable>(
        _ method: String,
        _ params: P,
        allowWhenCancelled: Bool = false
    ) async throws -> R {
        if !allowWhenCancelled {
            try Task.checkCancellation()
        }
        let data = try JSONEncoder().encode(params)
        let id = UUID().uuidString
        let reply: Data
        if allowWhenCancelled {
            reply = await Task.detached(priority: .userInitiated) {
                await withCheckedContinuation { continuation in
                    Self.queue.async {
                        let out = Self.rawCall(id: id, method: method, params: data)
                        continuation.resume(returning: out)
                    }
                }
            }.value
        } else {
            let gate = CallGate()
            reply = try await withTaskCancellationHandler {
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
        }
        let decoded = try JSONDecoder().decode(WireReply<R>.self, from: reply)
        let topRotatedKey = decoded.rotatedKey.flatMap { $0.isEmpty ? nil : $0 }
        if let rotated = topRotatedKey {
            onRotatedCodexKey?(rotated)
        }
        if let error = decoded.error {
            let effectiveRotated = (error.rotatedKey?.isEmpty == false) ? error.rotatedKey : topRotatedKey
            if let effectiveRotated, topRotatedKey == nil {
                onRotatedCodexKey?(effectiveRotated)
            }
            throw CoreError(
                code: error.code,
                message: error.message,
                field: error.field,
                rotatedKey: effectiveRotated
            )
        }
        guard let result = decoded.result else {
            throw CoreError(
                code: "reply",
                message: "the core's reply to \(method) has no result",
                rotatedKey: topRotatedKey
            )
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
