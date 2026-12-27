import Foundation

// Experimental, off by default: Dictation's clean-up with a language model
// the app runs itself. The Go core still owns every product step
// (dictionary, snippets, parts, rules, the answer's clean-up); only the
// model call moves into the app, between "process.prepare" and
// "process.finalize". Nothing here opens a network connection.

/// One chat message the Go core composed.
public struct CoreMessage: Codable, Equatable, Sendable {
    public var role: String
    public var content: String

    public init(role: String, content: String) {
        self.role = role
        self.content = content
    }
}

/// prepare's answer: a result that needs no model, or the parts to answer.
public struct PrepareResult: Codable, Equatable, Sendable {
    public var result: ProcessResult?
    public var parts: [[CoreMessage]]?
    public var digest: String?
}

/// The local model's answer to one part. error marks a part it failed on:
/// the Go core keeps that part as recognised and marks the result degraded.
public struct LocalAnswer: Codable, Equatable, Sendable {
    public var text: String
    public var finishReason: String
    public var error: String?
    public var promptTokens: Int?
    public var completionTokens: Int?

    public init(text: String, finishReason: String, error: String? = nil, promptTokens: Int? = nil, completionTokens: Int? = nil) {
        self.text = text
        self.finishReason = finishReason
        self.error = error
        self.promptTokens = promptTokens
        self.completionTokens = completionTokens
    }

    public static func failed(_ error: String) -> LocalAnswer { LocalAnswer(text: "", finishReason: "", error: error) }
}

public struct FinalizeRequest: Codable, Equatable, Sendable {
    public var request: ProcessRequest
    public var digest: String
    public var answers: [LocalAnswer]
}

/// A language model in the app. It answers one part; a failure it can
/// describe comes back as LocalAnswer.failed, a cancellation throws.
public protocol LocalLanguageModel: Sendable {
    func answer(_ messages: [CoreMessage]) async throws -> LocalAnswer
}

public protocol LocalProcessing: Sendable {
    func prepare(_ request: ProcessRequest) async throws -> PrepareResult
    func finalize(_ request: FinalizeRequest) async throws -> ProcessResult
}

extension VoxtCore: LocalProcessing {
    public func prepare(_ request: ProcessRequest) async throws -> PrepareResult {
        try await call("process.prepare", request)
    }

    public func finalize(_ request: FinalizeRequest) async throws -> ProcessResult {
        try await call("process.finalize", request)
    }
}

/// The core with Dictation's model call answered by model. Translate and
/// Rewrite, and every other call, go to base unchanged. warmup does
/// nothing: there is no remote model to wake.
public struct LocalProcessCore: CoreService {
    public let base: CoreService & LocalProcessing
    public let model: LocalLanguageModel

    public init(base: CoreService & LocalProcessing, model: LocalLanguageModel) {
        self.base = base
        self.model = model
    }

    public func process(_ request: ProcessRequest) async throws -> ProcessResult {
        guard request.task == "transcribe" else { return try await base.process(request) }
        let prepared = try await base.prepare(request)
        if var result = prepared.result {
            result.local = LocalOutcome(source: "not_called")
            return result
        }
        guard let parts = prepared.parts, let digest = prepared.digest else {
            throw CoreError(code: "internal", message: "prepare returned neither a result nor parts")
        }
        var answers: [LocalAnswer] = []
        for part in parts {
            try Task.checkCancellation()
            answers.append(try await model.answer(part))
        }
        // A part of only fillers ("Oh." after a pause) may go; a take of nothing else keeps its words.
        if answers.contains(where: { $0.error == nil && $0.finishReason == "stop" }) {
            for i in answers.indices where answers[i].error == "refused: empty answer: filler" {
                answers[i] = LocalAnswer(text: "<output></output>", finishReason: "stop")
            }
        }
        try Task.checkCancellation()
        var result = try await base.finalize(FinalizeRequest(request: request, digest: digest, answers: answers))
        result.local = LocalOutcome(source: Self.source(answers, degraded: result.degraded == true),
                                    skip: Self.skip(answers, degraded: result.degraded == true), why: Self.why(answers))
        return result
    }

    static func why(_ answers: [LocalAnswer]) -> String? {
        let all = answers.compactMap { a in
            a.error.map { String(($0.hasPrefix("refused: ") ? $0.dropFirst(9) : $0[...]).prefix { $0 != ":" }.prefix(60)) }
                ?? (a.finishReason == "stop" ? nil : "finish " + a.finishReason)
        }
        return all.isEmpty ? nil : all.joined(separator: "; ")
    }

    /// H4: why the text is not the full clean-up, from the first part that was not cleaned; nil when every part was.
    static func skip(_ answers: [LocalAnswer], degraded: Bool) -> CleanupSkip? {
        for a in answers {
            if let e = a.error {
                if e.hasPrefix("refused: ") { return CleanupSkip.Guard(reason: e).map(CleanupSkip.refused) ?? .failed }
                return e.contains("TooLong") ? .cut : .failed  // TooLong: the prompt leaves no room for the answer
            }
            if a.finishReason != "stop" { return .cut }
        }
        return degraded ? .failed : nil
    }

    /// Adopted only when every part came back whole and the Go core kept every one; a part kept as recognised for
    /// any reason is not adopted, whatever the text's length.
    static func source(_ answers: [LocalAnswer], degraded: Bool) -> String {
        if answers.contains(where: { $0.error?.hasPrefix("refused: ") == true }) { return "rejected" }
        return degraded || answers.contains { $0.error != nil || $0.finishReason != "stop" } ? "fallback" : "adopted"
    }

    public func warmup(_ request: WarmupRequest) async throws -> WarmupResult { WarmupResult(warmed: false) }
    public func transcribe(_ request: SpeechRequest) async throws -> SpeechResult { try await base.transcribe(request) }
    public func testProvider(_ provider: CoreProvider) async throws -> TestResult { try await base.testProvider(provider) }
    public func testSpeech(_ provider: SpeechProvider) async throws -> TestResult { try await base.testSpeech(provider) }
    public func presets() async throws -> [Preset] { try await base.presets() }
    public func speechPresets() async throws -> [SpeechPreset] { try await base.speechPresets() }
    public func speechTransports(_ request: SpeechTransportsRequest) async throws -> SpeechTransportsResult { try await base.speechTransports(request) }
    public func languages() async throws -> [Language] { try await base.languages() }
    public func cleanAudio(_ request: AudioCleanRequest) async throws -> AudioCleanResult { try await base.cleanAudio(request) }
    public func streamStart(_ request: StreamStartRequest) async throws -> StreamStartResult { try await base.streamStart(request) }
    public func streamPush(_ request: StreamPushRequest) async throws -> StreamPushResult { try await base.streamPush(request) }
    public func streamFinish(_ request: StreamFinishRequest) async throws -> SpeechResult { try await base.streamFinish(request) }
    public func streamCancel(_ request: StreamCancelRequest) async throws -> StreamCancelResult { try await base.streamCancel(request) }
}
