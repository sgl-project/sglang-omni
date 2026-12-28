import Foundation

/// An engine of the app (Apple's recognition, the models on the iPhone) with its
/// Chinese written in the user's script, as the Go core writes a remote
/// service's. Apple's zh-CN and the local Qwen models write Simplified only.
struct ScriptedSpeechEngine: StreamingSpeechEngine {
    let base: SpeechEngine
    let core: CoreService
    let script: ChineseScript

    func transcribe(_ input: SpeechInput) async throws -> String {
        await writer(input.language, input.terms)(try await base.transcribe(input))
    }

    func startStreaming(language: String?, terms: [Term]) async throws -> (any StreamingSpeechSession)? {
        try await startStreaming(language: language, languageHints: nil, terms: terms, prompt: nil, enableSpeakerDiarization: false)
    }

    func startStreaming(language: String?, languageHints: [String]?, terms: [Term], prompt: String?,
                        enableSpeakerDiarization: Bool) async throws -> (any StreamingSpeechSession)? {
        guard let session = try await (base as? StreamingSpeechEngine)?.startStreaming(
            language: language, languageHints: languageHints, terms: terms, prompt: prompt,
            enableSpeakerDiarization: enableSpeakerDiarization) else {
            return nil
        }
        return ScriptedSpeechSession(base: session, write: writer(language, terms))
    }

    /// Text stays as recognised when the core cannot write it: the words
    /// matter more than their script.
    private func writer(_ language: String?, _ terms: [Term]) -> @Sendable (String) async -> String {
        { [core, script] text in
            let request = ScriptRequest(text: text, script: script.rawValue, language: language, terms: terms)
            return (try? await core.writeScript(request).text) ?? text
        }
    }
}

/// A live session whose partials and final go through write. Partials are
/// written one at a time and only the newest one waits, so they stay in
/// order.
final class ScriptedSpeechSession: StreamingSpeechSession, @unchecked Sendable {
    private let base: any StreamingSpeechSession
    private let write: @Sendable (String) async -> String
    private let lock = NSLock()
    private var onPartial: (@Sendable (String) -> Void)?
    private var waiting: String?
    private var writing = false
    private var ended = false

    init(base: any StreamingSpeechSession, write: @escaping @Sendable (String) async -> String) {
        self.base = base
        self.write = write
    }

    var latestAudioReport: AudioCleanReport? { base.latestAudioReport }
    /// None of these engines tells speakers apart; a remote service's lines
    /// are written by the core.
    var latestSegments: [KotoSpeakerSegment] { base.latestSegments }

    func setPartialHandler(_ onPartial: @escaping @Sendable (String) -> Void) {
        lock.withLock { self.onPartial = onPartial }
        base.setPartialHandler { [weak self] in self?.heard($0) }
    }

    func append(_ samples: ArraySlice<Float>) async throws { try await base.append(samples) }

    func finish() async throws -> String { await write(try await base.finish()) }

    func cancel() async {
        lock.withLock { ended = true }
        await base.cancel()
    }

    private func heard(_ text: String) {
        let start = lock.withLock {
            defer { (waiting, writing) = (text, true) }
            return !writing
        }
        if start { Task { await writeWaiting() } }
    }

    private func next() -> String? {
        lock.withLock {
            defer { waiting = nil }
            writing = waiting != nil
            return waiting
        }
    }

    private func writeWaiting() async {
        while let text = next() {
            let out = await write(text)
            let callback = lock.withLock { () -> (@Sendable (String) -> Void)? in
                ended ? nil : onPartial
            }
            callback?(out)
        }
    }
}
