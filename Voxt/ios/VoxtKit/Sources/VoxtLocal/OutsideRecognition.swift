import Foundation
import KotoSessionKit
import VoxtBridge
import VoxtKit

/// A recognition model that another engine loads and runs, so that it can take turns with, or stay beside, the
/// clean-up models here.
public struct OutsideRecognition: Sendable {
    public var engine: StreamingSpeechEngine
    public var load: @Sendable () async throws -> Void
    public var unload: @Sendable () async -> Void

    public init(engine: StreamingSpeechEngine, load: @escaping @Sendable () async throws -> Void, unload: @escaping @Sendable () async -> Void) {
        (self.engine, self.load, self.unload) = (engine, load, unload)
    }

    static let qwen17B = OutsideRecognition(engine: Qwen3ASRANESpeechEngine.shared, load: { try await Qwen3ASRANESpeechEngine.shared.load() },
                                            unload: { await Qwen3ASRANESpeechEngine.shared.unloadMemory() })

    /// Runs async work from the model queue or a loader thread, never from a Swift task's thread.
    static func wait(_ work: @escaping @Sendable () async throws -> Void) throws {
        final class Box: @unchecked Sendable { var error: Error? }
        let box = Box(), done = DispatchSemaphore(value: 0)
        Task.detached(priority: .userInitiated) {
            do { try await work() } catch { box.error = error }
            done.signal()
        }
        done.wait()
        if let error = box.error { throw error }
    }
}

/// The other engine's recognition as the product's speech engine: each recording first brings its model back.
struct OutsideSpeechEngine: StreamingSpeechEngine {
    let models: LocalModels
    let outside: OutsideRecognition

    func transcribe(_ input: SpeechInput) async throws -> String {
        let use = OutsideUse(models)
        defer { use.end() }
        try await models.run { [models] in try models.recognition() }
        return try await outside.engine.transcribe(input)
    }

    func startStreaming(language: String?, terms: [Term]) async throws -> (any StreamingSpeechSession)? {
        try await startStreaming(language: language, languageHints: nil, terms: terms, prompt: nil)
    }

    func startStreaming(language: String?, languageHints: [String]?, terms: [Term], prompt: String?) async throws -> (any StreamingSpeechSession)? {
        let use = OutsideUse(models)
        try await models.run { [models] in try models.recognition() }
        guard let session = try await outside.engine.startStreaming(language: language, languageHints: languageHints, terms: terms, prompt: prompt) else { return nil }
        return OutsideStream(session: session, use: use)
    }
}

/// Keeps the clean-up from being prepared under a recording; ends once, at the latest when the recording is dropped.
private final class OutsideUse: @unchecked Sendable {
    private let lock = NSLock()
    private var models: LocalModels?
    init(_ models: LocalModels) { self.models = models; models.outsideUse(1) }
    func end() { lock.withLock { defer { models = nil }; return models }?.outsideUse(-1) }
    deinit { end() }
}

private struct OutsideStream: StreamingSpeechSession {
    let session: any StreamingSpeechSession
    let use: OutsideUse

    func setPartialHandler(_ onPartial: @escaping @Sendable (String) -> Void) { session.setPartialHandler(onPartial) }
    func setSegmentsHandler(_ onSegments: @escaping @Sendable ([KotoSpeakerSegment]) -> Void) { session.setSegmentsHandler(onSegments) }
    func append(_ samples: ArraySlice<Float>) async throws { try await session.append(samples) }
    func finish() async throws -> String {
        defer { use.end() }
        return try await session.finish()
    }
    func cancel() async {
        await session.cancel()
        use.end()
    }
    var latestAudioReport: AudioCleanReport? { session.latestAudioReport }
    var latestSegments: [KotoSpeakerSegment] { session.latestSegments }
    var spokenLanguage: String? { session.spokenLanguage }
}
