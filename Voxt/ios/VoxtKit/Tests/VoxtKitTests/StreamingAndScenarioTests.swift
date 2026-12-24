import Foundation
import Testing
@testable import VoxtBridge
@testable import VoxtKeyboard
@testable import VoxtKit
@testable import VoxtUI

/// Live streaming ASR, automatic batch fallback, connection warmup, and live keyboard partial tests.
@Suite("Streaming ASR & Warmup", .timeLimit(.minutes(1)))
struct StreamingAndScenarioTests {
    @Test func pcm16EncoderProducesLittleEndianSignedSamples() {
        let samples: [Float] = [-1.5, -1.0, 0.0, 0.5, 1.0, 1.5]
        let pcm = WAV.encodePCM16(samples[...])
        #expect(pcm.count == samples.count * 2)
        let decoded: [Int16] = stride(from: 0, to: pcm.count, by: 2).map { i in
            Int16(bitPattern: UInt16(pcm[i]) | (UInt16(pcm[i + 1]) << 8))
        }
        #expect(decoded[0] == -Int16.max)
        #expect(decoded[1] == -Int16.max)
        #expect(decoded[2] == 0)
        #expect(decoded[4] == Int16.max)
        #expect(decoded[5] == Int16.max)
    }

    @MainActor
    @Test func voiceSessionStreamsWhileRecordingWarmsUpLLMAndSkipsBatchASR() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-stream-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let core = StreamingTrackingCore(answer: "Streamed and cleaned.")
        let recorder = FakeRecorder()
        recorder.seconds = 1.0
        let streamSession = FakeStreamingSession(finalText: "streamed hello world", partialText: "streamed hello")
        let speechEngine = FakeStreamingEngine(streamSession: streamSession, batchText: "should not be used")

        var env = SessionEnvironment(
            core: core,
            recorder: recorder,
            keys: MemoryKeyStore(),
            history: HistoryStore(directory: dir),
            speech: { _, _ in speechEngine },
            microphoneAllowed: { true }
        )
        env.takes = TakeStore(directory: dir.appendingPathComponent("takes"))
        env.streamInterval = .milliseconds(30)

        let session = VoiceSession(environment: env, feature: .transcribe) { AppSettings() }
        await session.start()
        #expect(await Self.waitUntil { session.liveTranscript == "streamed hello" })
        session.stop()

        let settled = await Self.waitUntil { session.state == .done || Self.isFailed(session.state) }
        #expect(settled)
        #expect(session.state == .done)
        #expect(session.speech == "streamed hello world")
        #expect(session.result == "Streamed and cleaned.")
        #expect(core.warmupCount >= 1)
        #expect(streamSession.appendedSamples > 0)
        #expect(streamSession.finished)
        #expect(speechEngine.batchCalls == 0)
    }

    @MainActor
    /// M2: a stop before the live stream is set up sends the whole recording to the other path.
    @Test func stopBeforeTheStreamIsReady() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-stream-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let recorder = FakeRecorder()
        recorder.seconds = 1.0
        let stream = FakeStreamingSession(finalText: "from the stream")
        let engine = FakeStreamingEngine(streamSession: stream, batchText: "from the whole recording")
        engine.holdsStart = true
        var env = SessionEnvironment(core: StreamingTrackingCore(answer: "Done."), recorder: recorder, keys: MemoryKeyStore(),
                                     history: HistoryStore(directory: dir), speech: { _, _ in engine }, microphoneAllowed: { true })
        env.streamInterval = .milliseconds(30)
        let session = VoiceSession(environment: env, feature: .transcribe) { AppSettings() }
        await session.start()
        session.stop()  // at once: the stream is still being set up
        engine.finishStart()
        #expect(await Self.waitUntil { session.state == .done || Self.isFailed(session.state) })
        #expect(session.speech == "from the whole recording" && engine.batchCalls == 1 && !stream.finished)
    }

    @MainActor
    @Test func voiceSessionFallsBackToBatchWhenLiveStreamFailsWithoutLosingAudio() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-fallback-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let core = StreamingTrackingCore(answer: "Recovered via batch.")
        let recorder = FakeRecorder()
        recorder.seconds = 1.0
        let brokenStream = FakeStreamingSession(
            partialText: "partial prefix",
            finishError: SpeechError.unavailable("stream dropped")
        )
        let speechEngine = FakeStreamingEngine(streamSession: brokenStream, batchText: "batch recovered speech")

        var env = SessionEnvironment(
            core: core,
            recorder: recorder,
            keys: MemoryKeyStore(),
            history: HistoryStore(directory: dir),
            speech: { _, _ in speechEngine },
            microphoneAllowed: { true }
        )
        env.takes = TakeStore(directory: dir.appendingPathComponent("takes"))
        env.streamInterval = .milliseconds(25)

        let session = VoiceSession(environment: env, feature: .transcribe) { AppSettings() }
        await session.start()
        #expect(await Self.waitUntil { session.liveTranscript == "partial prefix" })
        session.stop()

        let settled = await Self.waitUntil { session.state == .done || Self.isFailed(session.state) }
        #expect(settled)
        #expect(session.state == .done)
        #expect(session.speech == "batch recovered speech")
        #expect(session.result == "Recovered via batch.")
        #expect(speechEngine.batchCalls == 1)
        let history = HistoryStore(directory: dir).entries()
        #expect(history.count == 1)
    }

    @MainActor
    @Test func voiceSessionSalvagesPartialOnlyWhenBothStreamAndBatchFail() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-salvage-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let core = StreamingTrackingCore(answer: "Salvaged partial answer.")
        let recorder = FakeRecorder()
        recorder.seconds = 1.0
        let brokenStream = FakeStreamingSession(
            partialText: "partial prefix",
            finishError: SpeechError.unavailable("stream dropped")
        )
        let speechEngine = FakeStreamingEngine(
            streamSession: brokenStream,
            batchText: "",
            batchError: SpeechError.unavailable("network offline")
        )

        var env = SessionEnvironment(
            core: core,
            recorder: recorder,
            keys: MemoryKeyStore(),
            history: HistoryStore(directory: dir),
            speech: { _, _ in speechEngine },
            microphoneAllowed: { true }
        )
        env.takes = TakeStore(directory: dir.appendingPathComponent("takes"))
        env.streamInterval = .milliseconds(25)

        let session = VoiceSession(environment: env, feature: .transcribe) { AppSettings() }
        await session.start()
        #expect(await Self.waitUntil { session.liveTranscript == "partial prefix" })
        session.stop()

        let settled = await Self.waitUntil { session.state == .done || Self.isFailed(session.state) }
        #expect(settled)
        #expect(speechEngine.batchCalls == 1)
        #expect(session.state == .done)
        #expect(session.speech == "partial prefix")
        #expect(session.result == "Salvaged partial answer.")
    }

    @MainActor
    @Test func voiceSessionCancelCleansUpActiveLiveStream() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-cancel-stream-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let core = StreamingTrackingCore(answer: "unused")
        let recorder = FakeRecorder()
        let streamSession = FakeStreamingSession(finalText: "unused")
        let speechEngine = FakeStreamingEngine(streamSession: streamSession, batchText: "unused")

        var env = SessionEnvironment(
            core: core,
            recorder: recorder,
            keys: MemoryKeyStore(),
            history: HistoryStore(directory: dir),
            speech: { _, _ in speechEngine },
            microphoneAllowed: { true }
        )
        env.streamInterval = .milliseconds(25)

        let session = VoiceSession(environment: env, feature: .transcribe) { AppSettings() }
        await session.start()
        await eventually { streamSession.appendedSamples > 0 }  // the live stream is up
        session.cancel()
        await eventually { session.state == .idle && streamSession.cancelled }

        #expect(session.state == .idle)
        #expect(streamSession.cancelled)
    }

    @MainActor
    @Test(arguments: ["openai-live", "doubao"])
    func mixedSpeechHintsSurviveRemoteRetryOnlyForMultilingualServices(preset: String) async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-mixed-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        // An empty final forces the same session through the WAV retry.
        let core = StreamingTrackingCore(answer: "Done.", supportsRemoteStream: true)
        let recorder = FakeRecorder()
        recorder.seconds = 1
        let env = SessionEnvironment(core: core, recorder: recorder, keys: MemoryKeyStore(),
                                     history: HistoryStore(directory: dir),
                                     speech: SessionEnvironment.speechEngine(core: core, scratch: dir),
                                     microphoneAllowed: { true })
        var settings = AppSettings()
        settings.speech.engine = .remote
        settings.speech.preset = preset
        settings.general.mainLanguage = "zh"
        settings.general.otherLanguages = ["en", "yue"]
        let session = VoiceSession(environment: env, feature: .transcribe) { [settings] in settings }
        await session.start()
        #expect(await Self.waitUntil { core.streamRequest != nil })
        session.stop()
        #expect(await Self.waitUntil { session.state == .done || Self.isFailed(session.state) })
        #expect(session.speech == "batch")
        let live = try #require(core.streamRequest)
        let retry = try #require(core.retryRequest)
        #expect(live.language == (preset == "openai-live" ? "zh" : nil))
        #expect(live.otherLanguages == (preset == "openai-live" ? ["en", "yue"] : nil))
        #expect(retry.language == live.language)
        #expect(retry.otherLanguages == live.otherLanguages)
    }

    @Test func remoteSpeechEngineStreamsThroughCoreWhenProviderSupportsStreaming() async throws {
        let core = StreamingTrackingCore(answer: "", supportsRemoteStream: true, remoteStreamText: "remote realtime text")
        let engine = RemoteSpeechEngine(core: core, preset: "doubao", endpoint: "", model: "", key: "k", appID: "app")
        let live = try await engine.startStreaming(language: "zh", terms: [Term(term: "Voxt")])
        #expect(live != nil)
        let samples = Self.makeTone(seconds: 0.4, amplitude: 0.2)
        try await live?.append(samples[...])
        let text = try await live?.finish()
        #expect(text == "remote realtime text")
        #expect(core.streamPushedBytes == samples.count * 2)
    }

    @MainActor
    @Test func livePartialForwardsThroughDictationHostToKeyboardModel() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-kb-partial-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let channel = DictationChannel(directory: dir, name: "voxt.partial.\(UUID().uuidString)")
        let core = StreamingTrackingCore(answer: "Hello world.")
        let recorder = FakeRecorder()
        recorder.seconds = 1.0
        let streamSession = FakeStreamingSession(finalText: "hello world", partialText: "hello")
        let speechEngine = FakeStreamingEngine(streamSession: streamSession, batchText: "hello world")

        var env = SessionEnvironment(
            core: core,
            recorder: recorder,
            keys: MemoryKeyStore(),
            history: HistoryStore(directory: dir),
            speech: { _, _ in speechEngine },
            microphoneAllowed: { true }
        )
        env.streamInterval = .milliseconds(20)
        let session = VoiceSession(environment: env, feature: .transcribe) { AppSettings() }
        let host = DictationHost(channel: channel, session: session, microphone: recorder, microphoneAllowed: { true }, describe: { "\($0)" })
        host.beat = .milliseconds(20)
        await host.activate()
        defer { host.end() }

        let input = FakePartialTextInput()
        let keyboard = testKeyboard(channel: channel, input: input, openApp: { _ in })
        keyboard.appear()
        keyboard.press()
        host.handleCommand()

        #expect(await Self.waitUntil {
            keyboard.refresh()
            return keyboard.liveTranscript == "hello"
        })
        keyboard.release()
        keyboard.finish()
        host.handleCommand()
        #expect(await Self.waitUntil {
            keyboard.refresh()
            return input.inserted == ["Hello world."] && keyboard.liveTranscript.isEmpty
        })
        // Confirm state.json in the shared container clears partial on stop/done.
        #expect(channel.state()?.partial == nil)
    }

    @MainActor
    @Test func livePartialIsClearedFromSharedContainerOnCancelAndExpiry() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-kb-partial-clear-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let channel = DictationChannel(directory: dir, name: "voxt.partial.clear.\(UUID().uuidString)")
        let core = StreamingTrackingCore(answer: "Unused.")
        let recorder = FakeRecorder()
        recorder.seconds = 1.0
        let streamSession = FakeStreamingSession(finalText: "hello world", partialText: "secret partial")
        let speechEngine = FakeStreamingEngine(streamSession: streamSession, batchText: "hello world")

        var env = SessionEnvironment(
            core: core,
            recorder: recorder,
            keys: MemoryKeyStore(),
            history: HistoryStore(directory: dir),
            speech: { _, _ in speechEngine },
            microphoneAllowed: { true }
        )
        env.streamInterval = .milliseconds(20)
        let session = VoiceSession(environment: env, feature: .transcribe) { AppSettings() }
        let host = DictationHost(channel: channel, session: session, microphone: recorder, microphoneAllowed: { true }, describe: { "\($0)" })
        host.beat = .milliseconds(20)
        host.idleTimeout = .milliseconds(120)
        await host.activate()
        defer { host.end() }

        let input = FakePartialTextInput()
        let keyboard = testKeyboard(channel: channel, input: input, openApp: { _ in })
        keyboard.appear()
        keyboard.press()
        host.handleCommand()

        #expect(await Self.waitUntil { channel.state()?.partial == "secret partial" })

        // 1. Cancel clears partial from state.json immediately.
        keyboard.cancel()
        host.handleCommand()
        #expect(await Self.waitUntil { channel.state()?.phase == .ready && channel.state()?.partial == nil })

        // 2. Idle lets the microphone go and keeps partial nil on disk.
        #expect(await Self.waitUntil { channel.state()?.phase == .idle })
        #expect(channel.state()?.partial == nil)
        #expect(channel.state()?.result == "")
    }

    @Test func realGoCoreBridgeHandlesStreamStartAndUnconfiguredWarmupSafely() async throws {
        let core = VoxtCore()
        let start = try await core.streamStart(StreamStartRequest(preset: "openai", key: "sk-test"))
        #expect(start.streaming == false)
        let warm = try await core.warmup(WarmupRequest(provider: nil))
        #expect(warm.warmed == false)
    }

    private static func makeTone(seconds: Double, amplitude: Float) -> [Float] {
        let count = Int(seconds * Double(Recording.sampleRate))
        return (0..<count).map { i in
            Float(sin(2.0 * Double.pi * 440.0 * Double(i) / Double(Recording.sampleRate))) * amplitude
        }
    }

    private static func isFailed(_ state: SessionState) -> Bool {
        if case .failed = state { return true }
        return false
    }

    @MainActor
    // No deadline: a busy machine only makes it slower; the suite's time limit bounds a run where it never holds.
    private static func waitUntil(_ condition: @MainActor () -> Bool) async -> Bool {
        await eventually { condition() }
        return condition()
    }
}

@MainActor
private final class FakePartialTextInput: TextInput {
    var documentIdentifier: UUID? = UUID()
    var documentContextBeforeInput: String? = ""
    var documentContextAfterInput: String? = ""
    var selectedText: String? = nil
    var inserted: [String] = []
    func insertText(_ text: String) { inserted.append(text) }
    func deleteBackward() {}
}

private final class FakeStreamingSession: StreamingSpeechSession, @unchecked Sendable {
    private let lock = NSLock()
    private let finalText: String
    private let partialText: String?
    private let finishError: Error?
    private var onPartial: (@Sendable (String) -> Void)?
    private(set) var appendedSamples = 0
    private(set) var finished = false
    private(set) var cancelled = false

    init(finalText: String = "", partialText: String? = nil, finishError: Error? = nil) {
        self.finalText = finalText
        self.partialText = partialText
        self.finishError = finishError
    }

    var latestPartial: String {
        lock.withLock { partialText ?? "" }
    }

    func setPartialHandler(_ onPartial: @escaping @Sendable (String) -> Void) {
        lock.withLock { self.onPartial = onPartial }
    }

    func append(_ samples: ArraySlice<Float>) async throws {
        let cb: (@Sendable (String) -> Void)? = lock.withLock {
            appendedSamples += samples.count
            return onPartial
        }
        if let partialText {
            cb?(partialText)
        }
    }

    func finish() async throws -> String {
        lock.withLock { finished = true }
        if let finishError { throw finishError }
        return finalText
    }

    func cancel() async {
        lock.withLock { cancelled = true }
    }
}

private final class FakeStreamingEngine: StreamingSpeechEngine, @unchecked Sendable {
    private let lock = NSLock()
    private let streamSession: FakeStreamingSession
    private let batchText: String
    private let batchError: Error?
    private(set) var batchCalls = 0
    /// When set, startStreaming waits until finishStart(): the stream is not ready until the test says so.
    var holdsStart = false
    private var waiting: [CheckedContinuation<Void, Never>] = []

    init(streamSession: FakeStreamingSession, batchText: String, batchError: Error? = nil) {
        self.streamSession = streamSession
        self.batchText = batchText
        self.batchError = batchError
    }

    func startStreaming(language: String?, terms: [Term]) async throws -> (any StreamingSpeechSession)? {
        await withCheckedContinuation { continuation in
            let ready = lock.withLock {
                if holdsStart { waiting.append(continuation) }
                return !holdsStart
            }
            if ready { continuation.resume() }
        }
        return streamSession
    }

    func finishStart() {
        let ready = lock.withLock {
            holdsStart = false
            defer { waiting = [] }
            return waiting
        }
        ready.forEach { $0.resume() }
    }

    func transcribe(_ input: SpeechInput) async throws -> String {
        lock.withLock { batchCalls += 1 }
        if let batchError { throw batchError }
        return batchText
    }
}

private final class StreamingTrackingCore: CoreService, @unchecked Sendable {
    private let lock = NSLock()
    private let answer: String
    private let supportsRemoteStream: Bool
    private let remoteStreamText: String
    private(set) var warmupCount = 0
    private(set) var streamPushedBytes = 0
    private var started: StreamStartRequest?
    private var retried: SpeechRequest?
    var streamRequest: StreamStartRequest? { lock.withLock { started } }
    var retryRequest: SpeechRequest? { lock.withLock { retried } }

    init(answer: String, supportsRemoteStream: Bool = false, remoteStreamText: String = "") {
        self.answer = answer
        self.supportsRemoteStream = supportsRemoteStream
        self.remoteStreamText = remoteStreamText
    }

    func process(_ request: ProcessRequest) async throws -> ProcessResult {
        ProcessResult(text: answer, latencyMillis: 5)
    }

    func transcribe(_ request: SpeechRequest) async throws -> SpeechResult {
        lock.withLock { retried = request }
        return SpeechResult(text: "batch", latencyMillis: 5)
    }

    func testProvider(_ provider: CoreProvider) async throws -> TestResult { TestResult(latencyMillis: 1) }
    func testSpeech(_ provider: SpeechProvider) async throws -> TestResult { TestResult(latencyMillis: 1) }
    func presets() async throws -> [Preset] { [] }
    func speechPresets() async throws -> [SpeechPreset] { [] }
    func languages() async throws -> [Language] { [] }

    func warmup(_ request: WarmupRequest) async throws -> WarmupResult {
        lock.withLock { warmupCount += 1 }
        return WarmupResult(warmed: true, latencyMillis: 1)
    }

    func streamStart(_ request: StreamStartRequest) async throws -> StreamStartResult {
        lock.withLock { started = request }
        guard supportsRemoteStream else { return StreamStartResult(streaming: false) }
        return StreamStartResult(streaming: true, streamID: "s-test-1")
    }

    func streamPush(_ request: StreamPushRequest) async throws -> StreamPushResult {
        let bytes = Data(base64Encoded: request.pcmBase64)?.count ?? 0
        lock.withLock { streamPushedBytes += bytes }
        return StreamPushResult(bytesSent: bytes)
    }

    func streamFinish(_ request: StreamFinishRequest) async throws -> SpeechResult {
        SpeechResult(text: remoteStreamText, latencyMillis: 2)
    }

    func streamCancel(_ request: StreamCancelRequest) async throws -> StreamCancelResult {
        StreamCancelResult(closed: true)
    }
}
