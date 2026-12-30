import Foundation
import Testing
@testable import VoxtBridge
@testable import VoxtKeyboard
@testable import VoxtKit
@testable import VoxtUI

/// Live streaming, silence trimming, warmup, and real multi-component scenario tests.
@Suite("Streaming & Real Scenarios")
struct StreamingAndScenarioTests {
    // MARK: - AudioTrimmer & SpeechGate

    @Test func audioTrimmerRejectsPureSilenceAndAcceptsSpeech() {
        let rate = Recording.sampleRate
        let silence = [Float](repeating: 0, count: rate)
        #expect(!AudioTrimmer.containsSpeech(silence))

        let quietHum = (0..<rate).map { i in Float(sin(Double(i) * 0.1)) * 0.0005 }
        #expect(!AudioTrimmer.containsSpeech(quietHum))

        let speech = Self.makeTone(seconds: 0.8, amplitude: 0.25)
        #expect(AudioTrimmer.containsSpeech(speech))
    }

    @Test func audioTrimmerStripsLeadingAndTrailingSilenceWithPadding() {
        let rate = Recording.sampleRate
        let lead = [Float](repeating: 0, count: Int(1.5 * Double(rate)))
        let speech = Self.makeTone(seconds: 1.0, amplitude: 0.2)
        let tail = [Float](repeating: 0, count: Int(2.0 * Double(rate)))
        let full = Recording(samples: lead + speech + tail)
        #expect(abs(full.duration - 4.5) < 0.01)

        let trimmed = AudioTrimmer.trimSilence(full, padSeconds: 0.2)
        // Expected: ~1.0s speech + 0.2s lead pad + 0.2s tail pad = ~1.4s
        #expect(trimmed.duration >= 1.25 && trimmed.duration <= 1.65)
        #expect(AudioTrimmer.containsSpeech(trimmed.samples))
    }

    @Test func audioTrimmerAdaptsToAmbientNoiseFloor() {
        let rate = Recording.sampleRate
        // -42 dBFS ambient hum (~0.008 amplitude) + -16 dBFS speech (~0.15 amplitude)
        let ambientLead = (0..<(2 * rate)).map { i in Float(sin(Double(i) * 0.05)) * 0.008 }
        let speech = Self.makeTone(seconds: 0.8, amplitude: 0.15)
        let ambientTail = (0..<(2 * rate)).map { i in Float(sin(Double(i) * 0.05)) * 0.008 }
        let trimmed = AudioTrimmer.trimSilence(Recording(samples: ambientLead + speech + ambientTail), padSeconds: 0.2)
        #expect(trimmed.duration < 2.0)
        #expect(trimmed.duration >= 1.0)
    }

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

    @Test func defaultTranscribeEnablesStructureOutOfTheBox() {
        let settings = AppSettings()
        #expect(settings.transcribe.cleanup == true)
        #expect(settings.transcribe.structure == true)
    }

    // MARK: - Live Streaming Pipeline & Fallback

    @MainActor
    @Test func voiceSessionStreamsWhileRecordingWarmsUpLLMAndSkipsBatchASR() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-stream-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let core = StreamingTrackingCore(answer: "Streamed and cleaned.")
        let recorder = FakeRecorder()
        recorder.seconds = 1.0
        let streamSession = FakeStreamingSession(finalText: "streamed hello world")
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
        env.archiveDeliveredAudio = true
        env.streamInterval = .milliseconds(30)

        let session = VoiceSession(environment: env, feature: .transcribe) { AppSettings() }
        await session.start()
        let streamed = await Self.waitUntil { streamSession.appendedSamples > 0 }
        #expect(streamed)
        session.stop()

        let settled = await Self.waitUntil { session.state == .done || Self.isFailed(session.state) }
        #expect(settled)
        #expect(session.state == .done)
        #expect(session.speech == "streamed hello world")
        #expect(session.result == "Streamed and cleaned.")
        #expect(await Self.waitUntil { core.warmupCount >= 1 })
        #expect(streamSession.appendedSamples > 0)
        #expect(streamSession.finished)
        #expect(speechEngine.batchCalls == 0)
    }

    @MainActor
    @Test func voiceSessionFallsBackToBatchWhenLiveStreamFailsWithoutLosingAudio() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-fallback-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let core = StreamingTrackingCore(answer: "Recovered via batch.")
        let recorder = FakeRecorder()
        recorder.seconds = 1.0
        let brokenStream = FakeStreamingSession(finishError: SpeechError.unavailable("stream dropped"))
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
        env.archiveDeliveredAudio = true
        env.streamInterval = .milliseconds(25)

        let session = VoiceSession(environment: env, feature: .transcribe) { AppSettings() }
        await session.start()
        let streamed = await Self.waitUntil { brokenStream.appendedSamples > 0 }
        #expect(streamed)
        session.stop()

        let settled = await Self.waitUntil { session.state == .done || Self.isFailed(session.state) }
        #expect(settled)
        #expect(session.state == .done)
        #expect(session.speech == "batch recovered speech")
        #expect(session.result == "Recovered via batch.")
        #expect(brokenStream.finished)
        #expect(brokenStream.cancelled)
        #expect(speechEngine.batchCalls == 1)
        // Archived full audio is still preserved in History.
        let history = HistoryStore(directory: dir).entries()
        #expect(history.count == 1)
        #expect(history[0].audioID != nil)
    }

    @MainActor
    @Test func voiceSessionFallbackWaitsThroughDelayedCompositionAndPreservesHistory() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-fallback-slow-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let core = StreamingTrackingCore(answer: "Recovered after slow compose.", processDelay: .milliseconds(120))
        let recorder = FakeRecorder()
        recorder.seconds = 1.0
        let brokenStream = FakeStreamingSession(finishError: SpeechError.unavailable("stream dropped"))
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
        env.archiveDeliveredAudio = true
        env.streamInterval = .milliseconds(25)

        let session = VoiceSession(environment: env, feature: .transcribe) { AppSettings() }
        await session.start()
        let streamed = await Self.waitUntil { brokenStream.appendedSamples > 0 }
        #expect(streamed)
        session.stop()

        let settled = await Self.waitUntil { session.state == .done || Self.isFailed(session.state) }
        #expect(settled)
        #expect(session.state == .done)
        #expect(session.speech == "batch recovered speech")
        #expect(session.result == "Recovered after slow compose.")
        #expect(brokenStream.finished)
        #expect(brokenStream.cancelled)
        #expect(speechEngine.batchCalls == 1)
        let history = HistoryStore(directory: dir).entries()
        #expect(history.count == 1)
        #expect(history[0].audioID != nil)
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
        let streamed = await Self.waitUntil { streamSession.appendedSamples > 0 }
        #expect(streamed)
        session.cancel()

        #expect(session.state == .idle)
        let cancelled = await Self.waitUntil { streamSession.cancelled }
        #expect(cancelled)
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

    // MARK: - Real Multi-Component End-to-End Scenarios

    @MainActor
    @Test func realScenarioKeyboardMultiCycleDismissAndFieldSwitchSafety() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-e2e-kb-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let channel = DictationChannel(directory: dir.appendingPathComponent("bridge"), name: "test.e2e.\(UUID().uuidString)")
        let recorder = FakeRecorder()
        let core = StreamingTrackingCore(answer: "Inserted text")
        let streamEngine = FakeStreamingEngine(streamSession: FakeStreamingSession(finalText: "raw speech"), batchText: "raw speech")
        let history = HistoryStore(directory: dir.appendingPathComponent("history"))
        let takes = TakeStore(directory: dir.appendingPathComponent("takes"))

        var env = SessionEnvironment(
            core: core,
            recorder: recorder,
            keys: MemoryKeyStore(),
            history: history,
            speech: { _, _ in streamEngine },
            microphoneAllowed: { true }
        )
        env.takes = takes
        env.archiveDeliveredAudio = true
        env.streamInterval = .milliseconds(25)

        let session = VoiceSession(environment: env, feature: .transcribe) { AppSettings() }
        let host = DictationHost(
            channel: channel,
            session: session,
            microphone: recorder,
            microphoneAllowed: { true },
            describe: { "\($0)" }
        )
        await host.activate()
        #expect(host.active)

        let input = FakeInput()
        let kb = KeyboardModel(channel: channel, input: input, openApp: { _ in })

        // Cycle 1: Open keyboard -> record -> stop -> auto-insert into Field A.
        kb.appear()
        kb.press()
        host.handleCommand()
        #expect(await Self.waitUntil { session.state == .recording })
        kb.refresh()
        #expect(Self.isRecording(kb.status))
        kb.finish()
        host.handleCommand()
        #expect(await Self.waitUntil { channel.state()?.resultID == 1 })
        kb.refresh()
        #expect(input.typed == ["Inserted text"])

        // Cycle 2: Dismiss keyboard, reopen in same Field A -> start recording -> dismiss mid-recording -> reopen -> finish -> auto-insert!
        kb.disappear()
        kb.appear()
        kb.press()
        host.handleCommand()
        #expect(await Self.waitUntil { session.state == .recording })
        kb.refresh()
        #expect(Self.isRecording(kb.status))
        // Dismiss mid-recording: host MUST NOT cancel!
        kb.disappear()
        host.handleCommand()
        try await Task.sleep(for: .milliseconds(50))
        #expect(session.state == .recording)
        // Reopen in same Field A: re-attaches live recording state.
        kb.appear()
        #expect(Self.isRecording(kb.status))
        kb.finish()
        host.handleCommand()
        #expect(await Self.waitUntil { channel.state()?.resultID == 2 })
        kb.refresh()
        #expect(input.typed == ["Inserted text", " Inserted text"])

        // Cycle 3: Start in Field A -> dismiss -> user switches to Field B -> result delivered while away -> reopen in Field B -> safe recoveryText, NO blind insert!
        kb.press()
        host.handleCommand()
        #expect(await Self.waitUntil { session.state == .recording })
        kb.refresh()
        kb.disappear()
        session.stop()
        #expect(await Self.waitUntil { channel.state()?.resultID == 3 })
        input.id = UUID()
        kb.appear()
        #expect(input.typed.count == 2) // Never pasted into wrong field
        #expect(kb.recoveryText == "Inserted text")

        // All 3 recordings archived in History with playable audio!
        #expect(history.entries().count == 3)
        #expect(history.entries().allSatisfy { $0.audioID != nil && takes.hasAudio($0.audioID!) })

        kb.disappear()
        host.end()
    }

    @MainActor
    @Test func realScenarioFileAudioRecorderEndToEndWithWarmupAndArchive() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-e2e-wav-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let samples = Self.makeTone(seconds: 0.8, amplitude: 0.25)
        let wavURL = try Recording(samples: samples).write(to: dir, name: "sample")
        let recorder = FileAudioRecorder(url: wavURL)
        let core = StreamingTrackingCore(answer: "Real WAV cleaned.")
        let streamSession = FakeStreamingSession(finalText: "real wav speech")
        let speechEngine = FakeStreamingEngine(streamSession: streamSession, batchText: "real wav speech")
        let history = HistoryStore(directory: dir.appendingPathComponent("history"))
        let takes = TakeStore(directory: dir.appendingPathComponent("takes"))

        var env = SessionEnvironment(
            core: core,
            recorder: recorder,
            keys: MemoryKeyStore(),
            history: history,
            speech: { _, _ in speechEngine },
            microphoneAllowed: { true }
        )
        env.takes = takes
        env.archiveDeliveredAudio = true
        env.streamInterval = .milliseconds(20)

        let session = VoiceSession(environment: env, feature: .transcribe) { AppSettings() }
        await session.start()
        let streamed = await Self.waitUntil { streamSession.appendedSamples > 0 }
        #expect(streamed)
        session.stop()

        #expect(await Self.waitUntil { session.state == .done })
        #expect(session.result == "Real WAV cleaned.")
        #expect(await Self.waitUntil { core.warmupCount >= 1 })
        let entry = try #require(history.entries().first)
        let audioID = try #require(entry.audioID)
        let exported = try takes.exportWAV(audioID)
        let wavData = try Data(contentsOf: exported)
        #expect(wavData.prefix(4) == Data("RIFF".utf8))
        #expect(wavData.count > 44)
    }

    @Test func realGoCoreBridgeHandlesStreamStartAndUnconfiguredWarmupSafely() async throws {
        let core = VoxtCore()
        // Custom/local OpenAI-compatible endpoint is batch-only: streamStart returns streaming=false cleanly without error.
        let start = try await core.streamStart(StreamStartRequest(
            preset: "openai",
            endpoint: "http://127.0.0.1:9000/v1/audio/transcriptions",
            key: "sk-test"
        ))
        #expect(start.streaming == false)
        // Warmup without a provider never throws.
        let warm = try await core.warmup(WarmupRequest(provider: nil))
        #expect(warm.warmed == false)
    }

    // MARK: - Helpers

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

    private static func isRecording(_ status: KeyboardModel.Status) -> Bool {
        if case .recording = status { return true }
        return false
    }

    @MainActor
    private static func waitUntil(timeout: Duration = .seconds(3), _ condition: @MainActor () -> Bool) async -> Bool {
        let deadline = ContinuousClock.now + timeout * ciSlack
        while ContinuousClock.now < deadline {
            if condition() { return true }
            try? await Task.sleep(for: .milliseconds(15))
        }
        return condition()
    }
}

// MARK: - Test Doubles

private final class FakeStreamingSession: StreamingSpeechSession, @unchecked Sendable {
    private let lock = NSLock()
    private let finalText: String
    private let finishError: Error?
    private var _appendedSamples = 0
    private var _finished = false
    private var _cancelled = false

    var appendedSamples: Int { lock.withLock { _appendedSamples } }
    var finished: Bool { lock.withLock { _finished } }
    var cancelled: Bool { lock.withLock { _cancelled } }

    init(finalText: String = "", finishError: Error? = nil) {
        self.finalText = finalText
        self.finishError = finishError
    }

    func append(_ samples: ArraySlice<Float>) async throws {
        lock.withLock { _appendedSamples += samples.count }
    }

    func finish() async throws -> String {
        lock.withLock { _finished = true }
        if let finishError { throw finishError }
        return finalText
    }

    func cancel() async {
        lock.withLock { _cancelled = true }
    }
}

private final class FakeStreamingEngine: StreamingSpeechEngine, @unchecked Sendable {
    private let lock = NSLock()
    private let streamSession: FakeStreamingSession
    private let batchText: String
    private var _batchCalls = 0

    var batchCalls: Int { lock.withLock { _batchCalls } }

    init(streamSession: FakeStreamingSession, batchText: String) {
        self.streamSession = streamSession
        self.batchText = batchText
    }

    func startStreaming(language: String?, terms: [Term]) async throws -> (any StreamingSpeechSession)? {
        streamSession
    }

    func transcribe(_ input: SpeechInput) async throws -> String {
        lock.withLock { _batchCalls += 1 }
        return batchText
    }
}

private final class StreamingTrackingCore: CoreService, @unchecked Sendable {
    private let lock = NSLock()
    private let answer: String
    private let supportsRemoteStream: Bool
    private let remoteStreamText: String
    private let processDelay: Duration?
    private var _warmupCount = 0
    private var _streamPushedBytes = 0

    var warmupCount: Int { lock.withLock { _warmupCount } }
    var streamPushedBytes: Int { lock.withLock { _streamPushedBytes } }

    init(
        answer: String,
        supportsRemoteStream: Bool = false,
        remoteStreamText: String = "",
        processDelay: Duration? = nil
    ) {
        self.answer = answer
        self.supportsRemoteStream = supportsRemoteStream
        self.remoteStreamText = remoteStreamText
        self.processDelay = processDelay
    }

    func process(_ request: ProcessRequest) async throws -> ProcessResult {
        if let processDelay {
            try await Task.sleep(for: processDelay)
        }
        return ProcessResult(text: answer, latencyMillis: 5)
    }

    func transcribe(_ request: SpeechRequest) async throws -> SpeechResult {
        SpeechResult(text: "batch", latencyMillis: 5)
    }

    func testProvider(_ provider: CoreProvider) async throws -> TestResult { TestResult(latencyMillis: 1) }
    func testSpeech(_ provider: SpeechProvider) async throws -> TestResult { TestResult(latencyMillis: 1) }
    func presets() async throws -> [Preset] { [] }
    func speechPresets() async throws -> [SpeechPreset] { [] }
    func languages() async throws -> [Language] { [] }

    func warmup(_ request: WarmupRequest) async throws -> WarmupResult {
        lock.withLock { _warmupCount += 1 }
        return WarmupResult(warmed: true, latencyMillis: 1)
    }

    func streamStart(_ request: StreamStartRequest) async throws -> StreamStartResult {
        guard supportsRemoteStream else { return StreamStartResult(streaming: false) }
        return StreamStartResult(streaming: true, streamID: "s-test-1")
    }

    func streamPush(_ request: StreamPushRequest) async throws -> StreamPushResult {
        let bytes = Data(base64Encoded: request.pcmBase64)?.count ?? 0
        lock.withLock { _streamPushedBytes += bytes }
        return StreamPushResult(bytesSent: bytes)
    }

    func streamFinish(_ request: StreamFinishRequest) async throws -> SpeechResult {
        SpeechResult(text: remoteStreamText, latencyMillis: 2)
    }

    func streamCancel(_ request: StreamCancelRequest) async throws -> StreamCancelResult {
        StreamCancelResult(closed: true)
    }
}
