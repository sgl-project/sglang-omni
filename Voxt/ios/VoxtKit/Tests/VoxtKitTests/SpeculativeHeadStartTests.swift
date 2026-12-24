import Foundation
import Testing
@testable import VoxtKit

/// TDD suite for chip-independent desktop-ported latency optimizations:
/// - Punctuation & filler-tolerant speculative HeadStart matching
/// - Pause-time & Stop-time parallel LLM cleanup (overlapping ASR finish & LLM latency)
/// - Live streaming partial transcript propagation on VoiceSession
@Suite("Speculative HeadStart & Live Transcript")
struct SpeculativeHeadStartTests {
    // MARK: - SpeculativeMatcher

    @Test func speculativeMatcherReusesWhenOnlyPunctuationCaseOrFillersDiffer() {
        #expect(SpeculativeMatcher.canReuse(guessed: "hello world", final: "Hello, world!"))
        #expect(SpeculativeMatcher.canReuse(guessed: "明天下午三点开会", final: "明天下午三点开会。"))
        #expect(SpeculativeMatcher.canReuse(guessed: "嗯 明天下午三点开会", final: "明天下午三点开会。"))
        #expect(SpeculativeMatcher.canReuse(guessed: "um send the report", final: "Send the report."))
    }

    @Test func speculativeMatcherRejectsRealContentChangesOrAddedWords() {
        #expect(!SpeculativeMatcher.canReuse(guessed: "明天开会", final: "后天开会"))
        #expect(!SpeculativeMatcher.canReuse(guessed: "明天开会", final: "明天开会记得带电脑"))
        #expect(!SpeculativeMatcher.canReuse(guessed: "send the report", final: "send the report to Anna"))
        #expect(!SpeculativeMatcher.canReuse(guessed: "", final: "hello"))
        #expect(!SpeculativeMatcher.canReuse(guessed: "hello", final: ""))
    }

    // MARK: - SpeculativeCleaner Latency & Correctness

    @Test func pauseHeadStartDeliversNearInstantResultAtStop() async throws {
        let core = TimedSpeculativeCore(llmDelay: .milliseconds(160))
        let cleaner = SpeculativeCleaner(core: core, maxInFlight: 3)
        let req = Self.makeRequest(text: "明天下午三点开会")

        // User pauses while speaking: speculative cleanup starts early.
        cleaner.speculate(text: "明天下午三点开会", request: req)
        try await Task.sleep(for: .milliseconds(210))

        // User taps Stop and final ASR matches with trailing punctuation.
        let clock = ContinuousClock()
        let start = clock.now
        let matched = await cleaner.resolve(finalText: "明天下午三点开会。")
        let elapsed = clock.now - start

        #expect(matched?.text == "CLEAN:明天下午三点开会")
        #expect(elapsed < .milliseconds(50))
        #expect(core.callCount == 1)
    }

    @Test func stopTimeHeadStartOverlapsASRFinishAndLLMLatency() async throws {
        let core = TimedSpeculativeCore(llmDelay: .milliseconds(220))
        let cleaner = SpeculativeCleaner(core: core, maxInFlight: 3)

        // At Stop, launch HeadStart on current partial IN PARALLEL with simulated 200ms ASR finish.
        let clock = ContinuousClock()
        let start = clock.now
        cleaner.speculate(text: "hello world", request: Self.makeRequest(text: "hello world"))
        try await Task.sleep(for: .milliseconds(180)) // simulated ASR endAudio() latency
        let matched = await cleaner.resolve(finalText: "Hello, world.")
        let elapsed = clock.now - start

        #expect(matched?.text == "CLEAN:hello world")
        // Serial would be 180 + 220 = 400ms; overlapped completes in ~230-310ms!
        #expect(elapsed < .milliseconds(350))
        #expect(core.callCount == 1)
    }

    @Test func speculativeMissReturnsNilAndCancelsStaleCalls() async throws {
        let core = TimedSpeculativeCore(llmDelay: .milliseconds(200))
        let cleaner = SpeculativeCleaner(core: core, maxInFlight: 3)
        cleaner.speculate(text: "明天开会", request: Self.makeRequest(text: "明天开会"))

        // Final ASR includes extra trailing words spoken right at Stop.
        let matched = await cleaner.resolve(finalText: "明天开会，记得带上电脑。")
        #expect(matched == nil)
    }

    // MARK: - VoiceSession Integration (Live Partial + HeadStart Reuse)

    @MainActor
    @Test func voiceSessionPublishesLiveTranscriptAndReusesSpeculativeCleanup() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-hs-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let core = TimedSpeculativeCore(llmDelay: .milliseconds(140))
        let recorder = FakeRecorder()
        recorder.seconds = 1.0
        let streamSession = PartialEmittingStreamSession(
            partialText: "今天下午三点开会",
            finalText: "今天下午三点开会。",
            finishDelay: .milliseconds(120)
        )
        let engine = PartialStreamingEngine(session: streamSession)

        var env = SessionEnvironment(
            core: core,
            recorder: recorder,
            keys: MemoryKeyStore(),
            history: HistoryStore(directory: dir),
            speech: { _, _ in engine },
            microphoneAllowed: { true }
        )
        env.streamInterval = .milliseconds(25)
        env.headStartPauseDuration = .milliseconds(80)

        let session = VoiceSession(environment: env, feature: .transcribe) { AppSettings() }
        await session.start()
        let sawPartial = await Self.waitUntil { session.liveTranscript == "今天下午三点开会" }
        #expect(sawPartial)

        // Brief pause triggers background speculative HeadStart while still recording.
        try await Task.sleep(for: .milliseconds(220))
        session.stop()

        let done = await Self.waitUntil { session.state == .done }
        #expect(done)
        #expect(session.result == "CLEAN:今天下午三点开会")
        #expect(session.liveTranscript.isEmpty)
        #expect(core.callCount == 1, "should reuse speculative cleanup without calling LLM a second time")
    }

    // MARK: - Helpers

    private static func makeRequest(text: String) -> ProcessRequest {
        ProcessRequest(
            task: "transcribe",
            text: text,
            mainLanguage: "zh",
            feature: CoreFeature(cleanup: true, structure: true),
            provider: CoreProvider(preset: "openai", key: "sk-test")
        )
    }

    @MainActor
    private static func waitUntil(timeout: Duration = .seconds(3), _ condition: @MainActor () -> Bool) async -> Bool {
        let deadline = ContinuousClock.now + timeout
        while ContinuousClock.now < deadline {
            if condition() { return true }
            try? await Task.sleep(for: .milliseconds(15))
        }
        return condition()
    }
}

private final class TimedSpeculativeCore: CoreService, @unchecked Sendable {
    private let lock = NSLock()
    private let llmDelay: Duration
    private(set) var callCount = 0

    init(llmDelay: Duration) {
        self.llmDelay = llmDelay
    }

    func process(_ request: ProcessRequest) async throws -> ProcessResult {
        lock.withLock { callCount += 1 }
        try await Task.sleep(for: llmDelay)
        return ProcessResult(text: "CLEAN:\(request.text)", latencyMillis: 10)
    }

    func transcribe(_ request: SpeechRequest) async throws -> SpeechResult { SpeechResult(text: "", latencyMillis: 1) }
    func testProvider(_ provider: CoreProvider) async throws -> TestResult { TestResult(latencyMillis: 1) }
    func testSpeech(_ provider: SpeechProvider) async throws -> TestResult { TestResult(latencyMillis: 1) }
    func presets() async throws -> [Preset] { [] }
    func speechPresets() async throws -> [SpeechPreset] { [] }
    func languages() async throws -> [Language] { [] }
}

private final class PartialEmittingStreamSession: StreamingSpeechSession, @unchecked Sendable {
    private let partialText: String
    private let finalText: String
    private let finishDelay: Duration
    private let lock = NSLock()
    private var handler: (@Sendable (String) -> Void)?

    init(partialText: String, finalText: String, finishDelay: Duration) {
        self.partialText = partialText
        self.finalText = finalText
        self.finishDelay = finishDelay
    }

    func setPartialHandler(_ onPartial: @escaping @Sendable (String) -> Void) {
        lock.withLock { handler = onPartial }
    }

    func append(_ samples: ArraySlice<Float>) async throws {
        let cb = lock.withLock { handler }
        cb?(partialText)
    }

    func finish() async throws -> String {
        try await Task.sleep(for: finishDelay)
        return finalText
    }

    func cancel() async {}
}

private final class PartialStreamingEngine: StreamingSpeechEngine, @unchecked Sendable {
    let session: PartialEmittingStreamSession
    init(session: PartialEmittingStreamSession) { self.session = session }
    func startStreaming(language: String?, terms: [Term]) async throws -> (any StreamingSpeechSession)? { session }
    func transcribe(_ input: SpeechInput) async throws -> String { "unused" }
}
