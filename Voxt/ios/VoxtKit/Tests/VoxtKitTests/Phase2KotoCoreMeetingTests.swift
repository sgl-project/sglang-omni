import Foundation
import KotoSessionKit
import Testing
@testable import VoxtKit
@testable import VoxtUI

@Suite struct Phase2KotoCoreMeetingTests {
    private final class DiarizeCoreStub: CoreService, @unchecked Sendable {
        private let lock = NSLock()
        var streamStartRequests: [StreamStartRequest] = []
        var diarizeRequests: [SpeechRequest] = []
        var summaryRequests: [MeetingSummaryRequest] = []
        var processRequests: [ProcessRequest] = []
        var streamPushSegments: [KotoSpeakerSegment] = []
        var diarizeResult = SpeechResult(
            text: "Speaker one discussed the quarterly mobile release timeline, testing checklist, and audio pipeline milestones in detail across every platform and team. Speaker two confirmed the evaluation benchmarks, device verification plan, and next week rollout schedule for the whole engineering team and partners.",
            model: "moss-transcribe-diarize-pro",
            segments: [
                KotoSpeakerSegment(id: "m1", speaker: "S01", startMs: 0, endMs: 16_000, text: "Speaker one discussed the quarterly mobile release timeline, testing checklist, and audio pipeline milestones in detail across every platform and product team."),
                KotoSpeakerSegment(id: "m2", speaker: "S02", startMs: 17_000, endMs: 34_000, text: "Speaker two confirmed the evaluation benchmarks, device verification plan, and next week rollout schedule for the whole engineering team and launch partners."),
            ]
        )
        var summaryResult = MeetingSummaryResult(
            title: "Phase 2 Sync",
            body: "Aligned on KotoCore primitives.",
            todos: ["Validate laptop Zoom acoustics"],
            latencyMillis: 42
        )

        func process(_ request: ProcessRequest) async throws -> ProcessResult {
            lock.withLock { processRequests.append(request) }
            return ProcessResult(text: request.text, latencyMillis: 5)
        }
        func transcribe(_ request: SpeechRequest) async throws -> SpeechResult {
            SpeechResult(text: "plain solo note", latencyMillis: 5)
        }
        func diarize(_ request: SpeechRequest) async throws -> SpeechResult {
            lock.withLock { diarizeRequests.append(request) }
            return diarizeResult
        }
        func summarizeMeeting(_ request: MeetingSummaryRequest) async throws -> MeetingSummaryResult {
            lock.withLock { summaryRequests.append(request) }
            return summaryResult
        }
        func testProvider(_ provider: CoreProvider) async throws -> TestResult { TestResult(latencyMillis: 1) }
        func testSpeech(_ provider: SpeechProvider) async throws -> TestResult { TestResult(latencyMillis: 1) }
        func presets() async throws -> [Preset] { [] }
        func speechPresets() async throws -> [SpeechPreset] { [] }
        func languages() async throws -> [Language] { [] }
        func readLibrary(at path: String, snippets: [Snippet]) async throws -> Library { Library() }
        func writeLibrary(_ library: Library, to path: String) async throws {}

        func streamStart(_ request: StreamStartRequest) async throws -> StreamStartResult {
            lock.withLock { streamStartRequests.append(request) }
            return StreamStartResult(streaming: true, streamID: "stream-1")
        }
        func streamPush(_ request: StreamPushRequest) async throws -> StreamPushResult {
            let segs = lock.withLock { streamPushSegments }
            return StreamPushResult(bytesSent: 3200, partial: segs.map(\.text).joined(separator: " "), segments: segs)
        }
        func streamFinish(_ request: StreamFinishRequest) async throws -> SpeechResult {
            let segs = lock.withLock { streamPushSegments }
            return SpeechResult(text: segs.map(\.text).joined(separator: " "), model: "stt-rt-v4", segments: segs)
        }
    }

    private final class FixedDurationRecorder: AudioRecorder, @unchecked Sendable {
        var samplesToReturn: [Float]
        init(seconds: Double) {
            let count = Int(seconds * Double(Recording.sampleRate))
            let tile = (0..<160).map { Float(0.2 * sin(Double($0) * 0.05)) }
            var out: [Float] = []
            out.reserveCapacity(count)
            while out.count + tile.count <= count {
                out.append(contentsOf: tile)
            }
            if out.count < count {
                out.append(contentsOf: tile.prefix(count - out.count))
            }
            self.samplesToReturn = out
        }
        func start(onLevel: @escaping @Sendable (Float) -> Void, onInterrupted: @escaping @Sendable () -> Void) throws {
            onLevel(0.25)
        }
        func stop() -> Recording {
            Recording(samples: samplesToReturn)
        }
        func cancel() {}
        func samples(from offset: Int) -> [Float] {
            guard offset < samplesToReturn.count else { return [] }
            return Array(samplesToReturn[offset...])
        }
    }

    @Test func historyStorePersistsAndSearchesKotoMeetingSummary() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-p2-hist-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = HistoryStore(directory: dir)
        let summary = KotoMeetingSummary(
            title: "Architecture Alignment",
            body: "Prioritized KotoCore 0.2.0 shared primitives.",
            todos: ["Push Build 106"],
            refinedBy: "moss-td",
            segments: [
                KotoSpeakerSegment(id: "1", speaker: "s1", startMs: 0, endMs: 3000, text: "First point."),
                KotoSpeakerSegment(id: "2", speaker: "s2", startMs: 3500, endMs: 7000, text: "Second point."),
            ]
        )
        let entry = HistoryEntry(
            feature: .transcribe,
            speech: "First point. Second point.",
            result: "First point. Second point.",
            title: summary.title,
            seconds: 185,
            meeting: summary
        )
        try store.add(entry)
        let loaded = store.entries()
        #expect(loaded.count == 1)
        #expect(loaded[0].meeting?.title == "Architecture Alignment")
        #expect(loaded[0].meeting?.todos == ["Push Build 106"])
        #expect(loaded[0].meeting?.segments.count == 2)
        #expect(loaded[0].meeting?.refinedBy == "moss-td")

        let page = store.page(feature: nil, search: "KotoCore 0.2.0", limit: 20, offset: 0)
        #expect(page.entries.count == 1)
    }

    @Test @MainActor func sonioxLiveMultiSpeakerAutoSummarizesAndDisablesSpeculativePrePolish() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-p2-soniox-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let core = DiarizeCoreStub()
        core.streamPushSegments = [
            KotoSpeakerSegment(
                id: "1",
                speaker: "1",
                startMs: 0,
                endMs: 16_000,
                text: "Hello everyone on the call today, let us review the mobile architecture milestones, streaming summary flow, and acoustic testing checklist."
            ),
            KotoSpeakerSegment(
                id: "2",
                speaker: "2",
                startMs: 17_000,
                endMs: 34_000,
                text: "Thanks for joining today, I will validate laptop Zoom acoustics and verify the evaluation gate before we ship the internal preview build."
            ),
        ]
        let recorder = FixedDurationRecorder(seconds: 2.0)
        let history = HistoryStore(directory: dir)
        let keys = MemoryKeyStore([
            KeyAccount.languageModel("openai"): "test-key",
            KeyAccount.speech("soniox"): "test-soniox",
        ])
        var appSettings = AppSettings()
        appSettings.speech.engine = .remote
        appSettings.speech.preset = "soniox"
        appSettings.speech.model = "stt-rt-v4"
        appSettings.developer.liveStreamingEnabled = true
        appSettings.developer.speculativeHeadStartEnabled = true

        var env = SessionEnvironment(
            core: core,
            recorder: recorder,
            keys: keys,
            history: history,
            speech: SessionEnvironment.speechEngine(core: core, scratch: dir),
            microphoneAllowed: { true }
        )
        env.enableLiveStreaming = true
        env.enableSpeakerDiarization = true
        env.streamInterval = .milliseconds(20)
        env.headStartPauseDuration = .milliseconds(20)

        let session = VoiceSession(environment: env, settings: { appSettings })
        await session.start()
        for _ in 0..<40 where !KotoAdaptiveTimeline.shouldShowSpeakerBadges(for: session.liveSegments) {
            try await Task.sleep(for: .milliseconds(25))
        }

        #expect(core.streamStartRequests.first?.enableSpeakerDiarization == true)
        #expect(KotoAdaptiveTimeline.shouldShowSpeakerBadges(for: session.liveSegments))
        // Multi-speaker detected -> speculative live HeadStart must be disabled (0 pre-stop LLM calls).
        #expect(core.processRequests.isEmpty)

        session.addSessionBookmark()
        session.stop()
        for _ in 0..<80 where session.state != .done || session.isGeneratingSummary {
            try await Task.sleep(for: .milliseconds(25))
        }
        #expect(session.state == .done)
        #expect(core.summaryRequests.count == 1)
        #expect(session.meetingSummary?.title == "Phase 2 Sync")
        #expect(session.meetingSummary?.todos == ["Validate laptop Zoom acoustics"])
        #expect(history.entries().first?.meeting?.segments.count == 2)
    }

    @Test @MainActor func shortSoloNoteSkipsAutoSummaryAndSupportsOnDemandGenerateSummary() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-p2-solo-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let core = DiarizeCoreStub()
        let recorder = FixedDurationRecorder(seconds: 1.5)
        let history = HistoryStore(directory: dir)
        let keys = MemoryKeyStore([KeyAccount.languageModel("openai"): "test-key"])
        var appSettings = AppSettings()
        appSettings.speech.engine = .remote
        appSettings.speech.preset = "openai"
        appSettings.speech.model = "gpt-4o-mini-transcribe"
        appSettings.developer.liveStreamingEnabled = false

        var env = SessionEnvironment(
            core: core,
            recorder: recorder,
            keys: keys,
            history: history,
            speech: { _, _ in FakeSpeechEngine(text: "Pick up groceries at six.") },
            microphoneAllowed: { true }
        )
        env.enableLiveStreaming = false
        env.enableSpeakerDiarization = true

        let session = VoiceSession(environment: env, settings: { appSettings })
        await session.start()
        try await Task.sleep(for: .milliseconds(40))
        session.stop()
        for _ in 0..<80 where session.state != .done {
            try await Task.sleep(for: .milliseconds(25))
        }
        #expect(session.state == .done)
        #expect(session.meetingSummary == nil)
        #expect(core.summaryRequests.isEmpty)

        // One-tap Generate summary upgrades the result and persists a first-class artifact.
        await session.generateMeetingSummary()
        #expect(core.summaryRequests.count == 1)
        #expect(session.meetingSummary?.title == "Phase 2 Sync")
        let entryID = try #require(history.entries().first?.id)
        #expect(history.artifacts(forRecordingID: entryID, kind: .summary).first?.summary.title == "Phase 2 Sync")
        #expect(history.entries().first?.meeting?.hasSummaryContent != true)
    }

    @Test @MainActor func mossBatchRecordingRoutesThroughDiarizeAndAutoSummarizes() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-p2-moss-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let core = DiarizeCoreStub()
        let recorder = FixedDurationRecorder(seconds: 6.0)
        let history = HistoryStore(directory: dir)
        let keys = MemoryKeyStore([
            KeyAccount.languageModel("openai"): "test-key",
            KeyAccount.speech("moss"): "test-moss",
        ])
        var appSettings = AppSettings()
        appSettings.speech.engine = .remote
        appSettings.speech.preset = "moss"
        appSettings.speech.model = "moss-transcribe-diarize-pro"
        appSettings.developer.liveStreamingEnabled = false

        var env = SessionEnvironment(
            core: core,
            recorder: recorder,
            keys: keys,
            history: history,
            speech: { _, _ in FakeSpeechEngine(text: "should not be used when MOSS diarize succeeds") },
            microphoneAllowed: { true }
        )
        env.enableLiveStreaming = false
        env.enableSpeakerDiarization = true

        let session = VoiceSession(environment: env, settings: { appSettings })
        await session.start()
        session.addSessionBookmark()
        try await Task.sleep(for: .milliseconds(40))
        session.stop()
        for _ in 0..<80 where session.state != .done || session.isGeneratingSummary {
            try await Task.sleep(for: .milliseconds(25))
        }
        #expect(session.state == .done)
        #expect(core.diarizeRequests.count == 1)
        #expect(session.meetingSummary?.refinedBy == "moss-td")
        #expect(session.meetingSummary?.speakerCount == 2)
        #expect(core.summaryRequests.count == 1)
    }

    private struct FakeSpeechEngine: SpeechEngine {
        let text: String
        func transcribe(_ input: SpeechInput) async throws -> String { text }
    }
}
