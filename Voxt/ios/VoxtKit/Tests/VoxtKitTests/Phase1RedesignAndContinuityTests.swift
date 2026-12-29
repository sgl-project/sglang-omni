import Foundation
import KotoLiveActivityKit
import Testing
@testable import VoxtKit
@testable import VoxtUI

@Suite struct Phase1RedesignAndContinuityTests {
    @MainActor
    private final class CapturingSpeechEngine: SpeechEngine {
        var capturedSampleCounts: [Int] = []
        let reply: String

        init(reply: String = "merged pause resume transcript") {
            self.reply = reply
        }

        func transcribe(_ input: SpeechInput) async throws -> String {
            capturedSampleCounts.append(input.recording.samples.count)
            return reply
        }
    }

    private final class SegmentRecorder: AudioRecorder, @unchecked Sendable {
        private let lock = NSLock()
        private let segments: [[Float]]
        private var index = 0
        private var current: [Float] = []
        private var onInterrupted: (@Sendable () -> Void)?
        private(set) var startCount = 0

        init(segments: [[Float]]) {
            self.segments = segments
        }

        func start(onLevel: @escaping @Sendable (Float) -> Void, onInterrupted: @escaping @Sendable () -> Void) async throws {
            lock.withLock {
                let seg = index < segments.count ? segments[index] : [Float](repeating: 0.25, count: 16_000)
                index += 1
                startCount += 1
                current = seg
                self.onInterrupted = onInterrupted
            }
            onLevel(0.3)
        }

        func samples(from offset: Int) -> [Float] {
            lock.withLock {
                guard offset < current.count else { return [] }
                return Array(current[offset...])
            }
        }

        func stop() -> Recording {
            lock.withLock {
                let out = current
                current = []
                onInterrupted = nil
                return Recording(samples: out)
            }
        }

        func cancel() {
            lock.withLock {
                current = []
                onInterrupted = nil
            }
        }

        func fireInterruption() {
            let cb = lock.withLock { onInterrupted }
            cb?()
        }
    }

    private func makeTone(_ seconds: Double, amplitude: Float = 0.25) -> [Float] {
        let count = Int(Double(Recording.sampleRate) * seconds)
        return (0..<count).map { i in
            amplitude * sinf(Float(i) * 2 * .pi * 440 / Float(Recording.sampleRate))
        }
    }

    @MainActor
    private func makeSession(
        recorder: AudioRecorder,
        speech: SpeechEngine,
        takes: TakeStore? = nil,
        pauseOnInterruption: Bool = false
    ) -> VoiceSession {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-p1-\(UUID().uuidString)")
        let core = FakeCore()
        core.answer = ProcessResult(text: "cleaned merged output", latencyMillis: 1)
        var env = SessionEnvironment(
            core: core,
            recorder: recorder,
            keys: MemoryKeyStore([KeyAccount.languageModel("openai"): "sk-test"]),
            history: HistoryStore(directory: dir),
            speech: { _, _ in speech },
            microphoneAllowed: { true }
        )
        env.takes = takes
        env.enableLiveStreaming = false
        env.pauseOnInterruption = pauseOnInterruption
        return VoiceSession(environment: env, settings: { AppSettings() })
    }

    @Test @MainActor func manualPauseResumeConcatenatesBothSegments() async throws {
        let seg1 = makeTone(1.0)
        let seg2 = makeTone(1.5)
        let recorder = SegmentRecorder(segments: [seg1, seg2])
        let speech = CapturingSpeechEngine(reply: "part one and part two")
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-p1-takes-\(UUID().uuidString)")
        let takes = TakeStore(directory: dir)
        let session = makeSession(recorder: recorder, speech: speech, takes: takes)

        await session.start()
        #expect(session.state == .recording)
        let takeID = session.activeTakeID
        #expect(takeID != nil)

        session.pause()
        #expect(session.state == .paused)
        #expect(session.isBusy)
        #expect(!session.isUsingMicrophone)
        #expect(session.activeTakeID == takeID)
        #expect(!session.pausedByInterruption)
        #expect(abs(session.elapsedRecordedSeconds - 1.0) < 0.05)

        await session.resume()
        #expect(session.state == .recording)
        #expect(recorder.startCount == 2)

        session.stop()
        try await waitUntil { session.state == .done }
        #expect(speech.capturedSampleCounts == [seg1.count + seg2.count])
        #expect(session.result == "cleaned merged output")
    }

    @Test @MainActor func stopDirectlyFromPausedTranscribesAccumulatedAudio() async throws {
        let seg1 = makeTone(1.2)
        let recorder = SegmentRecorder(segments: [seg1])
        let speech = CapturingSpeechEngine(reply: "stopped while paused")
        let session = makeSession(recorder: recorder, speech: speech)

        await session.start()
        session.pause()
        #expect(session.state == .paused)

        session.stop()
        try await waitUntil { session.state == .done }
        #expect(speech.capturedSampleCounts == [seg1.count])
        #expect(session.result == "cleaned merged output")
    }

    @Test @MainActor func cancelFromPausedPreservesAudioTakeWithoutLoss() async throws {
        let seg1 = makeTone(1.0)
        let recorder = SegmentRecorder(segments: [seg1])
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-p1-cancel-\(UUID().uuidString)")
        let takes = TakeStore(directory: dir)
        let session = makeSession(recorder: recorder, speech: CapturingSpeechEngine(), takes: takes)

        await session.start()
        session.pause()
        #expect(session.state == .paused)

        session.cancel()
        #expect(session.state == .idle)
        #expect(session.kept != nil)
        let saved = takes.takes()
        #expect(saved.count == 1)
    }

    @Test @MainActor func interruptionPausesLongSessionWhenPauseOnInterruptionEnabled() async throws {
        let seg1 = makeTone(1.0)
        let seg2 = makeTone(1.0)
        let recorder = SegmentRecorder(segments: [seg1, seg2])
        let speech = CapturingSpeechEngine()
        let session = makeSession(recorder: recorder, speech: speech, pauseOnInterruption: true)

        await session.start()
        #expect(session.state == .recording)

        recorder.fireInterruption()
        try await waitUntil { session.state == .paused }
        #expect(session.pausedByInterruption)

        await session.resume()
        #expect(session.state == .recording)
        #expect(!session.pausedByInterruption)

        session.stop()
        try await waitUntil { session.state == .done }
        #expect(speech.capturedSampleCounts == [seg1.count + seg2.count])
    }

    @Test func liveActivityMapperMapsPausedStateWithoutEndingActivity() {
        let mapped = VoxtLiveActivityMapper.liveState(
            for: .paused,
            feature: .transcribe,
            startedAt: nil,
            liveTranscript: "Meeting notes so far",
            inputDevice: "iPhone Microphone",
            elapsedSeconds: 125
        )
        #expect(mapped != nil)
        #expect(mapped?.state == "paused")
        #expect(mapped?.startedAt == nil)
        #expect(mapped?.elapsedSeconds == 125)
        #expect(mapped?.primaryLine == "Meeting notes so far")
    }

    @Test func historyInsightsCardVisibilityRules() {
        #expect(HistoryInsightsVisibility.shouldShow(totalSessions: 5, isSelecting: false, searchQuery: "", activeFilter: nil))
        #expect(!HistoryInsightsVisibility.shouldShow(totalSessions: 0, isSelecting: false, searchQuery: "", activeFilter: nil))
        #expect(!HistoryInsightsVisibility.shouldShow(totalSessions: 5, isSelecting: true, searchQuery: "", activeFilter: nil))
        #expect(!HistoryInsightsVisibility.shouldShow(totalSessions: 5, isSelecting: false, searchQuery: "meeting", activeFilter: nil))
        #expect(!HistoryInsightsVisibility.shouldShow(totalSessions: 5, isSelecting: false, searchQuery: " ", activeFilter: .transcribe))
        #expect(HistoryInsightsVisibility.shouldShow(totalSessions: 5, isSelecting: false, searchQuery: "   ", activeFilter: nil))
    }

    @MainActor
    private func waitUntil(_ condition: () -> Bool, timeout: Duration = .seconds(3)) async throws {
        let deadline = ContinuousClock.now + timeout
        while !condition() {
            if ContinuousClock.now >= deadline {
                Issue.record("Timed out waiting for condition")
                return
            }
            try await Task.sleep(for: .milliseconds(20))
        }
    }
}
