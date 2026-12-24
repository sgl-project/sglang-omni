import Combine
import Foundation
import KotoLiveActivityKit
import KotoSessionKit
import Testing
import VoxtBridge
@testable import VoxtKit
@testable import VoxtUI

@MainActor
private final class FakeLiveActivityDriver: VoxtLiveActivityDriving {
    var startOrUpdateEvents: [(sessionId: String, title: String, state: KotoLiveState)] = []
    var endCount = 0
    var cleanupOrphansCount = 0
    var isLiveActivityActive = false
    let areLiveActivitiesEnabled = true

    func startOrUpdate(sessionId: String, title: String, state: KotoLiveState) {
        startOrUpdateEvents.append((sessionId, title, state))
        isLiveActivityActive = true
    }

    func end() {
        isLiveActivityActive = false
        endCount += 1
    }

    func cleanupOrphans() {
        isLiveActivityActive = false
        cleanupOrphansCount += 1
    }
}

@MainActor
@Suite("WANG-316 KotoLiveActivityKit Integration")
struct LiveActivityIntegrationTests {
    @Test func liveActivityChannelCommandsRoundTripAndConsumeOnce() {
        let dir = scratchDirectory()
        let ch = DictationChannel(directory: dir, name: "test.la.cmd.\(UUID().uuidString)")

        #expect(ch.consumeLiveActivityCommand() == nil)
        ch.sendLiveActivity(.stop)
        let first = ch.consumeLiveActivityCommand()
        #expect(first?.action == .stop)
        #expect(ch.consumeLiveActivityCommand() == nil)

        ch.sendLiveActivity(.cancel)
        let second = ch.consumeLiveActivityCommand()
        #expect(second?.action == .cancel)
        #expect((second?.id ?? 0) > (first?.id ?? 0))
    }

    @Test func mapperProducesActiveFinishingAndNilForSessionStates() {
        let started = Date(timeIntervalSince1970: 1_700_000_000)

        let active = VoxtLiveActivityMapper.liveState(
            for: .recording,
            feature: .transcribe,
            startedAt: started,
            liveTranscript: "Testing live activity caption tail",
            inputDevice: "AirPods Pro"
        )
        #expect(active?.state == "active")
        #expect(active?.stage == "transcribe")
        #expect(active?.startedAt == started)
        #expect(active?.primaryLine == "Testing live activity caption tail")
        #expect(active?.secondaryLine == "AirPods Pro")

        let finishing = VoxtLiveActivityMapper.liveState(
            for: .recognizing,
            feature: .translate,
            startedAt: started,
            liveTranscript: "Testing",
            inputDevice: "AirPods Pro"
        )
        #expect(finishing?.state == "finishing")
        #expect(finishing?.stage == "translate")
        #expect(finishing?.startedAt == nil)

        #expect(VoxtLiveActivityMapper.liveState(for: .idle, feature: .transcribe, startedAt: nil, liveTranscript: "", inputDevice: nil) == nil)
        #expect(VoxtLiveActivityMapper.liveState(for: .done, feature: .transcribe, startedAt: nil, liveTranscript: "", inputDevice: nil) == nil)
        #expect(VoxtLiveActivityMapper.liveState(for: .failed(.microphoneDenied), feature: .transcribe, startedAt: nil, liveTranscript: "", inputDevice: nil) == nil)
    }

    @Test func coordinatorDrivesLifecycleAndHandlesInteractiveStopAndCancel() {
        let dir = scratchDirectory()
        let ch = DictationChannel(directory: dir, name: "test.la.coord.\(UUID().uuidString)")
        let driver = FakeLiveActivityDriver()
        var stopCount = 0
        var cancelCount = 0

        let coord = VoxtLiveActivityCoordinator(
            channel: ch,
            driver: driver,
            onStop: { stopCount += 1 },
            onCancel: { cancelCount += 1 }
        )

        let t0 = Date(timeIntervalSince1970: 1_700_000_100)
        coord.sync(state: .recording, feature: .transcribe, startedAt: t0, liveTranscript: "Hello", inputDevice: "iPhone Microphone")
        #expect(driver.startOrUpdateEvents.count == 1)
        #expect(driver.startOrUpdateEvents.last?.state.state == "active")
        #expect(driver.startOrUpdateEvents.last?.state.startedAt == t0)

        coord.sync(state: .composing, feature: .transcribe, startedAt: t0, liveTranscript: "Hello world", inputDevice: "iPhone Microphone")
        #expect(driver.startOrUpdateEvents.count == 2)
        #expect(driver.startOrUpdateEvents.last?.state.state == "finishing")

        coord.sync(state: .done, feature: .transcribe, startedAt: nil, liveTranscript: "", inputDevice: nil)
        #expect(driver.endCount == 1)

        // Interactive Stop & Cancel from Widget Extension AppIntent
        ch.sendLiveActivity(.stop)
        coord.processPendingCommand()
        #expect(stopCount == 1)
        #expect(cancelCount == 0)

        ch.sendLiveActivity(.cancel)
        coord.processPendingCommand()
        #expect(cancelCount == 1)
    }

    @Test func liveActivityDeepLinkRoutesDirectlyToVoiceRecordingTab() {
        #expect(DictationChannel.isRecording(DictationChannel.recordingURL) == true)
        #expect(DictationChannel.isRecording(DictationChannel.historyURL) == false)
        #expect(DictationChannel.isRecording(DictationChannel.startURL) == false)
        #expect(DictationChannel.isRecording(DictationChannel.appURL) == false)
        #expect(RootView.targetTab(for: DictationChannel.recordingURL) == 0)
        #expect(RootView.targetTab(for: DictationChannel.historyURL) == 1)
    }

    @Test func dualModeStreamingVsBatchAmbientAndTogglePauseIntent() {
        let dir = scratchDirectory()
        let ch = DictationChannel(directory: dir, name: "test.la.dual.\(UUID().uuidString)")
        let driver = FakeLiveActivityDriver()
        var pauseToggleCount = 0

        let coord = VoxtLiveActivityCoordinator(
            channel: ch,
            driver: driver,
            onStop: {},
            onCancel: {},
            onTogglePause: { pauseToggleCount += 1 }
        )
        coord.cleanupOrphansOnLaunch()
        #expect(driver.cleanupOrphansCount == 1)

        let started = Date(timeIntervalSince1970: 1_700_000_200)
        // Batch-only engine: ambient mode with engine + mic pill
        let ambient = VoxtLiveActivityMapper.liveState(
            for: .recording,
            feature: .transcribe,
            startedAt: started,
            liveTranscript: "",
            inputDevice: "AirPods Pro",
            engineLabel: "MOSS"
        )
        #expect(ambient?.controlMode == "ambient")
        #expect(ambient?.primaryLine == "")
        #expect(ambient?.secondaryLine == "MOSS AirPods Pro")
        #expect(ambient?.elapsedSeconds == 0)

        // Streaming multi-speaker mode: prefers finalized segment over volatile tail
        let seg1 = KotoSpeakerSegment(id: "1", speaker: "s1", startMs: 0, endMs: 2000, text: "First finalized turn.", isFinal: true)
        let seg2 = KotoSpeakerSegment(id: "2", speaker: "s2", startMs: 2100, endMs: 3500, text: "Second volatile...", isFinal: false)
        let streaming = VoxtLiveActivityMapper.liveState(
            for: .recording,
            feature: .transcribe,
            startedAt: started,
            liveTranscript: "fallback",
            inputDevice: "AirPods Pro",
            segments: [seg1, seg2]
        )
        #expect(streaming?.controlMode == "live")
        #expect(streaming?.primaryLine == "First finalized turn.")
        #expect(streaming?.secondaryLine == "S2 2p")

        // Interrupted pause preserves elapsed seconds & state="interrupted"
        let interrupted = VoxtLiveActivityMapper.liveState(
            for: .paused,
            feature: .transcribe,
            startedAt: started,
            liveTranscript: "",
            inputDevice: "iPhone",
            elapsedSeconds: 95,
            pausedByInterruption: true
        )
        #expect(interrupted?.state == "interrupted")
        #expect(interrupted?.elapsedSeconds == 95)
        #expect(interrupted?.startedAt == nil)

        // Finishing progress milestones
        let rec = VoxtLiveActivityMapper.liveState(for: .recognizing, feature: .transcribe, startedAt: started, liveTranscript: "", inputDevice: nil, elapsedSeconds: 95)
        let comp = VoxtLiveActivityMapper.liveState(for: .composing, feature: .transcribe, startedAt: started, liveTranscript: "", inputDevice: nil, elapsedSeconds: 95)
        #expect(rec?.progress == 0.40)
        #expect(comp?.progress == 0.80)

        ch.sendLiveActivity(.togglePause)
        coord.processPendingCommand()
        #expect(pauseToggleCount == 1)
    }

    @Test func boundCoordinatorTracksIncomingStateTransitionsAndEndsOnCancelAndDone() async throws {
        let dir = scratchDirectory()
        let ch = DictationChannel(directory: dir, name: "test.la.bind.\(UUID().uuidString)")
        let driver = FakeLiveActivityDriver()
        let coord = VoxtLiveActivityCoordinator(channel: ch, driver: driver, onStop: {}, onCancel: {})

        let recorder = FakeRecorder()
        let core = FakeCore()
        core.answer = ProcessResult(text: "done text", latencyMillis: 1)
        let speech = FakeSpeech("raw speech")
        var env = SessionEnvironment(
            core: core,
            recorder: recorder,
            keys: MemoryKeyStore([KeyAccount.languageModel("openai"): "sk-test"]),
            history: HistoryStore(directory: dir),
            speech: { _, _ in speech },
            microphoneAllowed: { true }
        )
        env.enableLiveStreaming = false
        let session = VoiceSession(environment: env, settings: { AppSettings() })
        var cancellables: Set<AnyCancellable> = []
        coord.bind(to: session, cancellables: &cancellables)

        await session.start()
        #expect(session.state == .recording)
        #expect(driver.isLiveActivityActive)
        #expect(driver.startOrUpdateEvents.last?.state.state == "active")

        // Pausing must push "paused" (not stale "active" from @Published willSet!)
        session.pause()
        #expect(session.state == .paused)
        #expect(driver.startOrUpdateEvents.last?.state.state == "paused")

        // Resuming must push "active" again
        await session.resume()
        #expect(session.state == .recording)
        #expect(driver.startOrUpdateEvents.last?.state.state == "active")

        // Cancelling must END the Live Activity (not re-push stale "active"!)
        let eventsBeforeCancel = driver.startOrUpdateEvents.count
        session.cancel()
        #expect(session.state == .idle)
        #expect(driver.endCount >= 1)
        #expect(!driver.isLiveActivityActive)
        #expect(driver.startOrUpdateEvents.count == eventsBeforeCancel)
    }

    @Test func syncAndForegroundReconcileEndOrphanedActivityWhenSessionIsIdle() {
        let dir = scratchDirectory()
        let ch = DictationChannel(directory: dir, name: "test.la.orphan.\(UUID().uuidString)")
        let driver = FakeLiveActivityDriver()
        let coord = VoxtLiveActivityCoordinator(channel: ch, driver: driver, onStop: {}, onCancel: {})

        // Simulate an active OS Live Activity while coordinator's local cache is false.
        driver.isLiveActivityActive = true
        coord.sync(state: .idle, feature: .transcribe, startedAt: nil, liveTranscript: "", inputDevice: nil)
        #expect(driver.endCount == 1)
        #expect(!driver.isLiveActivityActive)

        // AppModel foreground return must reconcile against idle session and end any lingering Live Activity.
        let suite = "voxt.la.reconcile.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer { defaults.removePersistentDomain(forName: suite) }
        let driver2 = FakeLiveActivityDriver()
        let model = AppModel(
            core: FakeCore(),
            keys: MemoryKeyStore([:]),
            recorder: FakeRecorder(),
            directory: dir,
            defaults: defaults,
            liveActivityDriver: driver2,
            microphoneAllowed: { true }
        )
        #expect(driver2.cleanupOrphansCount == 0)
        driver2.isLiveActivityActive = true
        model.noteScenePhaseActive()
        #expect(driver2.cleanupOrphansCount == 1)
        #expect(!driver2.isLiveActivityActive)

        // Subsequent foreground returns reconcile lingering activities via end().
        driver2.isLiveActivityActive = true
        model.noteScenePhaseActive()
        #expect(driver2.endCount >= 1)
        #expect(!driver2.isLiveActivityActive)
    }

    @Test func liveActivityWidgetPrioritizesFinishingOverStreamingAndEliminatesHardcodedLocaleTernaries() throws {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let widgetSrc = try String(
            contentsOf: root.appendingPathComponent("App/LiveActivity/VoxtLiveActivityWidget.swift"),
            encoding: .utf8
        )
        #expect(!widgetSrc.contains("isChineseLocale"))
        #expect(!widgetSrc.contains("hasPrefix(\"zh\")"))
        #expect(!widgetSrc.contains("Paused by call"))
        #expect(widgetSrc.contains("Paused by interruption, tap Resume"))
        #expect(widgetSrc.contains("AppLocalization.string"))

        // Both Dynamic Island .center and Lock Screen banner must check `if isFinishing`
        // before streaming caption branches so finishing progress is never shadowed.
        let diCenter = try #require(widgetSrc.range(of: "DynamicIslandExpandedRegion(.center)"))
        let diTail = widgetSrc[diCenter.upperBound...]
        let diFinishIdx = try #require(diTail.range(of: "if isFinishing")?.lowerBound)
        let diStreamIdx = try #require(diTail.range(of: "context.state.controlMode == \"live\"")?.lowerBound)
        #expect(diFinishIdx < diStreamIdx)

        let lockBody = try #require(widgetSrc.range(of: "private struct VoxtLockScreenBanner"))
        let lockTail = widgetSrc[lockBody.upperBound...]
        let lockFinishIdx = try #require(lockTail.range(of: "if isFinishing {\n                finishingProgressBar")?.lowerBound)
        let lockStreamIdx = try #require(lockTail.range(of: "else if isStreamingLive")?.lowerBound)
        #expect(lockFinishIdx < lockStreamIdx)
    }

    @Test func stopPreservesElapsedRecordedSecondsAcrossFinishingAndResetsOnDone() async throws {
        final class GatedCore: CoreService, @unchecked Sendable {
            private let lock = NSLock()
            private var cont: CheckedContinuation<Void, Never>?
            private var released = false

            func release() {
                let c: CheckedContinuation<Void, Never>? = lock.withLock {
                    released = true
                    let cur = cont
                    cont = nil
                    return cur
                }
                c?.resume()
            }

            func process(_ request: ProcessRequest) async throws -> ProcessResult {
                await withCheckedContinuation { (c: CheckedContinuation<Void, Never>) in
                    let already: Bool = lock.withLock {
                        if released { return true }
                        cont = c
                        return false
                    }
                    if already { c.resume() }
                }
                return ProcessResult(text: "done text", latencyMillis: 1)
            }

            func transcribe(_ request: SpeechRequest) async throws -> SpeechResult { SpeechResult(text: "ok", latencyMillis: 1) }
            func testProvider(_ provider: CoreProvider) async throws -> TestResult { TestResult(latencyMillis: 1) }
            func testSpeech(_ provider: SpeechProvider) async throws -> TestResult { TestResult(latencyMillis: 1) }
            func presets() async throws -> [Preset] { [] }
            func speechPresets() async throws -> [SpeechPreset] { [] }
            func languages() async throws -> [Language] { [] }
        }

        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let ch = DictationChannel(directory: dir, name: "test.la.elapsed.\(UUID().uuidString)")
        let driver = FakeLiveActivityDriver()
        let coord = VoxtLiveActivityCoordinator(channel: ch, driver: driver, onStop: {}, onCancel: {})

        let recorder = FakeRecorder()
        recorder.seconds = 3.0
        let core = GatedCore()
        let speech = FakeSpeech("finished text")
        var env = SessionEnvironment(
            core: core,
            recorder: recorder,
            keys: MemoryKeyStore([KeyAccount.languageModel("openai"): "sk-test"]),
            history: HistoryStore(directory: dir),
            speech: { _, _ in speech },
            microphoneAllowed: { true }
        )
        env.enableLiveStreaming = false
        let takes = TakeStore(directory: dir.appendingPathComponent("Takes"))
        env.takes = takes
        let session = VoiceSession(environment: env, settings: { AppSettings() })
        var cancellables: Set<AnyCancellable> = []
        coord.bind(to: session, cancellables: &cancellables)

        await session.start()
        let takeID = try #require(session.activeTakeID)
        #expect(session.state == .recording)

        session.stop()
        #expect(session.state == .recognizing)
        #expect(session.activeTakeID == takeID, "activeTakeID must stay non-nil during .recognizing")
        #expect(abs(session.elapsedRecordedSeconds - 3.0) < 0.05, "stop() must preserve elapsedRecordedSeconds across .recognizing")

        for _ in 0..<200 where session.state != .composing {
            try await Task.sleep(for: .milliseconds(10))
        }
        #expect(session.state == .composing)
        #expect(session.activeTakeID == takeID, "activeTakeID must stay non-nil during .composing")
        #expect(abs(session.elapsedRecordedSeconds - 3.0) < 0.05, "elapsedRecordedSeconds must stay preserved in .composing")
        #expect(driver.startOrUpdateEvents.last?.state.state == "finishing")
        #expect(driver.startOrUpdateEvents.last?.state.elapsedSeconds == 3)

        core.release()
        for _ in 0..<200 where session.state != .done {
            try await Task.sleep(for: .milliseconds(10))
        }
        #expect(session.state == .done)
        #expect(session.activeTakeID == nil)
        #expect(session.elapsedRecordedSeconds == 0)
    }
}
