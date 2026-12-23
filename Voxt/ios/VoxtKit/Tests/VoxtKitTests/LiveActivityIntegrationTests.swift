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
    private(set) var isLiveActivityActive = false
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
}
