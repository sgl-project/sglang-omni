import Foundation
import KotoLiveActivityKit
import Testing
import VoxtBridge
@testable import VoxtKit
@testable import VoxtUI

@MainActor
private final class FakeLiveActivityDriver: VoxtLiveActivityDriving {
    var startOrUpdateEvents: [(sessionId: String, title: String, state: KotoLiveState)] = []
    var endCount = 0

    func startOrUpdate(sessionId: String, title: String, state: KotoLiveState) {
        startOrUpdateEvents.append((sessionId, title, state))
    }

    func end() {
        endCount += 1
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
}
