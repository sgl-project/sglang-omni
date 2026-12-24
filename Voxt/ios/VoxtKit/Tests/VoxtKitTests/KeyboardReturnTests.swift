import Foundation
import Testing
@testable import VoxtBridge
@testable import VoxtKeyboard
@testable import VoxtKit
@testable import VoxtUI

/// The keyboard and the app behind it, from the keyboard's appearance to its leaving.
@MainActor struct KeyboardReturnTests {
    typealias Keyboard = KeyboardModelTests.Setup

    /// The host and the keyboard on one channel, with takes kept on disk.
    private func recording(grace: Duration = .seconds(45), limit: Duration = .seconds(600)) async -> (Keyboard, DictationHostTests.Setup, TakeStore) {
        let channel = testChannel(), takes = TakeStore(directory: scratchDirectory())
        let h = DictationHostTests.Setup(channel: channel, takes: takes)
        h.host.beat = .milliseconds(10)
        h.host.maxRecordingDuration = limit
        await h.host.activate()
        let k = Keyboard(channel: channel)
        k.model.disappearGrace = grace
        k.model.appear()
        k.model.press()
        k.model.release()
        h.host.handleCommand()
        await waitUntil { h.session.state == .recording }
        return (k, h, takes)
    }

    @Test func aKeyboardThatDoesNotReturnCancelsItsRecordingAndKeepsTheAudio() async {
        let (k, h, takes) = await recording(grace: .milliseconds(60))
        defer { h.host.end() }
        k.model.disappear()
        #expect(h.session.state == .recording)
        await waitUntil(seconds: 3) { h.session.state == .idle }
        #expect(h.session.state == .idle && takes.takes().map(\.status) == [.cancelled])
    }

    @Test func aQuickReturnKeepsTheRecording() async throws {
        let (k, h, _) = await recording(grace: .milliseconds(60))
        defer { h.host.end() }
        k.model.disappear()
        k.model.appear()
        try await Task.sleep(for: .milliseconds(150))
        #expect(h.session.state == .recording && k.model.isRecording)
    }

    @Test func aRecordingNobodyStopsEndsAtTheLimitAndTheKeyboardSeesIt() async {
        let (k, h, takes) = await recording(limit: .milliseconds(60))
        defer { h.host.end() }
        await waitUntil(seconds: 3) { h.session.state == .idle }
        k.model.refresh()
        #expect(h.session.state == .idle && takes.takes().map(\.status) == [.cancelled])
        #expect(!k.model.isRecording && k.model.status == .ready)
    }

    /// Each appearance starts the idle time over.
    @Test func aKeyboardAppearanceKeepsTheSessionOn() async throws {
        let h = DictationHostTests.Setup()
        h.host.beat = .milliseconds(10)
        h.host.idleTimeout = .milliseconds(400)
        await h.host.activate()
        for _ in 0..<8 {
            try h.channel.keyboardAppeared()
            try await Task.sleep(for: .milliseconds(100))
        }
        #expect(h.host.active)
        await waitUntil(seconds: 3) { !h.host.active }
        #expect(!h.host.active)
    }

    @Test func anEnglishAnswerAfterEnglishTextGetsOneSpace() {
        for (before, answer, after) in [("Tests are failing.", "Can you look?", "Tests are failing. Can you look?"),
                                        ("Done ", "Next.", "Done Next."), ("测试没过。", "Can you look?", "测试没过。Can you look?"),
                                        ("Done", "好的。", "Done好的。"), ("", "Hi.", "Hi.")] {
            let k = Keyboard(state: KeyboardModelTests.alive(.ready))
            k.input.text = before
            k.input.caret = before.count
            k.model.appear()
            k.publish(KeyboardModelTests.alive(.done, resultID: 1, result: answer))
            #expect(k.input.text == after)
        }
    }

    private func late(by seconds: TimeInterval, _ phase: DictationState.Phase = .ready) -> Keyboard {
        let k = Keyboard(state: DictationState(phase: phase, aliveUntil: Date().addingTimeInterval(-seconds)))
        k.model.appear()
        return k
    }

    /// An app whose heartbeat is late may only be busy: the press waits for it instead of opening Voxt.
    @Test func aPressOnALateAppTriesItFirst() {
        let k = late(by: 5)
        k.model.press()
        k.model.release()
        #expect(k.opened.urls.isEmpty && k.channel!.command()?.action == .start && k.model.isConnectingMic)
        #expect(k.channel!.command()?.deadline != nil, "an app that wakes after the keyboard gave up must not record")
        k.model.refresh()
        #expect(k.model.isRecording && k.model.isConnectingMic, "still waiting")
        k.handled(.recording)
        #expect(k.model.isRecording && !k.model.isConnectingMic)
        k.model.finish()
        #expect(k.channel!.command()?.action == .stop)
    }

    @Test func aPressOnAnAppThatIsOffOrLongGoneOpensVoxtAtOnce() {
        for k in [late(by: 31), late(by: 5, .off)] {
            k.model.press()
            #expect(k.opened.urls == [DictationChannel.startURL] && k.channel!.command() == nil)
        }
    }

    /// Nobody takes the press: it is cancelled, and the next one opens Voxt.
    @Test(arguments: [true, false]) func aPressNobodyTakesIsGivenUp(late isLate: Bool) {
        let k = isLate ? late(by: 5) : Keyboard(state: KeyboardModelTests.alive(.ready))
        k.model.startTimeout = 0
        k.model.press()
        #expect(k.model.isRecording)
        k.model.refresh()
        #expect(!k.model.isRecording && k.model.status == .off && k.channel!.command()?.action == .cancel)
        k.model.press()
        #expect(k.opened.urls == [DictationChannel.startURL])
        k.handled(.ready)
        #expect(k.model.status == .ready, "the app is back")
    }

    @Test func leavingOrFinishingBeforeALateAppRecordsGivesThePressUp() {
        for leave in [true, false] {
            let k = late(by: 5)
            k.model.press()
            k.model.release()
            if leave { k.model.disappear() } else { k.model.finish() }
            #expect(!k.model.isRecording && !k.model.isConnectingMic && k.channel!.command()?.action == .cancel)
        }
    }

    /// The app wakes after the keyboard gave the press up: nothing records.
    @Test func anExpiredStartDoesNotRecord() async throws {
        let h = DictationHostTests.Setup()
        await h.host.activate()
        defer { h.host.end() }
        try h.channel.send(DictationCommand(id: 1, action: .start, deadline: Date().addingTimeInterval(-1)))
        h.host.handleCommand()
        try await Task.sleep(for: .milliseconds(50))
        #expect(h.harness.recorder.started == 0 && h.state.phase == .ready && h.state.command == 1)
        try h.channel.send(DictationCommand(id: 2, action: .start, deadline: Date().addingTimeInterval(5)))
        h.host.handleCommand()
        await waitUntil { h.session.state == .recording }
        #expect(h.session.state == .recording)
    }
}

/// In LocalEnginesTests' serialized suite: the loader and the readiness are global.
extension LocalEnginesTests {
    /// The app with the local engine chosen and the keyboard's session on; `load` runs for each load asked for.
    @MainActor private func withKeyboard(_ load: @escaping @Sendable () -> Void, _ body: (AppModel, () -> Void) async throws -> Void) async throws {
        let before = LocalEngines.readiness, factory = LocalEngines.factory, prepare = LocalEngines.prepare, dir = scratchDirectory(), channel = testChannel()
        LocalEngines.factory = { _ in load(); return LocalEngines.Loaded(speech: NamedSpeech(name: "local"), cleanup: nil) }
        LocalEngines.prepare = nil
        defer {
            LocalEngines.factory = factory; LocalEngines.prepare = prepare; LocalEngines.readinessChanged = nil
            LocalEngines.update { $0 = before }; try? FileManager.default.removeItem(at: dir)
        }
        let app = AppModel(core: FakeCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir, channel: channel, microphoneAllowed: { true })
        app.settings.speech = settings(.local).speech
        let host = try #require(app.dictation)
        await host.activate()
        defer { host.end() }
        try await require { !LocalEngines.loading }
        let keyboard = KeyboardModel(channel: channel, input: FakeInput(), openApp: { _ in })
        try await body(app) { keyboard.disappear(); keyboard.appear(); host.handleCommand() }
    }

    @Test @MainActor func theKeyboardAppearingLoadsTheModelsBack() async throws {
        let loads = Counter()
        try await withKeyboard({ loads.add() }) { app, appear in
            LocalEngines.update { $0.asr = .ready }
            LocalEngines.update { $0.asr = .released(.memory) }
            let start = loads.value
            appear()
            try await Task.sleep(for: .milliseconds(50))
            #expect(loads.value == start, "let go for low memory just now: the press loads it")
            LocalEngines.update { $0.asr = .released(.idle) }
            appear()
            try await require { loads.value == start + 1 }
            #expect(app.session.state == .idle && app.dictation?.isBusy == false, "nothing records")
        }
    }

    @Test @MainActor func theKeyboardAppearingInsideThe4BBackoffLoadsItWhenThatEnds() async throws {
        let loads = Counter()
        try await withKeyboard({ loads.add() }) { _, appear in
            LocalEngines.update { $0.asr = .ready; $0.cleanup = .released(.memory); $0.cleanupRetryAt = Date() + 0.3 }
            let start = loads.value
            appear()
            try await require { loads.value == start + 1 }
            try await require { loads.value == start + 2 }
            try await Task.sleep(for: .milliseconds(400))
            #expect(loads.value == start + 2, "asked again once")
        }
    }
}
