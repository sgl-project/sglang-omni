import Combine
import Foundation
import Testing
@testable import VoxtBridge
@testable import VoxtKeyboard
@testable import VoxtKit

@Suite(.timeLimit(.minutes(1))) struct DictationChannelTests {
    @Test func anOlderStateHasNoSavedTake() throws {
        let old = #"{"phase":"failed","feature":"translate","level":0,"result":"","resultID":2,"message":"offline","command":7,"aliveUntil":0}"#
        let state = try JSONDecoder().decode(DictationState.self, from: Data(old.utf8))
        #expect(state.take == nil && state.phase == .failed && state.message == "offline")
    }

    @Test func theStartLink() throws {
        #expect(DictationChannel.startURL.absoluteString == "voxt://dictation")
        #expect(DictationChannel.isStart(DictationChannel.startURL))
        #expect(DictationChannel.isStart(URL(string: "voxt://dictation?from=keyboard")!))
        #expect(!DictationChannel.isStart(URL(string: "voxt://settings")!))
        #expect(!DictationChannel.isStart(URL(string: "https://dictation")!))
    }

    @Test func commandsAndStatesGoThroughFiles() throws {
        let channel = testChannel()
        #expect(channel.command() == nil && channel.state() == nil)
        try channel.send(DictationCommand(id: 3, action: .stop, feature: .translate))
        #expect(channel.command() == DictationCommand(id: 3, action: .stop, feature: .translate))
        let state = DictationState(phase: .done, feature: .translate, result: "hi", resultID: 2, message: "m", command: 3,
                                   aliveUntil: Date(timeIntervalSince1970: 100))
        try channel.publish(state)
        #expect(channel.state() == state)
        // The other side reads the same directory.
        let other = DictationChannel(directory: channel.directory, name: channel.name)
        #expect(other.state() == state && other.command()?.id == 3)
        #expect(channel.acknowledgedResultID() == 0)
        try other.acknowledge(2)
        #expect(channel.acknowledgedResultID() == 2)
    }

    @Test func aBrokenFileReadsAsNone() throws {
        let channel = testChannel()
        try channel.publish(DictationState(phase: .ready))
        try Data("{".utf8).write(to: channel.directory.appendingPathComponent("state.json"))
        #expect(channel.state() == nil)
    }

    @Test func aStateIsAliveUntilItsHeartbeatRunsOut() {
        let now = Date()
        #expect(DictationState(phase: .ready, aliveUntil: now.addingTimeInterval(1)).isAlive(at: now))
        #expect(!DictationState(phase: .ready, aliveUntil: now.addingTimeInterval(-1)).isAlive(at: now))
        #expect(!DictationState(phase: .off, aliveUntil: now.addingTimeInterval(1)).isAlive(at: now))
    }

    @Test func noGroupNoChannel() {
        #expect(DictationChannel.shared(group: nil) == nil)
        #expect(DictationChannel.appGroup == nil) // the test runner names none
        let channel = testChannel()
        #expect(channel.notificationName(.command) != channel.notificationName(.state))
        #expect(channel.notificationName(.state).hasPrefix(channel.name))
    }

    @MainActor @Test func theOtherSideHearsAPost() async throws {
        let channel = testChannel()
        final class Count: @unchecked Sendable { var value = 0 }
        let count = Count()
        let observation = channel.observe(.state) { count.value += 1 }
        try channel.publish(DictationState(phase: .ready))
        await eventually { count.value > 0 }
        #expect(count.value == 1)
        withExtendedLifetime(observation) {}
    }
}

@MainActor
@Suite(.timeLimit(.minutes(1))) struct DictationHostTests {
    @MainActor
    struct Setup {
        let harness: Harness
        let session: VoiceSession
        let channel: DictationChannel
        let host: DictationHost

        init(speech: String = "hello there", allowed: Bool = true, channel: DictationChannel = testChannel(), takes: TakeStore? = nil) {
            var harness = Harness(speech: speech, takes: takes)
            harness.allowed = allowed
            self.harness = harness
            session = harness.session(.transcribe)
            self.channel = channel
            host = DictationHost(channel: channel, session: session, microphone: harness.recorder,
                                 microphoneAllowed: { allowed }, describe: { "problem: \($0)" })
            host.beatLife = 30
        }

        func command(_ id: Int, _ action: DictationCommand.Action, _ feature: DictationFeature? = nil) throws {
            try channel.send(DictationCommand(id: id, action: action, feature: feature, request: action == .start ? "r\(id)" : nil))
            host.handleCommand()
        }

        /// A press, then the tap that finishes for feature, once the app recorded.
        func dictate(_ start: Int, _ feature: DictationFeature) async throws {
            try command(start, .start)
            await waitUntil(seconds: 10) { session.state == .recording }
            try command(start + 1, .stop, feature)
            await session.settled()
        }

        var state: DictationState { channel.state()! }
    }

    @Test func recoveryKeepsTheTranslationChosenAtStop() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let s = Setup(takes: TakeStore(directory: dir))
        s.harness.core.hang = true
        await s.host.activate()
        defer { s.host.end() }
        try s.command(1, .start)
        await waitUntil(seconds: 10) { s.session.state == .recording }
        try s.command(2, .stop, .translate)
        await waitUntil { !s.harness.core.requests.isEmpty }
        let reopened = TakeStore(directory: dir)
        reopened.recover()
        let take = try #require(reopened.takes().first)
        #expect(take.status == .interrupted && take.feature == .translate)
    }

    @Test func discardingAnotherTakeLeavesThePublishedTakeAlone() async throws {
        let store = TakeStore(directory: scratchDirectory())
        let s = Setup(takes: store)
        await s.host.activate()
        defer { s.host.end() }
        try s.command(1, .start)
        await waitUntil(seconds: 10) { s.session.state == .recording }
        try s.command(2, .cancel)
        let kept = try #require(s.state.take)
        let other = try store.begin(feature: .transcribe, source: "")
        try s.channel.send(DictationCommand(id: 3, action: .discard, take: other.id))
        s.host.handleCommand()
        #expect(s.state.take == kept && s.session.kept == kept)
    }

    @Test func failedAudioDeletionKeepsThePublishedTake() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = TakeStore(directory: dir)
        let s = Setup(takes: store)
        await s.host.activate()
        defer { s.host.end() }
        try s.command(1, .start)
        await waitUntil(seconds: 10) { s.session.state == .recording }
        try s.command(2, .cancel)
        let id = try #require(s.state.take)
        store.removeItem = { file in
            if file.pathExtension == "pcm" { throw CocoaError(.fileWriteNoPermission) }
            try FileManager.default.removeItem(at: file)
        }
        #expect(!store.delete(id))
        try s.channel.send(DictationCommand(id: 3, action: .discard, take: id))
        s.host.handleCommand()
        #expect(s.state.take == id && s.session.kept == id)
        #expect(store.takes().map(\.id) == [id])
    }

    @Test func aRetryUsesTheTranslationChosenAtStopAndTypesItsAnswer() async throws {
        let takes = TakeStore(directory: scratchDirectory())
        let s = Setup(takes: takes)
        await s.host.activate()
        defer { s.host.end() }
        let input = FakeInput()
        let keyboard = testKeyboard(channel: s.channel, input: input, openApp: { _ in })
        s.harness.core.error = CoreError(code: CoreError.untranslated, message: "unchanged")
        try await s.dictate(1, .translate)
        let take = try #require(takes.takes().first)
        #expect(take.feature == .translate && take.problem == .notTranslated && take.status == .failed)
        #expect(s.state.phase == .failed && s.state.take == take.id)
        keyboard.refresh()
        #expect(keyboard.saved == take.id)
        s.harness.core.error = nil
        let previous = s.state.resultID
        keyboard.retry()
        #expect(s.channel.command()?.unnamed == DictationCommand(id: 3, action: .retry, take: take.id))
        #expect(keyboard.saved == nil && keyboard.status == .processing(translating: false))
        s.host.handleCommand()
        await waitUntil { s.state.phase == .done }
        #expect(s.harness.core.requests.map(\.task) == ["translate", "translate"] && s.harness.recorder.started == 1)
        #expect(s.state.resultID == previous + 1 && s.state.result == "done" && s.state.take == nil)
        keyboard.refresh()
        #expect(input.typed == ["done"] && takes.takes().isEmpty)
    }

    /// A retry, then the user switches to another app: the keyboard there is rebuilt and finds the retried request on
    /// disk. Its answer belongs to the field the retry was tapped in, so the other app's field only gets it offered.
    @Test func aRetriedAnswerIsNotTypedIntoAnotherAppsField() async throws {
        let s = Setup(takes: TakeStore(directory: scratchDirectory()))
        await s.host.activate()
        defer { s.host.end() }
        let keyboard = testKeyboard(channel: s.channel, input: FakeInput(), openApp: { _ in })
        s.harness.core.error = CoreError(code: CoreError.untranslated, message: "unchanged")
        try await s.dictate(1, .translate)
        keyboard.refresh()
        s.harness.core.error = nil
        keyboard.retry()
        let other = FakeInput()
        let rebuilt = testKeyboard(channel: s.channel, input: other, openApp: { _ in })
        s.host.handleCommand()
        await waitUntil { s.state.phase == .done }
        rebuilt.refresh()
        #expect(other.typed == [] && rebuilt.recoveryText == "done")
    }

    @Test func cancelSendsItsCurrentChoiceAndTheKeptTranslationCanBeDiscarded() async throws {
        let takes = TakeStore(directory: scratchDirectory())
        let s = Setup(takes: takes)
        await s.host.activate()
        defer { s.host.end() }
        let keyboard = testKeyboard(channel: s.channel, input: FakeInput(), openApp: { _ in })
        keyboard.press()
        s.host.handleCommand()
        await waitUntil(seconds: 10) { s.session.state == .recording }
        keyboard.refresh()
        keyboard.choice = .translate
        keyboard.release()
        keyboard.cancel()
        #expect(s.channel.command()?.unnamed == DictationCommand(id: 2, action: .cancel, feature: .translate))
        s.host.handleCommand()
        let take = try #require(takes.takes().first)
        #expect(take.feature == .translate && take.status == .cancelled)
        #expect(s.state.phase == .ready && s.state.take == take.id)
        keyboard.refresh()
        #expect(keyboard.saved == take.id)
        let other = testKeyboard(channel: s.channel, input: FakeInput(), openApp: { _ in })
        #expect(other.saved == nil, "only the keyboard that cancelled shows the notice")
        keyboard.keptNotice = 0
        keyboard.refresh()
        #expect(keyboard.saved == nil)
        keyboard.keptNotice = 4
        keyboard.refresh()
        keyboard.discardSaved()
        #expect(s.channel.command()?.unnamed == DictationCommand(id: 3, action: .discard, take: take.id))
        s.host.handleCommand()
        #expect(takes.takes().isEmpty && s.state.take == nil && keyboard.saved == nil)
    }

    @Test func anUnwritableTakeShowsTheFailureWithoutOfferingRetry() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let file = dir.appendingPathComponent("file")
        try Data().write(to: file)
        let s = Setup(takes: TakeStore(directory: file.appendingPathComponent("Takes")))
        s.harness.speech.error = SpeechError.noSpeech
        await s.host.activate()
        defer { s.host.end() }
        try await s.dictate(1, .transcribe)
        let keyboard = testKeyboard(channel: s.channel, input: FakeInput(), openApp: { _ in })
        #expect(s.session.state == .failed(.noSpeech) && s.session.kept == nil && s.state.take == nil)
        #expect(keyboard.status == .failed("problem: noSpeech") && keyboard.saved == nil)
    }

    @Test func eachDictationRunsTheFeatureItsStopNames() async throws {
        let s = Setup()
        #expect(s.state.phase == .off)
        #expect(await s.host.open(URL(string: "voxt://dictation")!))
        #expect(s.host.active && s.harness.recorder.isHeld && s.session.state == .idle)
        #expect(s.state.phase == .ready && s.state.isAlive(at: Date()))

        try s.command(1, .start)
        await waitUntil(seconds: 10) { s.session.state == .recording }
        #expect(s.state.phase == .recording)
        try s.command(2, .stop, .translate)
        await s.session.settled()
        #expect(s.state.phase == .done && s.state.result == "done" && s.state.resultID == 1 && s.state.command == 2)
        #expect(s.state.feature == .translate && s.harness.core.requests.last?.task == "translate")

        try await s.dictate(3, .transcribe)
        #expect(s.state.resultID == 2 && s.harness.core.requests.last?.task == "transcribe")
        s.host.handleCommand() // the same command again is not run again
        #expect(s.harness.core.requests.count == 2)

        s.host.end()
        #expect(!s.host.active && s.harness.recorder.releases == 1 && s.state.phase == .off && !s.state.isAlive(at: Date()))
        try s.command(5, .start) // off: ignored
        await waitUntil { s.session.isBusy }
        #expect(!s.session.isBusy && s.state.command == 5)
    }

    @Test func aStopBeforeTheRecordingRunsStopsItOnceItDoes() async throws {
        let s = Setup()
        s.harness.recorder.holds = true // the microphone takes a while
        await s.host.activate()
        try s.command(1, .start)
        await waitUntil { s.harness.recorder.isHolding }
        try s.command(2, .stop, .translate)
        #expect(s.session.state == .starting)
        s.harness.recorder.finishStart()
        await waitUntil { s.state.phase == .done }
        #expect(s.state.phase == .done && s.harness.core.requests.last?.task == "translate")
    }

    @Test func aFailureIsTheAppsMessage() async throws {
        let s = Setup()
        s.harness.speech.error = SpeechError.noSpeech
        await s.host.activate()
        try await s.dictate(1, .transcribe)
        #expect(s.state.phase == .failed && s.state.message == "problem: noSpeech")
        try s.command(3, .start)
        await waitUntil(seconds: 10) { s.session.state == .recording }
        #expect(s.state.phase == .recording && s.state.message == "")
    }

    @Test func aWarningGoesWithTheAnswer() async throws {
        let s = Setup()
        s.harness.core.answer = ProcessResult(text: "hello there", degraded: true, warning: "no key", warningField: "key", latencyMillis: 1)
        await s.host.activate()
        try await s.dictate(1, .transcribe)
        #expect(s.state.phase == .done && s.state.result == "hello there" && s.state.message == "problem: missing(\"key\")")
    }

    @Test func cancelDropsTheAnswerInProgress() async throws {
        let s = Setup()
        s.harness.core.hang = true
        await s.host.activate()
        try s.command(1, .start)
        await waitUntil(seconds: 10) { s.session.state == .recording }
        try s.command(2, .stop)
        await waitUntil { s.session.state == .composing }
        #expect(s.state.phase == .processing)
        try s.command(3, .cancel)
        await waitUntil { s.state.phase == .ready }
        #expect(s.state.phase == .ready && s.state.resultID == 0 && s.session.state == .idle)
        try s.command(4, .stop) // nothing recording
        #expect(s.session.state == .idle)
    }

    @Test func aStartWhileBusyIsLeftAlone() async throws {
        let s = Setup()
        s.harness.core.hang = true
        await s.host.activate()
        try s.command(1, .start)
        await waitUntil(seconds: 10) { s.session.state == .recording }
        try s.command(2, .stop)
        await waitUntil { s.session.state == .composing }
        try s.command(3, .start)
        #expect(s.session.state == .composing && s.harness.recorder.started == 1 && s.state.command == 3)
    }

    @Test func turningItOffCancelsTheKeyboardsRecording() async throws {
        let s = Setup()
        await s.host.activate()
        try s.command(1, .start)
        await waitUntil(seconds: 10) { s.session.state == .recording }
        s.host.end()
        #expect(s.session.state == .idle && s.harness.recorder.cancelled == 1 && s.state.phase == .off)
        s.host.end() // already off
        #expect(s.harness.recorder.releases == 1)
    }

    @Test func noMicrophoneNoSession() async throws {
        let denied = Setup(allowed: false)
        await denied.host.activate()
        #expect(!denied.host.active && denied.state.phase == .off && denied.state.message == "problem: microphoneDenied")

        let broken = Setup()
        broken.harness.recorder.holdError = RecorderError.microphoneDenied
        await broken.host.activate()
        #expect(!broken.host.active && broken.state.message == "problem: microphoneDenied")
        // APP-04: a call holding the microphone says so, and the next activation after it ends works.
        broken.harness.recorder.holdError = NSError(domain: NSOSStatusErrorDomain, code: 561_017_449)
        await broken.host.activate()
        #expect(!broken.host.active && broken.state.message == "problem: microphoneInUse")
        broken.harness.recorder.holdError = nil
        await broken.host.activate()
        #expect(broken.host.active)
        #expect(await !broken.host.open(URL(string: "voxt://other")!))
    }

    @Test func aStartIsPublishedAsRecordingAtOnce() async throws {
        let s = Setup()
        await s.host.activate()
        try await s.dictate(1, .transcribe)
        #expect(s.state.phase == .done)
        try s.channel.send(DictationCommand(id: 3, action: .start))
        s.host.handleCommand()
        #expect(s.state.command == 3 && s.state.phase == .recording, "not the last answer's done beside the new id")
    }

    @Test func turningOffForgetsTheLastFailure() async throws {
        let s = Setup()
        s.harness.speech.error = SpeechError.noSpeech
        await s.host.activate()
        try await s.dictate(1, .transcribe)
        #expect(s.state.message != "")
        s.host.end()
        #expect(s.state.phase == .off && s.state.message == "")
    }

    /// AU2: a microphone that does not start, at turning on or lost later, leaves ready for the retry prompt (never the
    /// system's error) and stays on, so the keyboard's tap tries again there.
    @Test func aMicrophoneThatDoesNotStartShowsTheRetryPromptInsteadOfReady() async throws {
        let s = Setup()
        await s.host.activate()
        s.harness.recorder.loseMicrophone()
        await waitUntil { s.state.phase == .failed }
        #expect(s.host.active && s.state.phase == .failed && s.state.message == "problem: microphoneUnavailable")

        let broken = Setup()
        broken.harness.recorder.holdError = NSError(domain: "com.apple.coreaudio.avfaudio", code: -10868)
        await broken.host.activate()
        #expect(broken.host.active && broken.state.phase == .failed && broken.state.message == "problem: microphoneUnavailable")
        #expect(broken.state.isAlive(at: Date()))
    }

    @Test func aCallTakingTheReadyMicrophoneSaysSo() async throws {
        // APP-03: the held microphone lost to a call says so with the microphone-in-use message and stays on.
        let s = Setup()
        await s.host.activate()
        s.harness.recorder.loseMicrophone(NSError(domain: NSOSStatusErrorDomain, code: 561_017_449))
        await waitUntil { s.state.phase == .failed }
        #expect(s.host.active && s.state.message == "problem: microphoneInUse")
        // AU2: any other loss shows the retry prompt
        let t = Setup()
        await t.host.activate()
        t.harness.recorder.loseMicrophone(RecorderError.noInput)
        await waitUntil { t.state.phase == .failed }
        #expect(t.host.active && t.state.message == "problem: microphoneUnavailable")
    }

    @Test func itStaysOnAndBeatsUntilTurnedOff() async throws {
        let s = Setup()
        s.host.beat = .milliseconds(10)
        await s.host.activate()
        let first = s.state.aliveUntil
        await eventually { s.state.aliveUntil > first }
        #expect(s.state.aliveUntil > first && s.host.active && s.state.phase == .ready)
        s.host.end()
        let last = s.state.aliveUntil
        try? await Task.sleep(for: .milliseconds(50))
        #expect(s.state.aliveUntil == last && !s.state.isAlive(at: Date()))
    }

    @Test func theAppOpeningAndTheLinkTurnItOnOnce() async throws {
        let s = Setup()
        async let opening: Void = s.host.activate()
        async let link = s.host.open(DictationChannel.startURL)
        _ = await (opening, link)
        #expect(s.harness.recorder.heldCount == 1 && s.host.active && s.session.state == .idle)
    }

    @Test func theLevelIsPassedOn() async throws {
        let s = Setup()
        await s.host.activate()
        try s.command(1, .start)
        await waitUntil { s.state.level > 0 }
        #expect(s.state.level == 0.5)
    }

    @Test func aRelaunchNeitherRunsOldCommandsNorReusesAnswerNumbers() async throws {
        let channel = testChannel()
        try channel.send(DictationCommand(id: 7, action: .start))
        try channel.publish(DictationState(phase: .done, result: "old", resultID: 4, command: 7))
        let s = Setup(channel: channel)
        await s.host.activate()
        s.host.handleCommand()
        #expect(s.session.state == .idle && s.state.resultID == 4 && s.state.command == 7)
        try await s.dictate(8, .transcribe)
        #expect(s.state.resultID == 5 && s.state.result == "done")
    }

    /// SESSION: a start the keyboard sent while the session was off (its state late on disk) belongs to no session:
    /// turning on again does not record it; the next press does.
    @Test func aStartSentWhileTheSessionWasOffIsNotRunWhenItTurnsOn() async throws {
        let s = Setup()
        await s.host.activate()
        let first = s.state.session
        s.host.end()
        try s.channel.send(DictationCommand(id: 5, action: .start, request: "stale"))
        await s.host.activate()
        s.host.handleCommand()
        #expect(s.session.state == .idle && s.harness.recorder.started == 0 && s.state.phase == .ready)
        #expect(s.state.session != nil && s.state.session != first)
        try await s.dictate(6, .transcribe)
        #expect(s.state.resultFor == "r6" && s.state.result == "done")
    }

    /// APP-02: the host was killed while recording; the relaunch shows ready, not a recording nobody makes, and records again.
    @Test func aRelaunchAfterAKillMidRecordingIsReady() async throws {
        let channel = testChannel()
        try channel.send(DictationCommand(id: 3, action: .start))
        try channel.publish(DictationState(phase: .recording, command: 3))
        let s = Setup(channel: channel)
        await s.host.activate()
        s.host.handleCommand()
        #expect(s.state.phase == .ready && s.session.state == .idle && s.harness.recorder.started == 0)
        try await s.dictate(4, .transcribe)
        #expect(s.state.result == "done")
    }

    /// A3: a new recording keeps an answer the keyboard never acknowledged, and drops one it did.
    @Test func aStartKeepsAnAnswerTheKeyboardHasNotAcknowledged() async throws {
        let s = Setup()
        await s.host.activate()
        try await s.dictate(1, .transcribe)
        #expect(s.state.resultID == 1 && s.state.result == "done")
        try s.command(2, .start)
        await waitUntil(seconds: 10) { s.session.state == .recording }
        #expect(s.state.result == "done", "the unacknowledged answer was cleared")
        try s.command(3, .cancel)
        await waitUntil { s.session.state == .idle }
        #expect(s.state.result == "done")
        try s.channel.acknowledge(1)
        try s.command(4, .start)
        await waitUntil(seconds: 10) { s.session.state == .recording }
        #expect(s.state.result == "")
    }

    /// E2: the app appends one "published" per answer and a "cleared" with its reason, to its own event file.
    @Test func theAppWritesPublishAndClearToItsEventStream() async throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("app-events-\(UUID().uuidString).jsonl")
        defer { try? FileManager.default.removeItem(at: url) }
        let s = Setup()
        s.host.eventStream = EventStream(url: url)
        s.host.appState = { "background" }
        await s.host.activate()
        try await s.dictate(1, .transcribe)
        try s.channel.acknowledge(1)
        try s.command(2, .start)
        await waitUntil(seconds: 10) { s.session.state == .recording }
        let lines = try String(contentsOf: url, encoding: .utf8).split(separator: "\n")
            .map { try JSONSerialization.jsonObject(with: Data($0.utf8)) as! [String: Any] }
        let kinds = lines.map { "\($0["e"]!)/\($0["id"]!)" }
        #expect(kinds.filter { $0 == "published/1" }.count == 1, "one publish line per answer, not one per beat: \(kinds)")
        #expect(kinds.contains("cleared/1") && lines.first { $0["e"] as? String == "cleared" }?["reason"] as? String == "acknowledged", "\(kinds)")
        #expect(lines.allSatisfy { $0["t"] is Double })
        // no text and no hash of it: a short answer's hash is as good as its text
        #expect(lines.allSatisfy { $0["sha"] == nil }, "\(lines)")
        // D7: each start command logs when the app took it and in which state; the answer names its command.
        let started = lines.filter { $0["e"] as? String == "work_started" }
        #expect(started.contains { $0["id"] as? Int == 1 && $0["app_state"] as? String == "background" }, "\(lines)")
        #expect(lines.first { $0["e"] as? String == "published" }?["command"] is Int, "\(lines)")
    }

    /// MEAS-01/05: recognition's end is logged under the stop command, and the answer carries its local source and
    /// clean-up times; an answer from another route says "unknown" with no times, never a guess.
    @Test func theAppLogsRecognitionDoneAndTheAnswersSource() async throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("app-src-\(UUID().uuidString).jsonl")
        defer { try? FileManager.default.removeItem(at: url) }
        let s = Setup()
        s.host.eventStream = EventStream(url: url)
        await s.host.activate()
        try await s.dictate(1, .transcribe)  // FakeCore: no local outcome
        try s.channel.acknowledge(1)
        s.harness.core.answer = ProcessResult(text: "done", latencyMillis: 1, local: LocalOutcome(source: "rejected", skip: .refused(.number)))
        try await s.dictate(3, .transcribe)
        let lines = try String(contentsOf: url, encoding: .utf8).split(separator: "\n")
            .map { try JSONSerialization.jsonObject(with: Data($0.utf8)) as! [String: Any] }
        #expect(lines.filter { $0["e"] as? String == "asr_done" }.map { $0["id"] as? Int } == [2, 4], "\(lines)")
        let published = lines.filter { $0["e"] as? String == "published" }
        #expect(published.map { $0["source"] as? String } == ["unknown", "rejected"], "\(published)")
        #expect(published.map { $0["command"] as? Int } == [2, 4])
        // H4: the degraded-result reason is logged by name, so the daily report can count guard families
        #expect(published[0]["skip"] is NSNull && published[1]["skip"] as? String == "refused:number", "\(published)")
    }

    /// D7/MEAS-01: every answer the app publishes names the command it was made for, on each local route and after a
    /// retry; the keyboard's retry and cancel name the dictation they follow, so a tool never joins by time alone.
    @Test func everyPublishedAnswerNamesItsCommand() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let s = Setup(takes: TakeStore(directory: dir))
        s.host.eventStream = EventStream(url: dir.appendingPathComponent("app.jsonl"))
        let keyboard = testKeyboard(channel: s.channel, input: FakeInput(), openApp: { _ in })
        keyboard.eventStream = EventStream(url: dir.appendingPathComponent("keyboard.jsonl"))
        await s.host.activate()
        defer { s.host.end() }
        var start = 1
        for source in [nil, "fallback", "raw_only", "not_attached", "rejected"] {
            s.harness.core.answer = ProcessResult(text: "done", latencyMillis: 1, local: source.map { LocalOutcome(source: $0) })
            try await s.dictate(start, .transcribe)
            try s.channel.acknowledge(s.state.resultID)
            start += 2
        }
        s.harness.core.answer = ProcessResult(text: "done", latencyMillis: 1)
        s.harness.core.error = CoreError(code: CoreError.untranslated, message: "unchanged")
        try await s.dictate(start, .translate)  // the error path publishes no answer, it keeps a take
        keyboard.refresh()
        s.harness.core.error = nil
        keyboard.retry()
        let retry = try #require(s.channel.command())
        s.host.handleCommand()
        await waitUntil { s.state.phase == .done }
        keyboard.refresh()
        keyboard.press()
        let pressed = try #require(s.channel.command())
        keyboard.release()
        keyboard.cancel()
        let read = { (name: String) in try String(contentsOf: dir.appendingPathComponent(name), encoding: .utf8).split(separator: "\n")
            .map { try JSONSerialization.jsonObject(with: Data($0.utf8)) as! [String: Any] } }
        let published = try read("app.jsonl").filter { $0["e"] as? String == "published" }
        #expect(published.map { $0["for"] as? String } == ["r1", "r3", "r5", "r7", "r9", retry.request], "\(published)")
        #expect(published.map { $0["source"] as? String } == ["unknown", "fallback", "raw_only", "not_attached", "rejected", "unknown"])
        let kb = try read("keyboard.jsonl")
        #expect(kb.first { $0["e"] as? String == "retry" }?["id"] as? Int == retry.id, "\(kb)")
        let cancelled = kb.filter { $0["e"] as? String == "cancelled" }
        #expect(cancelled.count == 1 && cancelled[0]["for"] as? String == pressed.request, "\(kb)")
    }

    /// A3: the next answer still being made keeps the last one the keyboard has not acknowledged.
    @Test func processingKeepsAnAnswerTheKeyboardHasNotAcknowledged() async throws {
        let s = Setup()
        await s.host.activate()
        try await s.dictate(1, .transcribe)
        s.harness.core.hang = true
        try s.command(3, .start)
        await waitUntil(seconds: 10) { s.session.state == .recording }
        try s.command(4, .stop, .transcribe)
        await waitUntil { s.state.phase == .processing }
        #expect(s.state.phase == .processing && s.state.result == "done", "the unacknowledged answer was cleared")
        s.session.cancel()
    }

    @Test func busySessionDoesNotTimeOutWhileIdleTimerRuns() async throws {
        let s = Setup()
        s.host.beat = .milliseconds(10)
        s.host.idleTimeout = .milliseconds(50)
        await s.host.activate()
        try s.command(1, .start)
        await waitUntil(seconds: 10) { s.session.state == .recording }
        try? await Task.sleep(for: .milliseconds(90))
        #expect(s.host.active && s.session.state == .recording)
        s.host.end()
    }

    @Test func acknowledgedAndExpiredResultsAreClearedFromDisk() async throws {
        let s = Setup()
        s.host.beat = .milliseconds(10)
        // Long retention prevents slow CI runners from racing expiry during the
        // acknowledge / clearResult / end checks below.
        s.host.resultRetention = .seconds(10)
        await s.host.activate()

        // Acknowledged result is cleared immediately on command handling.
        try await s.dictate(1, .transcribe)
        #expect(s.state.result == "done" && s.state.resultID == 1)
        try s.channel.acknowledge(1)
        s.host.handleCommand()
        #expect(s.state.result == "" && s.state.resultID == 1)

        // clearResult() and end() also wipe lingering result text from disk.
        try await s.dictate(3, .transcribe)
        #expect(s.state.result == "done")
        s.host.clearResult()
        #expect(s.state.result == "" && s.state.resultID == 2)
        try await s.dictate(5, .transcribe)
        #expect(s.state.result == "done")
        s.host.end()
        #expect(s.state.result == "" && s.state.phase == .off)
    }

    @Test func expiredResultIsClearedFromDiskByHeartbeat() async throws {
        let s = Setup()
        s.host.beat = .milliseconds(10)
        s.host.resultRetention = .milliseconds(45)
        await s.host.activate()
        defer { s.host.end() }

        // Unacknowledged result expires after resultRetention on the heartbeat.
        try await s.dictate(1, .transcribe)
        #expect(s.state.resultID == 1)
        await eventually { s.state.result.isEmpty }
        #expect(s.state.result == "" && s.state.resultID == 1 && s.host.active)
    }
}

@MainActor
@Suite struct VoiceSessionStopTests {
    @Test func aStopWhileStartingStopsOnceRecording() async {
        let h = Harness()
        h.recorder.holds = true
        let session = h.session(.transcribe)
        let starting = Task { await session.start() }
        await waitUntil { h.recorder.isHolding }
        session.stop()
        #expect(session.state == .starting)
        h.recorder.finishStart()
        await starting.value
        await session.settled()
        #expect(session.state == .done && h.core.requests.count == 1)
    }

    @Test func cancelForgetsAStopWhileStarting() async {
        let h = Harness()
        h.recorder.holds = true
        let session = h.session(.transcribe)
        let starting = Task { await session.start() }
        await waitUntil { h.recorder.isHolding }
        session.stop()
        session.cancel()
        h.recorder.finishStart()
        await starting.value
        #expect(session.state == .idle && h.core.requests.isEmpty)
    }

    @Test func theWarningIsAProblem() async {
        let h = Harness()
        let session = h.session(.transcribe)
        #expect(session.warningProblem == nil)
        h.core.answer = ProcessResult(text: "x", degraded: true, warning: "slow", latencyMillis: 1)
        await session.start()
        session.stop()
        await session.settled()
        #expect(session.warningProblem == .other("slow"))
        h.core.answer = ProcessResult(text: "x", degraded: true, warningField: "model", latencyMillis: 1)
        await session.start()
        session.stop()
        await session.settled()
        #expect(session.warningProblem == .missing("model"))
    }
}

@MainActor
final class FakeInput: TextInput {
    var isReadyForInput = true
    var dropInserts = false
    var typed: [String] = []
    var deleted = 0
    var text = ""
    var caret = 0
    var selection: Range<Int>?
    var id: UUID? = UUID()
    var reportsContext = true
    var reportedBefore: String?

    var documentIdentifier: UUID? { isReadyForInput ? id : nil }
    var documentContextBeforeInput: String? {
        guard isReadyForInput else { return nil }
        return reportsContext ? (reportedBefore.map { text.isEmpty ? "" : $0 } ?? String(text.prefix(selection?.lowerBound ?? caret))) : nil
    }
    var documentContextAfterInput: String? {
        guard isReadyForInput else { return nil }
        return reportsContext ? String(text.dropFirst(selection?.upperBound ?? caret)) : nil
    }
    var selectedText: String? {
        guard isReadyForInput else { return nil }
        return selection.map { String(text.dropFirst($0.lowerBound).prefix($0.count)) }
    }

    /// E2: a host that takes this long to insert (blocks like a slow app would).
    var insertDelay: TimeInterval = 0
    func insertText(_ text: String) {
        guard isReadyForInput else { return }
        if insertDelay > 0 { Thread.sleep(forTimeInterval: insertDelay) }
        typed.append(text)
        guard !dropInserts else { return }
        replace(selection ?? (caret..<caret), with: text)
    }

    func deleteBackward() {
        deleted += 1
        replace(selection ?? (max(0, caret - 1)..<caret), with: "")
    }

    private func replace(_ range: Range<Int>, with replacement: String) {
        text = String(text.prefix(range.lowerBound)) + replacement + String(text.dropFirst(range.upperBound))
        caret = range.lowerBound + replacement.count
        selection = nil
    }
}

@MainActor
@Suite(.timeLimit(.minutes(1))) struct KeyboardModelTests {
    @MainActor
    struct Setup {
        let channel: DictationChannel?
        let input = FakeInput()
        let opened = Opened()
        let model: KeyboardModel

        final class Opened { var urls: [URL] = [] }

        init(channel: DictationChannel? = testChannel(), state: DictationState? = nil) {
            self.channel = channel
            if let state {
                try! channel?.publish(state)
            }
            let opened = self.opened
            model = testKeyboard(channel: channel, input: input, openApp: { opened.urls.append($0) })
        }

        func publish(_ state: DictationState) {
            try! channel!.publish(state)
            model.refresh()
        }

        /// The app handled the keyboard's last command.
        func handled(_ phase: DictationState.Phase, feature: DictationFeature = .transcribe, level: Float = 0) {
            publish(KeyboardModelTests.alive(phase, feature: feature, level: level, command: channel!.command()?.id ?? 0))
        }

        /// A press, a slide to choice, and the finger lifting.
        func record(_ choice: DictationFeature = .transcribe) {
            model.press()
            if let channel { model.listened(channel) }
            model.choice = choice
            model.release()
        }
    }

    static func alive(_ phase: DictationState.Phase, feature: DictationFeature = .transcribe, resultID: Int = 0, result: String = "",
                      message: String = "", level: Float = 0, command: Int = 0) -> DictationState {
        DictationState(phase: phase, feature: feature, level: level, result: result, resultID: resultID, message: message,
                       command: command, aliveUntil: Date().addingTimeInterval(3600))
    }

    @Test func aCancelNoticeWaitsForItsOwnCommand() throws {
        var state = Self.alive(.ready)
        state.take = UUID()
        let s = Setup(state: state)
        s.record()
        s.model.cancel()
        let command = try #require(s.channel?.command())
        state.command = command.id - 1
        s.publish(state)
        #expect(s.model.saved == nil)
        state.command = command.id
        state.take = UUID()
        s.publish(state)
        #expect(s.model.saved == state.take)
    }

    /// D7: a press that sends a start command logs it with that command's id, the id the app's work_started carries.
    @Test func aPressLogsItsStartCommand() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("kb-press-\(UUID().uuidString).jsonl")
        defer { try? FileManager.default.removeItem(at: url) }
        let s = Setup(state: Self.alive(.ready))
        s.model.eventStream = EventStream(url: url)
        s.model.press()
        let command = try #require(s.channel?.command())
        let lines = try String(contentsOf: url, encoding: .utf8).split(separator: "\n")
            .map { try JSONSerialization.jsonObject(with: Data($0.utf8)) as! [String: Any] }
        #expect(lines.filter { $0["e"] as? String == "pressed" }.map { $0["id"] as? Int } == [command.id], "\(lines)")
    }

    /// MEAS-01: the Finish tap is logged under the stop command's id (the id the app's answer names) with its press.
    @Test func theFinishTapLogsItsStopCommand() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("kb-release-\(UUID().uuidString).jsonl")
        defer { try? FileManager.default.removeItem(at: url) }
        let s = Setup(state: Self.alive(.ready))
        s.model.eventStream = EventStream(url: url)
        s.model.press()
        let start = try #require(s.channel?.command())
        s.model.listened(s.channel!)
        s.model.release()  // finger up after choosing: recording goes on
        s.model.release()  // the Finish tap
        let stop = try #require(s.channel?.command())
        #expect(stop.action == .stop && stop.id != start.id)
        let lines = try String(contentsOf: url, encoding: .utf8).split(separator: "\n")
            .map { try JSONSerialization.jsonObject(with: Data($0.utf8)) as! [String: Any] }
        let released = lines.filter { $0["e"] as? String == "released" }
        #expect(released.map { $0["id"] as? Int } == [stop.id] && released.first?["start"] as? Int == start.id, "\(lines)")
    }

    @Test func withoutFullAccessItSaysSo() {
        let s = Setup(channel: nil)
        #expect(s.model.status == .needsFullAccess)
        s.record()
        s.model.release()
        s.model.cancel()
        s.model.appear()
        #expect(s.model.status == .needsFullAccess && s.opened.urls.isEmpty && !s.model.isRecording)
    }

    /// Without a session the keyboard shows Open Voxt; a press never switches apps, only that button's tap does.
    @Test func withoutASessionOnlyOpenVoxtOpensTheApp() {
        let s = Setup()
        #expect(s.model.status == .off)
        s.model.press()
        #expect(s.opened.urls.isEmpty && !s.model.isRecording && s.model.status == .off)
        s.model.activateApp()
        #expect(s.opened.urls == [DictationChannel.startURL])
        // A session whose heartbeat ran out long ago is gone too.
        s.publish(DictationState(phase: .ready, aliveUntil: Date().addingTimeInterval(-60)))
        #expect(s.model.status == .off)
        s.model.press()
        #expect(s.opened.urls.count == 1 && s.channel!.command() == nil)
    }

    /// A press on a warm app heard within the quiet window goes straight to recording: waking never shows.
    @Test func aWarmPressHeardInTimeNeverShowsWaking() {
        let s = Setup(state: Self.alive(.ready, command: 4))
        let t0 = Date()
        s.model.clock = { t0 }
        var seen: [KeyboardModel.Status] = []
        let watch = s.model.$status.sink { seen.append($0) }
        defer { watch.cancel() }
        s.model.press()
        s.model.clock = { t0.addingTimeInterval(KeyboardModel.warmQuiet / 2) }
        s.model.refresh()
        s.model.listened(s.channel!)
        #expect(s.model.isRecording && s.model.status == .recording(0))
        #expect(!seen.contains(.waking) && s.model.caption != .waking, "\(seen)")
    }

    /// A press on a warm app not heard within the quiet window shows waking, then the deadline gives it up as before.
    @Test func aWarmPressNotHeardInTimeShowsWakingThenTheDeadline() throws {
        let s = Setup(state: Self.alive(.ready, command: 4))
        let t0 = Date()
        s.model.clock = { t0 }
        s.model.press()
        let start = try #require(s.channel?.command())
        #expect(s.model.status == .ready && s.model.caption != .waking)
        s.model.clock = { t0.addingTimeInterval(KeyboardModel.warmQuiet + 0.01) }
        s.model.refresh()
        #expect(s.model.status == .waking && s.model.caption == .waking && !s.model.isRecording)
        s.model.clock = { t0.addingTimeInterval(s.model.handshakeTimeout + 0.01) }
        s.model.refresh()
        #expect(s.model.status == .off && !s.model.isRecording)
        #expect(s.channel?.command()?.action == .cancel && s.channel?.command()?.request == start.request)
    }

    /// No notification comes at the end of the quiet window: the keyboard looks again by itself and shows waking.
    @Test func aWarmPressShowsWakingAfterTheWindowWithoutANotification() async throws {
        let s = Setup(state: Self.alive(.ready, command: 4))
        s.model.poll = .seconds(3600)
        s.model.appear()
        defer { s.model.disappear() }
        s.model.press()
        await eventually { s.model.status == .waking }
    }

    /// A press on an idle or late app shows waking at once.
    @Test func aColdPressShowsWakingAtOnce() {
        var late = Self.alive(.ready, command: 4)
        late.aliveUntil = Date().addingTimeInterval(-2)
        for state in [Self.alive(.idle, command: 4), late] {
            let s = Setup(state: state)
            s.model.press()
            #expect(s.model.status == .waking && s.model.caption == .waking, "\(state.phase)")
        }
    }

    @Test func pressChooseLetGoThenTapToFinish() throws {
        let s = Setup(state: Self.alive(.ready, command: 4))
        let t0 = Date()
        s.model.clock = { t0 }
        #expect(s.model.status == .ready)
        s.model.press()
        #expect(s.model.stage == nil && s.model.status == .ready && s.model.startedAt != nil)  // a warm press: no waking yet
        #expect(s.channel!.command()?.unnamed == DictationCommand(id: 5, action: .start))
        s.model.refresh() // the app has not started yet: not shown as recording
        #expect(s.model.status == .ready && !s.model.isRecording)
        s.model.listened(s.channel!)
        #expect(s.model.stage == .choosing && s.model.status == .recording(0))
        s.handled(.recording, level: 0.4)
        s.handled(.recording, level: 0.6)
        #expect(s.model.status == .recording(0.6) && s.model.levels == [0, 0.4, 0.6])
        s.model.press() // a second finger while choosing: nothing
        #expect(s.channel!.command()?.id == 5)

        s.model.choice = .translate
        s.model.release()
        #expect(s.model.stage == .listening && s.model.choice == .translate)
        #expect(s.channel!.command()?.id == 5, "letting go does not stop the recording")
        s.handled(.recording, level: 0.2)
        #expect(s.model.status == .recording(0.2))

        s.model.press() // the tap that finishes: on lifting
        #expect(s.model.stage == .listening && s.channel!.command()?.id == 5)
        s.model.release()
        #expect(!s.model.isRecording)
        #expect(s.channel!.command()?.unnamed == DictationCommand(id: 6, action: .stop, feature: .translate))
        #expect(s.model.status == .processing(translating: true))
        s.publish(Self.alive(.recording, command: 5)) // not handled yet: still writing
        #expect(s.model.status == .processing(translating: true))
        s.handled(.processing, feature: .translate)
        #expect(s.model.status == .processing(translating: true))
        s.handled(.ready)
        #expect(s.model.status == .ready)
        s.model.release() // no touch: nothing
        #expect(s.channel!.command()?.id == 6)
    }

    @Test func aTapWithoutSlidingTranscribes() {
        let s = Setup(state: Self.alive(.ready))
        s.record()
        s.model.release()
        #expect(s.channel!.command()?.unnamed == DictationCommand(id: 2, action: .stop, feature: .transcribe))
    }

    @Test func cancelDropsTheRecording() {
        let s = Setup(state: Self.alive(.ready))
        s.record(.translate)
        s.model.cancel()
        #expect(s.channel!.command()?.action == .cancel && !s.model.isRecording && s.model.status == .ready)
        s.model.cancel() // nothing to cancel
        #expect(s.channel!.command()?.id == 2)
    }

    @Test func aPressWhileWritingCancelsIt() {
        let s = Setup(state: Self.alive(.processing, feature: .translate))
        #expect(s.model.status == .processing(translating: true))
        s.model.press()
        #expect(s.channel!.command()?.unnamed == DictationCommand(id: 1, action: .cancel) && !s.model.isRecording)
    }

    @Test func reattachesToActiveHostRecordingInsteadOfIgnoringIt() {
        var recording = Self.alive(.recording, feature: .translate, level: 0.5)
        recording.listening = "r"  // the take the app confirms it records
        let s = Setup(state: recording)
        #expect(s.model.isRecording && s.model.stage == .listening && s.model.choice == .translate)
        s.model.finish()
        #expect(s.channel!.command()?.unnamed == DictationCommand(id: 1, action: .stop, feature: .translate))
    }

    @Test func leavingTheScreenWhileRecordingKeepsHostRecordingAndReattachesOnReturn() {
        let s = Setup(state: Self.alive(.ready))
        s.model.appear()
        s.record(.translate)
        s.handled(.recording, feature: .translate, level: 0.4)
        // Keyboard dismissed temporarily (e.g. scrolling, app switch, lock screen):
        // MUST NOT cancel the host recording.
        s.model.disappear()
        #expect(s.channel!.command()?.action == .start)
        // Reopening the keyboard re-attaches seamlessly to the ongoing recording.
        s.model.appear()
        #expect(s.model.isRecording && s.model.stage == .listening && s.model.choice == .translate)
        s.model.finish()
        #expect(s.channel!.command()?.unnamed == DictationCommand(id: 2, action: .stop, feature: .translate))
    }

    @Test func theAppEndingTheRecordingEndsItHereToo() {
        let s = Setup(state: Self.alive(.ready))
        s.record()
        s.handled(.recording)
        s.handled(.processing) // a call interrupted it: the app goes on with what it has
        #expect(!s.model.isRecording && s.model.status == .processing(translating: false))
        s.record()
        s.publish(DictationState(phase: .ready, aliveUntil: Date().addingTimeInterval(-60)))
        #expect(!s.model.isRecording && s.model.status == .off)
    }

    @Test func eachAnswerIsTypedOnce() {
        let s = Setup(state: Self.alive(.done, resultID: 3, result: "old"))
        #expect(s.input.typed == []) // typed before this keyboard showed
        let asked = s.model.ask(s.channel!)
        s.publish(Self.alive(.done, resultID: 4, result: "Hello.", message: "Add the key").named(asked))
        s.publish(Self.alive(.done, resultID: 4, result: "Hello.", message: "Add the key").named(asked))  // a repeated notification
        #expect(s.input.typed == ["Hello."] && s.model.status == .ready && s.model.note == "Add the key")
        #expect(s.channel!.acknowledgedResultID() == 4)
        s.model.press()
        #expect(s.model.note == "" && s.input.typed.count == 1)
        s.model.cancel()
        // The app's state started over: its numbers count from there.
        let again = s.model.ask(s.channel!)
        s.publish(Self.alive(.done, resultID: 1, result: "Again.").named(again))
        #expect(s.input.typed == ["Hello."])
        s.publish(Self.alive(.done, resultID: 2, result: "Again.").named(again))
        #expect(s.input.typed == ["Hello.", " Again."])  // one space after English text
        s.publish(Self.alive(.done, resultID: 3, result: ""))
        #expect(s.input.typed.count == 2)
    }

    @Test func failuresShowTheAppsMessage() {
        let s = Setup()
        s.publish(Self.alive(.failed, message: "No speech was heard."))
        #expect(s.model.status == .failed("No speech was heard."))
        s.publish(DictationState(phase: .off, message: "No microphone."))
        #expect(s.model.status == .off && s.model.offMessage == "No microphone.")
        s.publish(DictationState(phase: .off))
        #expect(s.model.status == .off && s.model.offMessage == "")
        s.publish(Self.alive(.off))
        #expect(s.model.status == .off)
    }

    @Test func keysTypeIntoTheField() {
        let s = Setup()
        s.model.type(" ")
        s.model.deleteBackward()
        #expect(s.input.typed == [" "] && s.input.deleted == 1)
    }

    @Test func theSideFollowsTheFinger() {
        #expect(KeyboardView.choice(for: .zero) == .transcribe)
        #expect(KeyboardView.choice(for: CGSize(width: -80, height: 0)) == .transcribe)
        #expect(KeyboardView.choice(for: CGSize(width: 30, height: 0)) == .transcribe)
        #expect(KeyboardView.choice(for: CGSize(width: 60, height: -90)) == .translate)
        #expect(KeyboardView.choice(for: .zero, startingFrom: .translate) == .translate)
        #expect(KeyboardView.choice(for: CGSize(width: -30, height: 0), startingFrom: .translate) == .translate)
        #expect(KeyboardView.choice(for: CGSize(width: -60, height: 0), startingFrom: .translate) == .transcribe)
    }

    @Test func selectingAModeAppliesToNextAndCurrentRecording() {
        let s = Setup(state: Self.alive(.ready))
        s.model.select(.translate)
        #expect(s.model.preferredChoice == .translate && s.model.choice == .translate)
        s.model.press()
        s.model.listened(s.channel!)
        #expect(s.model.stage == .choosing && s.model.choice == .translate)
        s.model.select(.transcribe) // does not override while finger is choosing
        #expect(s.model.preferredChoice == .transcribe && s.model.choice == .translate)
        s.model.release()
        #expect(s.model.stage == .listening && s.model.choice == .translate)
        s.model.select(.transcribe) // switches active listening mode
        #expect(s.model.choice == .transcribe)
        s.model.finish()
        #expect(!s.model.isRecording && s.channel!.command()?.unnamed == DictationCommand(id: 2, action: .stop, feature: .transcribe))
        s.model.finish() // idle: nothing
        #expect(s.channel!.command()?.id == 2)
    }

    @Test func cancellingWhileAwaitingStopDropsItImmediately() {
        let s = Setup(state: Self.alive(.ready))
        s.record(.translate)
        s.handled(.recording)
        s.model.finish()
        #expect(s.model.status == .processing(translating: true))
        // App has not flipped to processing yet; cancelProcessing cancels anyway.
        s.model.cancelProcessing()
        #expect(s.channel!.command()?.action == .cancel && s.model.status == .ready && !s.model.isRecording)
    }

    @Test func cancelProcessingNeverStartsARecordingIfAlreadyDoneOrExpired() {
        let s = Setup(state: Self.alive(.processing, feature: .transcribe))
        s.model.cancelProcessing()
        #expect(s.channel!.command()?.unnamed == DictationCommand(id: 1, action: .cancel) && !s.model.isRecording)
        // App finished right before the user tapped Cancel: refresh, never send .start.
        try! s.channel!.publish(Self.alive(.done, resultID: 1, result: "Done."))
        s.model.cancelProcessing()
        #expect(s.channel!.command()?.id == 1 && !s.model.isRecording && s.model.stage == nil)
        #expect(s.input.typed.isEmpty && s.model.recoveryText == "Done." && s.model.status == .ready, "no request of its own: offered")
        // Heartbeat expired: refresh to .off, never open the app.
        try! s.channel!.publish(DictationState(phase: .ready, aliveUntil: Date().addingTimeInterval(-60)))
        s.model.cancelProcessing()
        #expect(s.model.status == .off && s.opened.urls.isEmpty)
    }

    @Test func activateAppOpensOnlyWhenSessionIsOffline() {
        let noAccess = Setup(channel: nil)
        noAccess.model.activateApp()
        #expect(noAccess.model.status == .needsFullAccess && noAccess.opened.urls.isEmpty)

        let offline = Setup()
        offline.model.activateApp()
        #expect(offline.opened.urls == [DictationChannel.startURL] && !offline.model.isRecording)

        // If the app became alive just before the tap, refresh without starting a recording.
        try! offline.channel!.publish(Self.alive(.ready))
        offline.model.activateApp()
        #expect(offline.opened.urls.count == 1 && offline.model.status == .ready && !offline.model.isRecording)
    }

    @Test func keyboardFollowsAppLanguageThroughChannel() throws {
        let channel = testChannel()
        try channel.setLanguage("zh-Hans")
        let s = Setup(channel: channel)
        #expect(s.model.status == .off && s.model.language == "zh-Hans")
        try channel.setLanguage("en")
        s.model.refresh()
        #expect(s.model.language == "en")
    }

    @Test func anAnswerFinishedOffScreenAutoInsertsInSameFieldAndRecoversInDifferentField() {
        // 1) Same field on return: auto-inserts at the caret.
        let same = Setup(state: Self.alive(.ready))
        same.model.appear()
        same.record()
        same.model.release()
        same.model.disappear()
        try! same.channel!.publish(Self.alive(.done, resultID: 1, result: "Back in same field.").named(same.channel!.command()))
        same.model.appear()
        #expect(same.input.typed == ["Back in same field."] && same.model.recoveryText == nil && same.model.status == .ready)

        // 2) Different field on return: never types into the wrong app, offers 1-tap Copy recovery.
        let moved = Setup(state: Self.alive(.ready))
        moved.model.appear()
        moved.record()
        moved.model.release()
        moved.model.disappear()
        moved.input.id = UUID() // user switched to a different text field
        try! moved.channel!.publish(Self.alive(.done, resultID: 1, result: "For the other field.").named(moved.channel!.command()))
        moved.model.appear()
        #expect(moved.input.typed == [] && moved.model.recoveryText == "For the other field." && moved.model.status == .ready)
    }

    @Test func keyboardSecondPresentationStillObservesAndAutoInserts() async {
        let s = Setup(state: Self.alive(.ready))
        s.model.poll = .milliseconds(10)
        // First open -> dismiss -> second open (same KeyboardModel reused across viewWillAppear cycles).
        s.model.appear()
        s.model.disappear()
        s.model.appear()
        s.record()
        s.model.finish()
        try! s.channel!.publish(Self.alive(.done, resultID: 1, result: "Auto inserted on 2nd open.").named(s.channel!.command()))
        await eventually { !s.input.typed.isEmpty }
        #expect(s.input.typed == ["Auto inserted on 2nd open."])
    }

    @Test func onScreenItFollowsTheApp() async {
        let s = Setup(state: Self.alive(.ready))
        s.model.poll = .milliseconds(10)
        s.model.appear()
        s.model.appear() // once
        try! s.channel!.publish(Self.alive(.done, resultID: 1, result: "Typed.").named(s.model.ask(s.channel!)))
        await eventually { !s.input.typed.isEmpty }
        #expect(s.input.typed == ["Typed."])
        let asked = s.model.ask(s.channel!)
        s.model.disappear()
        try! s.channel!.publish(Self.alive(.done, resultID: 2, result: "Not now.").named(asked))
        try? await Task.sleep(for: .milliseconds(50))
        #expect(s.input.typed == ["Typed."])
    }
}

extension DictationHostTests {
    /// H4: a local result that is not the full clean-up carries one short reason to the keyboard and the history entry,
    /// in place of the core's raw warning.
    @Test func aLocalResultTellsTheKeyboardAndTheHistoryWhyItWasKept() async throws {
        let s = Setup()
        s.harness.core.answer = ProcessResult(text: "hello there", degraded: true, warning: "piece 1 of 1 kept as recognised: refused: digits changed: 12",
                                              latencyMillis: 1, local: LocalOutcome(source: "rejected", skip: .refused(.number)))
        await s.host.activate()
        try await s.dictate(1, .transcribe)
        #expect(s.state.phase == .done && s.state.message == "problem: cleanupSkipped(VoxtKit.CleanupSkip.refused(VoxtKit.CleanupSkip.Guard.number))")
        #expect(s.harness.history.entries().first?.cleanupSkip == .refused(.number))
    }
}
