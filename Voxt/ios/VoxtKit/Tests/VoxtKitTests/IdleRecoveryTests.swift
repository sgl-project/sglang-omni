import Foundation
import Testing
@testable import VoxtBridge
@testable import VoxtKeyboard
@testable import VoxtKit

/// P0 first press after idle: an automatic idle lets the microphone go but keeps the session, a press takes it again in
/// place, a press the keyboard gave up on never records, and each way the session goes off says why.
@MainActor
@Suite(.timeLimit(.minutes(1))) struct IdleHostTests {
    typealias Setup = DictationHostTests.Setup

    /// The app at idle: the microphone was let go, the session and its command entry stay.
    private func idle(_ s: Setup) async {
        s.host.beat = .milliseconds(10)
        s.host.idleTimeout = .milliseconds(30)
        await s.host.activate()
        await eventually { s.channel.state()?.phase == .idle }
        s.host.beat = .seconds(3600)
        s.host.beatOnce()
    }

    @Test func anIdleSessionLetsTheMicrophoneGoAndAPressTakesItAgain() async throws {
        let s = Setup()
        await idle(s)
        defer { s.host.end() }
        #expect(s.host.active && s.state.phase == .idle && s.state.isAlive(at: Date()))
        #expect(s.harness.recorder.releases == 1 && !s.harness.recorder.isHeld && s.state.offReason == nil)
        try await s.dictate(1, .transcribe)
        #expect(s.harness.recorder.heldCount == 2 && s.harness.recorder.started == 1)
        #expect(s.state.result == "done" && s.state.resultFor == "r1")
    }

    @Test func aStartPastItsDeadlineDoesNotRecord() async throws {
        let s = Setup()
        await idle(s)
        defer { s.host.end() }
        try s.channel.send(DictationCommand(id: 1, action: .start, request: "late", deadline: Date().addingTimeInterval(-1)))
        s.host.handleCommand()
        try await Task.sleep(for: .milliseconds(30))
        #expect(s.harness.recorder.started == 0 && s.harness.recorder.heldCount == 1 && s.state.phase == .idle)
        try await s.dictate(2, .transcribe)
        #expect(s.state.resultFor == "r2" && s.harness.recorder.started == 1)
    }

    /// The deadline runs out while the microphone opens again: the app holds it, shows ready and records nothing.
    @Test func aStartWhoseDeadlinePassesWhileTheMicrophoneOpensDoesNotRecord() async throws {
        let s = Setup()
        await idle(s)
        defer { s.host.end() }
        try s.channel.send(DictationCommand(id: 1, action: .start, request: "slow", deadline: Date().addingTimeInterval(0.02)))
        s.host.handleCommand()
        usleep(40_000)  // the reopening task cannot run before this test yields the main actor
        await eventually { s.state.phase == .ready }
        #expect(s.harness.recorder.started == 0 && s.harness.recorder.isHeld && s.state.phase == .ready)
    }

    /// A press while the microphone is let go (idle, or lost to a call), cancelled while it opens again (a second tap,
    /// the keyboard leaving): the state says idle, so the microphone is let go again, not held until the idle timeout.
    /// The idle here comes from a lost microphone: the suite's fast idle heartbeat would let it go by itself.
    @Test func aCancelWhileTheMicrophoneOpensLetsItGoAgain() async throws {
        let s = Setup()
        await s.host.activate()
        defer { s.host.end() }
        s.harness.recorder.loseMicrophone()
        await eventually { s.state.phase == .failed }
        try s.command(1, .start)
        try s.command(2, .cancel)  // before the reopening task runs on the main actor
        await eventually { s.harness.recorder.heldCount == 2 }
        await waitUntil { s.harness.recorder.releases == 1 }
        #expect(s.state.phase == .idle && s.harness.recorder.started == 0)
        #expect(s.harness.recorder.releases == 1, "the microphone is open while the state says idle")
        try await s.dictate(3, .transcribe)
        #expect(s.state.resultFor == "r3" && s.harness.recorder.heldCount == 3)
    }

    /// A press cancelled while the microphone reopens, then the next press: the first one ending must not clear the
    /// second one's start, or the stop sent before the second records is lost and that recording never ends.
    @Test func aCancelledStartDoesNotLoseTheNextStartsStop() async throws {
        let s = Setup()
        s.host.diagnostics = true  // the cancelled press's task logs its end
        await s.host.activate()
        defer { s.host.end() }
        s.harness.recorder.loseMicrophone()
        await eventually { s.state.phase == .failed }
        s.harness.recorder.gatesHold = true
        try s.command(1, .start)
        await eventually { s.harness.recorder.waitingHolds == 1 }
        try s.command(2, .cancel)
        try s.command(3, .start)
        await eventually { s.harness.recorder.waitingHolds == 2 }
        s.harness.recorder.openHold()  // the cancelled press ends first
        // The cancelled press's task has ended on the main actor once its line is written. A count of yields here spun
        // the main actor all tests share for 4 to 9 s in a full run, and pushed this test toward the suite's time limit.
        let events = s.channel.directory.appendingPathComponent("events-app.jsonl")
        await eventually { (try? String(contentsOf: events, encoding: .utf8))?.contains(#""e":"cancelled","from":"hold""#) == true }
        try s.command(4, .stop, .transcribe)  // before the second press records
        s.harness.recorder.openHold()
        await waitUntil { s.state.phase == .done }
        await s.session.settled()
        #expect(s.state.phase == .done && s.state.resultFor == "r3" && s.session.state != .recording)
    }

    /// A press cancelled while the microphone reopens, then Voxt comes to the foreground and wakes, holding it again
    /// (ready) before the cancelled press's hold ends: that press must not let go of the microphone the wake holds.
    @Test func aCancelledStartKeepsTheMicrophoneAWakeHolds() async throws {
        let s = Setup()
        await s.host.activate()
        defer { s.host.end() }
        s.harness.recorder.loseMicrophone()
        await eventually { s.state.phase == .failed }
        s.harness.recorder.gatesHold = true
        try s.command(1, .start)
        await eventually { s.harness.recorder.waitingHolds == 1 }
        try s.command(2, .cancel)
        s.harness.recorder.gatesHold = false
        await s.host.activate()  // the wake's own hold completes at once
        #expect(s.state.phase == .ready && s.harness.recorder.heldCount == 2)
        s.harness.recorder.openHold()  // the cancelled press's hold ends last
        await eventually { s.harness.recorder.heldCount == 3 }
        await waitUntil { false }  // yields until the cancelled press's task has ended on the main actor
        #expect(s.state.phase == .ready && s.harness.recorder.releases == 0, "ready with the microphone let go")
    }

    /// Voxt opened again after idle (its Open button, or the app's own foreground): it holds the microphone again and
    /// runs the press still within its deadline once, not a start the keyboard gave up on.
    @Test func openingVoxtAfterIdleHoldsTheMicrophoneAndRunsTheStillValidPress() async throws {
        let s = Setup()
        await idle(s)
        defer { s.host.end() }
        try s.channel.send(DictationCommand(id: 1, action: .start, request: "valid", deadline: Date().addingTimeInterval(30)))
        await s.host.activate()
        await waitUntil(seconds: 10) { s.session.state == .recording }
        #expect(s.harness.recorder.heldCount == 2 && s.harness.recorder.started == 1 && s.state.listening == "valid")
        s.session.cancel()

        let t = Setup()
        await idle(t)
        defer { t.host.end() }
        try t.channel.send(DictationCommand(id: 1, action: .start, request: "gone", deadline: Date().addingTimeInterval(-1)))
        await t.host.activate()
        #expect(t.harness.recorder.heldCount == 2 && t.harness.recorder.started == 0 && t.state.phase == .ready)
    }

    /// The keyboard says listening only once the app records: the state names the press then, not when it set the phase.
    @Test func theStateNamesThePressOnlyOnceTheMicrophoneRecords() async throws {
        let s = Setup()
        s.harness.recorder.holds = true
        await s.host.activate()
        defer { s.host.end() }
        try s.command(1, .start)
        await waitUntil { s.harness.recorder.isHolding }
        #expect(s.state.phase == .recording && s.state.listening == nil)
        s.harness.recorder.finishStart()
        await waitUntil(seconds: 10) { s.session.state == .recording }
        #expect(s.state.listening == "r1")
        try s.command(2, .stop, .transcribe)
        await s.session.settled()
        #expect(s.state.listening == nil)
    }

    @Test func eachWayOffSaysWhy() async throws {
        let user = Setup()
        await user.host.activate()
        user.host.end()
        #expect(user.state.phase == .off && user.state.offReason == .user)
        try user.command(1, .start)
        #expect(user.harness.recorder.started == 0 && user.state.phase == .off, "the user turned it off: a press does not turn it on")

        let denied = Setup(allowed: false)
        await denied.host.activate()
        #expect(denied.state.phase == .off && denied.state.offReason == .denied)
    }
}

/// The keyboard's side of the idle handshake: a press with a deadline, listening only once the app records, and a
/// press given up by a timeout, a second tap, a field switch, the keyboard leaving or being rebuilt never records.
@MainActor
@Suite(.timeLimit(.minutes(1))) struct IdleHandshakeTests {
    final class Opened { var urls: [URL] = [] }

    /// The app at idle under the shared keyboard harness.
    private func idle() async -> KeyboardAndHost {
        let k = await KeyboardAndHost()
        k.host.beat = .milliseconds(10)
        k.host.idleTimeout = .milliseconds(30)
        await k.host.activate()  // already on: restarts nothing, the heartbeat below takes the new values
        k.host.end()
        await k.host.activate()
        await eventually { k.channel.state()?.phase == .idle }
        k.host.beat = .seconds(3600)
        return k
    }

    private func lines(_ url: URL) throws -> [[String: Any]] {
        try String(contentsOf: url, encoding: .utf8).split(separator: "\n")
            .map { try JSONSerialization.jsonObject(with: Data($0.utf8)) as! [String: Any] }
    }

    /// The recoverable group's target: one press, no app switch, listening only once the app records, typed once.
    @Test func onePressAfterIdleRecordsInPlaceAndTypesOnce() async throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("kb-idle-\(UUID().uuidString).jsonl")
        defer { try? FileManager.default.removeItem(at: url) }
        let k = await idle()
        defer { k.host.end() }
        let opened = Opened()
        let keyboard = testKeyboard(channel: k.channel, input: k.input, openApp: { opened.urls.append($0) })
        keyboard.eventStream = EventStream(url: url)
        keyboard.refresh()
        #expect(keyboard.status == .ready)
        k.core.answer = ProcessResult(text: "After idle.", latencyMillis: 1)
        keyboard.press()
        let start = try #require(k.channel.command())
        #expect(start.deadline != nil && keyboard.status == .waking && !keyboard.isRecording && keyboard.caption == .waking)
        keyboard.release()  // the finger lifts before the app records
        #expect(keyboard.status == .waking && !keyboard.isRecording)
        k.host.handleCommand()
        keyboard.refresh()
        #expect(keyboard.status == .waking, "the app set recording before the microphone runs: not listening yet")
        await waitUntil(seconds: 10) { k.session.state == .recording }
        keyboard.refresh()
        #expect(keyboard.stage == .listening && keyboard.status == .recording(0.5))
        keyboard.finish()
        k.host.handleCommand()
        await k.session.settled()
        keyboard.refresh()
        keyboard.refresh()  // a repeated notification
        #expect(k.input.typed == ["After idle."] && opened.urls.isEmpty)
        let events = try lines(url)
        #expect(events.first { $0["e"] as? String == "pressed" }?["from"] as? String == "idle")
        let confirmed = events.filter { $0["e"] as? String == "confirmed" }
        #expect(confirmed.count == 1 && confirmed[0]["woke"] as? Bool == true && confirmed[0]["request"] as? String == start.request)
        #expect(events.filter { $0["e"] as? String == "typed" }.count == 1 && !events.contains { $0["e"] as? String == "needs_app" })
    }

    /// No answer within the deadline: Open Voxt shows once (no jump), the press is cancelled so an app that wakes later
    /// does not record it, and only the Open tap switches apps, logged as no_answer.
    @Test func aPressNoIdleAppTakesShowsOpenVoxtAndNeverRecordsLate() async throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("kb-idle-late-\(UUID().uuidString).jsonl")
        defer { try? FileManager.default.removeItem(at: url) }
        let k = await idle()
        defer { k.host.end() }
        let opened = Opened()
        let keyboard = testKeyboard(channel: k.channel, input: k.input, openApp: { opened.urls.append($0) })
        keyboard.eventStream = EventStream(url: url)
        keyboard.handshakeTimeout = 0
        keyboard.press()
        let request = try #require(k.channel.command()?.request)
        keyboard.refresh()
        #expect(keyboard.status == .off && !keyboard.isRecording && opened.urls.isEmpty)
        #expect(k.channel.command()?.action == .cancel && k.channel.command()?.request == request)
        k.host.handleCommand()  // the app wakes late
        keyboard.refresh()
        #expect(k.recorder.started == 0 && keyboard.status == .off, "still Open Voxt while the app stays idle")
        keyboard.press()
        #expect(opened.urls.isEmpty)
        keyboard.activateApp()
        #expect(opened.urls == [DictationChannel.startURL])
        let needsApp = try lines(url).filter { $0["e"] as? String == "needs_app" }
        #expect(needsApp.count == 1 && needsApp[0]["reason"] as? String == "no_answer")
        await k.host.activate()  // Voxt opened: it holds the microphone again
        keyboard.refresh()
        #expect(keyboard.status == .ready && k.channel.state()?.phase == .ready, "\(keyboard.status) \(String(describing: k.channel.state()))")
    }

    /// Cancel, the keyboard leaving and a field switch each give up a press the app has not recorded: the keyboard
    /// sends its cancel and the app records nothing for it.
    @Test func aPressGivenUpBeforeTheAppRecordsNeverRecords() async throws {
        let k = await idle()
        defer { k.host.end() }
        for giveUp in ["cancel", "leave", "field"] {
            k.keyboard.appear()
            k.keyboard.press()
            let request = try #require(k.channel.command()?.request)
            switch giveUp {
            case "cancel": k.keyboard.cancel()
            case "leave": k.keyboard.disappear()
            default:
                k.input.id = UUID()
                k.keyboard.refresh()
            }
            #expect(k.channel.command()?.action == .cancel && k.channel.command()?.request == request, "\(giveUp)")
            #expect(!k.keyboard.isRecording && k.keyboard.status == .ready, "\(giveUp)")
            k.host.handleCommand()
            try await Task.sleep(for: .milliseconds(20))
            #expect(k.recorder.started == 0, "\(giveUp)")
        }
    }

    /// A slow app: taps while it wakes keep the one press (no second start, no cancel, no silent give-up), which
    /// records once the app listens and types once. Cancel is the explicit way out: logged with its reason, and the
    /// start the app lets go of afterwards records nothing.
    @Test func tapsWhileTheAppWakesKeepThePressAndCancelGivesItUp() async throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("kb-wake-taps-\(UUID().uuidString).jsonl")
        defer { try? FileManager.default.removeItem(at: url) }
        let k = await idle()
        defer { k.host.end() }
        k.recorder.holds = true
        k.core.answer = ProcessResult(text: "Once.", latencyMillis: 1)
        k.keyboard.press()
        let start = try #require(k.channel.command())
        k.host.handleCommand()
        try await require { k.recorder.isHolding }
        for _ in 0..<3 {
            k.keyboard.press()
            k.keyboard.release()
            k.keyboard.refresh()
        }
        #expect(k.channel.command() == start && k.keyboard.status == .waking && !k.keyboard.isRecording)
        k.recorder.finishStart()
        try await require { k.channel.state()?.listening == start.request }
        k.keyboard.refresh()
        #expect(k.keyboard.stage == .listening)
        k.keyboard.finish()
        k.host.handleCommand()
        await k.session.settled()
        k.keyboard.refresh()
        #expect(k.input.typed == ["Once."] && k.recorder.started == 1)

        let c = await idle()
        defer { c.host.end() }
        c.keyboard.eventStream = EventStream(url: url)
        c.recorder.holds = true
        c.keyboard.press()
        let request = try #require(c.channel.command()?.request)
        c.host.handleCommand()
        try await require { c.recorder.isHolding }
        c.keyboard.cancel()
        #expect(c.channel.command()?.action == .cancel && c.channel.command()?.request == request)
        #expect(!c.keyboard.isRecording && c.keyboard.status == .ready)
        c.host.handleCommand()
        c.recorder.finishStart()
        try await require { c.recorder.cancelled == 1 }  // the late start let the recorder go
        c.keyboard.refresh()
        #expect(c.session.state != .recording && c.channel.state()?.listening == nil && !c.keyboard.isRecording)
        let ends = try lines(url).filter { $0["e"] as? String == "wake_end" }
        #expect(ends.count == 1 && ends[0]["reason"] as? String == "cancel" && ends[0]["request"] as? String == request, "\(ends)")
    }

    /// The user moves from field A to field B while the app wakes, and the app's first listening reaches the keyboard on
    /// the same read that shows B: the press for A is given up (never listening in B), and B's own press types into B.
    @Test func aFieldSwitchOnTheSameReadAsTheFirstListeningGivesThePressUp() async throws {
        let k = await idle()
        defer { k.host.end() }  // not on screen: no notification reads the state between the steps below
        let fieldA = try #require(k.input.id)
        k.keyboard.press()
        let request = try #require(k.channel.command()?.request)
        k.host.handleCommand()
        try await require { k.channel.state()?.listening == request }
        k.input.id = UUID()  // field B, before the keyboard read the listening
        k.keyboard.refresh()
        #expect(!k.keyboard.isRecording && k.keyboard.status == .ready, "\(k.keyboard.status)")
        #expect(k.channel.command()?.action == .cancel && k.channel.command()?.request == request)
        k.host.handleCommand()
        await waitUntil { k.session.state != .recording }
        #expect(k.channel.state()?.listening == nil)
        k.keyboard.refresh()
        await k.dictate("Into B.")
        #expect(k.input.typed == ["Into B."] && k.input.id != fieldA)
    }

    /// The keyboard rebuilt while the app wakes: the new keyboard cancels the old press, which then never records. The
    /// app read the start and opens the microphone (recording, nothing listening yet) when the rebuilt keyboard comes on
    /// screen: it does not show that press as recording, before or after the app reads the cancel.
    @Test func aKeyboardRebuiltDuringTheHandshakeCancelsThePress() async throws {
        let k = await idle()
        defer { k.host.end() }
        k.recorder.gatesHold = true
        k.keyboard.press()
        let request = try #require(k.channel.command()?.request)
        k.host.handleCommand()
        await eventually { k.recorder.waitingHolds == 1 }
        #expect(k.channel.state()?.phase == .recording && k.channel.state()?.listening == nil)
        let rebuilt = testKeyboard(channel: k.channel, input: k.input, openApp: { _ in })
        #expect(k.channel.command()?.action == .cancel && k.channel.command()?.request == request)
        rebuilt.appear()
        #expect(!rebuilt.isRecording, "shown recording before the app read the cancel")
        k.host.handleCommand()
        k.recorder.openHold()
        try await Task.sleep(for: .milliseconds(20))
        rebuilt.refresh()
        #expect(k.recorder.started == 0 && !rebuilt.isRecording && rebuilt.status == .ready, "\(rebuilt.status)")
        rebuilt.disappear()
    }

    /// Keyboard B pressed and the app opens the microphone for it (recording, nothing listening yet). Keyboard A comes on
    /// screen: it does not take B's unconfirmed press as its recording, so its Cancel cannot give B's press up.
    @Test func aKeyboardDoesNotAttachToAPressTheAppHasNotConfirmed() async throws {
        let k = await idle()
        defer { k.host.end() }
        k.recorder.gatesHold = true
        let b = testKeyboard(channel: k.channel, input: FakeInput(), openApp: { _ in })
        b.press()
        let request = try #require(k.channel.command()?.request)
        k.host.handleCommand()
        await eventually { k.recorder.waitingHolds == 1 }
        k.keyboard.appear()
        #expect(!k.keyboard.isRecording)
        k.keyboard.cancel()
        k.host.handleCommand()
        k.recorder.openHold()
        try await require { k.channel.state()?.listening == request }
        b.refresh()
        #expect(b.isRecording && k.recorder.started == 1)
        k.keyboard.disappear()
    }

    /// Keyboard A shows keyboard B's take; B cancels it and the app is ready again: A stops showing a recording.
    @Test func anAttachedTakeCancelledElsewhereEndsInTheKeyboardShowingIt() async throws {
        let k = await KeyboardAndHost()
        defer { k.host.end() }
        let b = testKeyboard(channel: k.channel, input: FakeInput(), openApp: { _ in })
        b.press()
        let request = try #require(k.channel.command()?.request)
        k.host.handleCommand()
        try await require { k.channel.state()?.listening == request }
        k.keyboard.refresh()
        #expect(k.keyboard.isRecording)
        b.refresh()
        b.cancel()
        k.host.handleCommand()
        #expect(k.channel.state()?.phase == .ready)
        k.keyboard.refresh()
        #expect(!k.keyboard.isRecording && k.keyboard.status == .ready, "\(k.keyboard.status)")
    }

    /// iOS will not open the microphone in the background: the keyboard stays in the field with Open Voxt and the app's
    /// reason, and switches apps only on that tap.
    @Test func aRefusedMicrophoneShowsOpenVoxtWithoutSwitching() async throws {
        let k = await idle()
        let opened = Opened()
        let keyboard = testKeyboard(channel: k.channel, input: k.input, openApp: { opened.urls.append($0) })
        k.recorder.holdError = RecorderError.noInput
        keyboard.press()
        k.host.handleCommand()
        await waitUntil { !k.host.active }
        keyboard.refresh()
        #expect(keyboard.status == .off && keyboard.offMessage == "problem: microphoneNeedsApp" && opened.urls.isEmpty)
        #expect(k.channel.state()?.offReason == .refused && k.recorder.started == 0)
    }
}

/// P0 LOAD in the keyboard: while a take that chose the 4B at its press records or waits, and the 4B is coming back
/// after a release, the keyboard says so; the text goes when the 4B is back or the take ends.
@MainActor
@Suite(.timeLimit(.minutes(1))) struct RestoringCleanupTests {
    @Test func aTakeThatChoseThe4BSaysItIsComingBack() async throws {
        var local = AppSettings()
        local.speech.engine = .local
        let k = await KeyboardAndHost(settings: { local })
        defer { k.host.end() }
        k.host.restoringMessage = "Restoring the cleanup"
        var restoring = LocalReadiness(cleanup: .loading)
        restoring.cleanupWasReady = true
        k.host.localReadinessChanged(restoring)
        k.keyboard.press()
        k.host.handleCommand()
        await waitUntil(seconds: 10) { k.session.state == .recording }
        #expect(k.channel.state()?.message == "Restoring the cleanup")
        k.host.localReadinessChanged(LocalReadiness(cleanup: .ready))
        #expect(k.channel.state()?.message == "")
        k.host.localReadinessChanged(restoring)
        k.core.hang = true
        k.keyboard.refresh()
        k.keyboard.release()
        k.keyboard.finish()
        k.host.handleCommand()
        await waitUntil { k.channel.state()?.phase == .processing }
        k.keyboard.refresh()
        #expect(k.keyboard.progressMessage == "Restoring the cleanup")
        k.keyboard.cancelProcessing()
        k.host.handleCommand()
        await waitUntil { k.channel.state()?.phase == .ready }
        #expect(k.channel.state()?.message == "", "the take ended")

        local.speech.localCleanup = false  // recognition only chosen: nothing is coming back for this take
        k.core.hang = false
        k.keyboard.press()
        k.host.handleCommand()
        await waitUntil(seconds: 10) { k.session.state == .recording }
        #expect(k.channel.state()?.message == "")
        k.session.cancel()
    }

    /// RC3: a take that waits for the speech model to load (a keyboard retry after a failed load) says so instead of
    /// plain processing, and a cancel still ends it; a take on another engine says nothing.
    @Test func aTakeWaitingForTheSpeechModelSaysItIsPreparing() async throws {
        var chosen = AppSettings()
        chosen.speech.engine = .local
        let k = await KeyboardAndHost(settings: { chosen })
        defer { k.host.end() }
        k.host.loadingMessage = "Preparing recognition"
        k.host.localReadinessChanged(LocalReadiness(asr: .loading))
        k.core.hang = true
        k.keyboard.press()
        k.host.handleCommand()
        await waitUntil(seconds: 10) { k.session.state == .recording }
        k.keyboard.refresh()
        k.keyboard.release()
        k.keyboard.finish()
        k.host.handleCommand()
        await waitUntil { k.channel.state()?.phase == .processing }
        k.keyboard.refresh()
        #expect(k.keyboard.progressMessage == "Preparing recognition")
        k.keyboard.cancelProcessing()
        k.host.handleCommand()
        await waitUntil { k.channel.state()?.phase == .ready }
        #expect(k.channel.state()?.message == "", "the take ended")

        chosen.speech.engine = .onDevice
        k.core.hang = false
        k.keyboard.press()
        k.host.handleCommand()
        await waitUntil(seconds: 10) { k.session.state == .recording }
        #expect(k.channel.state()?.message == "")
        k.session.cancel()
    }
}
