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
    }

    @Test func anIdleSessionLetsTheMicrophoneGoAndAPressTakesItAgain() async throws {
        let s = Setup()
        await idle(s)
        defer { s.host.end() }
        #expect(s.host.active && s.state.phase == .idle && s.state.isAlive(at: Date()))
        #expect(s.harness.recorder.releases == 1 && !s.harness.recorder.isHeld && s.state.offReason == nil)
        try await s.dictate(1, .transcribe)
        #expect(s.harness.recorder.heldCount == 2 && s.harness.recorder.started == 1)
        #expect(s.state.result == "done" && s.state.resultFor == "r1" && s.state.phase == .done)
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

    /// Voxt opened again after idle (its Open button, or the app's own foreground): it holds the microphone again and
    /// runs the press still within its deadline once, not a start the keyboard gave up on.
    @Test func openingVoxtAfterIdleHoldsTheMicrophoneAndRunsTheStillValidPress() async throws {
        let s = Setup()
        await idle(s)
        defer { s.host.end() }
        try s.channel.send(DictationCommand(id: 1, action: .start, request: "valid", deadline: Date().addingTimeInterval(30)))
        await s.host.activate()
        await waitUntil { s.session.state == .recording }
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
        await waitUntil { s.session.state == .recording }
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
