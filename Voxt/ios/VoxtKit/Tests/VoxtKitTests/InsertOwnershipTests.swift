import Foundation
import Testing
@testable import VoxtBridge
@testable import VoxtKeyboard
@testable import VoxtKit

/// INSERT ownership: only an answer named for this keyboard's request, from the session that took it, is typed, once.
/// An unnamed answer (an older build's, left across an update) is only offered; a pending request is consumed once even
/// by keyboards on separate channels over the same directory.
@MainActor
@Suite(.timeLimit(.minutes(1))) struct InsertOwnershipTests {
    typealias Setup = KeyboardModelTests.Setup

    /// What an older build left in state.json: an answer with no "for".
    private static func olderState(resultID: Int, result: String) throws -> DictationState {
        var state = try JSONDecoder().decode(DictationState.self, from: Data("""
            {"phase":"done","feature":"transcribe","level":0,"result":"\(result)","resultID":\(resultID),"message":"","command":2,"aliveUntil":0}
            """.utf8))
        state.aliveUntil = Date().addingTimeInterval(3600)
        return state
    }

    /// Across an update, a field switch, a rebuilt keyboard and repeated notifications, an unnamed answer is never typed:
    /// it is offered for an explicit tap.
    @Test func anUnnamedAnswerFromAnOlderBuildIsOnlyOffered() throws {
        let s = Setup(state: KeyboardModelTests.alive(.ready))
        _ = s.model.ask(s.channel!)  // the user is waiting for an answer of their own
        let old = try Self.olderState(resultID: 3, result: "Left by the older app.")
        #expect(old.resultFor == nil)
        s.publish(old)
        s.publish(old)  // a repeated notification
        #expect(s.input.typed.isEmpty && s.model.recoveryText == "Left by the older app.")

        s.input.id = UUID()  // another field
        let rebuilt = KeyboardModel(channel: s.channel, input: s.input, openApp: { _ in })
        rebuilt.refresh()
        rebuilt.refresh()
        #expect(s.input.typed.isEmpty && rebuilt.recoveryText == nil, "acknowledged: not offered twice")
        s.model.insertRecovery()  // only the explicit tap types it
        #expect(s.input.typed == ["Left by the older app."])
    }

    /// The app was relaunched and its new session published an answer named for a request sent to the old one: the
    /// session is checked before the answer, so it is late and never typed.
    @Test func anAnswerFromANewSessionForARequestSentToTheOldOneIsNotTyped() throws {
        var ready = KeyboardModelTests.alive(.ready)
        ready.session = UUID().uuidString
        let s = Setup(state: ready)
        let asked = s.model.ask(s.channel!)
        var answer = KeyboardModelTests.alive(.done, resultID: 1, result: "From another session.").named(asked)
        answer.session = UUID().uuidString
        s.publish(answer)
        #expect(s.input.typed.isEmpty && s.model.events.last?.kind == .acknowledged)
        #expect(s.model.events.contains { $0.kind == .late })
    }

    /// A cancelled request's answer, read by this keyboard and by a rebuilt one, is typed by neither.
    @Test func aCancelledAnswerIsNotTypedByARebuiltKeyboard() throws {
        let s = Setup(state: KeyboardModelTests.alive(.ready))
        s.record()
        let request = try #require(s.channel?.command()?.request)
        s.model.cancel()
        let answer = KeyboardModelTests.alive(.done, resultID: 1, result: "Cancelled.").named(DictationCommand(id: 3, action: .stop, request: request))
        s.publish(answer)
        let rebuilt = KeyboardModel(channel: s.channel, input: s.input, openApp: { _ in })
        rebuilt.refresh()
        #expect(s.input.typed.isEmpty)
    }

    /// Two keyboards hold two channels on one directory (shared() makes one each time). The old one read request A;
    /// the new one pressed (B); the old one consuming A must not remove B, which is consumed exactly once.
    @Test func anOldKeyboardNeverConsumesANewerRequest() throws {
        let dir = scratchDirectory()
        let old = DictationChannel(directory: dir, name: "voxt.tests.\(UUID().uuidString)")
        let new = DictationChannel(directory: dir, name: old.name)
        let a = UUID().uuidString, b = UUID().uuidString
        try old.setPendingRequest(PendingRequest(request: a, session: nil, document: nil))
        #expect(old.pendingRequest()?.request == a)
        try new.setPendingRequest(PendingRequest(request: b, session: nil, document: nil))
        #expect(!old.takePendingRequest(a), "superseded by the newer press")
        #expect(old.pendingRequest()?.request == b)
        #expect(new.takePendingRequest(b) && !old.takePendingRequest(b) && !new.takePendingRequest(b))
    }

    /// The interleaving itself: the old keyboard is inside its take of A when the new keyboard writes B. B survives
    /// and is consumed exactly once.
    @Test func aNewerRequestWrittenDuringAnOldTakeSurvives() throws {
        let dir = scratchDirectory()
        let old = DictationChannel(directory: dir, name: "voxt.tests.\(UUID().uuidString)")
        let new = DictationChannel(directory: dir, name: old.name)
        let a = UUID().uuidString, b = UUID().uuidString
        try old.setPendingRequest(PendingRequest(request: a, session: nil, document: nil))
        old.beforeTake = { try? new.setPendingRequest(PendingRequest(request: b, session: nil, document: nil)) }
        _ = old.takePendingRequest(a)
        old.beforeTake = nil
        #expect(new.pendingRequest()?.request == b)
        #expect(new.takePendingRequest(b) && !old.takePendingRequest(b))
    }

    /// Two keyboards press at once: A writes its record and pauses before pruning, B writes and prunes, then A prunes.
    /// A must not remove B, the newer press, which is claimable exactly once.
    @Test func anOlderPressPruningLateKeepsTheNewerRequest() throws {
        let dir = scratchDirectory()
        let older = DictationChannel(directory: dir, name: "voxt.tests.\(UUID().uuidString)")
        let newer = DictationChannel(directory: dir, name: older.name)
        let a = UUID().uuidString, b = UUID().uuidString
        older.beforePrune = { try? newer.setPendingRequest(PendingRequest(request: b, session: nil, document: nil)) }
        try older.setPendingRequest(PendingRequest(request: a, session: nil, document: nil))
        older.beforePrune = nil
        #expect(older.pendingRequest()?.request == b)
        #expect(newer.takePendingRequest(b) && !older.takePendingRequest(b) && !newer.takePendingRequest(b))
    }
}
