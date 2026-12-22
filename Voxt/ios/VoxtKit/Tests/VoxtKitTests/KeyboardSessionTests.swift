import Foundation
import Testing
@testable import VoxtBridge
@testable import VoxtKeyboard
@testable import VoxtKit

/// SESSION and INSERT: one request per press, named by the press, the answer and the receipt; a request to a session
/// that is gone is retired; a press on late beats tries the app before it says to open Voxt.
@MainActor
@Suite struct KeyboardSessionTests {
    final class Opened { var urls: [URL] = [] }

    private func json(_ url: URL) throws -> [String: Any] {
        try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any] ?? [:]
    }

    @Test func oneRequestNamesThePressTheStopTheAnswerAndTheReceipt() async throws {
        let k = await KeyboardAndHost()
        k.core.answer = ProcessResult(text: "Named.", latencyMillis: 1)
        k.keyboard.press()
        let request = try #require(k.channel.command()?.request)
        #expect(UUID(uuidString: request) != nil)
        k.host.handleCommand()
        await waitUntil(seconds: 10) { k.session.state == .recording }
        k.keyboard.refresh()
        k.keyboard.release()
        k.keyboard.finish()
        #expect(k.channel.command()?.action == .stop && k.channel.command()?.request == request)
        k.host.handleCommand()
        await k.session.settled()
        #expect(try json(k.channel.directory.appendingPathComponent("state.json"))["for"] as? String == request)
        k.keyboard.refresh()
        #expect(k.input.typed == ["Named."])
        #expect(try json(k.channel.directory.appendingPathComponent("ack.json"))["request"] as? String == request)
        #expect(k.channel.pendingRequest() == nil, "taken before it was typed")
    }

    /// The app was relaunched, or turned off and on, before the keyboard saw it go: the recording it showed went to a
    /// session that is gone. The keyboard stops showing it, cancels it in case the new session took the start, and the
    /// next press types its own answer once.
    @Test func aRequestToASessionThatIsGoneIsRetired() async throws {
        let k = await KeyboardAndHost()
        k.keyboard.press()
        k.host.handleCommand()
        await waitUntil(seconds: 10) { k.session.state == .recording }
        k.keyboard.refresh()
        k.keyboard.release()
        let request = try #require(k.channel.command()?.request)
        k.host.end()
        await k.host.activate()
        k.keyboard.refresh()
        #expect(!k.keyboard.isRecording && k.keyboard.status == .ready)
        #expect(k.channel.command()?.action == .cancel && k.channel.command()?.request == request)
        k.host.handleCommand()
        await k.dictate("New session.")
        #expect(k.input.typed == ["New session."])
    }

    /// The app relaunched under keyboard A's recording, and keyboard B (in another field) pressed in the new session
    /// before A read the change. A gives its request up without replacing B's start, and a cancel for A that reaches
    /// the app anyway does not end B's recording: B types its own answer once.
    @Test func aStaleKeyboardNeverCancelsAnotherKeyboardsTakeInTheNewSession() async throws {
        let k = await KeyboardAndHost()
        k.keyboard.press()
        let a = try #require(k.channel.command()?.request)
        k.host.handleCommand()
        try await require { k.channel.state()?.listening == a }
        k.keyboard.refresh()
        k.keyboard.release()
        #expect(k.keyboard.stage == .listening)
        k.host.end()
        await k.host.activate()
        let other = FakeInput()
        let b = testKeyboard(channel: k.channel, input: other, openApp: { _ in })
        k.core.answer = ProcessResult(text: "B.", latencyMillis: 1)
        b.press()
        let startB = try #require(k.channel.command())
        k.keyboard.refresh()  // A reads the new session while B's start waits
        #expect(!k.keyboard.isRecording && k.channel.command() == startB, "B's start is not replaced")
        k.host.handleCommand()
        try await require { k.channel.state()?.listening == startB.request }
        b.refresh()
        b.release()
        #expect(b.stage == .listening)
        try k.channel.send(DictationCommand(id: startB.id + 1, action: .cancel, request: a))  // a stale cancel for A
        k.host.handleCommand()
        #expect(k.session.state == .recording && k.channel.state()?.listening == startB.request)
        b.refresh()
        b.finish()
        k.host.handleCommand()
        await k.session.settled()
        b.refresh()
        #expect(other.typed == ["B."] && k.input.typed.isEmpty)
    }

    /// Keyboard A still waits for an earlier request (rebuilt with it pending) when keyboard B starts a take in another
    /// app. A cancel naming A's old request stays harmless, but once A shows B's take its own Cancel ends it, however A
    /// came to show it: polling, coming on screen or a press.
    @Test(arguments: ["refresh", "appear", "press"])
    func aKeyboardThatReattachesToAnotherKeyboardsTakeCancelsIt(_ path: String) async throws {
        let k = await KeyboardAndHost()
        let session = try #require(k.channel.state()?.session)
        try k.channel.setPendingRequest(PendingRequest(request: "W", session: session, document: nil))
        let a = testKeyboard(channel: k.channel, input: FakeInput(), openApp: { _ in })
        k.keyboard.press()
        let startB = try #require(k.channel.command())
        k.host.handleCommand()
        try await require { k.channel.state()?.listening == startB.request }
        try k.channel.send(DictationCommand(id: startB.id + 1, action: .cancel, request: "W"))  // A's old request
        k.host.handleCommand()
        #expect(k.session.state == .recording, "a cancel for a take nobody shows still does not end B's")
        switch path {
        case "appear": a.appear()
        case "press": a.press()
        default: a.refresh()
        }
        #expect(a.stage == .listening)
        a.cancel()
        #expect(k.channel.command()?.request == startB.request)
        k.host.handleCommand()
        try await require { k.session.state != .recording }
        a.refresh()
        #expect(!a.isRecording)
    }

    /// Keyboard A (in field A, an older request pending) shows keyboard B's take while B records in field B. Whichever
    /// keyboard reads the answer first, A never types it (it never asked for it) and B types it once, even when the app
    /// reads A's notification before B reads the answer. When the user dismisses the answer A offered, it is gone.
    @Test(arguments: ["b first", "a first", "a dismisses"])
    func aKeyboardShowingAnotherKeyboardsTakeNeverTypesItsAnswer(_ order: String) async throws {
        let k = await KeyboardAndHost()
        let session = try #require(k.channel.state()?.session)
        try k.channel.setPendingRequest(PendingRequest(request: "W", session: session, document: nil))
        let fieldA = FakeInput()
        let a = testKeyboard(channel: k.channel, input: fieldA, openApp: { _ in })
        #expect(fieldA.id != k.input.id)
        k.core.answer = ProcessResult(text: "B's words.", latencyMillis: 1)
        k.keyboard.press()
        let startB = try #require(k.channel.command())
        k.host.handleCommand()
        try await require { k.channel.state()?.listening == startB.request }
        a.refresh()
        #expect(a.stage == .listening)
        k.keyboard.refresh()
        k.keyboard.release()
        k.keyboard.finish()
        k.host.handleCommand()
        await k.session.settled()
        #expect(k.channel.state()?.resultFor == startB.request)
        if order == "b first" {
            k.keyboard.refresh()
            a.refresh()
        } else {
            a.refresh()
            #expect(a.recoveryText == "B's words.")
            if order == "a dismisses" { a.dismissRecovery() }
            k.host.handleCommand()  // the app takes A's notification before B reads the answer
            #expect(k.channel.state()?.result == (order == "a dismisses" ? "" : "B's words."))
            k.keyboard.refresh()
        }
        #expect(fieldA.typed.isEmpty, "B's answer typed into A's field")
        #expect(k.input.typed == (order == "a dismisses" ? [] : ["B's words."]))
    }

    /// The user acts on the answer A offers before the app reads A's acknowledgment, so B still finds it: Insert types it
    /// in A's field only, Dismiss nowhere, and an answer B typed first is not typed again. Neither B nor a rebuilt
    /// keyboard offers it afterwards, and B's next take works.
    @Test(arguments: ["a inserts", "a dismisses", "b types, a inserts"])
    func anOfferIsHandledByOneKeyboard(_ order: String) async throws {
        let k = await KeyboardAndHost()
        let fieldA = FakeInput()
        let a = testKeyboard(channel: k.channel, input: fieldA, openApp: { _ in })
        await k.record("B's words.")
        await k.session.settled()
        a.refresh()
        #expect(a.recoveryText == "B's words.")
        if order.hasPrefix("b types") { k.keyboard.refresh() }
        if order.hasSuffix("inserts") { a.insertRecovery() } else { a.dismissRecovery() }
        k.keyboard.refresh()
        #expect(fieldA.typed == (order == "a inserts" ? ["B's words."] : []))
        #expect(k.input.typed == (order.hasPrefix("b types") ? ["B's words."] : []))
        #expect(a.recoveryText == nil && k.keyboard.recoveryText == nil)
        let rebuilt = testKeyboard(channel: k.channel, input: k.input, openApp: { _ in })
        rebuilt.refresh()
        #expect(rebuilt.recoveryText == nil)
        k.host.handleCommand()
        let before = k.input.typed
        await k.dictate("Next.")
        #expect(k.input.typed.count == before.count + 1 && k.input.typed.last?.contains("Next.") == true)
    }

    /// Keyboard A shows keyboard B's take X; B ends X and starts Y, and the app records Y before A reads it. A's Finish,
    /// still for X, neither stops Y nor turns it into a translation; B finishes Y and types its transcript.
    @Test func anOldTakesStopNeverEndsANewerTake() async throws {
        let k = await KeyboardAndHost()
        let fieldA = FakeInput()
        let a = testKeyboard(channel: k.channel, input: fieldA, openApp: { _ in })
        k.core.answer = ProcessResult(text: "X.", latencyMillis: 1)
        k.keyboard.press()
        let x = try #require(k.channel.command()?.request)
        k.host.handleCommand()
        try await require { k.channel.state()?.listening == x }
        a.refresh()
        #expect(a.stage == .listening)
        k.keyboard.refresh()
        k.keyboard.release()
        k.keyboard.finish()
        k.host.handleCommand()
        await k.session.settled()
        k.keyboard.refresh()
        #expect(k.input.typed == ["X."])
        k.core.answer = ProcessResult(text: "Y.", latencyMillis: 1)
        k.keyboard.press()
        let y = try #require(k.channel.command()?.request)
        k.host.handleCommand()
        try await require { k.channel.state()?.listening == y }
        a.choice = .translate
        a.finish()  // A never read that X ended: its stop names X
        #expect(k.channel.command()?.action == .stop && k.channel.command()?.request == x)
        k.host.handleCommand()
        #expect(k.session.state == .recording && k.channel.state()?.listening == y && k.channel.state()?.feature == .transcribe)
        k.keyboard.refresh()
        k.keyboard.release()
        k.keyboard.finish()
        k.host.handleCommand()
        await k.session.settled()
        k.keyboard.refresh()
        #expect(k.channel.state()?.resultFor == y && k.channel.state()?.feature == .transcribe)
        #expect(k.input.typed == ["X.", " Y."] && fieldA.typed.isEmpty)
    }

    /// Two keyboard processes both read command N and prepare N+1; the app reads the first before the second writes.
    /// The second still reaches the app: here a rebuilt keyboard's Finish for the take the first one started.
    @Test func twoKeyboardsThatPreparedTheSameCommandIdAreBothHandled() async throws {
        let k = await KeyboardAndHost()
        let other = DictationChannel(directory: k.channel.directory, name: k.channel.name)  // the other process's channel
        let n = max(k.channel.command()?.id ?? 0, k.channel.state()?.command ?? 0)
        try k.channel.send(DictationCommand(id: n + 1, action: .start, request: "X"))
        k.host.handleCommand()
        try await require { k.channel.state()?.listening == "X" }
        try other.send(DictationCommand(id: n + 1, action: .stop, feature: .transcribe, request: "X"))
        #expect(k.channel.command()?.id == n + 2)
        k.host.handleCommand()
        await k.session.settled()
        #expect(k.session.state != .recording && k.channel.state()?.resultFor == "X")
    }

    /// Stale-ready: the app missed its beats (busy, such as loading a model) but is there. The keyboard still offers
    /// the press, the app takes it once it is free, and nothing opens Voxt.
    @Test func aPressOnLateBeatsReachesABusyAppWithoutOpeningVoxt() async throws {
        let k = await KeyboardAndHost()
        let opened = Opened()
        let keyboard = testKeyboard(channel: k.channel, input: k.input, openApp: { opened.urls.append($0) })
        var late = try #require(k.channel.state())
        late.aliveUntil = Date().addingTimeInterval(-2)
        try k.channel.publish(late)
        keyboard.refresh()
        #expect(keyboard.status == .ready)
        k.core.answer = ProcessResult(text: "Busy app.", latencyMillis: 1)
        keyboard.press()
        #expect(keyboard.status == .waking && !keyboard.isRecording && opened.urls.isEmpty)
        k.host.handleCommand()
        await waitUntil(seconds: 10) { k.session.state == .recording }
        keyboard.refresh()
        #expect(keyboard.isRecording && keyboard.stage == .choosing, "listening shows once the app records")
        keyboard.release()
        keyboard.finish()
        k.host.handleCommand()
        await k.session.settled()
        keyboard.refresh()
        #expect(k.input.typed == ["Busy app."] && opened.urls.isEmpty)
    }

    /// A ready app that keeps beating, takes the press and sets its phase to recording, but whose recorder stalls: the
    /// keyboard shows waking (never recording) until the app listens. Past the deadline it gives the press up and
    /// recovers, the start the app lets go of afterwards records nothing, and the next press types its own answer.
    @Test func aPressOnAReadyAppThatDoesNotListenInTimeNeverShowsRecording() async throws {
        let k = await KeyboardAndHost()
        // The keyboard's clock stands still until the step that moves it past the deadline, so a stalled machine neither
        // reaches the deadline early nor lets the app's beats look old. The app's copy of the deadline is 30 s away.
        let t0 = Date()
        k.keyboard.clock = { t0 }
        k.recorder.holds = true
        k.keyboard.press()
        let start = try #require(k.channel.command())
        #expect(start.deadline != nil && k.keyboard.status == .ready && !k.keyboard.isRecording)  // warm: no waking yet
        k.host.handleCommand()
        try await require { k.recorder.isHolding }
        k.keyboard.clock = { t0.addingTimeInterval(KeyboardModel.warmQuiet + 0.01) }
        k.keyboard.refresh()
        #expect(k.channel.state()?.phase == .recording && k.keyboard.status == .waking && !k.keyboard.isRecording,
                "\(String(describing: k.channel.state())) \(k.keyboard.status)")
        k.keyboard.clock = { t0.addingTimeInterval(31) }  // past the deadline, within the 30 s a late app is still tried
        k.keyboard.refresh()
        k.keyboard.clock = { t0 }
        #expect(!k.keyboard.isRecording && k.channel.command()?.action == .cancel && k.channel.command()?.request == start.request)
        k.host.handleCommand()
        k.recorder.finishStart()
        try await require { k.recorder.cancelled == 1 }  // the late start let the recorder go
        k.keyboard.refresh()
        #expect(k.session.state != .recording && k.channel.state()?.listening == nil)
        #expect(k.keyboard.status == .ready && !k.keyboard.isRecording, "\(k.keyboard.status)")
        k.recorder.holds = false
        k.keyboard.clock = Date.init
        await k.dictate("Next.")
        #expect(k.input.typed == ["Next."])
    }

    /// Process lost: no app takes the press. The keyboard says to open Voxt once (it does not jump there, the field
    /// keeps what the user typed), cancels the press so an app that wakes later does not record it, and the next press
    /// opens Voxt, logged as needs_app.
    @Test func aPressNoAppTakesSaysToOpenVoxtOnceThenOpensIt() async throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("kb-lost-\(UUID().uuidString).jsonl")
        defer { try? FileManager.default.removeItem(at: url) }
        let channel = testChannel()
        try channel.publish(DictationState(phase: .ready, command: 4, aliveUntil: Date().addingTimeInterval(-2), session: "gone"))
        let opened = Opened()
        let input = FakeInput()
        input.text = "Typed by hand"
        input.caret = input.text.count
        let keyboard = testKeyboard(channel: channel, input: input, openApp: { opened.urls.append($0) })
        keyboard.eventStream = EventStream(url: url)
        keyboard.handshakeTimeout = 0
        keyboard.press()
        #expect(keyboard.status == .waking && opened.urls.isEmpty)
        let request = try #require(channel.command()?.request)
        keyboard.refresh()
        #expect(!keyboard.isRecording && keyboard.status == .off && opened.urls.isEmpty)
        #expect(channel.command()?.action == .cancel && channel.command()?.request == request)
        keyboard.press()
        #expect(opened.urls.isEmpty && keyboard.status == .off)
        keyboard.activateApp()
        #expect(opened.urls == [DictationChannel.startURL] && input.text == "Typed by hand")
        let lines = try String(contentsOf: url, encoding: .utf8).split(separator: "\n")
            .map { try JSONSerialization.jsonObject(with: Data($0.utf8)) as! [String: Any] }
        let needsApp = lines.filter { $0["e"] as? String == "needs_app" }
        #expect(needsApp.count == 1 && needsApp[0]["reason"] as? String == "no_answer", "\(lines)")
    }
}
