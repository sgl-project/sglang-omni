import Foundation
import Testing
@testable import VoxtBridge
@testable import VoxtKeyboard

/// Round 5 A3: the same answer twice in one field (the phone's KB7 lost its second answer while the
/// field already ended with the first). A field that ends with the answer does not prove this insert landed.
@MainActor
@Suite(.timeLimit(.minutes(1))) struct KeyboardRepeatAnswerTests {
    @MainActor
    final class Host: TextInput {
        enum Mode { case normal, dropAll, firstChars(Int) }
        var isReadyForInput = true
        var mode = Mode.normal
        var text = ""
        var calls = 0
        /// iOS hands a keyboard only part of the text before the caret; nil shows all of it.
        var visibleTail: Int?
        let id = UUID()
        var documentIdentifier: UUID? { id }
        var documentContextBeforeInput: String? { visibleTail.map { String(text.suffix($0)) } ?? text }
        var documentContextAfterInput: String? { "" }
        var selectedText: String? { nil }
        func insertText(_ s: String) {
            calls += 1
            switch mode {
            case .normal: text += s
            case .dropAll: break
            case .firstChars(let n): text += s.prefix(n)
            }
        }
        func deleteBackward() { if !text.isEmpty { text.removeLast() } }
    }

    /// 280 characters with no repeating period (a repeating test text could match a suffix by chance), past the 160-character chunking.
    static let answer = (0..<58).map { "第\($0)项 " }.joined()

    func deliver(_ result: String, into host: Host, id: Int) async -> KeyboardModel {
        let channel = testChannel()
        try! channel.publish(KeyboardModelTests.alive(.ready))
        let model = KeyboardModel(channel: channel, input: host, openApp: { _ in })
        model.insertionVerifyDelay = .milliseconds(40)
        model.appear()
        try! channel.publish(KeyboardModelTests.alive(.done, resultID: id, result: result, command: 1).named(model.ask(channel)))
        model.refresh()
        await Self.settled(model)
        return model
    }

    /// Waits for the answer's last step: typed or offered, at once or after the recheck (insertionVerifyDelay).
    static func settled(_ model: KeyboardModel) async {
        await eventually { model.events.contains { $0.kind == .typed || $0.kind == .offered } }
    }

    /// An English answer after English text gets one space; Chinese, or English after Chinese, does not.
    @Test func anEnglishAnswerAfterEnglishTextGetsOneSpace() async {
        for (before, answer, after) in [("Tests are failing.", "Can you look?", "Tests are failing. Can you look?"),
                                        ("测试没过。", "Can you look?", "测试没过。Can you look?"),
                                        ("Done", "好的。", "Done好的。"), ("", "Hi.", "Hi.")] {
            let host = Host()
            host.text = before
            _ = await deliver(answer, into: host, id: 3)
            #expect(host.text == after)
        }
    }

    /// E2: the keyboard appends each insert event, with the answer's id, to its own event file.
    @Test func theKeyboardWritesItsInsertEventsToItsEventStream() async throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("kb-events-\(UUID().uuidString).jsonl")
        defer { try? FileManager.default.removeItem(at: url) }
        let channel = testChannel(), host = Host()
        try channel.publish(KeyboardModelTests.alive(.ready))
        let model = KeyboardModel(channel: channel, input: host, openApp: { _ in })
        let asked = model.ask(channel)  // its press and release lines are not insert events
        model.eventStream = EventStream(url: url)
        model.insertionVerifyDelay = .milliseconds(40)
        model.appear()
        try channel.publish(KeyboardModelTests.alive(.done, resultID: 7, result: Self.answer, command: 1).named(asked))
        model.refresh()
        await Self.settled(model)
        let lines = try String(contentsOf: url, encoding: .utf8).split(separator: "\n")
            .map { try JSONSerialization.jsonObject(with: Data($0.utf8)) as! [String: Any] }
            .filter { $0["e"] as? String != "appeared" }  // the appearance line is not an insert event
        #expect(lines.map { $0["e"] as! String } == model.events.map(\.kind.rawValue))
        #expect(lines.allSatisfy { $0["id"] as? Int == 7 })
        #expect(Set(lines.map { $0["e"] as! String }).isSuperset(of: ["received", "inserted", "typed"]))
        // M1: one run name, one clock that never goes back, and the insert attempt each event belongs to
        #expect(Set(lines.compactMap { $0["s"] as? String }).count == 1 && lines.allSatisfy { $0["s"] != nil })
        let m = lines.compactMap { $0["m"] as? Double }
        #expect(m.count == lines.count && m == m.sorted())
        let attempt = Dictionary(lines.map { ($0["e"] as! String, $0["attempt"] as? Int) }, uniquingKeysWith: { a, _ in a })
        #expect(attempt["received"] == 0 && attempt["inserted"] == 1 && attempt["typed"] == 1)
    }

    /// A→A, the host drops the second insert: the answer must be typed on retry or offered for recovery.
    @Test(arguments: [nil, 100] as [Int?])
    func repeatedAnswerDroppedIsNotCountedAsTyped(visibleTail: Int?) async {
        let host = Host()
        host.text = Self.answer
        host.visibleTail = visibleTail
        host.mode = .dropAll
        let model = await deliver(Self.answer, into: host, id: 2)
        #expect(model.recoveryText == Self.answer, "the second answer vanished: the field already ended with it")
        #expect(host.calls == 1, "no blind retry: it could type the answer twice")
    }

    /// A→A that lands: exactly one more copy, no recovery.
    @Test func repeatedAnswerThatLandsIsTypedOnce() async {
        let host = Host()
        host.text = Self.answer
        let model = await deliver(Self.answer, into: host, id: 2)
        #expect(host.text == Self.answer + Self.answer && host.calls == 1 && model.recoveryText == nil)
    }

    /// A→B→A control: the field ends with B, so a dropped A is caught today.
    @Test func droppedAnswerAfterAnotherIsOffered() async {
        let host = Host()
        host.text = Self.answer + "另一句话。"
        host.mode = .dropAll
        let model = await deliver(Self.answer, into: host, id: 3)
        #expect(model.recoveryText == Self.answer)
    }

    /// Only the first 120 characters land (one chunk of a 161-character answer): not complete.
    @Test func partialInsertOfRepeatedAnswerIsNotComplete() async {
        let a = String(Self.answer.prefix(161))
        let host = Host()
        host.text = a
        host.mode = .firstChars(120)
        let model = await deliver(a, into: host, id: 2)
        #expect(model.recoveryText == a, "a partial insert passed as the whole answer")
        #expect(host.calls == 1, "no retry over the part that landed")
    }

    /// A→A that lands past a short read-back: the read-back cannot change, so the answer is typed once and also offered.
    @Test func repeatedAnswerPastAShortReadBackIsOfferedNotRetyped() async {
        let host = Host()
        host.text = Self.answer
        host.visibleTail = 100
        let model = await deliver(Self.answer, into: host, id: 2)
        #expect(host.text == Self.answer + Self.answer && host.calls == 1 && model.recoveryText == Self.answer)
    }

    /// A/E: the events say how far each answer got, without its text.
    @Test func eventsShowTheLastStepOfEachAnswer() async {
        let host = Host()
        host.text = Self.answer
        host.mode = .dropAll
        let model = await deliver(Self.answer, into: host, id: 2)
        #expect(model.events.map(\.kind) == [.received, .inserted, .offered, .acknowledged])
        #expect(model.events.allSatisfy { $0.resultID == 2 && $0.chars == Self.answer.count })
        #expect(model.events[1].readBackChanged == false)

        let landed = Host()
        let typed = await deliver(Self.answer, into: landed, id: 2)
        #expect(typed.events.map(\.kind) == [.received, .inserted, .typed, .acknowledged] && typed.events[1].readBackChanged == true)
    }

    /// A/E: insert time is recomputed from the events; a verdict stamped before its answer arrived would show.
    @Test func insertSecondsComeFromTheEvents() {
        let t0 = Date(timeIntervalSince1970: 1_000)
        func e(_ k: KeyboardModel.InsertEvent.Kind, _ id: Int, _ s: TimeInterval) -> KeyboardModel.InsertEvent {
            .init(kind: k, resultID: id, chars: 3, readBackChanged: nil, at: t0.addingTimeInterval(s))
        }
        let events = [e(.received, 2, 0), e(.inserted, 2, 0.01), e(.typed, 2, 0.02), e(.received, 3, 1), e(.offered, 3, 1.5), e(.typed, 3, 9)]
        #expect(KeyboardModel.insertSeconds(events).mapValues { ($0 * 1000).rounded() } == [2: 20, 3: 500])
    }

    /// A3, lost receipt: the acknowledgement cannot be written. The answer is typed once; a reloaded keyboard offers it
    /// in recovery and does not type it again.
    @Test func aLostReceiptIsOfferedAfterAReloadNotTypedAgain() async throws {
        let dir = scratchDirectory()
        try FileManager.default.createDirectory(at: dir.appendingPathComponent("ack.json"), withIntermediateDirectories: true)
        let channel = DictationChannel(directory: dir, name: "dev.voxt.tests.\(UUID().uuidString)")
        try channel.publish(KeyboardModelTests.alive(.ready))
        let host = Host()
        let model = KeyboardModel(channel: channel, input: host, openApp: { _ in })
        model.appear()
        try channel.publish(KeyboardModelTests.alive(.done, resultID: 2, result: Self.answer, command: 1).named(model.ask(channel)))
        model.refresh()
        await Self.settled(model)
        #expect(host.text == Self.answer && channel.acknowledgedResultID() == 0)
        #expect(model.events.map(\.kind) == [.received, .inserted, .typed], "no acknowledged event without a receipt")

        let reloaded = Host()
        reloaded.text = Self.answer
        let again = KeyboardModel(channel: channel, input: reloaded, openApp: { _ in })
        again.appear()
        again.refresh()
        await eventually { again.recoveryText != nil }
        #expect(reloaded.calls == 0 && reloaded.text == Self.answer)
        #expect(again.recoveryText == Self.answer)
    }

    /// A3, quick re-record that lands: answer 2 typed, then a new recording, then answer 3 typed after it.
    @Test func aQuickReRecordTypesBothAnswersInOrder() async throws {
        let channel = testChannel()
        try channel.publish(KeyboardModelTests.alive(.ready))
        let host = Host()
        let model = KeyboardModel(channel: channel, input: host, openApp: { _ in })
        model.appear()
        let second = "另一句话，第二次录音。"
        try channel.publish(KeyboardModelTests.alive(.done, resultID: 2, result: Self.answer, command: 1).named(model.ask(channel)))
        model.refresh()
        let again = model.ask(channel)
        try channel.publish(KeyboardModelTests.alive(.recording, resultID: 2, command: 2))
        model.refresh()
        try channel.publish(KeyboardModelTests.alive(.done, resultID: 3, result: second, command: 3).named(again))
        model.refresh()
        await eventually { host.calls >= 2 }
        #expect(host.text == Self.answer + second && host.calls == 2 && model.recoveryText == nil)
    }

    /// A3, quick re-record the keyboard did not see land: the app keeps the unacknowledged answer through the new
    /// recording (DictationHost.dropDeliveredResult), and the keyboard types it from the "recording" state.
    @Test func anAnswerKeptThroughAQuickReRecordIsTyped() async throws {
        let channel = testChannel()
        try channel.publish(KeyboardModelTests.alive(.ready))
        let host = Host()
        let model = KeyboardModel(channel: channel, input: host, openApp: { _ in })
        model.appear()
        let asked = model.ask(channel)
        try channel.publish(KeyboardModelTests.alive(.done, resultID: 2, result: Self.answer, command: 1).named(asked))
        try channel.publish(KeyboardModelTests.alive(.recording, resultID: 2, result: Self.answer, command: 2).named(asked))  // missed "done"
        model.refresh()
        await eventually { host.calls >= 1 }
        #expect(host.text == Self.answer && host.calls == 1)
    }
}
