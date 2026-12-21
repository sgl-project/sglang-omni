import Foundation
import Testing
@testable import VoxtBridge
@testable import VoxtKeyboard

/// Mandatory pre-release evaluation gate for iOS keyboard text insertion reliability.
///
/// Unlike happy-path unit mocks (where `insertText` always succeeds synchronously),
/// this suite simulates hostile real-world UIKit and third-party host behaviors
/// (WeChat, Slack, Safari/WKWebView, extension memory reloads) and enforces:
///   - 0% silent text loss across all 7 real failure modes
///   - 0% duplicate insertion when host read-back lags asynchronously over XPC
@MainActor
@Suite("Keyboard Insertion Delivery Eval Gate (0% Silent Drop / 0% Duplicate)", .timeLimit(.minutes(1)))
struct KeyboardInsertionEvalTests {
    @MainActor
    private final class HostileHostInput: TextInput {
        enum Mode {
            case normal
            /// Simulates a flaky XPC/animation frame: drops first N inserts, then accepts.
            case dropFirst(Int)
            /// Simulates a host that silently ignores every insertText.
            case dropAll
            /// Simulates WKWebView/Safari where insertText lands immediately, but
            /// documentContextBeforeInput only catches up after the next XPC tick
            /// (triggered deterministically by `flushDeferredReadBack()`).
            case deferredReadBack
        }

        var isReadyForInput = true
        var mode: Mode = .normal
        var id: UUID? = UUID()
        var text = ""
        var visibleBefore = ""
        var insertCalls: [String] = []
        private var droppedSoFar = 0

        var documentIdentifier: UUID? { isReadyForInput ? id : nil }
        var documentContextBeforeInput: String? { isReadyForInput ? visibleBefore : nil }
        var documentContextAfterInput: String? { isReadyForInput ? "" : nil }
        var selectedText: String? { nil }

        func flushDeferredReadBack() {
            visibleBefore = text
        }

        func insertText(_ s: String) {
            guard isReadyForInput else { return }
            insertCalls.append(s)
            switch mode {
            case .normal:
                text += s
                visibleBefore = text
            case .dropFirst(let n):
                if droppedSoFar < n {
                    droppedSoFar += 1
                    return
                }
                text += s
                visibleBefore = text
            case .dropAll:
                return
            case .deferredReadBack:
                text += s
            }
        }

        func deleteBackward() {
            guard isReadyForInput, !text.isEmpty else { return }
            text.removeLast()
            visibleBefore = text
        }
    }

    private func makeModel(
        channel: DictationChannel = testChannel(),
        input: HostileHostInput? = nil,
        initialState: DictationState? = nil
    ) -> (KeyboardModel, DictationChannel, HostileHostInput) {
        let resolvedInput = input ?? HostileHostInput()
        let initial = initialState ?? KeyboardModelTests.alive(.ready)
        try! channel.publish(initial)
        let model = KeyboardModel(channel: channel, input: resolvedInput, openApp: { _ in })
        model.insertionVerifyDelay = .milliseconds(40)
        return (model, channel, resolvedInput)
    }

    @Test func scenario1_viewWillAppearBeforeWindowAttachesNeverDropsResult() {
        let (model, channel, input) = makeModel()
        input.isReadyForInput = false
        model.appear() // viewWillAppear (window == nil)

        try! channel.publish(KeyboardModelTests.alive(.done, resultID: 1, result: "你好世界", command: 1).named(model.ask(channel)))
        model.refresh()
        #expect(input.text == "" && channel.acknowledgedResultID() == 0)

        input.isReadyForInput = true
        model.appear() // viewDidAppear (window != nil)
        #expect(input.text == "你好世界" && input.insertCalls == ["你好世界"] && channel.acknowledgedResultID() == 1)
    }

    @Test func scenario2_briefDismissAndReturnThroughViewWillAppearThenViewDidAppearAutoInserts() {
        let (model, channel, input) = makeModel()
        model.appear()
        model.press()
        model.listened(channel)
        model.release()
        model.disappear()

        try! channel.publish(KeyboardModelTests.alive(.done, resultID: 2, result: "回到同一个输入框", command: 1).named(channel.command()))
        // viewWillAppear: window == nil -> proxy & documentIdentifier nil
        input.isReadyForInput = false
        model.appear()
        #expect(input.text == "" && model.recoveryText == nil && channel.acknowledgedResultID() == 0)

        // viewDidAppear: window attaches with same documentIdentifier
        input.isReadyForInput = true
        model.appear()
        #expect(input.text == "回到同一个输入框" && model.recoveryText == nil && channel.acknowledgedResultID() == 2)
    }

    @Test func scenario3_flakyHostDropsFirstInsertIsOfferedNotRetyped() async {
        let (model, channel, input) = makeModel()
        input.mode = .dropFirst(1)
        model.appear()

        try! channel.publish(KeyboardModelTests.alive(.done, resultID: 3, result: "插入结果不明就不重试", command: 1).named(model.ask(channel)))
        model.refresh()
        #expect(input.text == "" && input.insertCalls.count == 1)

        // Whether the first insert landed is unknown: typing it again could write it twice.
        await eventually { model.recoveryText == "插入结果不明就不重试" }
        #expect(input.insertCalls == ["插入结果不明就不重试"] && input.text == "")
        model.insertRecovery()
        #expect(input.text == "插入结果不明就不重试" && model.recoveryText == nil)
    }

    @Test func scenario4_permanentlyRejectingHostSurfacesRecoveryAndSupportsOneTapInsert() async {
        let (model, channel, input) = makeModel()
        input.mode = .dropAll
        model.appear()

        try! channel.publish(KeyboardModelTests.alive(.done, resultID: 4, result: "绝对不能静默丢失", command: 1).named(model.ask(channel)))
        model.refresh()

        await eventually { model.recoveryText == "绝对不能静默丢失" }
        #expect(input.text == "" && model.recoveryText == "绝对不能静默丢失")

        // Field becomes editable again -> user taps 1-tap Insert pill.
        input.mode = .normal
        model.insertRecovery()
        #expect(input.text == "绝对不能静默丢失" && model.recoveryText == nil)
    }

    @Test func scenario5_asyncHostReadBackNeverDoubleInserts() async {
        let (model, channel, input) = makeModel()
        model.insertionVerifyDelay = .milliseconds(80)
        // Host updates its internal buffer immediately, while XPC read-back catches up
        // right before the verification check runs -> MUST NOT retry or duplicate!
        input.mode = .deferredReadBack
        model.appear()

        try! channel.publish(KeyboardModelTests.alive(.done, resultID: 5, result: "不重复插入", command: 1).named(model.ask(channel)))
        model.refresh()
        #expect(input.insertCalls == ["不重复插入"] && !model.canUndo)

        // Simulate XPC read-back catching up before the verification window completes.
        input.flushDeferredReadBack()

        await eventually { model.canUndo }
        #expect(input.text == "不重复插入")
        #expect(input.insertCalls == ["不重复插入"], "async read-back must never trigger duplicate insertion")
        #expect(model.canUndo && model.recoveryText == nil)
    }

    @Test func scenario6_longMultiParagraphTextDeliversWithoutTruncationOrDuplication() {
        let (model, channel, input) = makeModel()
        model.appear()
        let longText = String(repeating: "这是一段包含 English words 和换行的长语音转写测试内容。\n", count: 14)
        #expect(longText.count > 400)

        try! channel.publish(KeyboardModelTests.alive(.done, resultID: 6, result: longText, command: 1).named(model.ask(channel)))
        model.refresh()
        #expect(input.text == longText && channel.acknowledgedResultID() == 6)
    }

    @Test func scenario7_extensionReloadWhileUnacknowledgedSurfacesRecoveryWithoutWrongFieldAutoType() {
        let channel = testChannel()
        try! channel.acknowledge(4)
        try! channel.publish(KeyboardModelTests.alive(.done, resultID: 5, result: "扩展重载后找回的句子", command: 9))

        // Fresh KeyboardModel simulating iOS killing & restarting the keyboard extension process.
        let input = HostileHostInput()
        let reloaded = KeyboardModel(channel: channel, input: input, openApp: { _ in })
        #expect(input.text == "", "cold reload must not blindly auto-type into an unknown field")
        #expect(reloaded.recoveryText == "扩展重载后找回的句子")

        // User taps 1-tap Insert -> types into cursor and acknowledges resultID 5.
        reloaded.insertRecovery()
        #expect(input.text == "扩展重载后找回的句子" && reloaded.recoveryText == nil && channel.acknowledgedResultID() == 5)

        // Subsequent reload sees resultID 5 already acknowledged -> clean slate.
        let nextReload = KeyboardModel(channel: channel, input: HostileHostInput(), openApp: { _ in })
        #expect(nextReload.recoveryText == nil)
    }
}
