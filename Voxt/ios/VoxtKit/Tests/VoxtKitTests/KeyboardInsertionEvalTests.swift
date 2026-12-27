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
@Suite("Keyboard Insertion Delivery Eval Gate (0% Silent Drop / 0% Duplicate)")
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

        try! channel.publish(KeyboardModelTests.alive(.done, resultID: 1, result: "你好世界", command: 1))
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
        model.release()
        model.disappear()

        try! channel.publish(KeyboardModelTests.alive(.done, resultID: 2, result: "回到同一个输入框", command: 1))
        // viewWillAppear: window == nil -> proxy & documentIdentifier nil
        input.isReadyForInput = false
        model.appear()
        #expect(input.text == "" && model.recoveryText == nil && channel.acknowledgedResultID() == 0)

        // viewDidAppear: window attaches with same documentIdentifier
        input.isReadyForInput = true
        model.appear()
        #expect(input.text == "回到同一个输入框" && model.recoveryText == nil && channel.acknowledgedResultID() == 2)
    }

    @Test func scenario3_flakyHostDropsFirstInsertAutoRetriesAndSucceedsWithZeroFriction() async {
        let (model, channel, input) = makeModel()
        input.mode = .dropFirst(1)
        model.appear()

        try! channel.publish(KeyboardModelTests.alive(.done, resultID: 3, result: "重试一次就插进去了", command: 1))
        model.refresh()
        #expect(input.text == "" && input.insertCalls.count == 1)

        await waitUntil(seconds: 2) { input.text == "重试一次就插进去了" }
        #expect(input.insertCalls == ["重试一次就插进去了", "重试一次就插进去了"])
        #expect(model.recoveryText == nil && model.canUndo)
    }

    @Test func scenario4_permanentlyRejectingHostSurfacesRecoveryAndSupportsOneTapInsert() async {
        let (model, channel, input) = makeModel()
        input.mode = .dropAll
        model.appear()

        try! channel.publish(KeyboardModelTests.alive(.done, resultID: 4, result: "绝对不能静默丢失", command: 1))
        model.refresh()

        await waitUntil(seconds: 2) { model.recoveryText == "绝对不能静默丢失" }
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

        try! channel.publish(KeyboardModelTests.alive(.done, resultID: 5, result: "不重复插入", command: 1))
        model.refresh()
        #expect(input.insertCalls == ["不重复插入"] && !model.canUndo)

        // Simulate XPC read-back catching up before the verification window completes.
        input.flushDeferredReadBack()

        await waitUntil(seconds: 3) { model.canUndo }
        #expect(input.text == "不重复插入")
        #expect(input.insertCalls == ["不重复插入"], "async read-back must never trigger duplicate insertion")
        #expect(model.canUndo && model.recoveryText == nil)
    }

    @Test func scenario6_longMultiParagraphTextDeliversWithoutTruncationOrDuplication() {
        let (model, channel, input) = makeModel()
        model.appear()
        let longText = String(repeating: "这是一段包含 English words 和换行的长语音转写测试内容。\n", count: 14)
        #expect(longText.count > 400)

        try! channel.publish(KeyboardModelTests.alive(.done, resultID: 6, result: longText, command: 1))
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

    @Test func persistedRecoverySurvivesMultipleAppSwitchesAndExtensionReloadsUntilConsumed() async {
        let channel = testChannel()
        let originalDoc = UUID()
        let otherDoc = UUID()
        channel.savePendingInKeyboardResult(
            PendingInKeyboardResult(text: "切好几次App也不能丢", documentID: originalDoc.uuidString, note: "Saved")
        )

        // First open in a different field: must surface recovery WITHOUT deleting the persisted file.
        let input1 = HostileHostInput()
        input1.id = otherDoc
        let m1 = KeyboardModel(channel: channel, input: input1, openApp: { _ in })
        m1.appear()
        #expect(input1.text == "")
        #expect(m1.recoveryText == "切好几次App也不能丢")
        #expect(channel.peekPendingInKeyboardResult() != nil)

        // Second switch + dismiss + reopen in same instance: still present!
        m1.disappear()
        m1.appear()
        #expect(m1.recoveryText == "切好几次App也不能丢")
        #expect(channel.peekPendingInKeyboardResult() != nil)

        // Simulated extension kill & reload into a brand-new KeyboardModel instance: still present!
        let input2 = HostileHostInput()
        input2.id = otherDoc
        let m2 = KeyboardModel(channel: channel, input: input2, openApp: { _ in })
        m2.appear()
        #expect(m2.recoveryText == "切好几次App也不能丢")

        // If host silently rejects insertRecovery(), recoveryText MUST reappear and stay persisted!
        input2.mode = .dropAll
        m2.insertionVerifyDelay = .milliseconds(30)
        m2.insertRecovery()
        await waitUntil(seconds: 2) { m2.recoveryText == "切好几次App也不能丢" }
        #expect(m2.recoveryText == "切好几次App也不能丢")
        #expect(channel.peekPendingInKeyboardResult() != nil)

        // Once host accepts insertRecovery(), text lands and persisted recovery is cleared.
        input2.mode = .normal
        m2.insertRecovery()
        #expect(input2.text == "切好几次App也不能丢")
        #expect(m2.recoveryText == nil)
        #expect(channel.peekPendingInKeyboardResult() == nil)

        // Dismiss clears persisted recovery cleanly.
        channel.savePendingInKeyboardResult(
            PendingInKeyboardResult(text: "点叉叉要清掉", documentID: nil)
        )
        let m3 = KeyboardModel(channel: channel, input: HostileHostInput(), openApp: { _ in })
        m3.appear()
        #expect(m3.recoveryText == "点叉叉要清掉")
        m3.dismissRecovery()
        #expect(m3.recoveryText == nil)
        #expect(channel.peekPendingInKeyboardResult() == nil)

        // Starting a new recording clears persisted recovery cleanly without blocking the mic.
        channel.savePendingInKeyboardResult(
            PendingInKeyboardResult(text: "重新录音要覆盖掉", documentID: nil)
        )
        try! channel.publish(KeyboardModelTests.alive(.ready))
        let m4 = KeyboardModel(channel: channel, input: HostileHostInput(), openApp: { _ in })
        m4.appear()
        #expect(m4.recoveryText == "重新录音要覆盖掉")
        m4.press()
        #expect(m4.isRecording)
        #expect(m4.recoveryText == nil)
        #expect(channel.peekPendingInKeyboardResult() == nil)
    }

    @Test func hostUndeliveredResultSurvivesExpiredHostStateAndNilDocumentID() {
        // 1) Expired host state with unacknowledged resultID still recovers on cold reload.
        let ch1 = testChannel()
        try! ch1.acknowledge(2)
        let expired = DictationState(
            phase: .done,
            result: "过期后也不能丢",
            resultID: 3,
            command: 3,
            aliveUntil: Date().addingTimeInterval(-60)
        )
        try! ch1.publish(expired)
        let m1 = KeyboardModel(channel: ch1, input: HostileHostInput(), openApp: { _ in })
        #expect(m1.recoveryText == "过期后也不能丢")

        // 2) Returning with nil documentIdentifier and unacknowledged resultID recovers without premature acknowledge.
        let ch2 = testChannel()
        try! ch2.publish(KeyboardModelTests.alive(.ready))
        let input2 = HostileHostInput()
        input2.id = nil
        let m2 = KeyboardModel(channel: ch2, input: input2, openApp: { _ in })
        m2.appear()
        m2.disappear()
        try! ch2.publish(KeyboardModelTests.alive(.done, resultID: 9, result: "空文档ID也不能静默丢", command: 4))
        m2.appear()
        #expect(m2.recoveryText == "空文档ID也不能静默丢")
        #expect(ch2.acknowledgedResultID() == 0)

        // Subsequent extension reload still sees the unacknowledged result.
        let m2Reloaded = KeyboardModel(channel: ch2, input: HostileHostInput(), openApp: { _ in })
        #expect(m2Reloaded.recoveryText == "空文档ID也不能静默丢")

        // 3) Zombie host state older than 24h or with .distantPast must NOT surface stale recovery.
        let ch3 = testChannel()
        let tooOld = DictationState(
            phase: .done,
            result: "超过24小时不应恢复",
            resultID: 1,
            command: 1,
            aliveUntil: Date().addingTimeInterval(-(25 * 60 * 60))
        )
        try! ch3.publish(tooOld)
        let m3 = KeyboardModel(channel: ch3, input: HostileHostInput(), openApp: { _ in })
        #expect(m3.recoveryText == nil)

        let ch4 = testChannel()
        let distantPast = DictationState(
            phase: .done,
            result: "distantPast不应恢复",
            resultID: 1,
            command: 1,
            aliveUntil: .distantPast
        )
        try! ch4.publish(distantPast)
        let m4 = KeyboardModel(channel: ch4, input: HostileHostInput(), openApp: { _ in })
        #expect(m4.recoveryText == nil)
    }
}
