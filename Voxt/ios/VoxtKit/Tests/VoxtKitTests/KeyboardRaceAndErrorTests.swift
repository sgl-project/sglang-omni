import Foundation
import XCTest
@testable import VoxtBridge
@testable import VoxtKeyboard

@MainActor
final class KeyboardRaceAndErrorTests: XCTestCase {
    private final class StubInput: TextInput {
        var documentIdentifier: UUID? = UUID()
        var documentContextBeforeInput: String? = ""
        var documentContextAfterInput: String? = nil
        var selectedText: String? = nil

        func insertText(_ text: String) {
            documentContextBeforeInput = (documentContextBeforeInput ?? "") + text
        }

        func deleteBackward() {
            guard let before = documentContextBeforeInput, !before.isEmpty else { return }
            documentContextBeforeInput = String(before.dropLast())
        }
    }

    private final class SlowFinishBackend: InKeyboardVoiceBackend {
        var isAvailable = true
        var pendingFinish: (@MainActor (Result<String, Error>) -> Void)?
        private var rawSpeechHandler: (@MainActor (String) -> Void)?

        func start(
            onLevel: @escaping @MainActor (Float) -> Void,
            onFailure: @escaping @MainActor (String) -> Void
        ) -> Bool {
            onLevel(0.4)
            return true
        }

        func emitRawSpeech(_ text: String) {
            rawSpeechHandler?(text)
        }

        func finish(
            feature: DictationFeature,
            onComplete: @escaping @MainActor (Result<String, Error>) -> Void
        ) {
            pendingFinish = onComplete
        }

        func transcribeInterruptedPCM(
            _ pcm16: Data,
            feature: DictationFeature,
            liveTranscript: String,
            onComplete: @escaping @MainActor (Result<String, Error>) -> Void
        ) -> Bool {
            false
        }

        func cancel() {
            pendingFinish = nil
        }

        func teardown() {
            pendingFinish = nil
        }

        func setRawSpeechHandler(_ handler: (@MainActor (String) -> Void)?) {
            rawSpeechHandler = handler
        }
    }

    private func makeModel(backend: SlowFinishBackend, input: StubInput) throws -> (KeyboardModel, URL) {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("voxt-race-test-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let channel = DictationChannel(directory: dir, name: "dev.voxt.race.\(UUID().uuidString)")
        try channel.setLanguage("zh-Hans")
        try channel.setUILabConfig(UILabConfig(keyboardRecordingUX: .fullPad, slowPolishSkipEnabled: true))
        let model = KeyboardModel(
            channel: channel,
            input: input,
            openApp: { _ in },
            inKeyboardBackend: backend
        )
        model.slowPolishDelay = .milliseconds(40)
        return (model, dir)
    }

    func testUndoIsSuppressedBrieflyAfterSlowPolishSkipDisappears() async throws {
        let backend = SlowFinishBackend()
        let input = StubInput()
        let (model, dir) = try makeModel(backend: backend, input: input)
        defer { try? FileManager.default.removeItem(at: dir) }

        var fakeNow = Date(timeIntervalSince1970: 1_700_000_000)
        model.currentDate = { fakeNow }

        model.appear()
        model.press()
        model.release()
        model.finish()
        backend.emitRawSpeech("原始草稿")

        // Wait for showSlowPolishSkip to arm
        let deadline = Date().addingTimeInterval(1.0)
        while !model.showSlowPolishSkip && Date() < deadline {
            try await Task.sleep(for: .milliseconds(15))
        }
        XCTAssertTrue(model.showSlowPolishSkip, "Expected Use raw text button to appear")

        // LLM finishes just as user reaches for Use raw text
        backend.pendingFinish?(.success("整理好的结果"))
        XCTAssertEqual(input.documentContextBeforeInput, "整理好的结果")
        XCTAssertTrue(model.canUndo)
        XCTAssertFalse(model.showSlowPolishSkip)

        // Accidental tap on the same slot 0.10s later must NOT wipe the result
        fakeNow = fakeNow.addingTimeInterval(0.10)
        model.undo()
        XCTAssertEqual(input.documentContextBeforeInput, "整理好的结果")
        XCTAssertTrue(model.canUndo)

        // Intentional undo after cooldown (0.90s total) succeeds
        fakeNow = fakeNow.addingTimeInterval(0.80)
        model.undo()
        XCTAssertEqual(input.documentContextBeforeInput, "")
    }

    func testFastTakeUndoWorksImmediatelyWithoutCooldown() async throws {
        let backend = SlowFinishBackend()
        let input = StubInput()
        let (model, dir) = try makeModel(backend: backend, input: input)
        defer { try? FileManager.default.removeItem(at: dir) }

        var fakeNow = Date(timeIntervalSince1970: 1_700_000_100)
        model.currentDate = { fakeNow }
        model.slowPolishDelay = .seconds(10)

        model.appear()
        model.press()
        model.release()
        model.finish()
        backend.pendingFinish?(.success("快速结果"))
        XCTAssertFalse(model.showSlowPolishSkip)
        XCTAssertEqual(input.documentContextBeforeInput, "快速结果")

        fakeNow = fakeNow.addingTimeInterval(0.01)
        model.undo()
        XCTAssertEqual(input.documentContextBeforeInput, "")
    }

    func testFriendlyFailureMessageMapsRawTransportErrors() {
        let raw = "peer closed connection without sending complete message body (incomplete chunked read)"
        let zh = KeyboardModel.friendlyFailureMessage(for: raw, language: "zh-Hans")
        XCTAssertEqual(zh, "网络中途断开，请点重试")
        XCTAssertFalse(zh.lowercased().contains("peer closed"))
        for bad in ["遥测", "服务商", "提供商", "供应商", "纪要", "转写", "润色", "与", "输", "·", "•", "—", "语音模型", "画布"] {
            XCTAssertFalse(zh.contains(bad), "Forbidden token in zh-Hans error message: \(bad)")
        }

        let en = KeyboardModel.friendlyFailureMessage(for: raw, language: "en")
        XCTAssertEqual(en, "Connection dropped. Tap Retry.")

        let wrapped = "Speech service error (502): peer closed connection without sending complete message body"
        XCTAssertEqual(KeyboardModel.friendlyFailureMessage(for: wrapped, language: "zh-Hans"), "网络中途断开，请点重试")

        XCTAssertEqual(KeyboardModel.friendlyFailureMessage(for: "No speech was heard.", language: "zh-Hans"), "No speech was heard.")
        XCTAssertEqual(KeyboardModel.friendlyFailureMessage(for: "MOSS timeout", language: "zh-Hans"), "MOSS timeout")
        XCTAssertEqual(KeyboardModel.friendlyFailureMessage(for: "Connection refused", language: "zh-Hans"), "暂时连不上服务器，请点重试")
        XCTAssertEqual(KeyboardModel.friendlyFailureMessage(for: "The request timed out.", language: "zh-Hans"), "请求超时，请点重试")
    }
}
