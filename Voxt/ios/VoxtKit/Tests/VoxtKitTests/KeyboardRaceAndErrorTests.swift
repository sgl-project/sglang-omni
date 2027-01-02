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

        XCTAssertEqual(KeyboardModel.friendlyFailureMessage(for: "No speech was heard.", language: "zh-Hans"), "没有听到语音。")
        XCTAssertEqual(KeyboardModel.friendlyFailureMessage(for: "No speech was heard.", language: "en"), "No speech was heard.")
        XCTAssertEqual(KeyboardModel.friendlyFailureMessage(for: "MOSS timeout", language: "zh-Hans"), "MOSS timeout")
        XCTAssertEqual(KeyboardModel.friendlyFailureMessage(for: "Connection refused", language: "zh-Hans"), "暂时连不上服务器，请点重试")
        XCTAssertEqual(KeyboardModel.friendlyFailureMessage(for: "The request timed out.", language: "zh-Hans"), "请求超时，请点重试")
    }

    func testFriendlyFailureMessageLocalizesAllKeyboardPipelineErrors() {
        let forbidden = ["遥测", "服务商", "提供商", "供应商", "纪要", "转写", "润色", "与", "输", "·", "•", "—", "语音模型", "画布"]
        let zhCases: [(String, String)] = [
            ("No speech was heard.", "没有听到语音。"),
            ("Transcription failed.", "转录失败。"),
            ("Too noisy here — open Voxt for noise cancel.", "环境太吵，打开 Voxt 开启降噪"),
            ("WebKit microphone capture timed out.", "请求超时，请点重试"),
            ("In-keyboard capture is not configured.", "转录失败。"),
            ("Invalid speech service endpoint.", "转录失败。"),
            ("Speech service error (500): internal", "转录失败。"),
            ("Speech service error (502): peer closed connection without sending complete message body", "网络中途断开，请点重试"),
            ("Missing language model API key", "请在“设置 → 语言模型”中填写 API 密钥。"),
            ("MOSS timeout", "MOSS timeout"),
        ]
        for (raw, expected) in zhCases {
            let actual = KeyboardModel.friendlyFailureMessage(for: raw, language: "zh-Hans")
            XCTAssertEqual(actual, expected, "zh-Hans mismatch for \(raw)")
            for bad in forbidden {
                XCTAssertFalse(actual.contains(bad), "Forbidden token \(bad) in zh-Hans output for \(raw): \(actual)")
            }
        }
        XCTAssertEqual(KeyboardModel.friendlyFailureMessage(for: "No speech was heard.", language: "en"), "No speech was heard.")
        XCTAssertEqual(KeyboardModel.friendlyFailureMessage(for: "Transcription failed.", language: "en"), "Transcription failed.")
        XCTAssertEqual(KeyboardModel.friendlyFailureMessage(for: "Speech service error (500): internal", language: "en"), "Transcription failed.")
        XCTAssertEqual(KeyboardModel.friendlyFailureMessage(for: "Missing language model API key", language: "en"), "Add the API key in Settings → Language models.")
    }

    func testFormattedSavedAlertNeverMixesEnglishAndChinese() {
        XCTAssertEqual(
            KeyboardModel.formattedSavedAlert("No speech was heard.", saved: true, language: "zh-Hans"),
            "没有听到语音。录音已保存。"
        )
        XCTAssertEqual(
            KeyboardModel.formattedSavedAlert("No speech was heard.", saved: true, language: "en"),
            "No speech was heard. Your recording is saved."
        )
        XCTAssertEqual(
            KeyboardModel.formattedSavedAlert("Connection refused", saved: true, language: "zh-Hans"),
            "暂时连不上服务器，请点重试 录音已保存。"
        )
        XCTAssertEqual(
            KeyboardModel.formattedSavedAlert("No speech was heard.", saved: false, language: "zh-Hans"),
            "没有听到语音。"
        )
    }

    func testLanguageSyncsEvenWhenRetryableFailureOrProcessingExistsOnColdInit() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("voxt-lang-ssot-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let channel = DictationChannel(directory: dir, name: "dev.voxt.lang.\(UUID().uuidString)")
        try channel.setLanguage("", resolved: "zh-Hans")
        XCTAssertEqual(channel.language(), "")
        XCTAssertEqual(channel.resolvedLanguage(), "zh-Hans")

        let take = RetryableInKeyboardTake(feature: .transcribe, errorMessage: "No speech was heard.")
        channel.saveRetryableInKeyboardTake(take, pcm16: Data(repeating: 1, count: 1600))

        let input = StubInput()
        let model = KeyboardModel(channel: channel, input: input, openApp: { _ in })
        XCTAssertEqual(model.language, "zh-Hans", "language must sync before inKeyboardError early return")
        model.refresh(checkLanguage: true)
        XCTAssertEqual(model.language, "zh-Hans")

        // Transiently missing/unreadable language.json must preserve last valid language.
        try FileManager.default.removeItem(at: dir.appendingPathComponent("language.json"))
        XCTAssertNil(channel.resolvedLanguage())
        model.refresh(checkLanguage: true)
        XCTAssertEqual(model.language, "zh-Hans")
    }

    func testLanguageSyncStaysThrottledOnFastTicks() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("voxt-lang-cache-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let channel = DictationChannel(directory: dir, name: "dev.voxt.lang.cache.\(UUID().uuidString)")
        try channel.setLanguage("zh-Hans", resolved: "zh-Hans")
        XCTAssertEqual(channel.resolvedLanguage(), "zh-Hans")
        XCTAssertEqual(channel.resolvedLanguage(), "zh-Hans")

        // Immediate atomic write updates both disk and stat cache even within same millisecond.
        try channel.setLanguage("en", resolved: "en")
        XCTAssertEqual(channel.resolvedLanguage(), "en")
    }
}
