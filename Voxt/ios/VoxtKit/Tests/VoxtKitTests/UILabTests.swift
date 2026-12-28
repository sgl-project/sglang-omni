import Foundation
import Testing
import VoxtBridge
@testable import VoxtKeyboard

@Suite struct UILabTests {
    @MainActor
    private final class MockTextInput: TextInput {
        var documentIdentifier: UUID? = UUID()
        var documentContextBeforeInput: String?
        var documentContextAfterInput: String?
        var selectedText: String?
        var inserted: [String] = []

        func insertText(_ text: String) {
            inserted.append(text)
            documentContextBeforeInput = (documentContextBeforeInput ?? "") + text
        }

        func deleteBackward() {
            guard let before = documentContextBeforeInput, !before.isEmpty else { return }
            documentContextBeforeInput = String(before.dropLast())
        }
    }

    @MainActor
    private final class MockInKeyboardBackend: InKeyboardVoiceBackend {
        var isAvailable = true
        var onRawSpeech: (@MainActor (String) -> Void)?
        var onPolishDegraded: (@MainActor (String) -> Void)?
        var finishOutcome: Result<String, Error> = .success("raw transcript")
        var repolishOutcome: Result<String, Error> = .success("Polished transcript.")
        var degradeOnFinish = false
        var repolishCalls: [String] = []
        var useRawCalled = false

        func start(
            onLevel: @escaping @MainActor (Float) -> Void,
            onFailure: @escaping @MainActor (String) -> Void
        ) -> Bool {
            true
        }

        func finish(
            feature: DictationFeature,
            onComplete: @escaping @MainActor (Result<String, Error>) -> Void
        ) {
            if degradeOnFinish {
                onPolishDegraded?("timeout")
            }
            onComplete(finishOutcome)
        }

        func cancel() {}
        func teardown() {}

        func setRawSpeechHandler(_ handler: (@MainActor (String) -> Void)?) {
            onRawSpeech = handler
        }

        func setPolishDegradedHandler(_ handler: (@MainActor (String) -> Void)?) {
            onPolishDegraded = handler
        }

        func useRawNow() -> Bool {
            useRawCalled = true
            return true
        }

        func repolishRawText(
            _ rawText: String,
            onComplete: @escaping @MainActor (Result<String, Error>) -> Void
        ) -> Bool {
            repolishCalls.append(rawText)
            onComplete(repolishOutcome)
            return true
        }
    }

    @Test func uiLabConfigRoundTripsThroughDictationChannel() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("ui-lab-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let channel = DictationChannel(directory: dir, name: "test.voxt.uilab")
        #expect(channel.uiLabConfig() == .classic)
        #expect(!channel.uiLabConfig().isAnyExperimentActive)

        try channel.setUILabConfig(.dreamPreset)
        let loaded = channel.uiLabConfig()
        #expect(loaded == .dreamPreset)
        #expect(loaded.isAllDreamEnabled)
        #expect(loaded.keyboardRecordingUX == .canvas)
        #expect(loaded.transcriptPacing == .soft)
        #expect(loaded.slowPolishSkipEnabled)
        #expect(loaded.polishFailRepolishEnabled)
        #expect(loaded.designFoundationV2)
    }

    @Test @MainActor func slowPolishSkipAppearsAfterDelayAndResetsOnUseRaw() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("ui-lab-skip-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let channel = DictationChannel(directory: dir, name: "test.voxt.uilab.skip")
        try channel.setUILabConfig(.dreamPreset)
        let backend = MockInKeyboardBackend()
        let input = MockTextInput()
        let model = KeyboardModel(channel: channel, input: input, openApp: { _ in }, inKeyboardBackend: backend)
        model.slowPolishDelay = .milliseconds(40)
        model.appear()
        defer { model.disappear() }

        model.press()
        model.release()
        // Hold completion open by overriding finish inside a custom scenario: use direct processing state via backend callback check.
        #expect(!model.showSlowPolishSkip)

        let rawChannel = DictationChannel(directory: dir.appendingPathComponent("live"), name: "test.voxt.uilab.skip.live")
        try FileManager.default.createDirectory(at: dir.appendingPathComponent("live"), withIntermediateDirectories: true)
        try rawChannel.setUILabConfig(.dreamPreset)
        let holdBackend = HoldingFinishBackend()
        let holdModel = KeyboardModel(channel: rawChannel, input: MockTextInput(), openApp: { _ in }, inKeyboardBackend: holdBackend)
        holdModel.slowPolishDelay = .milliseconds(30)
        holdModel.appear()
        defer { holdModel.disappear() }

        holdModel.press()
        holdModel.release()
        holdModel.finish()
        holdBackend.onRawSpeech?("hello world")
        #expect(!holdModel.showSlowPolishSkip)

        try await Task.sleep(for: .milliseconds(90))
        #expect(holdModel.showSlowPolishSkip)
        #expect(holdModel.canUseRawNow)

        holdModel.useRawNow()
        #expect(!holdModel.showSlowPolishSkip)
        #expect(holdBackend.useRawCalled)
    }

    @MainActor
    private final class HoldingFinishBackend: InKeyboardVoiceBackend {
        var isAvailable = true
        var onRawSpeech: (@MainActor (String) -> Void)?
        var useRawCalled = false
        var savedCompletion: (@MainActor (Result<String, Error>) -> Void)?

        func start(onLevel: @escaping @MainActor (Float) -> Void, onFailure: @escaping @MainActor (String) -> Void) -> Bool { true }
        func finish(feature: DictationFeature, onComplete: @escaping @MainActor (Result<String, Error>) -> Void) {
            savedCompletion = onComplete
        }
        func cancel() { savedCompletion = nil }
        func teardown() {}
        func setRawSpeechHandler(_ handler: (@MainActor (String) -> Void)?) { onRawSpeech = handler }
        func useRawNow() -> Bool {
            useRawCalled = true
            return true
        }
    }

    @Test @MainActor func repolishAfterFailureOffersSafeRecoveryWithoutOverwriting() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("ui-lab-repolish-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let channel = DictationChannel(directory: dir, name: "test.voxt.uilab.repolish")
        try channel.setUILabConfig(.dreamPreset)
        let backend = MockInKeyboardBackend()
        backend.degradeOnFinish = true
        backend.finishOutcome = .success("um raw spoken text")
        backend.repolishOutcome = .success("Raw spoken text.")

        let input = MockTextInput()
        let model = KeyboardModel(channel: channel, input: input, openApp: { _ in }, inKeyboardBackend: backend)
        model.appear()
        defer { model.disappear() }

        model.press()
        model.release()
        model.finish()

        #expect(input.inserted == ["um raw spoken text"])
        #expect(model.failedPolishRawText == "um raw spoken text")
        #expect(model.recoveryText == nil)

        model.repolishFailedTake()
        #expect(backend.repolishCalls == ["um raw spoken text"])
        // Never overwrites already-typed text; offers polished text via recovery pill instead.
        #expect(input.inserted == ["um raw spoken text"])
        #expect(model.recoveryText == "Raw spoken text.")
        #expect(model.failedPolishRawText == nil)
    }
}
