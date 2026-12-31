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
        #expect(channel.uiLabConfig().keyboardRecordingUX == .fullPad)
        #expect(!channel.uiLabConfig().isAnyExperimentActive)

        try channel.setUILabConfig(.dreamPreset)
        let loaded = channel.uiLabConfig()
        #expect(loaded == .dreamPreset)
        #expect(loaded.isAllDreamEnabled)
        #expect(loaded.keyboardRecordingUX == .fullPad)
        #expect(loaded.transcriptPacing == .instant)
        #expect(loaded.slowPolishSkipEnabled)
        #expect(loaded.polishFailRepolishEnabled)
        #expect(loaded.designFoundationV2)

        // Verify legacy persisted values migrate cleanly to .waveOrb
        let legacyJSON = Data(#"{"keyboardRecordingUX":"canvas","transcriptPacing":"soft","slowPolishSkipEnabled":true,"polishFailRepolishEnabled":false,"designFoundationV2":true}"#.utf8)
        let migrated = try JSONDecoder().decode(UILabConfig.self, from: legacyJSON)
        #expect(migrated.keyboardRecordingUX == .waveOrb)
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

    @Test @MainActor func repolishAfterFailureOffersRawAndInsertsPolishedOnce() throws {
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

        #expect(input.inserted.isEmpty)
        #expect(model.failedPolishRawText == "um raw spoken text")
        #expect(model.recoveryText == "um raw spoken text")
        #expect(!model.canUndo)

        model.repolishFailedTake()
        #expect(backend.repolishCalls == ["um raw spoken text"])
        #expect(input.inserted == ["Raw spoken text."])
        #expect(input.documentContextBeforeInput == "Raw spoken text.")
        #expect(model.recoveryText == nil)
        #expect(model.failedPolishRawText == nil)
        #expect(model.canUndo)
    }

    @Test @MainActor func polishFailureOffersRepolishEvenWhenUILabClassic() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("ui-lab-always-repolish-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let channel = DictationChannel(directory: dir, name: "test.voxt.always.repolish")
        #expect(channel.uiLabConfig() == .classic)
        let backend = MockInKeyboardBackend()
        backend.degradeOnFinish = true
        backend.finishOutcome = .success("raw fallback")
        let model = KeyboardModel(channel: channel, input: MockTextInput(), openApp: { _ in }, inKeyboardBackend: backend)
        model.appear()
        defer { model.disappear() }

        model.press()
        model.release()
        model.finish()
        #expect(model.failedPolishRawText == "raw fallback")
    }

    @Test @MainActor func routeAPolishFailureExposesRepolishAndDeliversRecovery() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("ui-lab-routea-repolish-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let channel = DictationChannel(directory: dir, name: "test.voxt.routea.repolish")
        try channel.publish(DictationState(
            phase: .ready,
            result: "",
            resultID: 0,
            aliveUntil: Date().addingTimeInterval(60)
        ))

        let input = MockTextInput()
        let model = KeyboardModel(channel: channel, input: input, openApp: { _ in })
        model.appear()
        defer { model.disappear() }

        try channel.publish(DictationState(
            phase: .done,
            result: "raw route a text",
            resultID: 1,
            message: "Polish timed out.",
            aliveUntil: Date().addingTimeInterval(60),
            polishFailed: true
        ))
        model.refresh()

        #expect(input.inserted.isEmpty)
        #expect(model.failedPolishRawText == "raw route a text")
        #expect(model.recoveryText == "raw route a text")

        model.repolishFailedTake()
        #expect(channel.command()?.action == .repolish)

        try channel.publish(DictationState(
            phase: .done,
            result: "Clean Route A text.",
            resultID: 2,
            message: "",
            aliveUntil: Date().addingTimeInterval(60),
            polishFailed: false
        ))
        model.refresh()

        // Inserts polished text once after retry succeeds and enables Undo.
        #expect(input.inserted == ["Clean Route A text."])
        #expect(input.documentContextBeforeInput == "Clean Route A text.")
        #expect(model.recoveryText == nil)
        #expect(model.failedPolishRawText == nil)
        #expect(model.canUndo)
    }

    @Test @MainActor func undoSurvivesDelayedReadBackAndTrimmedContext() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("ui-lab-undo-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        final class DelayedInput: TextInput {
            var documentIdentifier: UUID? = UUID()
            var documentContextBeforeInput: String? = "prefix "
            var documentContextAfterInput: String? = nil
            var selectedText: String? = nil
            func insertText(_ text: String) { /* simulates async XPC read-back lag */ }
            func deleteBackward() {}
        }

        let input = DelayedInput()
        let channel = DictationChannel(directory: dir, name: "test.voxt.undo.delayed")
        try channel.publish(DictationState(
            phase: .ready,
            result: "",
            resultID: 0,
            aliveUntil: Date().addingTimeInterval(60)
        ))
        let model = KeyboardModel(channel: channel, input: input, openApp: { _ in })
        model.appear()
        defer { model.disappear() }

        try channel.publish(DictationState(
            phase: .done,
            result: "hello world",
            resultID: 1,
            aliveUntil: Date().addingTimeInterval(60)
        ))
        model.refresh()

        #expect(!model.canUndo)

        // Host echoes inserted text asynchronously via fieldChanged()
        input.documentContextBeforeInput = "prefix hello world"
        model.fieldChanged()
        #expect(model.canUndo)

        // Host trims earlier prefix around same caret — Undo must remain available
        input.documentContextBeforeInput = "hello world"
        model.fieldChanged()
        #expect(model.canUndo)
    }

    @Test @MainActor func mossNonRealtimeConfigReportsNoLiveCaptions() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("ui-lab-moss-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let channel = DictationChannel(directory: dir, name: "test.voxt.moss.cap")
        let mossCfg = ExperimentalKeyboardMicConfig(
            enabled: true,
            speechEngine: "remote",
            speechPreset: "moss",
            speechEndpoint: "https://example.invalid/v1/audio/transcriptions",
            speechModel: "moss-transcribe"
        )
        try channel.setExperimentalMicConfig(mossCfg)
        let backend = MockInKeyboardBackend()
        let model = KeyboardModel(channel: channel, input: MockTextInput(), openApp: { _ in }, inKeyboardBackend: backend)
        model.appear()
        defer { model.disappear() }

        #expect(!model.asrStreamsPartials)
        #expect(!model.supportsRealtimeLiveCaptions)
    }

    @Test func fullPadGlassConfigAndLegacyMigrationRoundTrip() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("ui-lab-fullpad-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let channel = DictationChannel(directory: dir, name: "test.voxt.uilab.fullpad")
        let cfg = UILabConfig(keyboardRecordingUX: .fullPad, glassStyle: .liquidGlass)
        #expect(cfg.isAnyExperimentActive)
        try channel.setUILabConfig(cfg)

        let loaded = channel.uiLabConfig()
        #expect(loaded.keyboardRecordingUX == .fullPad)
        #expect(loaded.glassStyle == .liquidGlass)

        let tactileCfg = UILabConfig(keyboardRecordingUX: .fullPad, glassStyle: .tactile)
        try channel.setUILabConfig(tactileCfg)
        #expect(channel.uiLabConfig().glassStyle == .tactile)

        // Legacy persisted JSON without glassStyle must default cleanly to .tactile
        let legacyJSON = Data(#"{"keyboardRecordingUX":"fullPad","transcriptPacing":"instant","slowPolishSkipEnabled":true,"polishFailRepolishEnabled":true,"designFoundationV2":true}"#.utf8)
        let migrated = try JSONDecoder().decode(UILabConfig.self, from: legacyJSON)
        #expect(migrated.keyboardRecordingUX == .fullPad)
        #expect(migrated.glassStyle == .tactile)
    }

    @Test func fullPadKeyboardObeysUnifiedLanguageDirectionAAndDualGlassContract() throws {
        let viewURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // VoxtKitTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // VoxtKit
            .appendingPathComponent("Sources/VoxtKeyboard/KeyboardFullPadView.swift")
        let source = try String(contentsOf: viewURL, encoding: .utf8)

        #expect(source.contains(".tactile"))
        #expect(source.contains(".liquidGlass"))
        #expect(source.contains(".voxtGlass("))
        #expect(source.contains("VoxtGlassContainer"))
        #expect(source.contains("VoxtSiriWave.ribbonPaths("))
        #expect(source.contains("accessibilityReduceMotion"))
        #expect(source.contains("scrollEdgeEffectHidden(true, for: .all)") || source.contains("voxtDisableScrollEdgeEffects()"))
        #expect(!source.contains("VoxtRecordingDot("))
        #expect(!source.contains("VoxtStatusDot("))
        #expect(!source.contains(".blur("))
        #expect(!source.contains("·"))
        #expect(!source.contains("•"))
        #expect(source.contains("model.selectAudioInput("))
        #expect(source.contains("Back to bottom"))
        #expect(!source.contains("@ObservedObject var model: KeyboardModel"))
        #expect(source.contains("@GestureState"))
        #expect(source.contains("model.isConnectingMic"))
    }
}
