import Foundation
import Testing
import VoxtBridge
@testable import VoxtKeyboard

@Suite struct KeyboardBug161Tests {
    @MainActor
    private final class MockTextInput: TextInput {
        var documentIdentifier: UUID? = UUID()
        var documentContextBeforeInput: String?
        var documentContextAfterInput: String?
        var selectedText: String?
        var inserted: [String] = []
        var deleteCount = 0

        func insertText(_ text: String) {
            inserted.append(text)
            if let selected = selectedText, !selected.isEmpty {
                selectedText = nil
            }
            documentContextBeforeInput = (documentContextBeforeInput ?? "") + text
        }

        func deleteBackward() {
            deleteCount += 1
            guard let before = documentContextBeforeInput, !before.isEmpty else { return }
            documentContextBeforeInput = String(before.dropLast())
        }
    }

    @MainActor
    private final class MockInKeyboardBackend: InKeyboardVoiceBackend {
        var isAvailable = true
        var onPolishDegraded: (@MainActor (String) -> Void)?
        var finishOutcome: Result<String, Error> = .success("raw transcript")
        var repolishOutcome: Result<String, Error> = .success("Polished transcript.")
        var degradeOnFinish = false
        var deferFinish = false
        var deferredFinish: (() -> Void)?
        var repolishCalls: [String] = []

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
            let deliver = { [weak self] in
                guard let self else { return }
                if self.degradeOnFinish {
                    self.onPolishDegraded?("timeout")
                }
                onComplete(self.finishOutcome)
            }
            if deferFinish {
                deferredFinish = deliver
            } else {
                deliver()
            }
        }

        func cancel() {}
        func teardown() {}

        func setPolishDegradedHandler(_ handler: (@MainActor (String) -> Void)?) {
            onPolishDegraded = handler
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

    @Test @MainActor func repolishReplacesUneditedRawTextInPlaceWithoutDuplicating() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("b161-repolish-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let channel = DictationChannel(directory: dir, name: "test.voxt.b161.repolish")
        let backend = MockInKeyboardBackend()
        backend.degradeOnFinish = true
        backend.finishOutcome = .success("um raw spoken text")
        backend.repolishOutcome = .success("Raw spoken text.")

        let input = MockTextInput()
        input.documentContextBeforeInput = "prefix "
        let model = KeyboardModel(channel: channel, input: input, openApp: { _ in }, inKeyboardBackend: backend)
        model.appear()
        defer { model.disappear() }

        model.press()
        model.release()
        model.finish()

        #expect(input.documentContextBeforeInput == "prefix um raw spoken text")
        #expect(model.failedPolishRawText == "um raw spoken text")
        #expect(model.canUndo)

        model.repolishFailedTake()

        #expect(backend.repolishCalls == ["um raw spoken text"])
        #expect(input.documentContextBeforeInput == "prefix Raw spoken text.")
        #expect(model.recoveryText == nil)
        #expect(model.failedPolishRawText == nil)
        #expect(model.canUndo)

        model.undo()
        #expect(input.documentContextBeforeInput == "prefix ")
    }

    @Test @MainActor func repolishRouteAReplacesUneditedRawTextInPlace() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("b161-routea-repolish-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let channel = DictationChannel(directory: dir, name: "test.voxt.b161.routea.repolish")
        try channel.publish(DictationState(
            phase: .ready,
            result: "",
            resultID: 0,
            aliveUntil: Date().addingTimeInterval(60)
        ))

        let input = MockTextInput()
        input.documentContextBeforeInput = "start: "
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

        #expect(input.documentContextBeforeInput == "start: raw route a text")
        #expect(model.failedPolishRawText == "raw route a text")
        #expect(model.canUndo)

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

        #expect(input.documentContextBeforeInput == "start: Clean Route A text.")
        #expect(model.recoveryText == nil)
        #expect(model.failedPolishRawText == nil)
        #expect(model.canUndo)

        model.undo()
        #expect(input.documentContextBeforeInput == "start: ")
    }

    @Test @MainActor func repolishFallsBackToRecoveryWhenUserEditedOrMovedCaret() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("b161-repolish-edit-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let channel = DictationChannel(directory: dir, name: "test.voxt.b161.repolish.edit")
        let backend = MockInKeyboardBackend()
        backend.degradeOnFinish = true
        backend.finishOutcome = .success("raw spoken")
        backend.repolishOutcome = .success("Clean spoken.")

        let input = MockTextInput()
        input.documentContextBeforeInput = ""
        let model = KeyboardModel(channel: channel, input: input, openApp: { _ in }, inKeyboardBackend: backend)
        model.appear()
        defer { model.disappear() }

        model.press()
        model.release()
        model.finish()

        #expect(input.documentContextBeforeInput == "raw spoken")
        // Simulate user typing more text after raw insertion.
        input.documentContextBeforeInput = "raw spoken plus manual edit"
        model.fieldChanged()

        model.repolishFailedTake()

        #expect(input.documentContextBeforeInput == "raw spoken plus manual edit")
        #expect(input.deleteCount == 0)
        #expect(model.recoveryText == "Clean spoken.")
        #expect(model.failedPolishRawText == nil)
    }

    @Test @MainActor func polishFailurePersistsAcrossBackgroundDismissAndReopen() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("b161-persist-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let channel = DictationChannel(directory: dir, name: "test.voxt.b161.persist")
        let backend = MockInKeyboardBackend()
        backend.degradeOnFinish = true
        backend.deferFinish = true
        backend.finishOutcome = .success("raw background text")
        backend.repolishOutcome = .success("Polished background text.")

        let docID = UUID()
        let input = MockTextInput()
        input.documentIdentifier = docID
        let model = KeyboardModel(channel: channel, input: input, openApp: { _ in }, inKeyboardBackend: backend)
        model.appear()
        model.press()
        model.release()
        model.finish()
        // Dismiss while processing is still in flight, then let completion arrive off-screen.
        model.disappear()
        backend.deferredFinish?()

        let pending = channel.peekPendingInKeyboardResult()
        #expect(pending?.text == "raw background text")
        #expect(pending?.polishFailed == true)

        // Simulate extension reload on the same document field.
        let reloadedInput = MockTextInput()
        reloadedInput.documentIdentifier = docID
        let reloaded = KeyboardModel(channel: channel, input: reloadedInput, openApp: { _ in }, inKeyboardBackend: backend)
        reloaded.appear()
        defer { reloaded.disappear() }

        #expect(reloadedInput.documentContextBeforeInput == "raw background text")
        #expect(reloaded.failedPolishRawText == "raw background text")
    }

    @Test @MainActor func fieldChangedIgnoresTransientAllNilProxyReadback() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("b161-nil-readback-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let channel = DictationChannel(directory: dir, name: "test.voxt.b161.nilreadback")
        let backend = MockInKeyboardBackend()
        backend.finishOutcome = .success("hello world")

        let docID = UUID()
        let input = MockTextInput()
        input.documentIdentifier = docID
        input.documentContextBeforeInput = ""
        let model = KeyboardModel(channel: channel, input: input, openApp: { _ in }, inKeyboardBackend: backend)
        model.appear()
        defer { model.disappear() }

        model.press()
        model.release()
        model.finish()
        #expect(model.canUndo)

        // Simulate transient UIKit layout pass where proxy briefly returns all-nil context on same docID.
        input.documentContextBeforeInput = nil
        input.documentContextAfterInput = nil
        input.selectedText = nil
        model.fieldChanged()

        #expect(model.canUndo)
    }

    @Test func fullPadWaveSmootherInterpolatesSmoothlyAcross15HzSteps() {
        var smoother = FullPadWaveSmoother()
        let first = smoother.advance(target: 0.9, time: 0.0083)
        #expect(first > 0.0 && first < 0.9)

        var prev = first
        // Advance across ~65 ms at 120 Hz (8.3 ms per frame).
        for step in 2...8 {
            let t = Double(step) * (1.0 / 120.0)
            let v = smoother.advance(target: 0.9, time: t)
            #expect(v >= prev && v <= 0.9)
            prev = v
        }
        #expect(prev > first)

        // Verify smooth exponential decay when audio drops to 0.
        let afterDrop = smoother.advance(target: 0.0, time: 0.075)
        #expect(afterDrop > 0.0 && afterDrop < prev)
    }

    @Test func webKitInputOptionMergingUsesStableExternalIDs() {
        let webKit = [
            WebKitAudioDeviceSnapshot(id: "ephemeral-1", label: "iPhone Microphone", isBuiltIn: true),
            WebKitAudioDeviceSnapshot(id: "ephemeral-2", label: "Tesla Model 3 Hands-Free", isBuiltIn: false),
        ]
        let sessionPorts = [
            AudioInputOption(id: "Built-In Microphone", name: "iPhone Microphone", portType: "MicrophoneBuiltIn", isBuiltIn: true),
        ]

        let merged1 = AudioInputOption.mergeWebKitDevices(webKit, sessionPorts: sessionPorts)
        #expect(merged1.count == 2)
        #expect(merged1.contains(where: { $0.isBuiltIn && $0.id == "Built-In Microphone" }))
        #expect(merged1.contains(where: { !$0.isBuiltIn && $0.id == "webkit-ext:tesla model 3 hands-free" }))

        // Ephemeral WebKit IDs changing across extension reload must keep identical contextKey.
        let webKitReloaded = [
            WebKitAudioDeviceSnapshot(id: "different-99", label: "iPhone Microphone", isBuiltIn: true),
            WebKitAudioDeviceSnapshot(id: "different-42", label: "Tesla Model 3 Hands-Free", isBuiltIn: false),
        ]
        let merged2 = AudioInputOption.mergeWebKitDevices(webKitReloaded, sessionPorts: sessionPorts)
        #expect(AudioInputRoutePreferences.contextKey(for: merged1) == AudioInputRoutePreferences.contextKey(for: merged2))
    }
}
