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

    private enum MockError: Error {
        case timeout
    }

    @Test @MainActor func polishFailureDoesNotAutoInsertAndOffersRepolishAndInsertRaw() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("b162-no-auto-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let channel = DictationChannel(directory: dir, name: "test.voxt.b162.noauto")
        let backend = MockInKeyboardBackend()
        backend.degradeOnFinish = true
        backend.finishOutcome = .success("um raw spoken text")

        let input = MockTextInput()
        input.documentContextBeforeInput = "prefix "
        let model = KeyboardModel(channel: channel, input: input, openApp: { _ in }, inKeyboardBackend: backend)
        model.appear()
        defer { model.disappear() }

        model.press()
        model.release()
        model.finish()

        #expect(input.documentContextBeforeInput == "prefix ")
        #expect(input.inserted.isEmpty)
        #expect(model.recoveryText == "um raw spoken text")
        #expect(model.failedPolishRawText == "um raw spoken text")
        #expect(!model.canUndo)
        #expect(model.note.isEmpty)
    }

    @Test @MainActor func repolishFailureIsRepeatableAndPreservesRawOption() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("b162-repeat-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let channel = DictationChannel(directory: dir, name: "test.voxt.b162.repeat")
        let backend = MockInKeyboardBackend()
        backend.degradeOnFinish = true
        backend.finishOutcome = .success("raw spoken text")
        backend.repolishOutcome = .failure(MockError.timeout)

        let input = MockTextInput()
        input.documentContextBeforeInput = ""
        let model = KeyboardModel(channel: channel, input: input, openApp: { _ in }, inKeyboardBackend: backend)
        model.appear()
        defer { model.disappear() }

        model.press()
        model.release()
        model.finish()

        let token0 = model.repolishFailureToken
        model.repolishFailedTake()
        #expect(model.repolishFailureToken == token0 + 1)
        #expect(input.inserted.isEmpty)
        #expect(model.failedPolishRawText == "raw spoken text")
        #expect(model.recoveryText == "raw spoken text")
        #expect(model.note.isEmpty)

        model.repolishFailedTake()
        #expect(model.repolishFailureToken == token0 + 2)
        #expect(backend.repolishCalls == ["raw spoken text", "raw spoken text"])
        #expect(model.failedPolishRawText == "raw spoken text")
        #expect(model.recoveryText == "raw spoken text")
    }

    @Test @MainActor func repolishSuccessInsertsOnceAndEnablesUndo() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("b162-repolish-ok-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let channel = DictationChannel(directory: dir, name: "test.voxt.b162.repolish.ok")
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

        model.repolishFailedTake()

        #expect(backend.repolishCalls == ["um raw spoken text"])
        #expect(input.inserted == ["Raw spoken text."])
        #expect(input.deleteCount == 0)
        #expect(input.documentContextBeforeInput == "prefix Raw spoken text.")
        #expect(model.recoveryText == nil)
        #expect(model.failedPolishRawText == nil)
        #expect(model.canUndo)

        model.undo()
        #expect(input.documentContextBeforeInput == "prefix ")
    }

    @Test @MainActor func insertRawAfterPolishFailureInsertsOnceAndEnablesUndo() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("b162-insert-raw-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let channel = DictationChannel(directory: dir, name: "test.voxt.b162.insertraw")
        let backend = MockInKeyboardBackend()
        backend.degradeOnFinish = true
        backend.finishOutcome = .success("raw spoken text")

        let input = MockTextInput()
        input.documentContextBeforeInput = "lead: "
        let model = KeyboardModel(channel: channel, input: input, openApp: { _ in }, inKeyboardBackend: backend)
        model.appear()
        defer { model.disappear() }

        model.press()
        model.release()
        model.finish()

        model.insertRecovery()

        #expect(input.inserted == ["raw spoken text"])
        #expect(input.documentContextBeforeInput == "lead: raw spoken text")
        #expect(model.recoveryText == nil)
        #expect(model.failedPolishRawText == nil)
        #expect(model.note.isEmpty)
        #expect(model.canUndo)

        model.undo()
        #expect(input.documentContextBeforeInput == "lead: ")
    }

    @Test @MainActor func dismissRecoveryClearsPolishFailureStateWithoutInserting() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("b162-dismiss-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let channel = DictationChannel(directory: dir, name: "test.voxt.b162.dismiss")
        let backend = MockInKeyboardBackend()
        backend.degradeOnFinish = true
        backend.finishOutcome = .success("raw spoken text")

        let input = MockTextInput()
        input.documentContextBeforeInput = "keep"
        let model = KeyboardModel(channel: channel, input: input, openApp: { _ in }, inKeyboardBackend: backend)
        model.appear()
        defer { model.disappear() }

        model.press()
        model.release()
        model.finish()

        model.dismissRecovery()

        #expect(input.documentContextBeforeInput == "keep")
        #expect(input.inserted.isEmpty)
        #expect(model.recoveryText == nil)
        #expect(model.failedPolishRawText == nil)
        #expect(!model.canUndo)
    }

    @Test @MainActor func routeAPolishFailureDoesNotAutoInsertAndSupportsRepolishAndUndo() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("b162-routea-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let channel = DictationChannel(directory: dir, name: "test.voxt.b162.routea")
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

        #expect(input.inserted.isEmpty)
        #expect(input.documentContextBeforeInput == "start: ")
        #expect(model.recoveryText == "raw route a text")
        #expect(model.failedPolishRawText == "raw route a text")
        #expect(!model.canUndo)

        // First retry fails again: repeatable shake token increments, raw stays available.
        let token0 = model.repolishFailureToken
        model.repolishFailedTake()
        #expect(channel.command()?.action == .repolish)
        try channel.publish(DictationState(
            phase: .done,
            result: "raw route a text",
            resultID: 2,
            message: "Polish timed out again.",
            aliveUntil: Date().addingTimeInterval(60),
            polishFailed: true
        ))
        model.refresh()
        #expect(model.repolishFailureToken == token0 + 1)
        #expect(model.recoveryText == "raw route a text")
        #expect(model.failedPolishRawText == "raw route a text")
        #expect(input.inserted.isEmpty)

        // Second retry succeeds: inserts polished text once and enables Undo.
        model.repolishFailedTake()
        try channel.publish(DictationState(
            phase: .done,
            result: "Clean Route A text.",
            resultID: 3,
            message: "",
            aliveUntil: Date().addingTimeInterval(60),
            polishFailed: false
        ))
        model.refresh()

        #expect(input.inserted == ["Clean Route A text."])
        #expect(input.documentContextBeforeInput == "start: Clean Route A text.")
        #expect(model.recoveryText == nil)
        #expect(model.failedPolishRawText == nil)
        #expect(model.canUndo)

        model.undo()
        #expect(input.documentContextBeforeInput == "start: ")
    }

    @Test @MainActor func polishFailurePersistsAcrossBackgroundDismissAndReopen() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("b162-persist-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let channel = DictationChannel(directory: dir, name: "test.voxt.b162.persist")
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
        model.disappear()
        backend.deferredFinish?()

        let pending = channel.peekPendingInKeyboardResult()
        #expect(pending?.text == "raw background text")
        #expect(pending?.polishFailed == true)

        let reloadedInput = MockTextInput()
        reloadedInput.documentIdentifier = docID
        let reloaded = KeyboardModel(channel: channel, input: reloadedInput, openApp: { _ in }, inKeyboardBackend: backend)
        reloaded.appear()
        defer { reloaded.disappear() }

        // Must NOT auto-insert even on the same field when polish failed.
        #expect(reloadedInput.inserted.isEmpty)
        #expect(reloadedInput.documentContextBeforeInput == nil)
        #expect(reloaded.recoveryText == "raw background text")
        #expect(reloaded.failedPolishRawText == "raw background text")
    }

    @Test @MainActor func fieldChangedIgnoresTransientAllNilProxyReadback() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("b162-nil-readback-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let channel = DictationChannel(directory: dir, name: "test.voxt.b162.nilreadback")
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
        for step in 2...8 {
            let t = Double(step) * (1.0 / 120.0)
            let v = smoother.advance(target: 0.9, time: t)
            #expect(v >= prev && v <= 0.9)
            prev = v
        }
        #expect(prev > first)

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

        let webKitReloaded = [
            WebKitAudioDeviceSnapshot(id: "different-99", label: "iPhone Microphone", isBuiltIn: true),
            WebKitAudioDeviceSnapshot(id: "different-42", label: "Tesla Model 3 Hands-Free", isBuiltIn: false),
        ]
        let merged2 = AudioInputOption.mergeWebKitDevices(webKitReloaded, sessionPorts: sessionPorts)
        #expect(AudioInputRoutePreferences.contextKey(for: merged1) == AudioInputRoutePreferences.contextKey(for: merged2))
    }
}
